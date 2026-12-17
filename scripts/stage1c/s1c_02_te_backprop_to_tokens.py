#!/usr/bin/env python3
"""Stage 1C Step 2: Raw Logit Lens + Exact Backprop Through Qwen3-VL TE (49 -> 0) to Discrete Tokens p*.

STRICT ZERO-CHEAT PIPELINE (2026-12-15 Operator Ruling):
  - Inputs: ONLY the optimal Layer-50 states c* produced by `s1c_01_dit_backprop_to_l50.py`.
  - Phase A (One 96 GiB GPU, ~69 GiB VRAM):
      Load frozen Qwen3-VL-32B BF16 Layers 0..49 (gradient checkpointing enabled) + native BF16
      tail (Layers 50..63 -> norm -> lm_head).
      1) Run parameter-free RAW LOGIT LENS (`L50 direct` and `L63 causal`, ZERO chat prompt!) on c*.
      2) Run exact autograd backprop through TE Layers 49 -> 0 to `embed_tokens` + gradient-guided
         discrete coordinate swaps (GCG-Lite / PEZ) minimizing:
           L(p) = MSE(TE_L50(p)[:, 1:], c*[:, 1:]) + lambda_cos * (1 - cos) + beta * NLL_TE(p)
         sweeping intrinsic TE fluency weight `beta in {0.0, 0.05, 0.25}` (mapping the exact
         H3-fidelity vs. readable-English Pareto frontier!). BOS Token-0 stays strictly frozen.
  - Phase B (after freeing TE, optional `--verify-dit`):
      Load H3 DiT BF16 + VAEs to score every recovered discrete prompt p* on strictly held-out
      sigmas (FM MSE, cProjCos) and render closed-loop verification contact strips.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/weights/ai/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import musubi_tuner.minimax_h3.text_encoder as te_mod
from musubi_tuner.minimax_h3.audio_vae import load_audio_vae
from musubi_tuner.minimax_h3.model import load_h3_transformer
from musubi_tuner.minimax_h3.sampling import write_joint_av
from musubi_tuner.minimax_h3.text_encoder import load_h3_processor, load_h3_text_encoder
from musubi_tuner.minimax_h3.video_vae import load_video_vae

from s1c_01_dit_backprop_to_l50 import (
    evaluate_conditioning_on_sigmas,
    render_continuous_ceiling,
    save_contact_strip,
)
from s1c_common import (
    AVAE_PATH,
    DEFAULT_CLIPS,
    DIT_BF16_PATH,
    FLUENCY_BETAS,
    H3_SNAP,
    HELDOUT_SIGMAS,
    REPO_STAGE1C_RESULTS,
    STAGE1B_DIR,
    STAGE1C_OUT_DIR,
    TAIL_DIR,
    TE_BF16_PATH,
    VVAE_PATH,
    build_allowed_vocab_mask,
    compute_gcg_swap_scores,
    enable_frozen_te_grad_checkpointing,
    free_gpu,
    load_qwen3vl_tail_bf16,
    log,
    propose_gcg_candidates,
    run_raw_logit_lens,
    te_intrinsic_nll_from_h50,
)


def _match_loss_and_metrics(
    h50: torch.Tensor,
    c_star: torch.Tensor,
    *,
    prefix_freeze_len: int,
    cos_weight: float,
) -> tuple[torch.Tensor, float, float]:
    a = h50[:, prefix_freeze_len:, :].float()
    b = c_star[:, prefix_freeze_len:, :].float()
    mse = F.mse_loss(a, b)
    cos = F.cosine_similarity(a, b, dim=-1).mean()
    loss = mse + float(cos_weight) * (1.0 - cos)
    return loss, float(mse.detach().item()), float(cos.detach().item())


def invert_c_star_to_discrete_tokens(
    head_lm,
    tail_lm,
    lm_head,
    c_star: torch.Tensor,
    init_ids: torch.Tensor,
    allowed_mask: torch.Tensor,
    *,
    beta_fluency: float,
    cos_weight: float,
    steps: int,
    num_candidates: int,
    prefix_freeze_len: int,
) -> dict:
    """Exact backprop through Qwen3-VL TE Layers 49 -> 0 + greedy exact GCG-Lite coordinate swaps."""
    device = next(head_lm.parameters()).device
    embed_w = head_lm.embed_tokens.weight  # [V, 5120] BF16, frozen
    L = init_ids.shape[1]
    pos_ids = torch.arange(0, L, device=device).view(1, 1, L).expand(3, 1, L)

    cur_ids = init_ids.to(device).clone()
    c_tgt = c_star.to(device=device, dtype=torch.float32)

    @torch.no_grad()
    def _eval_discrete(ids_1xL: torch.Tensor) -> tuple[float, float, float, float, torch.Tensor]:
        h50 = head_lm(input_ids=ids_1xL, position_ids=pos_ids, use_cache=False).last_hidden_state
        m_loss, mse_v, cos_v = _match_loss_and_metrics(
            h50, c_tgt, prefix_freeze_len=prefix_freeze_len, cos_weight=cos_weight
        )
        nll_v = float(te_intrinsic_nll_from_h50(h50, ids_1xL, tail_lm, lm_head).item())
        tot = float(m_loss.item()) + float(beta_fluency) * nll_v
        return tot, mse_v, cos_v, nll_v, h50

    cur_tot, cur_mse, cur_cos, cur_nll, cur_h50 = _eval_discrete(cur_ids)
    init_summary = {"total": cur_tot, "mse": cur_mse, "cos": cur_cos, "nll": cur_nll}
    accepted = 0
    history = [{"step": 0, "total": round(cur_tot, 5), "mse": round(cur_mse, 5), "cos": round(cur_cos, 4), "nll": round(cur_nll, 4)}]

    for step in range(1, steps + 1):
        # Exact autograd backward through TE layers 49 -> 0 (and tail if beta > 0) to inputs_embeds E
        e_in = head_lm.embed_tokens(cur_ids).detach().requires_grad_(True)
        h50 = head_lm(inputs_embeds=e_in, position_ids=pos_ids, use_cache=False).last_hidden_state
        m_loss, _, _ = _match_loss_and_metrics(
            h50, c_tgt, prefix_freeze_len=prefix_freeze_len, cos_weight=cos_weight
        )
        if beta_fluency > 0.0:
            nll_loss = te_intrinsic_nll_from_h50(h50, cur_ids, tail_lm, lm_head)
            loss = m_loss + float(beta_fluency) * nll_loss
        else:
            loss = m_loss
        loss.backward()

        grad_e = e_in.grad.detach()
        scores = compute_gcg_swap_scores(
            grad_e,
            e_in.detach(),
            embed_w,
            allowed_mask=allowed_mask,
            prefix_freeze_len=prefix_freeze_len,
        )
        candidates = propose_gcg_candidates(
            cur_ids,
            scores,
            num_candidates=num_candidates,
            topk_per_pos=4,
            prefix_freeze_len=prefix_freeze_len,
        )
        del e_in, h50, grad_e, scores

        # Exact discrete forward verification over top candidates (strictly monotonic acceptance)
        best_cand = None
        best_stats = (cur_tot, cur_mse, cur_cos, cur_nll, cur_h50)
        for _pos, _tid, _pred_gain, cand_ids in candidates:
            tot, mse_v, cos_v, nll_v, h50_c = _eval_discrete(cand_ids)
            if tot < best_stats[0] - 1e-7:
                best_cand = cand_ids
                best_stats = (tot, mse_v, cos_v, nll_v, h50_c)

        if best_cand is not None:
            cur_ids = best_cand
            cur_tot, cur_mse, cur_cos, cur_nll, cur_h50 = best_stats
            accepted += 1
        else:
            # Converged locally at current coordinate neighborhood
            if step >= 10:
                history.append({
                    "step": step,
                    "total": round(cur_tot, 5),
                    "mse": round(cur_mse, 5),
                    "cos": round(cur_cos, 4),
                    "nll": round(cur_nll, 4),
                    "early_stop": True,
                })
                break

        if step % 10 == 0 or step == steps:
            history.append({
                "step": step,
                "total": round(cur_tot, 5),
                "mse": round(cur_mse, 5),
                "cos": round(cur_cos, 4),
                "nll": round(cur_nll, 4),
            })

    return {
        "token_ids": cur_ids[0].detach().cpu(),
        "h50": cur_h50[0].detach().cpu().to(torch.bfloat16),
        "accepted_swaps": accepted,
        "init": {k: round(v, 5) for k, v in init_summary.items()},
        "final": {
            "total": round(cur_tot, 5),
            "mse": round(cur_mse, 5),
            "cos": round(cur_cos, 4),
            "nll": round(cur_nll, 4),
            "perplexity": round(float(min(1e6, torch.exp(torch.tensor(cur_nll)).item())), 2),
        },
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 1C Step 2: Raw Logit Lens + Exact TE (49->0) Backprop")
    ap.add_argument("--clips", nargs="+", default=list(DEFAULT_CLIPS))
    ap.add_argument("--arms", nargs="+", default=["armA_cold", "armB_plato_warm"])
    ap.add_argument("--betas", nargs="+", type=float, default=list(FLUENCY_BETAS))
    ap.add_argument("--gcg-steps", type=int, default=60, help="Max GCG-Lite coordinate swap steps per clip x arm x beta")
    ap.add_argument("--num-candidates", type=int, default=16, help="Top gradient-scored single-token swaps verified per step")
    ap.add_argument("--cos-weight", type=float, default=2.0, help="Weight on (1 - cosine) alongside Layer-50 MSE")
    ap.add_argument("--prefix-freeze-len", type=int, default=1)
    ap.add_argument("--init-from-logit-lens", action="store_true", help="Seed GCG-Lite from raw L63 logit-lens IDs (still 0-chat, 0-ViT)")
    ap.add_argument("--verify-dit", action="store_true", help="Phase B: score recovered discrete p* in H3 DiT & render contact strips")
    ap.add_argument("--in-dir", type=Path, default=STAGE1C_OUT_DIR)
    ap.add_argument("--tag", type=str, default="", help="Optional suffix for repo JSON file")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    device = torch.device("cuda:0")
    te_mod.H3_REPO_ID = str(H3_SNAP)
    REPO_STAGE1C_RESULTS.mkdir(parents=True, exist_ok=True)

    l50_path = args.in_dir / "stage1c_l50_states.safetensors"
    init_path = args.in_dir / "stage1c_init_states.safetensors"
    if not l50_path.exists():
        raise FileNotFoundError(f"Missing Step 1 output {l50_path}; run s1c_01_dit_backprop_to_l50.py first")

    processor = load_h3_processor()
    tok = processor.tokenizer

    log("Phase A: Loading frozen Qwen3-VL-32B BF16 (0..49) + native tail (50..63 -> norm -> lm_head) ...")
    te_full = load_h3_text_encoder(TE_BF16_PATH.resolve(), device=str(device), dtype=torch.bfloat16)
    head_lm = te_full.language_model
    enable_frozen_te_grad_checkpointing(head_lm)

    tail_lm, lm_head = load_qwen3vl_tail_bf16(
        TAIL_DIR, device=device, dtype=torch.bfloat16, gradient_checkpointing=True
    )
    tail_lm.rotary_emb = head_lm.rotary_emb
    allowed_mask = build_allowed_vocab_mask(tok, head_lm.embed_tokens.weight.shape[0], device=device)
    log(f"Qwen3-VL BF16 (0..63) ready in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    saved_discrete: dict[str, torch.Tensor] = {}
    results_per_clip = []

    with safe_open(str(l50_path), framework="pt") as f_l50:
        neutral_ids = f_l50.get_tensor("neutral_ids").unsqueeze(0)  # [1, L]
        c0_tags = f_l50.get_tensor("c0_tags")

        for cid in args.clips:
            clip_entry = {"id": cid, "arms": {}}
            for arm_name in args.arms:
                key = f"{cid}__{arm_name}__c_star"
                if key not in f_l50.keys():
                    log(f"  [skip] missing {key}")
                    continue
                c_star = f_l50.get_tensor(key).unsqueeze(0)  # [1, L, 5120]

                # 1) Pure-MI parameter-free Raw Logit Lens (ZERO chat prompt!)
                lens = run_raw_logit_lens(c_star, tail_lm, lm_head, tok, topk=5)
                log(
                    f"  [{cid} | {arm_name}] Raw L63 Lens (p1={lens['l63_causal']['mean_top1_prob']:.3f}): "
                    f"{lens['l63_causal']['greedy_text'][:110]}"
                )

                # Choose discrete initialization (BOS Token-0 always preserved from neutral_ids!)
                if args.init_from_logit_lens:
                    lens_ids = torch.tensor([lens["l63_causal"]["greedy_ids"]], dtype=torch.long)
                    # Replace any disallowed/special ID with neutral filler and keep slot 0 intact
                    lens_ids[:, : args.prefix_freeze_len] = neutral_ids[:, : args.prefix_freeze_len]
                    ok_cpu = allowed_mask.cpu()
                    bad = ~ok_cpu[lens_ids]
                    bad[:, : args.prefix_freeze_len] = False
                    lens_ids = torch.where(bad, neutral_ids, lens_ids)
                    seed_ids = lens_ids
                else:
                    seed_ids = neutral_ids.clone()

                # 2) Exact TE (49 -> 0) Backprop + GCG-Lite discrete coordinate swaps across fluency betas
                beta_runs = {}
                for beta in args.betas:
                    b_tag = f"beta_{beta:.2f}".replace(".", "p")
                    t_b = time.time()
                    inv = invert_c_star_to_discrete_tokens(
                        head_lm,
                        tail_lm,
                        lm_head,
                        c_star,
                        seed_ids,
                        allowed_mask,
                        beta_fluency=beta,
                        cos_weight=args.cos_weight,
                        steps=args.gcg_steps,
                        num_candidates=args.num_candidates,
                        prefix_freeze_len=args.prefix_freeze_len,
                    )
                    decoded_text = tok.decode(inv["token_ids"].tolist(), skip_special_tokens=True).replace("\n", " ").strip()
                    saved_discrete[f"{cid}__{arm_name}__{b_tag}__ids"] = inv["token_ids"].clone().contiguous()
                    saved_discrete[f"{cid}__{arm_name}__{b_tag}__h50"] = inv["h50"].clone().contiguous()
                    beta_runs[b_tag] = {
                        "beta": beta,
                        "runtime_s": round(time.time() - t_b, 1),
                        "accepted_swaps": inv["accepted_swaps"],
                        "init": inv["init"],
                        "final": inv["final"],
                        "token_ids": inv["token_ids"].tolist(),
                        "decoded_text": decoded_text,
                        "history": inv["history"],
                    }
                    log(
                        f"    [{cid} | {arm_name} | {b_tag}] swaps={inv['accepted_swaps']:2d} | "
                        f"L50_mse={inv['final']['mse']:.4f} cos={inv['final']['cos']:.4f} "
                        f"ppl={inv['final']['perplexity']:.1f} | text: {decoded_text[:100]}"
                    )

                clip_entry["arms"][arm_name] = {
                    "raw_logit_lens": lens,
                    "gcg_pareto": beta_runs,
                }
            results_per_clip.append(clip_entry)

    saved_discrete["c0_tags"] = c0_tags.clone().contiguous()
    save_file(saved_discrete, str(args.in_dir / "stage1c_discrete_tokens.safetensors"))

    del te_full, head_lm, tail_lm, lm_head
    free_gpu()
    log(f"Phase A complete & Qwen3-VL freed | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    # ==========================================================================
    #  PHASE B (Optional): CLOSED-LOOP H3 DiT VERIFICATION ON HELD-OUT SIGMAS
    # ==========================================================================
    if args.verify_dit:
        log("Phase B: Loading H3 DiT BF16 + VAEs for closed-loop discrete p* verification ...")
        with torch.no_grad():
            dit = load_h3_transformer(DIT_BF16_PATH.resolve(), device=str(device), dtype=torch.bfloat16, attn_mode="sdpa")
            dit.eval()
            vvae = load_video_vae(VVAE_PATH.resolve(), device=str(device), dtype=torch.float16)
            avae = load_audio_vae(AVAE_PATH.resolve(), device=str(device), dtype=torch.float32)

            strip_dir = args.in_dir / "discrete_closedloop"
            strip_dir.mkdir(parents=True, exist_ok=True)
            with (
                safe_open(str(STAGE1B_DIR / "eval_latents.safetensors"), framework="pt") as f_lat,
                safe_open(str(init_path), framework="pt") as f_init,
                safe_open(str(l50_path), framework="pt") as f_l50,
            ):
                blank_h = f_init.get_tensor("blank_h").unsqueeze(0)
                blank_tags = f_init.get_tensor("blank_tags").unsqueeze(0)
                tags_1 = c0_tags.unsqueeze(0)

                for idx, entry in enumerate(results_per_clip):
                    cid = entry["id"]
                    z_clean = f_lat.get_tensor(f"{cid}__latent").float().unsqueeze(0)
                    blank_mse, _, v_uncond_ho = evaluate_conditioning_on_sigmas(
                        dit, z_clean, blank_h, blank_tags, HELDOUT_SIGMAS, noise_seed=9900 + idx, device=device
                    )
                    entry["verify_blank_heldout_fm_mse"] = round(blank_mse, 6)

                    z_orig = z_clean.to(device, torch.float16)
                    dec_orig = vvae.decode(z_orig)[0].float().clamp(-1.0, 1.0)
                    orig_u8 = ((dec_orig + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
                    del z_orig, dec_orig

                    for arm_name, arm_doc in entry["arms"].items():
                        strip_rows = [("1. Original Video\n(Target Latent)", orig_u8)]
                        c_star = f_l50.get_tensor(f"{cid}__{arm_name}__c_star").unsqueeze(0)
                        vid_c, aud_c = render_continuous_ceiling(dit, vvae, avae, c_star, tags_1, device, seed=42, steps=20)
                        strip_rows.append((f"2. {arm_name}\nContinuous c*", vid_c))
                        write_joint_av(
                            type("AV", (), {"video": torch.from_numpy(vid_c), "audio": aud_c, "fps": 24, "sample_rate": 32000})(),
                            strip_dir / f"{cid}__{arm_name}__continuous_cstar.mp4",
                        )

                        for b_tag, b_doc in arm_doc["gcg_pareto"].items():
                            h50_p = saved_discrete[f"{cid}__{arm_name}__{b_tag}__h50"].unsqueeze(0)
                            ho_mse, ho_cproj, _ = evaluate_conditioning_on_sigmas(
                                dit, z_clean, h50_p, tags_1, HELDOUT_SIGMAS, noise_seed=9900 + idx, device=device, v_uncond_cache=v_uncond_ho
                            )
                            b_doc["closedloop_heldout_fm_mse"] = round(ho_mse, 6)
                            b_doc["closedloop_heldout_cproj_cos"] = round(ho_cproj, 5)

                            vid_p, aud_p = render_continuous_ceiling(dit, vvae, avae, h50_p, tags_1, device, seed=42, steps=20)
                            strip_rows.append((f"Discrete p*\n{b_tag} (ppl={b_doc['final']['perplexity']:.0f})", vid_p))
                            write_joint_av(
                                type("AV", (), {"video": torch.from_numpy(vid_p), "audio": aud_p, "fps": 24, "sample_rate": 32000})(),
                                strip_dir / f"{cid}__{arm_name}__{b_tag}.mp4",
                            )
                        save_contact_strip(strip_rows, strip_dir / f"strip__{cid}__{arm_name}.jpg", n_cols=6)

            del dit, vvae, avae
        free_gpu()

    report = {
        "stage": "stage1c_step2_te_backprop_to_tokens",
        "zero_cheat_contract": "Raw L50/L63 logit lens + exact TE 49->0 backprop GCG-Lite; zero ViT/pixels/chat/LLM",
        "config": {
            "clips": args.clips,
            "arms": args.arms,
            "betas": args.betas,
            "gcg_steps": args.gcg_steps,
            "num_candidates": args.num_candidates,
            "cos_weight": args.cos_weight,
            "init_from_logit_lens": args.init_from_logit_lens,
            "verify_dit": args.verify_dit,
        },
        "runtime_s": round(time.time() - t0, 1),
        "clips": results_per_clip,
    }
    sfx = f"_{args.tag}" if args.tag else ""
    (args.in_dir / "stage1c_step2_metrics.json").write_text(json.dumps(report, indent=2))
    (REPO_STAGE1C_RESULTS / f"stage1c_step2_metrics{sfx}.json").write_text(json.dumps(report, indent=2))
    log(f"STAGE 1C STEP 2 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
