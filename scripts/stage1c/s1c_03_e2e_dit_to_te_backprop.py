#!/usr/bin/env python3
"""Stage 1C v2 (Dual-GPU Exact Chain Rule + Straight-Through PEZ + Exp X6 Attention-Sharpness Warm-Start).

STRICT ZERO-CHEAT PIPELINE (Durable Operator Rulings: 2026-12-15 Pure MI & 2026-12-17 MiniMax-H3 Core):
  - Requires TWO free 96 GiB Blackwell GPUs:
      * GPU 0 (`--dit-device cuda:0`): Frozen MiniMax-H3 DiT BF16 (~45–72 GiB checkpointed)
      * GPU 1 (`--te-device  cuda:1`): Frozen Qwen3-VL-32B BF16 Layers 0..49 (+ tail 50..63, ~69 GiB)
  - Eliminates all three Stage 1C v1 root causes documented in `STAGE1C_REPORT.md`:
      1. High-noise `shift=12.0` semantic sigma grid (`{0.82, 0.90, 0.95, 0.985}`, held-out `{0.86, 0.93, 0.97}`),
         matching the 70% of MiniMax-H3's denoising trajectory where global scene/subject/style forms.
      2. CFG-amplified directional velocity loss against precomputed `v_uncond`:
           `L_H3 = MSE(v_uncond + cfg_scale * (v_pred - v_uncond), v_tgt) - cos_weight * cProjCos`
         directly boosting text-steering gradient SNR instead of drowning in Gaussian noise variance.
      3. Always-on-manifold Straight-Through Discrete PEZ (`L = 24` compact tokens, BOS Token-0 frozen):
         every forward pass evaluates EXACT discrete Qwen3-VL tokens through `TE_0..49` (off-manifold
         gibberish states are mathematically impossible), while exact chain-rule gradients update all
         editable token embeddings simultaneously + optional intrinsic TE L63 fluency NLL (`beta`)
         + optional final greedy GCG-Lite polish pass.
      4. Controlled Arm A (`armA_cold_diverse`, zero video info, non-repetitive init) vs.
         Arm B (`armB_sharp_plato_warm`, zero-pixel pure-L50 Exp X6 attention-sharpness-weighted Ridge
         warm-start + deduplicated raw L63 logit-lens init).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import fmean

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

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

import musubi_tuner.minimax_h3.text_encoder as te_mod
from musubi_tuner.minimax_h3.audio_vae import load_audio_vae
from musubi_tuner.minimax_h3.model import load_h3_transformer
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout
from musubi_tuner.minimax_h3.sampling import write_joint_av
from musubi_tuner.minimax_h3.text_encoder import (
    H3Presentation,
    encode_h3_presentation,
    load_h3_processor,
    load_h3_text_encoder,
)
from musubi_tuner.minimax_h3.video_vae import load_video_vae

from s1c_01_dit_backprop_to_l50 import (
    evaluate_conditioning_on_sigmas,
    extract_dit_b30_b35_txt_readout,
    render_continuous_ceiling,
    save_contact_strip,
)
from s1c_common import (
    AVAE_PATH,
    DEFAULT_CLIPS,
    DIT_BF16_PATH,
    H3_SNAP,
    HELDOUT_SIGMAS,
    PILOT_DIR,
    REPO_STAGE1C_RESULTS,
    STAGE1B_DIR,
    STAGE1C_OUT_DIR,
    STAGE1C_V2_HELDOUT_SIGMAS,
    STAGE1C_V2_TRAIN_SIGMAS,
    TAIL_DIR,
    TE_BF16_PATH,
    VVAE_PATH,
    StraightThroughPEZState,
    build_allowed_vocab_mask,
    cfg_directional_velocity_loss,
    compute_gcg_swap_scores,
    compute_h3_text_attention_sharpness,
    dual_device_chain_step,
    enable_frozen_dit_grad_checkpointing,
    enable_frozen_te_grad_checkpointing,
    fit_attention_sharpness_ridge,
    free_gpu,
    init_diverse_allowed_ids,
    init_ids_from_logit_lens_dedup,
    interpolate_chunks_to_slots,
    load_qwen3vl_tail_bf16,
    log,
    predict_pure_l50_ridge,
    propose_gcg_candidates,
    te_intrinsic_nll_from_h50,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 1C v2: Dual-GPU Exact E2E H3 DiT -> TE Backprop (PEZ + Sharpness Ridge)")
    ap.add_argument("--clips", nargs="+", default=list(DEFAULT_CLIPS))
    ap.add_argument("--arms", nargs="+", default=["armA_cold_diverse", "armB_sharp_plato_warm"])
    ap.add_argument("--mode", choices=["pez", "gcg"], default="pez")
    ap.add_argument("--dit-device", type=str, default="cuda:0")
    ap.add_argument("--te-device", type=str, default="cuda:1")
    ap.add_argument("--seq-len", type=int, default=24)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--sigmas-per-step", type=int, default=2)
    ap.add_argument("--pez-lr", type=float, default=0.08)
    ap.add_argument("--cfg-scale", type=float, default=5.0)
    ap.add_argument("--cos-weight", type=float, default=0.5)
    ap.add_argument("--beta-fluency", type=float, default=0.05)
    ap.add_argument("--polish-gcg-steps", type=int, default=8)
    ap.add_argument("--num-candidates", type=int, default=8)
    ap.add_argument("--ridge-rel", type=float, default=0.05)
    ap.add_argument("--prefix-freeze-len", type=int, default=1)
    ap.add_argument("--render-closedloop", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=STAGE1C_OUT_DIR / "v2_e2e_pez")
    ap.add_argument("--tag", type=str, default="v2")
    return ap.parse_args()


def build_stratified_uncond_probe_bank(
    dit,
    z_clean: torch.Tensor,
    blank_h: torch.Tensor,
    blank_tags: torch.Tensor,
    sigmas: tuple[float, ...],
    *,
    repeats: int = 2,
    base_seed: int = 20261217,
    device: torch.device,
) -> list[dict[str, torch.Tensor | float]]:
    """Precompute stratified high-noise probe bank + exact v_uncond cache once per clip."""
    _, _, T, H, W = z_clean.shape
    audio_frames = _expected_audio_frames(T)
    blank_layout = build_h3_layout(
        task="t2va", text_length=blank_h.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames
    )
    blank_h_g = blank_h.to(device=device, dtype=torch.bfloat16)
    blank_t_g = blank_tags.to(device=device)
    z_dev = z_clean.to(device=device, dtype=torch.float32)

    gen = torch.Generator(device="cpu").manual_seed(base_seed)
    bank: list[dict[str, torch.Tensor | float]] = []
    with torch.no_grad():
        for _rep in range(repeats):
            for sigma in sigmas:
                eps_cpu = torch.randn(z_clean.shape, generator=gen, dtype=torch.float32)
                a_cpu = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32)
                eps_dev = eps_cpu.to(device=device)
                z_t = ((1.0 - float(sigma)) * z_dev + float(sigma) * eps_dev).to(torch.bfloat16)
                out_u = dit(
                    video_latents=z_t,
                    audio_latents=a_cpu.to(device=device, dtype=torch.bfloat16),
                    text_hidden_states=blank_h_g,
                    text_token_tags=blank_t_g,
                    layout=blank_layout,
                    model_t_video=1.0 - float(sigma),
                    model_t_audio=0.0,
                )
                bank.append({
                    "sigma": float(sigma),
                    "eps": eps_cpu,
                    "a_noise": a_cpu,
                    "v_uncond": out_u.video.detach().float().cpu(),
                })
    return bank


def fit_sharpness_weighted_platos_key_l50(
    dit,
    *,
    dit_device: torch.device,
    ridge_rel: float = 0.05,
    probe_h: torch.Tensor | None = None,
    probe_tags: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Fit pure-L50 Exp X6 attention-sharpness-weighted Ridge on disjoint train[0:20] (ZERO ViT/pixels)."""
    manifest = json.loads((STAGE1B_DIR / "manifest_stage1b.json").read_text())
    tr20 = [x["id"] for x in manifest if x["split"] == "train"][:20]
    xs, ys, weights = [], [], []
    with (
        safe_open(str(PILOT_DIR / "dit_activations.safetensors"), framework="pt") as f_dit,
        safe_open(str(PILOT_DIR / "text_states.safetensors"), framework="pt") as f_txt,
        safe_open(str(STAGE1B_DIR / "train_latents.safetensors"), framework="pt") as f_tlat,
    ):
        tlat_keys = set(f_tlat.keys())
        for idx, cid in enumerate(tr20):
            dk = f"{cid}__dit_s001_txt_readout"
            tk = f"{cid}__raw_chunks8"
            if dk not in f_dit.keys() or tk not in f_txt.keys():
                continue
            tr_blk = f_dit.get_tensor(dk).float()  # [11, 5376]; idx 6=B30, idx 7=B35
            xs.append(torch.cat((tr_blk[6], tr_blk[7]), dim=-1))
            ys.append(f_txt.get_tensor(tk).float())  # [8, 5120]

            # Forward attention sharpness weight per train clip (zero backprop; fallback 1.0 if latent absent)
            lk = f"{cid}__latent"
            if probe_h is not None and probe_tags is not None and lk in tlat_keys:
                z_tr = f_tlat.get_tensor(lk).float().unsqueeze(0)
                _, clip_sharp = compute_h3_text_attention_sharpness(
                    dit, z_tr, probe_h, probe_tags, block_indices=(24, 30, 35, 40), sigma=0.92, device=dit_device, seed=idx
                )
                weights.append(max(clip_sharp, 1e-4))
            else:
                weights.append(1.0)

    if len(xs) < 10:
        raise RuntimeError(f"Expected >=10 disjoint train clips for pure-L50 Sharpness Plato's Key, found {len(xs)}")
    X = torch.stack(xs, dim=0)
    Y = torch.stack(ys, dim=0)
    W = torch.tensor(weights, dtype=torch.float64)
    model = fit_attention_sharpness_ridge(X, Y, weights=W, ridge_rel=ridge_rel)
    log(
        f"Fitted Exp X6 Sharpness-Weighted pure-L50 Plato's Key on N={X.shape[0]} disjoint clips "
        f"(ridge_rel={ridge_rel}, lam={float(model['lam'].item()):.2f}, w_range=[{W.min():.3f}, {W.max():.3f}])"
    )
    return model


def optimize_discrete_e2e_pez_step_loop(
    *,
    init_ids: torch.Tensor,
    head_lm,
    tail_lm,
    lm_head,
    embed_w: torch.Tensor,
    embed_w_normed: torch.Tensor,
    allowed_mask: torch.Tensor,
    dit,
    z_clean_dit: torch.Tensor,
    probe_bank: list[dict[str, torch.Tensor | float]],
    layout,
    pos_ids_te: torch.Tensor,
    c_tags_dit: torch.Tensor,
    dit_dev: torch.device,
    te_dev: torch.device,
    steps: int,
    sigmas_per_step: int,
    pez_lr: float,
    cfg_scale: float,
    cos_weight: float,
    beta_fluency: float,
    prefix_freeze_len: int,
    polish_gcg_steps: int = 0,
    num_candidates: int = 8,
    tokenizer=None,
    log_prefix: str = "",
) -> dict:
    """Core dual-device Straight-Through Discrete PEZ + optional greedy GCG polish loop.

    Factored cleanly so both full dual-GPU H3 runs and tiny CPU unit tests execute the exact same code!
    """
    te_dtype = embed_w.dtype
    dit_dtype = next(dit.parameters()).dtype
    pez = StraightThroughPEZState.from_token_ids(
        init_ids, embed_w, prefix_freeze_len=prefix_freeze_len, jitter_std=0.0
    )
    opt = torch.optim.AdamW([pez.soft_tail], lr=pez_lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.0)
    n_s = max(1, min(int(sigmas_per_step), len(probe_bank)))

    def _te_fwd(e_in: torch.Tensor) -> torch.Tensor:
        return head_lm(inputs_embeds=e_in, position_ids=pos_ids_te, use_cache=False).last_hidden_state

    def _make_dit_loss(step_probes: list[dict[str, torch.Tensor | float]]):
        # Cache probe metrics in mutable box for logging without extra forwards
        last_metrics = {"cfg_mse": 0.0, "cproj_cos": 0.0}

        def _dit_loss_fn(c_dit: torch.Tensor) -> torch.Tensor:
            losses, mses, cprojs = [], [], []
            for p in step_probes:
                sigma = float(p["sigma"])
                eps = p["eps"].to(device=dit_dev)
                a_noise = p["a_noise"].to(device=dit_dev, dtype=dit_dtype)
                v_uncond = p["v_uncond"].to(device=dit_dev)
                z_t = ((1.0 - sigma) * z_clean_dit + sigma * eps).to(dtype=dit_dtype)
                v_tgt = z_clean_dit - eps
                out = dit(
                    video_latents=z_t,
                    audio_latents=a_noise,
                    text_hidden_states=c_dit.to(dtype=dit_dtype),
                    text_token_tags=c_tags_dit,
                    layout=layout,
                    model_t_video=1.0 - sigma,
                    model_t_audio=0.0,
                )
                tot, cmse, ccos = cfg_directional_velocity_loss(
                    out.video, v_tgt, v_uncond, cfg_scale=cfg_scale, cos_weight=cos_weight
                )
                losses.append(tot)
                mses.append(float(cmse.detach().item()))
                cprojs.append(float(ccos.detach().item()))
            last_metrics["cfg_mse"] = fmean(mses)
            last_metrics["cproj_cos"] = fmean(cprojs)
            return torch.stack(losses).mean()

        return _dit_loss_fn, last_metrics

    @torch.no_grad()
    def _eval_full_bank(ids_eval: torch.Tensor) -> tuple[float, float, float, float]:
        c_te = head_lm(input_ids=ids_eval.to(te_dev), position_ids=pos_ids_te, use_cache=False).last_hidden_state
        dit_fn, metrics = _make_dit_loss(probe_bank)
        dit_val = float(dit_fn(c_te.to(dit_dev)).item())
        aux_val = 0.0
        if beta_fluency > 0.0 and tail_lm is not None and lm_head is not None:
            aux_val = float((beta_fluency * te_intrinsic_nll_from_h50(c_te, ids_eval.to(te_dev), tail_lm, lm_head)).item())
        return dit_val + aux_val, dit_val, metrics["cproj_cos"], aux_val

    init_tot, init_dit, init_cproj, init_aux = _eval_full_bank(init_ids)
    best_ids = init_ids.to(te_dev).clone()
    best_tot = init_tot
    best_cproj = init_cproj
    best_step = 0
    unique_states = 1
    prev_ids = best_ids.clone()
    history: list[dict] = []

    for step in range(1, steps + 1):
        frac = (step - 1) / max(1, steps - 1)
        cur_lr = pez_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        e_ste, cur_ids = pez.project_and_compose(
            embed_w, allowed_mask=allowed_mask, embed_weight_normed=embed_w_normed, out_dtype=te_dtype
        )
        if not torch.equal(cur_ids, prev_ids):
            unique_states += 1
            prev_ids = cur_ids.clone()

        step_probes = [probe_bank[((step - 1) * n_s + j) % len(probe_bank)] for j in range(n_s)]
        dit_loss_fn, step_m = _make_dit_loss(step_probes)

        aux_fn = None
        if beta_fluency > 0.0 and tail_lm is not None and lm_head is not None:
            def aux_fn(c_te: torch.Tensor) -> torch.Tensor:
                return float(beta_fluency) * te_intrinsic_nll_from_h50(c_te, cur_ids, tail_lm, lm_head)

        dit_val, aux_val, _grad_e, _ = dual_device_chain_step(
            _te_fwd, dit_loss_fn, e_ste, dit_device=dit_dev, aux_loss_fn=aux_fn
        )

        # Clip and update all editable soft embeddings simultaneously, then keep RMS on vocab sphere
        grad_norm = float(torch.nn.utils.clip_grad_norm_([pez.soft_tail], max_norm=1.0).item())
        opt.step()
        pez.renormalize_soft_tail_(blend=0.2)

        # Periodic exact full-bank selection so best_ids is always strictly verified on all probes
        if step == 1 or step % 5 == 0 or step == steps:
            _, cand_ids = pez.project_and_compose(
                embed_w, allowed_mask=allowed_mask, embed_weight_normed=embed_w_normed, out_dtype=te_dtype
            )
            fb_tot, fb_dit, fb_cproj, fb_aux = _eval_full_bank(cand_ids)
            if fb_tot < best_tot:
                best_tot = fb_tot
                best_cproj = fb_cproj
                best_ids = cand_ids.clone()
                best_step = step
            txt = tokenizer.decode(cand_ids[0].tolist(), skip_special_tokens=True).replace("\n", " ").strip() if tokenizer is not None else ""
            rec = {
                "step": step,
                "lr": round(cur_lr, 5),
                "step_dit_loss": round(dit_val, 5),
                "step_cproj": round(step_m["cproj_cos"], 5),
                "fullbank_tot": round(fb_tot, 5),
                "fullbank_cproj": round(fb_cproj, 5),
                "fullbank_aux": round(fb_aux, 5),
                "grad_norm": round(grad_norm, 5),
                "unique_states": unique_states,
            }
            history.append(rec)
            if log_prefix:
                log(
                    f"  [{log_prefix} step {step:3d}/{steps}] fb_tot={fb_tot:.4f} fb_cproj={fb_cproj:+.4f} "
                    f"best={best_tot:.4f}@{best_step} uniq={unique_states} | {txt[:75]}"
                )

    # Optional final greedy GCG-Lite polish pass on best discrete sequence (strictly monotonic!)
    polish_swaps = 0
    cur_ids = best_ids.clone()
    for p_step in range(1, polish_gcg_steps + 1):
        dit_loss_fn, _ = _make_dit_loss(probe_bank)
        aux_fn = None
        if beta_fluency > 0.0 and tail_lm is not None and lm_head is not None:
            def aux_fn(c_te: torch.Tensor) -> torch.Tensor:
                return float(beta_fluency) * te_intrinsic_nll_from_h50(c_te, cur_ids, tail_lm, lm_head)

        e_cur = F.embedding(cur_ids, embed_w).detach().requires_grad_(True)
        cur_dit, cur_aux, grad_e, _ = dual_device_chain_step(
            _te_fwd, dit_loss_fn, e_cur, dit_device=dit_dev, aux_loss_fn=aux_fn
        )
        scores = compute_gcg_swap_scores(
            grad_e, e_cur.detach(), embed_w, allowed_mask=allowed_mask, prefix_freeze_len=prefix_freeze_len
        )
        cands = propose_gcg_candidates(
            cur_ids, scores, num_candidates=num_candidates, topk_per_pos=4, prefix_freeze_len=prefix_freeze_len
        )
        improved = False
        for _pos, _tid, _gain, cand_ids in cands:
            c_tot, _c_dit, c_cproj, _c_aux = _eval_full_bank(cand_ids)
            if c_tot < best_tot - 1e-6:
                best_tot = c_tot
                best_cproj = c_cproj
                cur_ids = cand_ids.to(te_dev).clone()
                best_ids = cur_ids.clone()
                polish_swaps += 1
                improved = True
        if not improved:
            break

    with torch.no_grad():
        c_final = head_lm(input_ids=best_ids.to(te_dev), position_ids=pos_ids_te, use_cache=False).last_hidden_state
        ppl = 0.0
        if tail_lm is not None and lm_head is not None:
            nll = float(te_intrinsic_nll_from_h50(c_final, best_ids.to(te_dev), tail_lm, lm_head).item())
            ppl = float(math.exp(min(nll, 20.0)))

    return {
        "best_ids": best_ids.detach().cpu(),
        "best_h50": c_final.detach().cpu(),
        "init_fullbank_tot": round(init_tot, 6),
        "init_fullbank_cproj": round(init_cproj, 5),
        "best_fullbank_tot": round(best_tot, 6),
        "best_fullbank_cproj": round(best_cproj, 5),
        "best_step": best_step,
        "unique_discrete_states": unique_states,
        "polish_swaps": polish_swaps,
        "perplexity": round(ppl, 2),
        "history": history,
    }


def main() -> None:
    args = parse_args()
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"Dual-GPU E2E chain rule requires 2 visible CUDA GPUs, found {torch.cuda.device_count()}")

    t0 = time.time()
    dit_dev = torch.device(args.dit_device)
    te_dev = torch.device(args.te_device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    REPO_STAGE1C_RESULTS.mkdir(parents=True, exist_ok=True)
    te_mod.H3_REPO_ID = str(H3_SNAP)

    processor = load_h3_processor()
    tok = processor.tokenizer

    log(f"Loading frozen H3 DiT BF16 on {dit_dev} ...")
    dit = load_h3_transformer(DIT_BF16_PATH.resolve(), device=str(dit_dev), dtype=torch.bfloat16, attn_mode="sdpa")
    enable_frozen_dit_grad_checkpointing(dit)

    log(f"Loading frozen Qwen3-VL BF16 (0..49) on {te_dev} ...")
    te_full = load_h3_text_encoder(TE_BF16_PATH.resolve(), device=str(te_dev), dtype=torch.bfloat16)
    head_lm = te_full.language_model
    enable_frozen_te_grad_checkpointing(head_lm)

    # Always load tail (50..63) on GPU 1: needed for intrinsic TE fluency NLL AND deduplicated L63 Arm-B init!
    log(f"Loading Qwen3-VL BF16 tail (50..63) on {te_dev} (beta={args.beta_fluency}) ...")
    tail_lm, lm_head = load_qwen3vl_tail_bf16(
        TAIL_DIR, device=te_dev, dtype=torch.bfloat16, gradient_checkpointing=(args.beta_fluency > 0.0)
    )
    tail_lm.rotary_emb = head_lm.rotary_emb

    allowed_mask = build_allowed_vocab_mask(tok, head_lm.embed_tokens.weight.shape[0], device=te_dev)
    embed_w = head_lm.embed_tokens.weight
    embed_w_normed = F.normalize(embed_w.detach().float(), dim=-1, eps=1e-12)
    L = int(args.seq_len)
    pos_ids_te = torch.arange(0, L, device=te_dev).view(1, 1, L).expand(3, 1, L)
    c_tags_dit = torch.ones((1, L), dtype=torch.int64, device=dit_dev)

    # Encode exact blank unconditional state once for CFG-directional velocity loss & held-out cProjCos
    with torch.no_grad():
        head_lm.eval()
        blank_h, blank_tags = encode_h3_presentation(processor, te_full, H3Presentation(text=" ", processor_text=" "))
        blank_h = blank_h.unsqueeze(0).detach().cpu().to(torch.bfloat16)
        blank_tags = blank_tags.unsqueeze(0).detach().cpu()
        # Probe text state for DiT [B30,B35] txt_readout extraction
        probe_h, probe_tags = encode_h3_presentation(processor, te_full, H3Presentation(text="A scene", processor_text="A scene"))
        probe_h = probe_h.unsqueeze(0).detach().cpu().to(torch.bfloat16)
        probe_tags = probe_tags.unsqueeze(0).detach().cpu()
        enable_frozen_te_grad_checkpointing(head_lm)

    anchor_id = tok("A", add_special_tokens=False).input_ids[0]
    prefix_ids = [int(anchor_id)]

    sharp_ridge_model = None
    if "armB_sharp_plato_warm" in args.arms:
        sharp_ridge_model = fit_sharpness_weighted_platos_key_l50(
            dit, dit_device=dit_dev, ridge_rel=args.ridge_rel, probe_h=probe_h, probe_tags=probe_tags
        )

    saved_e2e: dict[str, torch.Tensor] = {"c0_tags": torch.ones((L,), dtype=torch.int64)}
    clip_reports = []

    with safe_open(str(STAGE1B_DIR / "eval_latents.safetensors"), framework="pt") as f_lat:
        for idx, cid in enumerate(args.clips):
            t_c = time.time()
            z_clean = f_lat.get_tensor(f"{cid}__latent").float().unsqueeze(0)
            _, _, T, H, W = z_clean.shape
            audio_frames = _expected_audio_frames(T)
            layout = build_h3_layout(task="t2va", text_length=L, target_video=(T, H, W), target_audio_frames=audio_frames)
            z_clean_dit = z_clean.to(dit_dev)

            log(f"[{idx+1}/{len(args.clips)}] {cid}: precomputing high-noise shift=12 v_uncond probe bank ...")
            probe_bank = build_stratified_uncond_probe_bank(
                dit, z_clean, blank_h, blank_tags, STAGE1C_V2_TRAIN_SIGMAS, repeats=2, base_seed=20261217 + idx * 100, device=dit_dev
            )

            # Evaluate blank unconditional baseline on BOTH v2 high-noise held-out and legacy held-out sigmas
            blank_v2_mse, _, v_uncond_v2 = evaluate_conditioning_on_sigmas(
                dit, z_clean, blank_h, blank_tags, STAGE1C_V2_HELDOUT_SIGMAS, noise_seed=9800 + idx, device=dit_dev
            )
            blank_v1_mse, _, v_uncond_v1 = evaluate_conditioning_on_sigmas(
                dit, z_clean, blank_h, blank_tags, HELDOUT_SIGMAS, noise_seed=9900 + idx, device=dit_dev
            )

            clip_entry = {
                "id": cid,
                "blank_v2_heldout_fm_mse": round(blank_v2_mse, 6),
                "blank_v1_heldout_fm_mse": round(blank_v1_mse, 6),
                "arms": {},
            }

            for arm_name in args.arms:
                t_a = time.time()
                if arm_name == "armA_cold_diverse":
                    init_ids = init_diverse_allowed_ids(
                        embed_w.shape[0], L, prefix_ids=prefix_ids, allowed_mask=allowed_mask, seed=20261217 + idx * 31
                    )
                elif arm_name == "armB_sharp_plato_warm":
                    assert sharp_ridge_model is not None
                    feat = extract_dit_b30_b35_txt_readout(dit, z_clean, probe_h, probe_tags, dit_dev)
                    pred_chunks = predict_pure_l50_ridge(sharp_ridge_model, feat)  # [8, 5120]
                    c_tail = interpolate_chunks_to_slots(pred_chunks, L - args.prefix_freeze_len)
                    with torch.no_grad():
                        bos_c = head_lm(
                            input_ids=torch.tensor([prefix_ids], dtype=torch.long, device=te_dev),
                            position_ids=torch.arange(0, len(prefix_ids), device=te_dev).view(1, 1, -1).expand(3, 1, -1),
                            use_cache=False,
                        ).last_hidden_state.cpu().float()
                    c_warm = torch.cat((bos_c, c_tail.float()), dim=1)
                    init_ids = init_ids_from_logit_lens_dedup(
                        c_warm, tail_lm, lm_head, allowed_mask, prefix_ids=prefix_ids, max_repeat=1, topk=32
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm_name}")

                init_text = tok.decode(init_ids[0].tolist(), skip_special_tokens=True).replace("\n", " ").strip()
                log(f"  [{cid} | {arm_name}] init ({L} tok): {init_text[:90]}")

                res = optimize_discrete_e2e_pez_step_loop(
                    init_ids=init_ids,
                    head_lm=head_lm,
                    tail_lm=tail_lm,
                    lm_head=lm_head,
                    embed_w=embed_w,
                    embed_w_normed=embed_w_normed,
                    allowed_mask=allowed_mask,
                    dit=dit,
                    z_clean_dit=z_clean_dit,
                    probe_bank=probe_bank,
                    layout=layout,
                    pos_ids_te=pos_ids_te,
                    c_tags_dit=c_tags_dit,
                    dit_dev=dit_dev,
                    te_dev=te_dev,
                    steps=args.steps,
                    sigmas_per_step=args.sigmas_per_step,
                    pez_lr=args.pez_lr,
                    cfg_scale=args.cfg_scale,
                    cos_weight=args.cos_weight,
                    beta_fluency=args.beta_fluency,
                    prefix_freeze_len=args.prefix_freeze_len,
                    polish_gcg_steps=args.polish_gcg_steps if args.mode == "pez" else args.steps,
                    num_candidates=args.num_candidates,
                    tokenizer=tok,
                    log_prefix=f"{cid}|{arm_name}",
                )

                best_ids = res["best_ids"]
                best_h50 = res["best_h50"].to(torch.bfloat16)
                v2_mse, v2_cproj, _ = evaluate_conditioning_on_sigmas(
                    dit, z_clean, best_h50, c_tags_dit.cpu(), STAGE1C_V2_HELDOUT_SIGMAS,
                    noise_seed=9800 + idx, device=dit_dev, v_uncond_cache=v_uncond_v2,
                )
                v1_mse, v1_cproj, _ = evaluate_conditioning_on_sigmas(
                    dit, z_clean, best_h50, c_tags_dit.cpu(), HELDOUT_SIGMAS,
                    noise_seed=9900 + idx, device=dit_dev, v_uncond_cache=v_uncond_v1,
                )
                final_text = tok.decode(best_ids[0].tolist(), skip_special_tokens=True).replace("\n", " ").strip()
                saved_e2e[f"{cid}__{arm_name}__ids"] = best_ids[0].clone().contiguous()
                saved_e2e[f"{cid}__{arm_name}__h50"] = best_h50[0].clone().contiguous()

                clip_entry["arms"][arm_name] = {
                    "runtime_s": round(time.time() - t_a, 1),
                    "init_text": init_text,
                    "final_text": final_text,
                    "token_ids": best_ids[0].tolist(),
                    "bos_preserved": bool(int(best_ids[0, 0].item()) == int(prefix_ids[0])),
                    "v2_heldout_fm_mse": round(v2_mse, 6),
                    "v2_heldout_cproj_cos": round(v2_cproj, 5),
                    "v1_heldout_fm_mse": round(v1_mse, 6),
                    "v1_heldout_cproj_cos": round(v1_cproj, 5),
                    **{k: v for k, v in res.items() if k not in ("best_ids", "best_h50")},
                }
                log(
                    f"  DONE [{cid} | {arm_name}] v2_ho_cproj={v2_cproj:+.4f} v1_ho_cproj={v1_cproj:+.4f} "
                    f"ppl={res['perplexity']:.1f} uniq={res['unique_discrete_states']} polish={res['polish_swaps']} | {final_text}"
                )

            clip_reports.append(clip_entry)
            # Per-clip incremental checkpoint
            save_file(saved_e2e, str(args.out_dir / f"stage1c_v2_e2e_tokens_{args.tag}.safetensors"))

    # Free Qwen3-VL before optional closed-loop rendering
    del te_full, head_lm, tail_lm, lm_head
    free_gpu()

    if args.render_closedloop:
        log("Rendering closed-loop 20-step H3 verification strips (torch.no_grad) ...")
        with torch.no_grad():
            dit.disable_gradient_checkpointing()
            dit.eval()
            vvae = load_video_vae(VVAE_PATH.resolve(), device=str(dit_dev), dtype=torch.float16)
            avae = load_audio_vae(AVAE_PATH.resolve(), device=str(dit_dev), dtype=torch.float32)
            strip_dir = args.out_dir / "closedloop_renders"
            strip_dir.mkdir(parents=True, exist_ok=True)
            with safe_open(str(STAGE1B_DIR / "eval_latents.safetensors"), framework="pt") as f_lat:
                for entry in clip_reports:
                    cid = entry["id"]
                    z_orig = f_lat.get_tensor(f"{cid}__latent").float().unsqueeze(0).to(dit_dev, torch.float16)
                    dec_orig = vvae.decode(z_orig)[0].float().clamp(-1.0, 1.0)
                    orig_u8 = ((dec_orig + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
                    del z_orig, dec_orig

                    rows = [("1. Original Video\n(Target Latent)", orig_u8)]
                    for arm_name in args.arms:
                        h50 = saved_e2e[f"{cid}__{arm_name}__h50"].unsqueeze(0)
                        vid_u8, aud_f32 = render_continuous_ceiling(dit, vvae, avae, h50, c_tags_dit.cpu(), dit_dev, seed=42, steps=20)
                        a_doc = entry["arms"][arm_name]
                        rows.append((f"{arm_name}\ncProj={a_doc['v2_heldout_cproj_cos']:+.3f} ppl={a_doc['perplexity']:.0f}", vid_u8))
                        write_joint_av(
                            type("AV", (), {"video": torch.from_numpy(vid_u8), "audio": aud_f32, "fps": 24, "sample_rate": 32000})(),
                            strip_dir / f"{cid}__{arm_name}.mp4",
                        )
                    save_contact_strip(rows, strip_dir / f"strip__{cid}.jpg", n_cols=6)
            del vvae, avae
        free_gpu()

    doc = {
        "stage": "stage1c_v2_dual_gpu_exact_e2e_pez",
        "zero_cheat_contract": "Exact dual-GPU chain rule Straight-Through PEZ + Exp X6 sharpness Ridge; zero ViT/pixels/chat/LLM",
        "config": {
            "clips": args.clips,
            "arms": args.arms,
            "mode": args.mode,
            "seq_len": args.seq_len,
            "steps": args.steps,
            "sigmas_per_step": args.sigmas_per_step,
            "train_sigmas": list(STAGE1C_V2_TRAIN_SIGMAS),
            "v2_heldout_sigmas": list(STAGE1C_V2_HELDOUT_SIGMAS),
            "v1_heldout_sigmas": list(HELDOUT_SIGMAS),
            "pez_lr": args.pez_lr,
            "cfg_scale": args.cfg_scale,
            "cos_weight": args.cos_weight,
            "beta_fluency": args.beta_fluency,
            "polish_gcg_steps": args.polish_gcg_steps,
            "ridge_rel": args.ridge_rel,
        },
        "runtime_s": round(time.time() - t0, 1),
        "clips": clip_reports,
    }
    (args.out_dir / f"stage1c_v2_e2e_metrics_{args.tag}.json").write_text(json.dumps(doc, indent=2))
    (REPO_STAGE1C_RESULTS / f"stage1c_v2_e2e_metrics_{args.tag}.json").write_text(json.dumps(doc, indent=2))

    del dit
    free_gpu()
    log(f"STAGE 1C v2 DUAL-GPU E2E PEZ COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
