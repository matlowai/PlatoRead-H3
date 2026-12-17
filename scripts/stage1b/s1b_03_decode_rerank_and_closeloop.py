#!/usr/bin/env python3
"""Stage 1B Step 3 (Legacy Stepping Stone): Multi-candidate latent-only decoding,
calibrated cProjCos reranking, and closed-loop video regeneration on GPU 1.

NOTE (2026-12-15 Operator Ruling):
  All automated LLM prompt-tweaking (`apply_one_clause_tweak_llm` / Row 4) has been REMOVED
  as a cheat/planning hallucination. Stage 1B's linear geometry is superseded for native prompt
  inversion by Stage 1C (`scripts/stage1c_backprop_to_te/`), which performs pure-MI backprop
  directly through MiniMax-H3 DiT (BF16) into H3's Text Encoder (Qwen3-VL Layers 49 -> 0)
  with zero ViT targets, zero chat prompting, and zero LLM rewriting.

Pipeline (sequential VRAM loading, peak ~45 GiB on 96 GiB Blackwell GPU 1, < 8 GiB host RAM):
  Phase A: Load stitched 64-layer Qwen3-VL-32B ONCE ->
           - Decode multi-sentence [Shot 1] prompts across 16 test clips (5 pilot heldout +
             3 GoPro OOD + 8 unseen realworld/HD clips) for oracle, raw_vae_Nall, b30_N20,
             b30_Nall, and K=4 diverse candidates from the winning Stage 1B projector.
           - Encode all decoded prompts + orig prompts + blank with H3's exact Layer-50 text
             encoder -> release Qwen3-VL-32B VRAM cleanly.
  Phase B: Load H3 DiT ConvRot INT8 + Video VAE + Audio VAE ONCE ->
           - Score EVERY arm on every clip's true video latent using calibrated cProjCos
             (and paired-noise FM MSE) across sigma in {0.55, 0.70, 0.85}.
           - Select `stage1b_cproj_reranked` = argmax_{k=0..3} cProjCos(k).
  Phase C: Closed-loop 20-step H3 AV regeneration (864x480 x 73f, seed=42) on 4 showcase
           clips across 3 arms (Orig GT / Pilot 20-vid / Stage 1B 420-vid+cProjCos),
           saving MP4s, labeled 3-row contact strips, compact JSON results, and an HTML viewer.
"""
from __future__ import annotations

import gc
import html
import json
import os
import time
from pathlib import Path
from statistics import fmean

os.environ["HF_HOME"] = "/mnt/weights/ai/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/inductor_cache"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import Qwen3VLConfig, Qwen3VLProcessor
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

import musubi_tuner.minimax_h3.text_encoder as te_mod
from musubi_tuner.minimax_h3.audio_vae import load_audio_vae
from musubi_tuner.minimax_h3.model import load_h3_transformer
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout
from musubi_tuner.minimax_h3.sampling import (
    build_shifted_schedule,
    create_sampling_generator,
    initialize_target_latents,
    synchronize_decoded_av,
    write_joint_av,
)
from musubi_tuner.minimax_h3.text_encoder import (
    H3Presentation,
    encode_h3_presentation,
    load_h3_text_encoder,
)
from musubi_tuner.minimax_h3.video_vae import load_video_vae

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_stage1b")
GALLERY_DIR = OUT_DIR / "gallery"
REPO_RESULTS = Path("/mnt/work/AI/h3-platos-key/results/stage1b_2026-12-14")

H3_SNAP = Path("/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe")
TE_PATH = Path("/mnt/weights/ai/comfyui/models/text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors").resolve()
TAIL_DIR = Path("/mnt/weights/ai/model-packages/qwen/Qwen3-VL-32B-Instruct-tail")
DIT_PATH = Path("/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors").resolve()
VVAE_PATH = Path("/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_video_vae_fp16.safetensors").resolve()
AVAE_PATH = Path("/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_audio_vae_fp32.safetensors").resolve()

DEVICE = torch.device("cuda:0")
VIDEO_TOKEN_ID = 151656
NUM_VIDEO_TOKENS = 1215
VIDEO_GRID_THW = torch.tensor([[3, 30, 54]], dtype=torch.long)
JUDGE_SIGMAS = (0.55, 0.70, 0.85)
TARGETS = ("vit_emb", "vit_ds0", "vit_ds1", "vit_ds2")

USER_INSTRUCTION = (
    "Write a concise official MiniMax-H3 video generation prompt for this clip. "
    "Start directly with '[Shot 1]' and state the visual medium (2D anime, cel-shaded or Live-action, cinematic), "
    "camera framing and movement, setting, lighting/time of day, subjects, clothing/appearance, and exact motion/action in 2 to 4 vivid sentences."
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_qwen3vl_tail(device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16):
    full_cfg = Qwen3VLConfig.from_pretrained(str(TAIL_DIR), local_files_only=True)
    tail_text_cfg = full_cfg.text_config
    tail_text_cfg.num_hidden_layers = 14
    tail_text_cfg.use_cache = True

    with init_empty_weights():
        tail_model = Qwen3VLTextModel(tail_text_cfg)
        lm_head = nn.Linear(tail_text_cfg.hidden_size, tail_text_cfg.vocab_size, bias=False, dtype=dtype)

    wm = json.loads((TAIL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k in ("lm_head.weight", "model.language_model.norm.weight"):
            shard_to_keys.setdefault(shard, []).append(k)
        elif k.startswith("model.language_model.layers."):
            layer_num = int(k.split(".")[3])
            if 50 <= layer_num <= 63:
                shard_to_keys.setdefault(shard, []).append(k)

    tail_sd = {}
    lm_head_weight = None
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(TAIL_DIR / shard), framework="pt", device=device) as f:
            for k in keys:
                t = f.get_tensor(k).to(dtype=dtype)
                if k == "lm_head.weight":
                    lm_head_weight = t
                elif k == "model.language_model.norm.weight":
                    tail_sd["norm.weight"] = t
                else:
                    parts = k.split(".")
                    new_idx = int(parts[3]) - 50
                    tail_sd[".".join(["layers", str(new_idx), *parts[4:]])] = t

    tail_sd["embed_tokens.weight"] = torch.empty((1, tail_text_cfg.hidden_size), dtype=dtype, device=device)
    tail_model.embed_tokens = nn.Embedding(1, tail_text_cfg.hidden_size, device="meta")
    tail_model.load_state_dict(tail_sd, strict=False, assign=True)
    lm_head.load_state_dict({"weight": lm_head_weight}, strict=True, assign=True)
    tail_model.eval()
    lm_head.eval()
    return tail_model, lm_head


def _sample_next_token(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator | None) -> int:
    if temperature <= 1e-4:
        return int(torch.argmax(logits).item())
    probs = F.softmax(logits.float() / float(temperature), dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        mask = (cdf - sorted_probs) > top_p
        sorted_probs = torch.where(mask, torch.zeros_like(sorted_probs), sorted_probs)
        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
        pick = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


@torch.no_grad()
def generate_from_vision_slots(
    head_full,
    tail_lm,
    lm_head,
    tokenizer,
    input_ids: torch.Tensor,
    video_embeds: torch.Tensor,
    deepstack_embeds: list[torch.Tensor],
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.90,
    seed: int = 0,
) -> str:
    device = input_ids.device
    head_lm = head_full.language_model
    L = input_ids.shape[1]

    inputs_embeds = head_lm.embed_tokens(input_ids).clone()
    video_mask_1d = input_ids == VIDEO_TOKEN_ID
    assert int(video_mask_1d.sum().item()) == NUM_VIDEO_TOKENS
    inputs_embeds[video_mask_1d] = video_embeds.to(device=device, dtype=inputs_embeds.dtype)
    ds_list = [d.to(device=device, dtype=inputs_embeds.dtype) for d in deepstack_embeds]

    position_ids, rope_deltas = head_full.get_rope_index(
        input_ids=input_ids,
        image_grid_thw=None,
        video_grid_thw=VIDEO_GRID_THW.to(device),
        attention_mask=torch.ones_like(input_ids),
    )
    hc = DynamicCache()
    tc = DynamicCache()
    cache_pos = torch.arange(0, L, device=device)

    h50 = head_lm(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        past_key_values=hc,
        use_cache=True,
        cache_position=cache_pos,
        visual_pos_masks=video_mask_1d,
        deepstack_visual_embeds=ds_list,
    ).last_hidden_state
    out_tail = tail_lm(
        inputs_embeds=h50,
        position_ids=position_ids,
        past_key_values=tc,
        use_cache=True,
        cache_position=cache_pos,
    ).last_hidden_state

    gen = torch.Generator(device=device).manual_seed(seed) if temperature > 0.0 else None
    eos_ids = {tokenizer.eos_token_id, 151645, 151643}
    nxt = _sample_next_token(lm_head(out_tail[:, -1, :])[0], temperature, top_p, gen)
    gen_ids = []
    if nxt not in eos_ids:
        gen_ids.append(nxt)

    for step in range(1, max_new_tokens):
        if nxt in eos_ids:
            break
        cur_idx = L + step - 1
        cp = torch.tensor([cur_idx], device=device)
        delta_pos = (cp + rope_deltas.to(device)).view(1, 1).expand(3, 1, 1)
        tok_t = torch.tensor([[nxt]], device=device, dtype=torch.long)
        h50_s = head_lm(input_ids=tok_t, position_ids=delta_pos, past_key_values=hc, use_cache=True, cache_position=cp).last_hidden_state
        out_s = tail_lm(inputs_embeds=h50_s, position_ids=delta_pos, past_key_values=tc, use_cache=True, cache_position=cp).last_hidden_state
        nxt = _sample_next_token(lm_head(out_s[:, -1, :])[0], temperature, top_p, gen)
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)

    return ("[Shot 1]" + tokenizer.decode(gen_ids, skip_special_tokens=True)).replace("\n", " ").strip()


def save_contact_strip(labeled_videos: list[tuple[str, np.ndarray]], out_jpg: Path, n_cols: int = 6) -> None:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    thumb_w, thumb_h = 288, 160
    label_w = 230
    canvas = Image.new("RGB", (label_w + n_cols * thumb_w, len(labeled_videos) * thumb_h), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (label, vid) in enumerate(labeled_videos):
        f_tot = vid.shape[0]
        idxs = [int(round(i * (f_tot - 1) / max(1, n_cols - 1))) for i in range(n_cols)]
        draw.text((12, r_idx * thumb_h + 62), label, fill=(238, 242, 248))
        for c_idx, fi in enumerate(idxs):
            im = Image.fromarray(vid[fi]).resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
            canvas.paste(im, (label_w + c_idx * thumb_w, r_idx * thumb_h))
    canvas.save(out_jpg, quality=92)


@torch.no_grad()
def render_h3_t2va(model, vvae, avae, text_h: torch.Tensor, text_tags: torch.Tensor, seed: int = 42, steps: int = 20):
    T, H, W = 22, 30, 54
    audio_frames = _expected_audio_frames(T)
    ch_g = text_h.to(DEVICE, torch.bfloat16).unsqueeze(0)
    ct_g = text_tags.to(DEVICE).unsqueeze(0)
    layout = build_h3_layout(task="t2va", text_length=ch_g.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames)

    gen = create_sampling_generator(seed)
    vid_lat, aud_lat = initialize_target_latents(
        video_shape=(1, 24, T, H, W),
        audio_shape=(1, 32, 2, audio_frames),
        generator=gen,
        device=DEVICE,
        video_dtype=torch.float32,
        audio_dtype=torch.float32,
    )
    sched = build_shifted_schedule(steps, video_shift=12.0, audio_shift=3.0, device=DEVICE)
    for i in range(steps):
        sig_v = sched.video[i].to(dtype=torch.float32)
        sig_a = sched.audio[i].to(dtype=torch.float32)
        pred = model(
            video_latents=vid_lat.to(torch.bfloat16),
            audio_latents=aud_lat.to(torch.bfloat16),
            text_hidden_states=ch_g,
            text_token_tags=ct_g,
            layout=layout,
            model_t_video=1.0 - sig_v,
            model_t_audio=1.0 - sig_a,
        )
        dv = (sched.video[i] - sched.video[i + 1]).to(vid_lat)
        da = (sched.audio[i] - sched.audio[i + 1]).to(aud_lat)
        vid_lat = vid_lat + dv * pred.video.float()
        aud_lat = aud_lat + da * pred.audio.float()

    dec_v = vvae.decode(vid_lat.to(DEVICE, torch.float16))
    dec_a = avae.decode(aud_lat.to(DEVICE, torch.float32))
    synced = synchronize_decoded_av(dec_v, dec_a, frame_count=73, fps=24, sample_rate=32000)
    del vid_lat, aud_lat, dec_v, dec_a
    free_gpu()
    return synced.video.numpy(), synced.audio


@torch.no_grad()
def main():
    t0 = time.time()
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    REPO_RESULTS.mkdir(parents=True, exist_ok=True)
    te_mod.H3_REPO_ID = str(H3_SNAP)

    manifest = json.loads((OUT_DIR / "manifest_stage1b.json").read_text())
    scaling = json.loads((OUT_DIR / "stage1b_scaling_metrics.json").read_text())
    winner_feat = scaling["winner_feature_by_diverse20"]
    log(f"Stage 1B Step 3 starting | winning projector feature={winner_feat}")

    # Select 16 diverse evaluation clips: all 5 pilot heldouts + all 3 GoPro OOD + 4 Rapidata HD + 4 VideoFeedback real
    pilot5 = [x for x in manifest if x["split"] == "heldout_pilot5"]
    ood3 = [x for x in manifest if x["split"] == "ood_gopro3"]
    div_rp = [x for x in manifest if x["split"] == "heldout_diverse20" and x["domain"] == "gen_hd_24fps"][:4]
    div_vf = [x for x in manifest if x["split"] == "heldout_diverse20" and x["domain"] == "realworld_camera"][:4]
    eval_clips = pilot5 + ood3 + div_rp + div_vf
    log(f"Selected {len(eval_clips)} clips for full prompt decoding + cProjCos reranking")

    # ==========================================================================
    #  PHASE A: LOAD STITCHED 64-LAYER QWEN3-VL-32B ONCE -> DECODE & ENCODE
    # ==========================================================================
    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    tok = processor.tokenizer
    video_pads = "<|video_pad|>" * NUM_VIDEO_TOKENS
    prompt_str = (
        f"<|im_start|>user\n<|vision_start|>{video_pads}<|vision_end|>\n"
        f"{USER_INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n[Shot 1]"
    )
    input_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
    assert int((input_ids == VIDEO_TOKEN_ID).sum().item()) == NUM_VIDEO_TOKENS

    log("Phase A: Loading stitched 64-layer Qwen3-VL-32B onto GPU ...")
    head_full = load_h3_text_encoder(TE_PATH, device=str(DEVICE), dtype=torch.bfloat16)
    head_full.language_model.config.use_cache = True
    tail_lm, lm_head = load_qwen3vl_tail(device=str(DEVICE), dtype=torch.bfloat16)
    tail_lm.rotary_emb = head_full.language_model.rotary_emb
    log(f"Qwen3-VL-32B ready in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    f_or = safe_open(str(OUT_DIR / "eval_oracle_vit.safetensors"), framework="pt")
    f_mp = safe_open(str(OUT_DIR / "stage1b_mapped_preds.safetensors"), framework="pt")

    def get_slots(cid: str, tag: str):
        if tag == "oracle":
            return f_or.get_tensor(f"{cid}__oracle__vit_emb"), [f_or.get_tensor(f"{cid}__oracle__vit_ds{i}") for i in range(3)]
        return f_mp.get_tensor(f"{cid}__{tag}__vit_emb"), [f_mp.get_tensor(f"{cid}__{tag}__vit_ds{i}") for i in range(3)]

    win_tag = f"{winner_feat}_Nall"
    cand_temps = [(0.0, 0), (0.35, 101), (0.55, 102), (0.75, 103)]

    decoded_rows = []
    for idx, item in enumerate(eval_clips):
        cid = item["id"]
        t_c = time.time()
        gen_map = {}

        # Single greedy decodes for baselines + b30_Nall
        for arm, tag in (
            ("oracle_vit_pixels", "oracle"),
            ("raw_vae_Nall", "raw_vae_Nall"),
            ("b30_N20", "b30_N20"),
            ("b30_Nall", "dit_b30_Nall"),
        ):
            emb, ds = get_slots(cid, tag)
            gen_map[arm] = generate_from_vision_slots(head_full, tail_lm, lm_head, tok, input_ids, emb, ds, temperature=0.0)

        # K=4 diverse candidates from the winning Stage 1B projector for calibrated cProjCos reranking!
        emb_w, ds_w = get_slots(cid, win_tag)
        for ki, (temp, sd) in enumerate(cand_temps):
            if ki == 0 and win_tag == "dit_b30_Nall":
                gen_map["win_k0"] = gen_map["b30_Nall"]
            else:
                gen_map[f"win_k{ki}"] = generate_from_vision_slots(
                    head_full, tail_lm, lm_head, tok, input_ids, emb_w, ds_w,
                    temperature=temp, top_p=0.90, seed=sd + idx * 17,
                )

        decoded_rows.append({
            "id": cid,
            "split": item["split"],
            "domain": item["domain"],
            "true_prompt": item.get("caption", ""),
            "generated": gen_map,
        })
        log(
            f"  [Decode {idx+1:2d}/{len(eval_clips)}] {cid:20s} ({time.time()-t_c:4.1f}s) | "
            f"N420: {gen_map['win_k0'][:110]}..."
        )

    # Encode ALL prompts with H3's Layer-50 text encoder while head_full is already in VRAM!
    log("Encoding all decoded candidates + orig prompts + blank with H3 Layer-50 text encoder ...")
    # Turn off use_cache during clean single-shot H3 presentation encoding
    head_full.language_model.config.use_cache = False
    enc_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def enc_txt(key: str, text: str) -> None:
        h, tags = encode_h3_presentation(processor, head_full, H3Presentation(text=text, processor_text=text))
        enc_map[key] = (h.detach().cpu().to(torch.bfloat16), tags.detach().cpu())

    enc_txt("SPECIAL_BLANK", " ")
    for row in decoded_rows:
        cid = row["id"]
        if row["true_prompt"].strip():
            enc_txt(f"{cid}__true_orig_prompt", row["true_prompt"])
        for arm, txt in row["generated"].items():
            enc_txt(f"{cid}__{arm}", txt)

    showcase_ids = ["p5b_windowcrash", "anime_rooftop", "p5b_wolflunge", div_rp[0]["id"]]
    log(f"Encoded {len(enc_map)} H3 text embeddings cleanly ({time.time() - t0:.1f}s)")

    # Free Qwen3-VL-32B completely before loading H3 DiT!
    del head_full, tail_lm, lm_head
    free_gpu()
    log(f"Qwen3-VL freed | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    # ==========================================================================
    #  PHASE B: CALIBRATED cProjCos + FM MSE SCORING & MULTI-CANDIDATE RERANKING
    # ==========================================================================
    log("Phase B: Loading H3 DiT ConvRot INT8 + Video VAE + Audio VAE for cProjCos scoring & closed-loop regen ...")
    dit = load_h3_transformer(DIT_PATH, device=str(DEVICE), dtype=torch.bfloat16, attn_mode="sdpa", convrot_int8=True)
    dit.eval()
    vvae = load_video_vae(VVAE_PATH, device=str(DEVICE), dtype=torch.float16)
    avae = load_audio_vae(AVAE_PATH, device=str(DEVICE), dtype=torch.float32)

    f_lat = safe_open(str(OUT_DIR / "eval_latents.safetensors"), framework="pt")
    frames6_npz = np.load(str(OUT_DIR / "eval_frames6.npz"))

    scoring_rows = []
    for idx, row in enumerate(decoded_rows):
        cid = row["id"]
        z_clean = f_lat.get_tensor(f"{cid}__latent").float().unsqueeze(0)  # [1, 24, 22, 30, 54]
        _, _, T, H, W = z_clean.shape
        audio_frames = _expected_audio_frames(T)
        gen = torch.Generator(device="cpu").manual_seed(1234)
        noise_list = [torch.randn((1, 24, T, H, W), generator=gen, dtype=torch.float32) for _ in JUDGE_SIGMAS]
        a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(DEVICE, torch.bfloat16)

        arms = ["blank_uncond", "oracle_vit_pixels", "raw_vae_Nall", "b30_N20", "b30_Nall", "win_k0", "win_k1", "win_k2", "win_k3"]
        if f"{cid}__true_orig_prompt" in enc_map:
            arms.append("true_orig_prompt")

        v_uncond_by_sig = {}
        mse_by_arm = {}
        cproj_by_arm = {}

        for arm in arms:
            key = "SPECIAL_BLANK" if arm == "blank_uncond" else f"{cid}__{arm}"
            ch, ct = enc_map[key]
            ch_g = ch.to(DEVICE, torch.bfloat16).unsqueeze(0)
            ct_g = ct.to(DEVICE).unsqueeze(0)
            layout = build_h3_layout(task="t2va", text_length=ch_g.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames)

            mses, cprojs = [], []
            for sigma, eps in zip(JUDGE_SIGMAS, noise_list):
                sk = f"{sigma:.2f}"
                z_t = ((1.0 - sigma) * z_clean + sigma * eps).to(DEVICE, torch.bfloat16)
                out = dit(
                    video_latents=z_t,
                    audio_latents=a_noise,
                    text_hidden_states=ch_g,
                    text_token_tags=ct_g,
                    layout=layout,
                    model_t_video=1.0 - sigma,
                    model_t_audio=0.0,
                )
                v_pred = out.video.float().cpu()
                v_tgt = z_clean - eps
                mses.append(float(F.mse_loss(v_pred, v_tgt).item()))
                if arm == "blank_uncond":
                    v_uncond_by_sig[sk] = v_pred
                    cprojs.append(0.0)
                else:
                    dv_pred = (v_pred - v_uncond_by_sig[sk]).reshape(-1)
                    dv_true = (v_tgt - v_uncond_by_sig[sk]).reshape(-1)
                    denom = (dv_pred.norm() * dv_true.norm()).clamp_min(1e-12)
                    cprojs.append(float((torch.dot(dv_pred, dv_true) / denom).item()))

            mse_by_arm[arm] = round(fmean(mses), 6)
            cproj_by_arm[arm] = round(fmean(cprojs), 5)

        best_k = max(("win_k0", "win_k1", "win_k2", "win_k3"), key=lambda k: cproj_by_arm[k])
        mse_by_arm["stage1b_cproj_reranked"] = mse_by_arm[best_k]
        cproj_by_arm["stage1b_cproj_reranked"] = cproj_by_arm[best_k]

        row_out = {
            **row,
            "best_k_by_cproj": best_k,
            "stage1b_reranked_prompt": row["generated"][best_k],
            "cproj_cos": cproj_by_arm,
            "fm_mse": mse_by_arm,
        }
        scoring_rows.append(row_out)
        log(
            f"  [Judge {idx+1:2d}/{len(decoded_rows)}] {cid:20s} | cProjCos: "
            f"vae={cproj_by_arm['raw_vae_Nall']:+.4f} N20={cproj_by_arm['b30_N20']:+.4f} "
            f"N420={cproj_by_arm['b30_Nall']:+.4f} rerank({best_k})={cproj_by_arm['stage1b_cproj_reranked']:+.4f} "
            f"oracle={cproj_by_arm['oracle_vit_pixels']:+.4f}"
        )

    # Aggregate summary by split
    summary_by_split = {}
    for sp in ("all", "heldout_pilot5", "ood_gopro3", "heldout_diverse20"):
        sub = scoring_rows if sp == "all" else [r for r in scoring_rows if r["split"] == sp]
        if not sub:
            continue
        sp_arms = ["raw_vae_Nall", "b30_N20", "b30_Nall", "win_k0", "stage1b_cproj_reranked", "oracle_vit_pixels"]
        if all("true_orig_prompt" in r["cproj_cos"] for r in sub):
            sp_arms.append("true_orig_prompt")
        summary_by_split[sp] = {
            "n": len(sub),
            "mean_cproj_cos": {a: round(fmean(r["cproj_cos"][a] for r in sub), 5) for a in sp_arms},
            "mean_fm_mse": {a: round(fmean(r["fm_mse"][a] for r in sub), 6) for a in sp_arms},
            "wins_N420_over_N20_cproj": sum(1 for r in sub if r["cproj_cos"]["b30_Nall"] > r["cproj_cos"]["b30_N20"]),
            "wins_rerank_over_N20_cproj": sum(1 for r in sub if r["cproj_cos"]["stage1b_cproj_reranked"] > r["cproj_cos"]["b30_N20"]),
            "wins_rerank_over_vae_cproj": sum(1 for r in sub if r["cproj_cos"]["stage1b_cproj_reranked"] > r["cproj_cos"]["raw_vae_Nall"]),
        }

    # ==========================================================================
    #  PHASE C: CLOSED-LOOP VIDEO REGENERATION (NO LLM TWEAK — REMOVED 2026-12-15)
    # ==========================================================================
    log("Phase C: Rendering 4 closed-loop showcase clips x 2 generated arms + orig GT (20 steps, 864x480x73f) ...")
    showcase_results = []
    for sc_id in showcase_ids:
        row = next(r for r in scoring_rows if r["id"] == sc_id)
        best_k = row["best_k_by_cproj"]
        t_sc = time.time()

        # Also decode exact orig video 73f from latent for smooth MP4 playback in gallery
        z_orig = f_lat.get_tensor(f"{sc_id}__latent").float().unsqueeze(0).to(DEVICE, torch.float16)
        dec_orig = vvae.decode(z_orig)[0].float().clamp(-1.0, 1.0)
        orig_u8 = ((dec_orig + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        del z_orig, dec_orig

        arms_to_render = [
            ("pilot_20vid", f"{sc_id}__b30_N20", row["generated"]["b30_N20"]),
            ("stage1b_420vid_reranked", f"{sc_id}__{best_k}", row["stage1b_reranked_prompt"]),
        ]
        rendered_vids = [("1. Original Video\n(Ground Truth)", orig_u8)]
        arm_files = {}

        # Save orig silent MP4 for gallery
        orig_mp4 = GALLERY_DIR / f"{sc_id}__01_orig.mp4"
        write_joint_av(
            type("AV", (), {"video": torch.from_numpy(orig_u8), "audio": torch.zeros((2, 97333), dtype=torch.float32), "fps": 24, "sample_rate": 32000})(),
            orig_mp4,
        )
        arm_files["orig"] = orig_mp4.name

        for idx_a, (arm_name, enc_key, p_txt) in enumerate(arms_to_render, start=2):
            ch, ct = enc_map[enc_key]
            vid_u8, aud_f32 = render_h3_t2va(dit, vvae, avae, ch, ct, seed=42, steps=20)
            mp4_path = GALLERY_DIR / f"{sc_id}__{idx_a:02d}_{arm_name}.mp4"
            write_joint_av(
                type("AV", (), {"video": torch.from_numpy(vid_u8), "audio": aud_f32, "fps": 24, "sample_rate": 32000})(),
                mp4_path,
            )
            arm_files[arm_name] = mp4_path.name
            nice_lbl = {
                "pilot_20vid": "2. Pilot 20-vid\n(Plato's Key)",
                "stage1b_420vid_reranked": f"3. Stage 1B 420-vid\n+ cProjCos ({best_k})",
            }[arm_name]
            rendered_vids.append((nice_lbl, vid_u8))

        strip_path = GALLERY_DIR / f"strip__{sc_id}.jpg"
        save_contact_strip(rendered_vids, strip_path, n_cols=6)
        showcase_results.append({
            "id": sc_id,
            "split": row["split"],
            "domain": row["domain"],
            "best_k": best_k,
            "prompts": {
                "true_orig": row["true_prompt"],
                "oracle_vit": row["generated"]["oracle_vit_pixels"],
                "pilot_20vid": row["generated"]["b30_N20"],
                "stage1b_420vid_reranked": row["stage1b_reranked_prompt"],
            },
            "cproj_cos": row["cproj_cos"],
            "strip": strip_path.name,
            "mp4s": arm_files,
        })
        log(f"  [Showcase {sc_id}] rendered 2x 20-step clips + 3-row strip in {time.time() - t_sc:.1f}s")

    # Save compact results JSONs to both /mnt/weights and repo results/
    full_doc = {
        "winner_feature": winner_feat,
        "runtime_s": round(time.time() - t0, 1),
        "summary_by_split": summary_by_split,
        "clips": scoring_rows,
        "showcase": showcase_results,
    }
    (OUT_DIR / "stage1b_closeloop_results.json").write_text(json.dumps(full_doc, indent=2))
    (REPO_RESULTS / "stage1b_closeloop_results.json").write_text(json.dumps(full_doc, indent=2))
    (REPO_RESULTS / "stage1b_scaling_metrics.json").write_text((OUT_DIR / "stage1b_scaling_metrics.json").read_text())

    # Build lightweight HTML visual gallery for Stage 1B closed-loop showcase (3-column, LLM tweak removed)
    cards = []
    for sc in showcase_results:
        cards.append(f"""
        <div class="card">
          <h2>{html.escape(sc['id'])} <span class="tag">{html.escape(sc['split'])} / {html.escape(sc['domain'])}</span></h2>
          <p><strong>cProjCos:</strong> raw_vae={sc['cproj_cos']['raw_vae_Nall']:+.4f} | N20={sc['cproj_cos']['b30_N20']:+.4f} | <strong>Stage 1B 420-vid+cProjCos={sc['cproj_cos']['stage1b_cproj_reranked']:+.4f}</strong> | oracle={sc['cproj_cos']['oracle_vit_pixels']:+.4f}</p>
          <img class="strip" src="{html.escape(sc['strip'])}" />
          <div class="grid">
            <div><h4>1. Original Video</h4><video controls loop muted playsinline src="{html.escape(sc['mp4s']['orig'])}"></video><p class="cap">{html.escape(sc['prompts']['true_orig'][:320] or '[No ground-truth caption; see oracle]')}</p></div>
            <div><h4>2. Pilot 20-vid Plato's Key</h4><video controls loop playsinline src="{html.escape(sc['mp4s']['pilot_20vid'])}"></video><p class="cap">{html.escape(sc['prompts']['pilot_20vid'])}</p></div>
            <div><h4>3. Stage 1B 420-vid + cProjCos</h4><video controls loop playsinline src="{html.escape(sc['mp4s']['stage1b_420vid_reranked'])}"></video><p class="cap">{html.escape(sc['prompts']['stage1b_420vid_reranked'])}</p></div>
          </div>
        </div>""")
    index_html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Stage 1B Plato's Key Closed-Loop Showcase</title>
    <style>body{{background:#0f1318;color:#e6edf3;font-family:system-ui,sans-serif;margin:24px}}
    .card{{background:#161b22;border:1px solid #30363d;border-radius:12px;padding:18px;margin-bottom:24px}}
    .tag{{font-size:13px;background:#21262d;padding:3px 8px;border-radius:6px;color:#79c0ff}}
    .strip{{width:100%;border-radius:8px;margin:10px 0 14px 0}}
    .grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
    video{{width:100%;border-radius:6px;background:#000}} .cap{{font-size:12px;color:#9da7b3;line-height:1.4}}</style></head>
    <body><h1>MiniMax-H3 Plato's Key Stage 1B — 420-Video Closed-Loop Regeneration (Legacy Warm-Start; LLM Tweak Removed 2026-12-15)</h1>
    {''.join(cards)}</body></html>"""
    (GALLERY_DIR / "index.html").write_text(index_html)

    del dit, vvae, avae
    free_gpu()
    log(f"STAGE 1B STEP 3 COMPLETE in {time.time() - t0:.1f}s! Gallery: {GALLERY_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
