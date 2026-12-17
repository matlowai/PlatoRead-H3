#!/usr/bin/env python3
"""Stage 1B Step 3 (Untruncated v2 — Fast Native BF16 + 2-Process + Per-Clip/Per-Video Disk Flush):
  - Process 1 (`--phase a`): Loads native BF16 Qwen3-VL-32B (~62 GiB VRAM, ~8-10x faster than
    weight-only NVFP4, streamed directly to GPU via disable_numpy_memmap=True). Decodes all 8 arms
    per clip in batched B=8 (`max_new_tokens=1024`, EOS-terminated) and IMMEDIATELY flushes each
    clip's prompts (`phaseA_clips/{cid}.json`) and Layer-50 embeddings (`phaseA_enc/{cid}.pt`) to
    disk before moving to the next clip, then EXITS so the OS reclaims 100% of VRAM & host RAM.
  - Process 2 (`--phase bc`): Loads H3 DiT ConvRot INT8 + VAEs, scores each clip and IMMEDIATELY
    flushes `phaseB_scores/{cid}.json` to disk, then renders the 4 showcase clips ONE VIDEO AT A
    TIME (immediately writing each MP4, its 3-row contact strip, AND its 1728x720 Side-by-Side +
    2-second pauseable prompt-card MP4 to disk, skipping any file already on disk on resume!).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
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

torch.set_num_threads(8)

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_sbs_prompt_card_videos as sbs_mod

DEFAULT_CACHE_DIR = Path("/mnt/weights/ai/platos_key_h3_stage1b")
DEFAULT_OUT_DIR = DEFAULT_CACHE_DIR / "rerun_untruncated"

H3_SNAP = Path("/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe")
TE_PATH_BF16 = Path("/mnt/weights/ai/comfyui/models/text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_bf16.safetensors").resolve()
TE_PATH_NVFP4 = Path("/mnt/weights/ai/comfyui/models/text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors").resolve()
TE_PATH = TE_PATH_BF16 if TE_PATH_BF16.exists() else TE_PATH_NVFP4
TAIL_DIR = Path("/mnt/weights/ai/model-packages/qwen/Qwen3-VL-32B-Instruct-tail")
DIT_PATH = Path("/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors").resolve()
VVAE_PATH = Path("/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_video_vae_fp16.safetensors").resolve()
AVAE_PATH = Path("/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_audio_vae_fp32.safetensors").resolve()

VIDEO_TOKEN_ID = 151656
NUM_VIDEO_TOKENS = 1215
VIDEO_GRID_THW = torch.tensor([[3, 30, 54]], dtype=torch.long)
DEFAULT_JUDGE_SIGMAS = (0.55, 0.70, 0.85, 0.93, 0.97)
LEGACY_SIGMAS = (0.55, 0.70, 0.85)
SHIFT12_HIGH_SIGMAS = (0.85, 0.93, 0.97)
DEFAULT_MAX_NEW_TOKENS = 1024

USER_INSTRUCTION = (
    "Write one complete, detailed official MiniMax-H3 single-shot video generation prompt ('[Shot 1]' only — do not invent [Shot 2]) "
    "that fully describes this entire 3-second clip from start to finish in a single cohesive paragraph. "
    "Start directly with '[Shot 1]' and cover the visual medium (2D anime, cel-shaded or Live-action, cinematic), "
    "camera framing and movement, environment and setting, lighting and time of day, subjects and clothing/appearance, "
    "and the complete sequence of motion, physical actions, and transitions across the whole clip without omitting the ending. Stop immediately once the shot is described."
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1B Step 3 (Fast Native BF16 + 2-Process + Per-Video Disk Flush)")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--repo-results-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--phase", choices=("all", "a", "bc"), default="all", help="Run Phase A only, Phase B+C only, or all")
    p.add_argument("--te-precision", choices=("bf16", "nvfp4"), default="bf16")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--judge-sigmas", type=str, default=",".join(f"{s:.2f}" for s in DEFAULT_JUDGE_SIGMAS))
    p.add_argument("--rerank-mode", choices=("all", "legacy3", "shift12_high"), default="all")
    p.add_argument("--showcase-only", action="store_true")
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args(argv)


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


def _has_exact_repeat_loop(ids: list[int], span: int = 16, repeats: int = 3) -> bool:
    need = span * repeats
    if len(ids) < need:
        return False
    tail = ids[-span:]
    for r in range(2, repeats + 1):
        if ids[-r * span : -(r - 1) * span] != tail:
            return False
    return True


def _trim_after_shot2(text: str) -> tuple[str, bool]:
    idx = text.find("[Shot 2]")
    if idx != -1:
        return text[:idx].strip(), True
    return text.strip(), False


@torch.no_grad()
def generate_batch_from_vision_slots(
    head_full,
    tail_lm,
    lm_head,
    tokenizer,
    input_ids_1d: torch.Tensor,
    video_embeds_list: list[torch.Tensor],
    deepstack_lists: list[list[torch.Tensor]],
    sampling_configs: list[tuple[float, float, int]],
    *,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    video_token_id: int = VIDEO_TOKEN_ID,
    video_grid_thw: torch.Tensor = VIDEO_GRID_THW,
    log_prefix: str = "",
) -> list[tuple[str, dict]]:
    if max_new_tokens < 256:
        raise ValueError(f"max_new_tokens={max_new_tokens} is too small; use >= 256 (default {DEFAULT_MAX_NEW_TOKENS}).")
    B = len(video_embeds_list)
    assert B == len(deepstack_lists) == len(sampling_configs) and B >= 1

    device = input_ids_1d.device
    head_lm = head_full.language_model
    L = input_ids_1d.shape[1]
    batch_ids = input_ids_1d.expand(B, L).contiguous()

    inputs_embeds = head_lm.embed_tokens(batch_ids).clone()
    video_mask = batch_ids == video_token_id
    vid_cat = torch.cat([v.to(device=device, dtype=inputs_embeds.dtype) for v in video_embeds_list], dim=0)
    assert int(video_mask.sum().item()) == vid_cat.shape[0]
    inputs_embeds[video_mask] = vid_cat

    n_ds = len(deepstack_lists[0])
    ds_cat = [
        torch.cat([ds[k].to(device=device, dtype=inputs_embeds.dtype) for ds in deepstack_lists], dim=0)
        for k in range(n_ds)
    ]

    pos_1, rope_d_1 = head_full.get_rope_index(
        input_ids=input_ids_1d,
        image_grid_thw=None,
        video_grid_thw=video_grid_thw.to(device),
        attention_mask=torch.ones_like(input_ids_1d),
    )
    position_ids = pos_1.expand(3, B, L).contiguous()
    rope_deltas = rope_d_1.to(device).expand(B, 1).contiguous()

    hc = DynamicCache()
    tc = DynamicCache()
    cache_pos = torch.arange(0, L, device=device)

    h50 = head_lm(
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        past_key_values=hc,
        use_cache=True,
        cache_position=cache_pos,
        visual_pos_masks=video_mask,
        deepstack_visual_embeds=ds_cat,
    ).last_hidden_state
    out_tail = tail_lm(
        inputs_embeds=h50,
        position_ids=position_ids,
        past_key_values=tc,
        use_cache=True,
        cache_position=cache_pos,
    ).last_hidden_state

    eos_ids = {tokenizer.eos_token_id, 151645, 151643}
    eos_fallback = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 151645)
    gens = [torch.Generator(device=device).manual_seed(sd) if temp > 0.0 else None for (temp, _tp, sd) in sampling_configs]
    gen_ids: list[list[int]] = [[] for _ in range(B)]
    stop_reason: list[str] = ["" for _ in range(B)]
    done = [False] * B

    logits0 = lm_head(out_tail[:, -1, :])
    nxt_tokens = [eos_fallback] * B
    for i in range(B):
        temp, top_p, _ = sampling_configs[i]
        tok_id = _sample_next_token(logits0[i], temp, top_p, gens[i])
        if tok_id in eos_ids:
            done[i] = True
            stop_reason[i] = "eos"
            nxt_tokens[i] = eos_fallback
        else:
            gen_ids[i].append(tok_id)
            nxt_tokens[i] = tok_id

    t_dec0 = time.time()
    for step in range(1, max_new_tokens):
        if all(done):
            break
        cur_idx = L + step - 1
        cp = torch.tensor([cur_idx], device=device)
        delta_pos = (cp.view(1, 1) + rope_deltas).unsqueeze(0).expand(3, B, 1).contiguous()
        tok_t = torch.tensor(nxt_tokens, device=device, dtype=torch.long).view(B, 1)
        h50_s = head_lm(input_ids=tok_t, position_ids=delta_pos, past_key_values=hc, use_cache=True, cache_position=cp).last_hidden_state
        out_s = tail_lm(inputs_embeds=h50_s, position_ids=delta_pos, past_key_values=tc, use_cache=True, cache_position=cp).last_hidden_state
        logits_s = lm_head(out_s[:, -1, :])

        for i in range(B):
            if done[i]:
                nxt_tokens[i] = eos_fallback
                continue
            temp, top_p, _ = sampling_configs[i]
            tok_id = _sample_next_token(logits_s[i], temp, top_p, gens[i])
            if tok_id in eos_ids:
                done[i] = True
                stop_reason[i] = "eos"
                nxt_tokens[i] = eos_fallback
            else:
                gen_ids[i].append(tok_id)
                nxt_tokens[i] = tok_id
                if _has_exact_repeat_loop(gen_ids[i], span=16, repeats=3):
                    gen_ids[i] = gen_ids[i][:-32]
                    done[i] = True
                    stop_reason[i] = "repeat_loop"
                elif len(gen_ids[i]) >= 16 and step % 8 == 0:
                    tail_txt = tokenizer.decode(gen_ids[i][-16:], skip_special_tokens=True)
                    if "[Shot 2]" in tail_txt:
                        done[i] = True
                        stop_reason[i] = "shot2_stop"

        if log_prefix and (step % 128 == 0 or all(done)):
            dt = max(1e-3, time.time() - t_dec0)
            active = sum(1 for d in done if not d)
            vram = (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            log(f"  {log_prefix} step={step:4d}/{max_new_tokens} | active={active}/{B} | agg={step*B/dt:5.1f} tok/s ({step/dt:4.1f} row-tok/s) | VRAM={vram:.1f} GiB")

    results: list[tuple[str, dict]] = []
    for i in range(B):
        raw_txt = ("[Shot 1]" + tokenizer.decode(gen_ids[i], skip_special_tokens=True)).replace("\n", " ").strip()
        clean_txt, trimmed_s2 = _trim_after_shot2(raw_txt)
        reason = stop_reason[i] or ("shot2_stop" if trimmed_s2 else "max_new_tokens")
        hit_eos = reason in ("eos", "shot2_stop")
        meta = {
            "gen_tokens": len(gen_ids[i]),
            "hit_eos": bool(hit_eos),
            "stop_reason": reason,
            "cutoff": bool(reason == "max_new_tokens"),
            "repeat_loop": bool(reason == "repeat_loop"),
            "max_new_tokens_cap": int(max_new_tokens),
        }
        results.append((clean_txt, meta))
    del hc, tc, inputs_embeds, h50, out_tail
    return results


def summarize_generation_telemetry(meta_list: list[dict], max_new_tokens_cap: int) -> dict:
    if not meta_list:
        return {"total_decodes": 0, "mean_gen_tokens": 0.0, "max_gen_tokens": 0, "cutoffs": 0, "repeat_loops": 0, "max_new_tokens_cap": int(max_new_tokens_cap)}
    lens = [int(m["gen_tokens"]) for m in meta_list]
    cutoffs = sum(1 for m in meta_list if m["cutoff"])
    loops = sum(1 for m in meta_list if m.get("repeat_loop", False))
    return {
        "total_decodes": len(meta_list),
        "mean_gen_tokens": round(fmean(lens), 2),
        "max_gen_tokens": max(lens),
        "min_gen_tokens": min(lens),
        "cutoffs": int(cutoffs),
        "repeat_loops": int(loops),
        "eos_rate": round(sum(1 for m in meta_list if m["hit_eos"]) / len(meta_list), 4),
        "max_new_tokens_cap": int(max_new_tokens_cap),
    }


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


def _read_mp4_frames_u8(mp4_path: Path) -> np.ndarray:
    """Decode saved 864x480 MP4 back into [F, H, W, 3] uint8 frames via ffmpeg (for resume strip building)."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8)
    n_f = arr.size // (480 * 864 * 3)
    return arr[: n_f * 480 * 864 * 3].reshape(n_f, 480, 864, 3)


@torch.no_grad()
def render_h3_t2va(model, vvae, avae, text_h: torch.Tensor, text_tags: torch.Tensor, device: torch.device, seed: int = 42, steps: int = 20):
    T, H, W = 22, 30, 54
    audio_frames = _expected_audio_frames(T)
    ch_g = text_h.to(device, torch.bfloat16).unsqueeze(0)
    ct_g = text_tags.to(device).unsqueeze(0)
    layout = build_h3_layout(task="t2va", text_length=ch_g.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames)

    gen = create_sampling_generator(seed)
    vid_lat, aud_lat = initialize_target_latents(
        video_shape=(1, 24, T, H, W),
        audio_shape=(1, 32, 2, audio_frames),
        generator=gen,
        device=device,
        video_dtype=torch.float32,
        audio_dtype=torch.float32,
    )
    sched = build_shifted_schedule(steps, video_shift=12.0, audio_shift=3.0, device=device)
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

    dec_v = vvae.decode(vid_lat.to(device, torch.float16))
    dec_a = avae.decode(aud_lat.to(device, torch.float32))
    synced = synchronize_decoded_av(dec_v, dec_a, frame_count=73, fps=24, sample_rate=32000)
    del vid_lat, aud_lat, dec_v, dec_a
    free_gpu()
    return synced.video.numpy(), synced.audio


def select_eval_clips(manifest: list[dict], showcase_only: bool) -> tuple[list[dict], list[str]]:
    pilot5 = [x for x in manifest if x["split"] == "heldout_pilot5"]
    ood3 = [x for x in manifest if x["split"] == "ood_gopro3"]
    div_rp = [x for x in manifest if x["split"] == "heldout_diverse20" and x["domain"] == "gen_hd_24fps"][:4]
    div_vf = [x for x in manifest if x["split"] == "heldout_diverse20" and x["domain"] == "realworld_camera"][:4]
    showcase_ids = ["p5b_windowcrash", "anime_rooftop", "p5b_wolflunge", div_rp[0]["id"]]
    eval_clips = pilot5 + ood3 + div_rp + div_vf
    if showcase_only:
        eval_clips = [x for x in eval_clips if x["id"] in showcase_ids]
    return eval_clips, showcase_ids


def run_preflight(cache_dir: Path, showcase_only: bool) -> dict:
    req_paths = [
        cache_dir / "manifest_stage1b.json",
        cache_dir / "stage1b_scaling_metrics.json",
        cache_dir / "eval_oracle_vit.safetensors",
        cache_dir / "stage1b_mapped_preds.safetensors",
        cache_dir / "eval_latents.safetensors",
        H3_SNAP,
        TE_PATH,
        TAIL_DIR,
        DIT_PATH,
        VVAE_PATH,
        AVAE_PATH,
    ]
    missing = [str(p) for p in req_paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Preflight failed — missing required files:\n  " + "\n  ".join(missing))

    manifest = json.loads((cache_dir / "manifest_stage1b.json").read_text())
    scaling = json.loads((cache_dir / "stage1b_scaling_metrics.json").read_text())
    winner_feat = scaling["winner_feature_by_diverse20"]
    win_tag = f"{winner_feat}_Nall"
    eval_clips, showcase_ids = select_eval_clips(manifest, showcase_only=showcase_only)

    with safe_open(str(cache_dir / "eval_oracle_vit.safetensors"), framework="pt") as f_or:
        or_keys = set(f_or.keys())
    with safe_open(str(cache_dir / "stage1b_mapped_preds.safetensors"), framework="pt") as f_mp:
        mp_keys = set(f_mp.keys())
    with safe_open(str(cache_dir / "eval_latents.safetensors"), framework="pt") as f_lat:
        lat_keys = set(f_lat.keys())

    missing_keys = []
    for item in eval_clips:
        cid = item["id"]
        if f"{cid}__latent" not in lat_keys:
            missing_keys.append(f"eval_latents:{cid}__latent")
        for t in ("vit_emb", "vit_ds0", "vit_ds1", "vit_ds2"):
            if f"{cid}__oracle__{t}" not in or_keys:
                missing_keys.append(f"eval_oracle:{cid}__oracle__{t}")
            for tag in ("raw_vae_Nall", "b30_N20", "dit_b30_Nall", win_tag):
                if f"{cid}__{tag}__{t}" not in mp_keys:
                    missing_keys.append(f"mapped_preds:{cid}__{tag}__{t}")
    if missing_keys:
        raise KeyError(f"Preflight failed — missing {len(missing_keys)} tensor keys (sample: {missing_keys[:8]})")

    return {
        "winner_feature": winner_feat,
        "n_eval_clips": len(eval_clips),
        "showcase_ids": showcase_ids,
        "all_paths_and_keys_verified": True,
    }


@torch.no_grad()
def run_phase_a(args: argparse.Namespace, eval_clips: list[dict], winner_feat: str) -> None:
    t0 = time.time()
    device = torch.device(args.device)
    clips_dir = args.out_dir / "phaseA_clips"
    enc_dir = args.out_dir / "phaseA_enc"
    clips_dir.mkdir(parents=True, exist_ok=True)
    enc_dir.mkdir(parents=True, exist_ok=True)
    te_mod.H3_REPO_ID = str(H3_SNAP)

    blank_pt = enc_dir / "SPECIAL_BLANK.pt"
    todo = [item for item in eval_clips if not ((clips_dir / f"{item['id']}.json").exists() and (enc_dir / f"{item['id']}.pt").exists())]
    if not todo and blank_pt.exists():
        log(f"Phase A: All {len(eval_clips)} clips + SPECIAL_BLANK already flushed on disk — skipping!")
        return

    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    tok = processor.tokenizer
    video_pads = "<|video_pad|>" * NUM_VIDEO_TOKENS
    prompt_str = (
        f"<|im_start|>user\n<|vision_start|>{video_pads}<|vision_end|>\n"
        f"{USER_INSTRUCTION}<|im_end|>\n<|im_start|>assistant\n[Shot 1]"
    )
    input_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    assert int((input_ids == VIDEO_TOKEN_ID).sum().item()) == NUM_VIDEO_TOKENS

    te_ckpt = TE_PATH_BF16 if (args.te_precision == "bf16" and TE_PATH_BF16.exists()) else TE_PATH_NVFP4
    log(f"Phase A: Streaming stitched 64-layer Qwen3-VL-32B ({args.te_precision}: {te_ckpt.name}) directly to {device} ...")
    head_full = load_h3_text_encoder(te_ckpt, device=str(device), dtype=torch.bfloat16, disable_numpy_memmap=True)
    tail_lm, lm_head = load_qwen3vl_tail(device=str(device), dtype=torch.bfloat16)
    tail_lm.rotary_emb = head_full.language_model.rotary_emb
    log(f"Qwen3-VL-32B ({args.te_precision}) ready in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    def enc_one(text: str) -> tuple[torch.Tensor, torch.Tensor]:
        head_full.language_model.config.use_cache = False
        h, tags = encode_h3_presentation(processor, head_full, H3Presentation(text=text, processor_text=text))
        return h.detach().cpu().to(torch.bfloat16), tags.detach().cpu()

    if not blank_pt.exists():
        torch.save(enc_one(" "), str(blank_pt))

    f_or = safe_open(str(args.cache_dir / "eval_oracle_vit.safetensors"), framework="pt")
    f_mp = safe_open(str(args.cache_dir / "stage1b_mapped_preds.safetensors"), framework="pt")

    def get_slots(cid: str, tag: str):
        if tag == "oracle":
            return f_or.get_tensor(f"{cid}__oracle__vit_emb"), [f_or.get_tensor(f"{cid}__oracle__vit_ds{i}") for i in range(3)]
        return f_mp.get_tensor(f"{cid}__{tag}__vit_emb"), [f_mp.get_tensor(f"{cid}__{tag}__vit_ds{i}") for i in range(3)]

    win_tag = f"{winner_feat}_Nall"
    cand_temps = [(0.0, 0), (0.35, 101), (0.55, 102), (0.75, 103)]

    for idx, item in enumerate(eval_clips):
        cid = item["id"]
        c_json = clips_dir / f"{cid}.json"
        c_pt = enc_dir / f"{cid}.pt"
        if c_json.exists() and c_pt.exists():
            log(f"  [Phase A {idx+1:2d}/{len(eval_clips)}] {cid:18s} — already saved on disk, skipping.")
            continue

        t_c = time.time()
        head_full.language_model.config.use_cache = True
        batch_arms: list[tuple[str, str, float, float, int]] = [
            ("oracle_vit_pixels", "oracle", 0.0, 0.90, 0),
            ("raw_vae_Nall", "raw_vae_Nall", 0.0, 0.90, 0),
            ("b30_N20", "b30_N20", 0.0, 0.90, 0),
            ("b30_Nall", "dit_b30_Nall", 0.0, 0.90, 0),
        ]
        for ki, (temp, sd) in enumerate(cand_temps):
            if ki == 0 and win_tag == "dit_b30_Nall":
                continue
            batch_arms.append((f"win_k{ki}", win_tag, temp, 0.90, sd + idx * 17))

        v_list, ds_lists, cfgs = [], [], []
        for _arm, tag, temp, top_p, sd in batch_arms:
            emb, ds = get_slots(cid, tag)
            v_list.append(emb)
            ds_lists.append(ds)
            cfgs.append((temp, top_p, sd))

        outs = generate_batch_from_vision_slots(
            head_full, tail_lm, lm_head, tok, input_ids, v_list, ds_lists, cfgs,
            max_new_tokens=args.max_new_tokens,
            log_prefix=f"[{idx+1:2d}/{len(eval_clips)} {cid}]",
        )
        free_gpu()

        gen_map: dict[str, str] = {}
        meta_map: dict[str, dict] = {}
        for (arm, _tag, _temp, _tp, _sd), (txt, gm) in zip(batch_arms, outs):
            gen_map[arm] = txt
            meta_map[arm] = gm
        if "win_k0" not in gen_map:
            gen_map["win_k0"] = gen_map["b30_Nall"]
            meta_map["win_k0"] = dict(meta_map["b30_Nall"])

        # Immediately encode all prompts for THIS clip and flush straight to disk!
        clip_enc: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if item.get("caption", "").strip():
            clip_enc["true_orig_prompt"] = enc_one(item["caption"])
        for arm, txt in gen_map.items():
            clip_enc[arm] = enc_one(txt)

        row_obj = {
            "id": cid,
            "split": item["split"],
            "domain": item["domain"],
            "true_prompt": item.get("caption", ""),
            "generated": gen_map,
            "gen_meta": meta_map,
        }
        torch.save(clip_enc, str(c_pt))
        c_json.write_text(json.dumps(row_obj, indent=2) + "\n")
        del clip_enc, outs
        free_gpu()

        tok_summary = " ".join(
            f"{a[:4]}={meta_map[a]['gen_tokens']}({meta_map[a]['stop_reason'][0]})"
            for a in ("oracle_vit_pixels", "raw_vae_Nall", "b30_N20", "win_k0", "win_k1", "win_k2", "win_k3")
        )
        log(f"  [Saved {idx+1:2d}/{len(eval_clips)}] {cid:18s} ({time.time()-t_c:5.1f}s) | {tok_summary}")

    # Compute & flush aggregate telemetry across all saved clips
    all_meta = []
    for item in eval_clips:
        row = json.loads((clips_dir / f"{item['id']}.json").read_text())
        all_meta.extend(row["gen_meta"].values())
    gen_telemetry = summarize_generation_telemetry(all_meta, args.max_new_tokens)
    (args.out_dir / "phaseA_telemetry.json").write_text(json.dumps(gen_telemetry, indent=2) + "\n")
    log(
        f"Phase A COMPLETE in {time.time()-t0:.1f}s | Total={gen_telemetry['total_decodes']} | "
        f"MeanGen={gen_telemetry['mean_gen_tokens']} | MaxGen={gen_telemetry['max_gen_tokens']} | "
        f"Cutoffs={gen_telemetry['cutoffs']} | EOS={gen_telemetry['eos_rate']*100:.1f}%"
    )
    del head_full, tail_lm, lm_head, f_or, f_mp
    free_gpu()


@torch.no_grad()
def run_phase_bc(args: argparse.Namespace, eval_clips: list[dict], showcase_ids: list[str], winner_feat: str) -> None:
    t0 = time.time()
    device = torch.device(args.device)
    judge_sigmas = tuple(float(x.strip()) for x in args.judge_sigmas.split(",") if x.strip())

    clips_dir = args.out_dir / "phaseA_clips"
    enc_dir = args.out_dir / "phaseA_enc"
    scores_dir = args.out_dir / "phaseB_scores"
    gallery_dir = args.out_dir / "gallery"
    sbs_dir = args.out_dir / "sbs_reels"
    scores_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir.mkdir(parents=True, exist_ok=True)
    sbs_dir.mkdir(parents=True, exist_ok=True)

    blank_ch, blank_ct = torch.load(str(enc_dir / "SPECIAL_BLANK.pt"), map_location="cpu", weights_only=False)
    gen_telemetry = json.loads((args.out_dir / "phaseA_telemetry.json").read_text())

    log("Phase B+C: Loading H3 DiT ConvRot INT8 + Video VAE + Audio VAE ...")
    dit = load_h3_transformer(DIT_PATH, device=str(device), dtype=torch.bfloat16, attn_mode="sdpa", convrot_int8=True)
    dit.eval()
    vvae = load_video_vae(VVAE_PATH, device=str(device), dtype=torch.float16)
    avae = load_audio_vae(AVAE_PATH, device=str(device), dtype=torch.float32)
    f_lat = safe_open(str(args.cache_dir / "eval_latents.safetensors"), framework="pt")
    log(f"H3 DiT + VAEs loaded in {time.time()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    # ---- PHASE B: Score each clip and flush immediately to phaseB_scores/{cid}.json ----
    scoring_rows = []
    for idx, item in enumerate(eval_clips):
        cid = item["id"]
        sc_path = scores_dir / f"{cid}.json"
        if sc_path.exists():
            row_out = json.loads(sc_path.read_text())
            scoring_rows.append(row_out)
            log(f"  [Judge {idx+1:2d}/{len(eval_clips)}] {cid:18s} — loaded cached score from disk.")
            continue

        t_j = time.time()
        row = json.loads((clips_dir / f"{cid}.json").read_text())
        clip_enc = torch.load(str(enc_dir / f"{cid}.pt"), map_location="cpu", weights_only=False)

        z_clean = f_lat.get_tensor(f"{cid}__latent").float().unsqueeze(0)
        _, _, T, H, W = z_clean.shape
        audio_frames = _expected_audio_frames(T)
        gen = torch.Generator(device="cpu").manual_seed(1234)
        noise_list = [torch.randn((1, 24, T, H, W), generator=gen, dtype=torch.float32) for _ in judge_sigmas]
        a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(device, torch.bfloat16)

        arms = ["blank_uncond", "oracle_vit_pixels", "raw_vae_Nall", "b30_N20", "b30_Nall", "win_k0", "win_k1", "win_k2", "win_k3"]
        if "true_orig_prompt" in clip_enc:
            arms.append("true_orig_prompt")

        v_uncond_by_sig: dict[str, torch.Tensor] = {}
        mse_by_arm: dict[str, float] = {}
        cproj_by_arm: dict[str, float] = {}
        cproj_legacy3: dict[str, float] = {}
        cproj_high3: dict[str, float] = {}

        for arm in arms:
            ch, ct = (blank_ch, blank_ct) if arm == "blank_uncond" else clip_enc[arm]
            ch_g = ch.to(device, torch.bfloat16).unsqueeze(0)
            ct_g = ct.to(device).unsqueeze(0)
            layout = build_h3_layout(task="t2va", text_length=ch_g.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames)

            mses, cprojs = [], []
            per_sig_cproj: dict[float, float] = {}
            for sigma, eps in zip(judge_sigmas, noise_list):
                sk = f"{sigma:.2f}"
                z_t = ((1.0 - sigma) * z_clean + sigma * eps).to(device, torch.bfloat16)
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
                    cp_v = 0.0
                else:
                    dv_pred = (v_pred - v_uncond_by_sig[sk]).reshape(-1)
                    dv_true = (v_tgt - v_uncond_by_sig[sk]).reshape(-1)
                    denom = (dv_pred.norm() * dv_true.norm()).clamp_min(1e-12)
                    cp_v = float((torch.dot(dv_pred, dv_true) / denom).item())
                cprojs.append(cp_v)
                per_sig_cproj[round(sigma, 2)] = cp_v

            mse_by_arm[arm] = round(fmean(mses), 6)
            cproj_by_arm[arm] = round(fmean(cprojs), 5)
            leg_vals = [per_sig_cproj[s] for s in LEGACY_SIGMAS if s in per_sig_cproj]
            hi_vals = [per_sig_cproj[s] for s in SHIFT12_HIGH_SIGMAS if s in per_sig_cproj]
            if leg_vals:
                cproj_legacy3[arm] = round(fmean(leg_vals), 5)
            if hi_vals:
                cproj_high3[arm] = round(fmean(hi_vals), 5)

        rerank_dict = {"all": cproj_by_arm, "legacy3": cproj_legacy3 or cproj_by_arm, "shift12_high": cproj_high3 or cproj_by_arm}[args.rerank_mode]
        best_k = max(("win_k0", "win_k1", "win_k2", "win_k3"), key=lambda k: rerank_dict[k])
        mse_by_arm["stage1b_cproj_reranked"] = mse_by_arm[best_k]
        cproj_by_arm["stage1b_cproj_reranked"] = cproj_by_arm[best_k]
        if best_k in cproj_legacy3:
            cproj_legacy3["stage1b_cproj_reranked"] = cproj_legacy3[best_k]
        if best_k in cproj_high3:
            cproj_high3["stage1b_cproj_reranked"] = cproj_high3[best_k]

        row_out = {
            **row,
            "best_k_by_cproj": best_k,
            "stage1b_reranked_prompt": row["generated"][best_k],
            "cproj_cos": cproj_by_arm,
            "cproj_cos_legacy3": cproj_legacy3,
            "cproj_cos_shift12_high": cproj_high3,
            "fm_mse": mse_by_arm,
        }
        sc_path.write_text(json.dumps(row_out, indent=2) + "\n")
        scoring_rows.append(row_out)
        del clip_enc, v_uncond_by_sig
        free_gpu()
        log(
            f"  [Judge {idx+1:2d}/{len(eval_clips)}] {cid:18s} ({time.time()-t_j:4.1f}s) | cProjCos: "
            f"vae={cproj_by_arm['raw_vae_Nall']:+.4f} N20={cproj_by_arm['b30_N20']:+.4f} "
            f"rerank({best_k})={cproj_by_arm['stage1b_cproj_reranked']:+.4f} oracle={cproj_by_arm['oracle_vit_pixels']:+.4f}"
        )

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

    # ---- PHASE C: Render & flush ONE VIDEO AT A TIME (+ 3-row strip + SBS 2s prompt-card MP4!) ----
    showcase_results = []
    if not args.skip_render:
        log("Phase C: Rendering showcase clips ONE VIDEO AT A TIME (flushing each MP4, 3-row strip & SBS 2s prompt-card MP4 immediately) ...")
        sbs_clip_mp4s: list[Path] = []
        for sc_id in showcase_ids:
            row = next(r for r in scoring_rows if r["id"] == sc_id)
            best_k = row["best_k_by_cproj"]
            clip_enc = torch.load(str(enc_dir / f"{sc_id}.pt"), map_location="cpu", weights_only=False)
            t_sc = time.time()

            orig_mp4 = gallery_dir / f"{sc_id}__01_orig.mp4"
            if orig_mp4.exists() and orig_mp4.stat().st_size > 10_000:
                orig_u8 = _read_mp4_frames_u8(orig_mp4)
                log(f"    [Video] {orig_mp4.name} already on disk — reused.")
            else:
                z_orig = f_lat.get_tensor(f"{sc_id}__latent").float().unsqueeze(0).to(device, torch.float16)
                dec_orig = vvae.decode(z_orig)[0].float().clamp(-1.0, 1.0)
                orig_u8 = ((dec_orig + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
                del z_orig, dec_orig
                write_joint_av(
                    type("AV", (), {"video": torch.from_numpy(orig_u8), "audio": torch.zeros((2, 97333), dtype=torch.float32), "fps": 24, "sample_rate": 32000})(),
                    orig_mp4,
                )
                log(f"    [Video] Wrote {orig_mp4.name} ({orig_mp4.stat().st_size/1e6:.2f} MB)")

            rendered_vids = [("1. Original Video\n(Ground Truth)", orig_u8)]
            arm_files = {"orig": orig_mp4.name}

            for idx_a, (arm_name, enc_key, nice_lbl) in enumerate([
                ("pilot_20vid", "b30_N20", "2. Pilot 20-vid\n(Untruncated)"),
                ("stage1b_420vid_reranked", best_k, f"3. Stage 1B 420-vid\n+ cProjCos ({best_k})"),
            ], start=2):
                mp4_path = gallery_dir / f"{sc_id}__{idx_a:02d}_{arm_name}.mp4"
                if mp4_path.exists() and mp4_path.stat().st_size > 10_000:
                    vid_u8 = _read_mp4_frames_u8(mp4_path)
                    log(f"    [Video] {mp4_path.name} already on disk — reused.")
                else:
                    t_v = time.time()
                    ch, ct = clip_enc[enc_key]
                    vid_u8, aud_f32 = render_h3_t2va(dit, vvae, avae, ch, ct, device=device, seed=42, steps=20)
                    write_joint_av(
                        type("AV", (), {"video": torch.from_numpy(vid_u8), "audio": aud_f32, "fps": 24, "sample_rate": 32000})(),
                        mp4_path,
                    )
                    log(f"    [Video] Rendered & flushed {mp4_path.name} ({mp4_path.stat().st_size/1e6:.2f} MB) in {time.time()-t_v:.1f}s")
                arm_files[arm_name] = mp4_path.name
                rendered_vids.append((nice_lbl, vid_u8))

            strip_path = gallery_dir / f"strip_3row__{sc_id}.jpg"
            save_contact_strip(rendered_vids, strip_path, n_cols=6)

            # Immediately compose THIS clip's 1728x720 Side-by-Side + 2s Pauseable Prompt Card MP4!
            sbs_mp4 = sbs_dir / f"sbs__{sc_id}.mp4"
            ec_png = sbs_dir / f"endcard__{sc_id}.png"
            title = sbs_mod.CLIP_TITLES.get(sc_id, sc_id)
            gm_best = row["gen_meta"][best_k]
            with tempfile.TemporaryDirectory() as tmp:
                ov_png = Path(tmp) / f"ov_{sc_id}.png"
                sbs_mod.make_video_frame_overlay(
                    sc_id, title, row["cproj_cos"].get("true_orig_prompt"), row["cproj_cos"]["stage1b_cproj_reranked"],
                    gm_best.get("gen_tokens"), gm_best.get("hit_eos"),
                ).save(ov_png)
                sbs_mod.make_prompt_end_card(
                    sc_id, title, row["true_prompt"], row["stage1b_reranked_prompt"],
                    row["cproj_cos"].get("true_orig_prompt"), row["cproj_cos"]["stage1b_cproj_reranked"],
                    gm_best.get("gen_tokens"), gm_best.get("hit_eos"),
                ).save(ec_png)
                sbs_mod.build_clip_sbs_mp4(orig_mp4, gallery_dir / arm_files["stage1b_420vid_reranked"], ov_png, ec_png, sbs_mp4, hold_sec=2.0)
            sbs_clip_mp4s.append(sbs_mp4)
            log(f"  [Showcase {sc_id}] flushed 3-row strip + {sbs_mp4.name} ({sbs_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t_sc:.1f}s")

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
                "gen_meta": {
                    "oracle_vit": row["gen_meta"]["oracle_vit_pixels"],
                    "pilot_20vid": row["gen_meta"]["b30_N20"],
                    "stage1b_420vid_reranked": gm_best,
                },
                "cproj_cos": row["cproj_cos"],
                "strip": strip_path.name,
                "mp4s": arm_files,
                "sbs_mp4": sbs_mp4.name,
            })

            # Flush partial/full JSON immediately after EVERY showcase clip!
            partial_doc = {
                "schema_version": "stage1b_untruncated_v2",
                "winner_feature": winner_feat,
                "judge_sigmas": list(judge_sigmas),
                "rerank_mode": args.rerank_mode,
                "generation_telemetry": gen_telemetry,
                "runtime_s": round(time.time() - t0, 1),
                "summary_by_split": summary_by_split,
                "clips": scoring_rows,
                "showcase": showcase_results,
            }
            (args.out_dir / "stage1b_closeloop_results.json").write_text(json.dumps(partial_doc, indent=2) + "\n")
            del clip_enc, rendered_vids
            free_gpu()

        # Concatenate all 4 clips cleanly into sbs__ALL_4_CLIPS_REEL.mp4
        if sbs_clip_mp4s:
            with tempfile.TemporaryDirectory() as tmp:
                ct = Path(tmp) / "concat.txt"
                ct.write_text("\n".join(f"file '{m.resolve()}'" for m in sbs_clip_mp4s) + "\n")
                reel_mp4 = sbs_dir / "sbs__ALL_4_CLIPS_REEL.mp4"
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(ct), "-c", "copy", "-movflags", "+faststart", str(reel_mp4)],
                    check=True,
                )
                log(f"Built combined 4-clip reel: {reel_mp4} ({reel_mp4.stat().st_size/1e6:.2f} MB)")

    if args.repo_results_dir is not None and (args.out_dir / "stage1b_closeloop_results.json").exists():
        args.repo_results_dir.mkdir(parents=True, exist_ok=True)
        (args.repo_results_dir / "stage1b_closeloop_results.json").write_text((args.out_dir / "stage1b_closeloop_results.json").read_text())

    del dit, vvae, avae
    free_gpu()
    log(f"STAGE 1B UNTRUNCATED V2 (PHASE B+C) COMPLETE in {time.time() - t0:.1f}s!")


@torch.no_grad()
def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.max_new_tokens < 256:
        raise ValueError(f"--max-new-tokens={args.max_new_tokens} refused (must be >= 256 to prevent mid-sentence truncation)")

    pf = run_preflight(args.cache_dir, showcase_only=args.showcase_only)
    log(
        f"Preflight OK | phase={args.phase} | te={args.te_precision} | winner={pf['winner_feature']} "
        f"| clips={pf['n_eval_clips']} | max_new_tokens={args.max_new_tokens}"
    )
    if args.preflight_only:
        print(json.dumps(pf, indent=2))
        return

    manifest = json.loads((args.cache_dir / "manifest_stage1b.json").read_text())
    scaling = json.loads((args.cache_dir / "stage1b_scaling_metrics.json").read_text())
    winner_feat = scaling["winner_feature_by_diverse20"]
    eval_clips, showcase_ids = select_eval_clips(manifest, showcase_only=args.showcase_only)

    if args.phase in ("all", "a"):
        run_phase_a(args, eval_clips, winner_feat)
    if args.phase in ("all", "bc"):
        run_phase_bc(args, eval_clips, showcase_ids, winner_feat)


if __name__ == "__main__":
    main()
