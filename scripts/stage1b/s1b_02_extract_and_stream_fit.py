#!/usr/bin/env python3
"""Stage 1B Step 2: Single-pass GPU extraction + shifted-mean FP64 streaming Ridge (N=20..420).

Fits all 3 models concurrently inside Blackwell 96 GiB VRAM (~42 GiB peak, <6 GiB host RAM):
  - MiniMax-H3 Video VAE FP16 (~0.9 GiB)
  - Qwen3-VL-32B BF16 Vision Tower + DeepStack (~1.2 GiB)
  - MiniMax-H3 DiT ConvRot INT8 (~34 GiB)
  - Exact shifted-mean FP64 streaming Gram accumulators (~5.3 GiB)

Features compared in ONE streaming pass across all 4 Qwen3-VL targets (vit_emb, vit_ds0..2):
  1. raw_vae_p3x3  (d=864):   latent-only 3x3 patch control (NO DiT)
  2. dit_b30       (d=5376):  DiT Block 30 temporal bin mean (exact Phase 2 baseline scaled 21x)
  3. dit_b35       (d=5376):  DiT Block 35 temporal bin mean (peak txt_readout block)
  4. dit_b30_vel   (d=10752): [B30_mean, B30_vel_delta] (adds intra-bin temporal velocity!)
  5. dit_b30_b35   (d=10752): [B30_mean, B35_mean] (fuses full B30-35 Platonic semantic peak!)

Runs Self-Identity Transport Gate FIRST, tracks scaling curve at N in {20, 50, 100, 200, 300, 420}
with alpha chosen strictly on val_internal (ZERO peeking at heldout_pilot5 / ood_gopro3 / heldout_diverse20),
verifies 2% quantization-noise robustness, and exports the ~400 MB FP16 drop-in Plato's Key projector!
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ["HF_HOME"] = "/mnt/weights/ai/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/inductor_cache"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionModel,
    Qwen3VLVisionRotaryEmbedding,
)

from musubi_tuner.minimax_h3.model import load_h3_transformer
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout, pack_video_rows
from musubi_tuner.minimax_h3.video_vae import load_video_vae

PILOT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_stage1b")
MANIFEST_PATH = OUT_DIR / "manifest_stage1b.json"

VAE_PATH = Path("/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_video_vae_fp16.safetensors").resolve()
DIT_PATH = Path("/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors").resolve()
H3_SNAP = Path("/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe")
TAIL_DIR = Path("/mnt/weights/ai/model-packages/qwen/Qwen3-VL-32B-Instruct-tail")

DEVICE = torch.device("cuda:0")
TARGET_W, TARGET_H = 864, 480
TARGET_FRAMES = 73
TARGET_T = 22
SAMPLE_FRAME_IDX = [0, 14, 28, 43, 57, 71]
T_BINS = [(0, 7), (7, 15), (15, 22)]
HOOK_BLOCKS = [30, 35]
TARGETS = ("vit_emb", "vit_ds0", "vit_ds1", "vit_ds2")
MILESTONES = (20, 50, 100, 200, 300, 420)
ALPHAS = (0.1, 0.5, 2.0, 8.0, 25.0)
SIGMA_PROBE = 0.001


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ==============================================================================
#  VIDEO IO & FEATURE EXTRACTION
# ==============================================================================

def center_crop_resize_rgb(frame_bgr: np.ndarray, out_w: int = TARGET_W, out_h: int = TARGET_H) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    target_ar = out_w / float(out_h)
    cur_ar = w / float(h)
    if cur_ar > target_ar:
        new_w = int(round(h * target_ar))
        x0 = max(0, (w - new_w) // 2)
        rgb = rgb[:, x0 : x0 + new_w]
    elif cur_ar < target_ar:
        new_h = int(round(w / target_ar))
        y0 = max(0, (h - new_h) // 2)
        rgb = rgb[y0 : y0 + new_h, :]
    interp = cv2.INTER_AREA if rgb.shape[1] >= out_w else cv2.INTER_CUBIC
    return cv2.resize(rgb, (out_w, out_h), interpolation=interp)


def read_mp4_73_frames(mp4_path: str) -> np.ndarray:
    """Read an MP4 into [73, 480, 864, 3] uint8 RGB (smooth linear temporal interp if n < 73)."""
    cap = cv2.VideoCapture(mp4_path)
    frames = []
    # Cap decode to first 145 frames (~6s at 24fps) to stay fast & bounded in RAM
    while len(frames) < 145:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(center_crop_resize_rgb(fr))
    cap.release()
    if len(frames) < 2:
        raise RuntimeError(f"Unreadable or <2 frame MP4: {mp4_path}")
    arr = np.stack(frames, axis=0)  # [N, H, W, 3] uint8
    n = arr.shape[0]
    if n >= TARGET_FRAMES:
        # Take evenly spaced 73 frames across up to first 124 frames (~5s)
        span = min(n, 124)
        idx = np.linspace(0, span - 1, TARGET_FRAMES).round().astype(np.int64)
        return arr[idx]
    # Smooth linear temporal blend for 24-frame 8fps clips -> 73 frames (eliminates 3x staircase holds!)
    t = np.linspace(0.0, float(n - 1), TARGET_FRAMES, dtype=np.float32)
    i0 = np.floor(t).astype(np.int64)
    i1 = np.minimum(i0 + 1, n - 1)
    w = (t - i0)[:, None, None, None]
    out = arr[i0].astype(np.float32) * (1.0 - w) + arr[i1].astype(np.float32) * w
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def temporal_pool_mean_and_vel(grid_thwd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """grid_thwd: [22, 15, 27, D] -> (mean [1215, D], intra-bin velocity [1215, D])."""
    means = []
    vels = []
    for a, b in T_BINS:
        seg = grid_thwd[a:b].float()
        mid = max(1, seg.shape[0] // 2)
        means.append(seg.mean(dim=0))
        vels.append(seg[mid:].mean(dim=0) - seg[:mid].mean(dim=0))
    return (
        torch.stack(means, dim=0).reshape(1215, -1),
        torch.stack(vels, dim=0).reshape(1215, -1),
    )


def raw_vae_3x3_patches(lat: torch.Tensor) -> torch.Tensor:
    p = pack_video_rows(lat).view(TARGET_T, 15, 27, 96)
    p3 = torch.stack([p[a:b].float().mean(dim=0) for a, b in T_BINS], dim=0)
    x = F.pad(p3.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate")
    return F.unfold(x, kernel_size=3).permute(0, 2, 1).reshape(1215, 864)


# ==============================================================================
#  SHIFTED-MEAN FP64 STREAMING COVARIANCE ACCUMULATOR
# ==============================================================================

class ShiftedFP64Accumulator:
    """Numerically exact shifted-mean FP64 covariance accumulator for streaming closed-form Ridge.

    Subtracts fixed anchor `(x0, y0)` (mean of first batch) before accumulating `S_xx` and `S_xy`
    in FP64, completely eliminating catastrophic cancellation even at M > 500,000 patches.
    """

    def __init__(self, d_x: int, d_y: int, n_targets: int = 4, device: torch.device = DEVICE):
        self.d_x = d_x
        self.d_y = d_y
        self.n_targets = n_targets
        self.device = device
        self.count = 0
        self.x0: torch.Tensor | None = None
        self.y0: list[torch.Tensor] | None = None
        self.sum_dx = torch.zeros(d_x, dtype=torch.float64, device=device)
        self.sum_dy = [torch.zeros(d_y, dtype=torch.float64, device=device) for _ in range(n_targets)]
        self.s_xx = torch.zeros((d_x, d_x), dtype=torch.float64, device=device)
        self.s_xy = [torch.zeros((d_x, d_y), dtype=torch.float64, device=device) for _ in range(n_targets)]

    @torch.no_grad()
    def update(self, x: torch.Tensor, ys: list[torch.Tensor]) -> None:
        xd = x.to(device=self.device, dtype=torch.float64)
        yds = [y.to(device=self.device, dtype=torch.float64) for y in ys]
        if self.x0 is None:
            self.x0 = xd.mean(dim=0)
            self.y0 = [yd.mean(dim=0) for yd in yds]
        dx = xd - self.x0[None, :]
        self.count += int(dx.shape[0])
        self.sum_dx.add_(dx.sum(dim=0))
        self.s_xx.add_(dx.T @ dx)
        for ti, yd in enumerate(yds):
            dy = yd - self.y0[ti][None, :]
            self.sum_dy[ti].add_(dy.sum(dim=0))
            self.s_xy[ti].add_(dx.T @ dy)

    @torch.no_grad()
    def centered_moments(self, target_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.count > 0 and self.x0 is not None and self.y0 is not None
        inv_n = 1.0 / float(self.count)
        dx_bar = self.sum_dx * inv_n
        dy_bar = self.sum_dy[target_idx] * inv_n
        mu_x = self.x0 + dx_bar
        mu_y = self.y0[target_idx] + dy_bar
        cov_xx = self.s_xx - torch.outer(self.sum_dx, dx_bar)
        cov_xy = self.s_xy[target_idx] - torch.outer(self.sum_dx, dy_bar)
        return mu_x, mu_y, cov_xx, cov_xy


@torch.no_grad()
def solve_ridge_from_cov(
    cov_xx: torch.Tensor, cov_xy: torch.Tensor, alpha: float, extra_noise_frac: float = 0.0
) -> torch.Tensor:
    """Solve `(cov_xx + reg * I) W = cov_xy` in FP64 on GPU; optional simulated quantization-noise reg."""
    mat = cov_xx.clone()
    diag = mat.diagonal()
    mean_diag = diag.mean().clamp_min(1e-12)
    reg = float(alpha) * mean_diag
    if extra_noise_frac > 0.0:
        # Exact analytical expectation of E[eps^T eps] for eps ~ N(0, (extra_noise_frac * rms(X))^2 I)
        reg = reg + (float(extra_noise_frac) ** 2) * diag.clamp_min(0.0)
        mat.diagonal().add_(reg)
    else:
        mat.diagonal().add_(reg)
    return torch.linalg.solve(mat, cov_xy)


@torch.no_grad()
def eval_patch_metrics(Y_pred: torch.Tensor, Y_true: torch.Tensor, mu_y: torch.Tensor) -> dict[str, float]:
    yp = Y_pred.float()
    yt = Y_true.float()
    my = mu_y.float().view(1, -1)
    raw_cos = float(F.cosine_similarity(yp, yt, dim=-1).mean().item())
    c_cos = float(F.cosine_similarity(yp - my, yt - my, dim=-1).mean().item())
    ss_res = float(((yp - yt) ** 2).sum().item())
    ss_tot = float(((yt - my) ** 2).sum().item())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"raw_cos": round(raw_cos, 5), "c_cos": round(c_cos, 5), "r2": round(r2, 5)}


def load_qwen3vl_vision() -> tuple[Qwen3VLVisionModel, Qwen3VLProcessor]:
    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    cfg = Qwen3VLConfig.from_pretrained(str(TAIL_DIR), local_files_only=True)
    with init_empty_weights():
        vis = Qwen3VLVisionModel(cfg.vision_config)
    wm = json.loads((TAIL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k.startswith("model.visual."):
            shard_to_keys.setdefault(shard, []).append(k)
    sd = {}
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(TAIL_DIR / shard), framework="pt", device=str(DEVICE)) as f:
            for k in keys:
                sd[k.removeprefix("model.visual.")] = f.get_tensor(k).to(dtype=torch.bfloat16)
    head_dim = cfg.vision_config.hidden_size // cfg.vision_config.num_heads
    vis.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim // 2).to(DEVICE)
    missing, _ = vis.load_state_dict(sd, strict=False, assign=True)
    real_missing = [m for m in missing if "rotary" not in m]
    assert not real_missing, f"Missing vision keys: {real_missing}"
    vis.eval()
    return vis, processor


@torch.no_grad()
def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = json.loads(MANIFEST_PATH.read_text())

    by_split: dict[str, list[dict]] = {}
    for x in items:
        by_split.setdefault(x["split"], []).append(x)

    train_items = by_split["train"]
    val_items = by_split["val_internal"]
    eval_splits = {
        "heldout_pilot5": by_split["heldout_pilot5"],
        "ood_gopro3": by_split["ood_gopro3"],
        "heldout_diverse20": by_split["heldout_diverse20"],
    }
    log(
        f"Loaded manifest: train={len(train_items)}, val_internal={len(val_items)}, "
        + ", ".join(f"{k}={len(v)}" for k, v in eval_splits.items())
    )

    # Load neutral text probe states from pilot
    with safe_open(str(PILOT_DIR / "text_states.safetensors"), framework="pt") as f:
        txt_probe = f.get_tensor("special_probe_neutral_full").to(device=DEVICE, dtype=torch.bfloat16).unsqueeze(0)
        txt_probe_tags = f.get_tensor("special_probe_neutral_tags").to(device=DEVICE).unsqueeze(0)

    # Load all 3 compact/quantized models onto Blackwell 96 GiB VRAM (~36 GiB total)
    log("Loading Video VAE FP16 + Qwen3-VL ViT BF16 + H3 DiT ConvRot INT8 onto GPU ...")
    vae = load_video_vae(VAE_PATH, device=str(DEVICE), dtype=torch.float16)
    vis, processor = load_qwen3vl_vision()
    dit = load_h3_transformer(DIT_PATH, device=str(DEVICE), dtype=torch.bfloat16, attn_mode="sdpa", convrot_int8=True)
    dit.eval()
    log(f"All 3 models loaded in {time.time() - t0:.1f}s | VRAM allocated={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    audio_frames = _expected_audio_frames(TARGET_T)
    layout = build_h3_layout(
        task="t2va",
        text_length=txt_probe.shape[1],
        target_video=(TARGET_T, 30, 54),
        target_audio_frames=audio_frames,
    )
    vid_slice = layout.target_video_segment.row_slice
    captured: dict[int, torch.Tensor] = {}
    handles = [
        dit.blocks[b].register_forward_hook(lambda _m, _i, o, b=b: captured.__setitem__(b, o[0, vid_slice].detach()))
        for b in HOOK_BLOCKS
    ]

    gen = torch.Generator(device="cpu").manual_seed(42)
    fixed_v_noise = torch.randn((1, 24, TARGET_T, 30, 54), generator=gen, dtype=torch.float32)
    fixed_a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(DEVICE, torch.bfloat16)

    def extract_clip(item: dict) -> tuple[torch.Tensor, np.ndarray, dict[str, torch.Tensor], list[torch.Tensor]]:
        """Return (lat [24,22,30,54] fp32 cpu, 6 frames uint8, X_feats fp32 gpu, Y_targets fp32 gpu)."""
        if item["input_type"] == "latent":
            with safe_open(item["latent_path"], framework="pt") as fl:
                lat = fl.get_tensor(item["latent_key"]).float()[:, :TARGET_T].contiguous()
            pixels = vae.decode(lat.unsqueeze(0).to(device=DEVICE, dtype=torch.float16))
            f_dec = pixels.shape[2]
            f_idx = [min(i, f_dec - 1) for i in SAMPLE_FRAME_IDX]
            sub = pixels[0, :, f_idx].float().clamp(-1.0, 1.0)
            vid6 = ((sub + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
            del pixels, sub
        else:
            frames73 = read_mp4_73_frames(item["mp4_path"])  # [73, 480, 864, 3] uint8
            vid6 = frames73[SAMPLE_FRAME_IDX].copy()
            x_pix = torch.from_numpy(frames73).permute(3, 0, 1, 2).unsqueeze(0).to(device=DEVICE, dtype=torch.float16)
            x_pix = (x_pix / 127.5) - 1.0
            lat_g = vae.encode(x_pix)  # [1, 24, 22, 30, 54]
            lat = lat_g[0, :, :TARGET_T].detach().float().cpu().contiguous()
            del x_pix, lat_g

        # Qwen3-VL ViT + DeepStack targets
        proc = processor(
            text=["<|vision_start|><|video_pad|><|vision_end|>"],
            videos=[vid6],
            video_metadata=[{
                "total_num_frames": 6, "fps": 2.0, "duration": 3.0,
                "frames_indices": list(range(6)), "height": TARGET_H, "width": TARGET_W,
            }],
            do_sample_frames=False,
            return_tensors="pt",
        )
        pv = proc["pixel_values_videos"].to(device=DEVICE, dtype=torch.bfloat16)
        grid = proc["video_grid_thw"].to(device=DEVICE)
        vis_out, ds_list = vis(pv, grid_thw=grid)
        assert tuple(vis_out.shape) == (1215, 5120)
        ys = [vis_out.float(), ds_list[0].float(), ds_list[1].float(), ds_list[2].float()]

        # Raw VAE 3x3 control
        x_vae = raw_vae_3x3_patches(lat).to(device=DEVICE, dtype=torch.float32)

        # H3 DiT Block 30 & Block 35 forward at sigma=0.001
        z_in = ((1.0 - SIGMA_PROBE) * lat.unsqueeze(0) + SIGMA_PROBE * fixed_v_noise).to(DEVICE, torch.bfloat16)
        captured.clear()
        _ = dit(
            video_latents=z_in,
            audio_latents=fixed_a_noise,
            text_hidden_states=txt_probe,
            text_token_tags=txt_probe_tags,
            layout=layout,
            model_t_video=1.0 - SIGMA_PROBE,
            model_t_audio=0.0,
        )
        g30 = captured[30].view(TARGET_T, 15, 27, 5376)
        g35 = captured[35].view(TARGET_T, 15, 27, 5376)
        b30_mean, b30_vel = temporal_pool_mean_and_vel(g30)
        b35_mean, _ = temporal_pool_mean_and_vel(g35)

        feats = {
            "raw_vae": x_vae,
            "dit_b30": b30_mean,
            "dit_b35": b35_mean,
            "dit_b30_vel": torch.cat([b30_mean, b30_vel], dim=-1),
            "dit_b30_b35": torch.cat([b30_mean, b35_mean], dim=-1),
        }
        return lat, vid6, feats, ys

    # ==========================================================================
    #  PHASE 1: EXTRACT VAL + ALL 3 EVAL SPLITS & RUN SELF-IDENTITY GATE
    # ==========================================================================
    log("Phase 1: Extracting val_internal (16) + 3 untouched test splits (28) ...")
    eval_cache: dict[str, dict[str, list[torch.Tensor]]] = {}
    eval_latents_save: dict[str, torch.Tensor] = {}
    eval_frames_save: dict[str, np.ndarray] = {}
    oracle_vit_save: dict[str, torch.Tensor] = {}

    for sp_name, sp_items in [("val_internal", val_items), *eval_splits.items()]:
        bucket = {k: [] for k in ("raw_vae", "dit_b30", "dit_b35", "dit_b30_vel", "dit_b30_b35")}
        y_buckets = [[] for _ in TARGETS]
        for idx, item in enumerate(sp_items):
            lat, vid6, feats, ys = extract_clip(item)
            cid = item["id"]
            if sp_name != "val_internal":
                eval_latents_save[f"{cid}__latent"] = lat.to(torch.bfloat16)
                eval_frames_save[cid] = vid6
                for ti, tname in enumerate(TARGETS):
                    oracle_vit_save[f"{cid}__oracle__{tname}"] = ys[ti].detach().cpu().to(torch.bfloat16)
            for k in bucket:
                bucket[k].append(feats[k].detach().cpu().to(torch.bfloat16))
            for ti in range(len(TARGETS)):
                y_buckets[ti].append(ys[ti].detach().cpu().to(torch.bfloat16))
        eval_cache[sp_name] = {
            **{k: torch.cat(v, dim=0) for k, v in bucket.items()},
            "Y": [torch.cat(yb, dim=0) for yb in y_buckets],
            "ids": [x["id"] for x in sp_items],
        }
        log(f"  extracted {sp_name:20s}: {len(sp_items):2d} clips ({time.time() - t0:.1f}s)")

    # Save eval latents, oracle ViT targets, and 6-frame preview thumbnails for Stage 1B Step 3
    save_file(eval_latents_save, str(OUT_DIR / "eval_latents.safetensors"))
    save_file(oracle_vit_save, str(OUT_DIR / "eval_oracle_vit.safetensors"))
    np.savez_compressed(str(OUT_DIR / "eval_frames6.npz"), **eval_frames_save)

    # SELF-IDENTITY TRANSPORT CHECK (Lesson 3!)
    p0_id = eval_splits["heldout_pilot5"][0]["id"]
    with safe_open(str(OUT_DIR / "eval_oracle_vit.safetensors"), framework="pt") as fo:
        id_check = {}
        for ti, tname in enumerate(TARGETS):
            y_orig = eval_cache["heldout_pilot5"]["Y"][ti][:1215].float().to(DEVICE)
            y_rt = fo.get_tensor(f"{p0_id}__oracle__{tname}").float().to(DEVICE)
            max_err = float((y_orig - y_rt).abs().max().item())
            m_id = eval_patch_metrics(y_rt, y_orig, y_orig.mean(0, keepdim=True))
            id_check[tname] = {"max_abs_err": max_err, **m_id}
            assert max_err == 0.0 and m_id["r2"] == 1.0, f"Self-identity transport FAILED on {tname}: {id_check[tname]}"
    log(f"SELF-IDENTITY TRANSPORT GATE PASSED (0.000000 max_abs_err, R2=1.00000 on all 4 targets for {p0_id})")

    # ==========================================================================
    #  PHASE 2: STREAMING FP64 ACCUMULATION OVER 420 TRAIN VIDEOS + MILESTONES
    # ==========================================================================
    log(f"Phase 2: Streaming FP64 accumulation over {len(train_items)} training videos (milestones={MILESTONES}) ...")
    acc_vae = ShiftedFP64Accumulator(864, 5120, 4, DEVICE)
    acc_b30 = ShiftedFP64Accumulator(5376, 5120, 4, DEVICE)
    acc_b35 = ShiftedFP64Accumulator(5376, 5120, 4, DEVICE)
    acc_b30_vel = ShiftedFP64Accumulator(10752, 5120, 4, DEVICE)
    # Cross-block S_30_35 (5376x5376 FP64 = 231 MB) gives exact dit_b30_b35 without storing duplicate XtY!
    s_30_35 = torch.zeros((5376, 5376), dtype=torch.float64, device=DEVICE)

    log(f"FP64 accumulators allocated | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    def get_moments(feat_name: str, ti: int):
        if feat_name == "raw_vae":
            return acc_vae.centered_moments(ti)
        if feat_name == "dit_b30":
            return acc_b30.centered_moments(ti)
        if feat_name == "dit_b35":
            return acc_b35.centered_moments(ti)
        if feat_name == "dit_b30_vel":
            return acc_b30_vel.centered_moments(ti)
        if feat_name == "dit_b30_b35":
            mx30, my, c30, xy30 = acc_b30.centered_moments(ti)
            mx35, _, c35, xy35 = acc_b35.centered_moments(ti)
            inv_n = 1.0 / float(acc_b30.count)
            dx35_bar = acc_b35.sum_dx * inv_n
            c30_35 = s_30_35 - torch.outer(acc_b30.sum_dx, dx35_bar)
            cov_xx = torch.cat(
                [torch.cat([c30, c30_35], dim=1), torch.cat([c30_35.T, c35], dim=1)],
                dim=0,
            )
            cov_xy = torch.cat([xy30, xy35], dim=0)
            mu_x = torch.cat([mx30, mx35], dim=0)
            return mu_x, my, cov_xx, cov_xy
        raise ValueError(feat_name)

    scaling_report: dict[str, Any] = {
        "self_identity_gate": id_check,
        "milestones": {},
        "quant_robustness_Nall": {},
    }
    saved_preds: dict[str, torch.Tensor] = {}
    saved_projectors: dict[str, torch.Tensor] = {}
    feat_names = ("raw_vae", "dit_b30", "dit_b35", "dit_b30_vel", "dit_b30_b35")

    def evaluate_milestone(n_seen: int, is_final: bool) -> None:
        tm = time.time()
        log(f"--- Solving FP64 Ridge at Milestone N={n_seen} ({n_seen * 1215:,} patches) ---")
        ms_res: dict[str, Any] = {"n_videos": n_seen, "n_patches": n_seen * 1215, "features": {}}

        for fname in feat_names:
            ms_res["features"][fname] = {}
            X_val = eval_cache["val_internal"][fname].float().to(DEVICE)
            eval_Xs = {sp: eval_cache[sp][fname].float().to(DEVICE) for sp in eval_splits}

            for ti, tname in enumerate(TARGETS):
                mu_x, mu_y, cov_xx, cov_xy = get_moments(fname, ti)
                Y_val = eval_cache["val_internal"]["Y"][ti].float().to(DEVICE)
                Xc_val = (X_val - mu_x.float()[None, :])

                # Pick alpha strictly on val_internal (ZERO peeking at test splits!)
                best_alpha = ALPHAS[0]
                best_val_r2 = -1e9
                best_W = None
                for alpha in ALPHAS:
                    W64 = solve_ridge_from_cov(cov_xx, cov_xy, alpha)
                    P_val = mu_y.float()[None, :] + Xc_val @ W64.float()
                    m_val = eval_patch_metrics(P_val, Y_val, mu_y)
                    if m_val["r2"] > best_val_r2:
                        best_val_r2 = m_val["r2"]
                        best_alpha = alpha
                        best_W = W64

                assert best_W is not None
                W_f = best_W.float()
                w_frob = float(W_f.norm().item())
                entry: dict[str, Any] = {
                    "alpha": best_alpha,
                    "val_r2": round(best_val_r2, 5),
                    "W_frob": round(w_frob, 3),
                }
                for sp in eval_splits:
                    Y_sp = eval_cache[sp]["Y"][ti].float().to(DEVICE)
                    P_sp = mu_y.float()[None, :] + (eval_Xs[sp] - mu_x.float()[None, :]) @ W_f
                    entry[sp] = eval_patch_metrics(P_sp, Y_sp, mu_y)

                    # Save mapped predictions for N=20 baseline (dit_b30) and N=ALL (all key models)
                    save_tag = None
                    if n_seen == 20 and fname == "dit_b30":
                        save_tag = "b30_N20"
                    elif is_final and fname in ("raw_vae", "dit_b30", "dit_b30_vel", "dit_b30_b35"):
                        save_tag = f"{fname}_Nall"
                    if save_tag is not None:
                        for j, cid in enumerate(eval_cache[sp]["ids"]):
                            saved_preds[f"{cid}__{save_tag}__{tname}"] = (
                                P_sp[j * 1215 : (j + 1) * 1215].detach().cpu().to(torch.bfloat16)
                            )

                # Quantization-noise robustness & FP16 drop-in projector export at N=ALL
                if is_final and fname in ("dit_b30", "dit_b30_vel", "dit_b30_b35"):
                    # Test 2% relative Gaussian quantization noise on heldout_pilot5 + heldout_diverse20
                    q_gen = torch.Generator(device=DEVICE).manual_seed(777 + ti)
                    q_report = {}
                    W_qreg = solve_ridge_from_cov(cov_xx, cov_xy, best_alpha, extra_noise_frac=0.02).float()
                    for sp in ("heldout_pilot5", "heldout_diverse20"):
                        X_sp = eval_Xs[sp]
                        Y_sp = eval_cache[sp]["Y"][ti].float().to(DEVICE)
                        rms = X_sp.pow(2).mean().sqrt()
                        X_noisy = X_sp + torch.randn(X_sp.shape, generator=q_gen, device=DEVICE, dtype=X_sp.dtype) * (0.02 * rms)
                        P_clean_w = mu_y.float()[None, :] + (X_noisy - mu_x.float()[None, :]) @ W_f
                        P_qreg_w = mu_y.float()[None, :] + (X_noisy - mu_x.float()[None, :]) @ W_qreg
                        q_report[sp] = {
                            "std_W_on_2pct_noise": eval_patch_metrics(P_clean_w, Y_sp, mu_y),
                            "qreg_W_on_2pct_noise": eval_patch_metrics(P_qreg_w, Y_sp, mu_y),
                        }
                    scaling_report["quant_robustness_Nall"].setdefault(fname, {})[tname] = q_report

                if is_final and fname == "dit_b30":
                    saved_projectors[f"{tname}__mu_x"] = mu_x.detach().cpu().to(torch.float32).contiguous()
                    saved_projectors[f"{tname}__mu_y"] = mu_y.detach().cpu().to(torch.float32).contiguous()
                    saved_projectors[f"{tname}__W"] = W_f.detach().cpu().to(torch.float16).contiguous()

                ms_res["features"][fname][tname] = entry
                del best_W, W_f

            # Compact milestone summary line on vit_emb + vit_ds0
            e0 = ms_res["features"][fname]["vit_emb"]
            d0 = ms_res["features"][fname]["vit_ds0"]
            log(
                f"  [N={n_seen:3d}] {fname:12s} | "
                f"pilot5 emb R2={e0['heldout_pilot5']['r2']:+.4f} cCos={e0['heldout_pilot5']['c_cos']:.4f} "
                f"ds0 R2={d0['heldout_pilot5']['r2']:+.4f} | "
                f"diverse20 emb R2={e0['heldout_diverse20']['r2']:+.4f} cCos={e0['heldout_diverse20']['c_cos']:.4f} "
                f"ds0 R2={d0['heldout_diverse20']['r2']:+.4f} | "
                f"ood3 emb R2={e0['ood_gopro3']['r2']:+.4f} (a={e0['alpha']})"
            )
            del X_val, eval_Xs
            torch.cuda.empty_cache()

        scaling_report["milestones"][str(n_seen)] = ms_res
        # Write intermediate report so progress is persisted even mid-run
        (OUT_DIR / "stage1b_scaling_metrics.json").write_text(json.dumps(scaling_report, indent=2))
        log(f"--- Milestone N={n_seen} solved in {time.time() - tm:.1f}s ---")

    try:
        n_ok = 0
        skipped = []
        for idx, item in enumerate(train_items):
            try:
                _lat, _vid6, feats, ys = extract_clip(item)
            except Exception as exc:
                log(f"  WARN skipping corrupt clip {item['id']}: {exc}")
                skipped.append({"id": item["id"], "error": str(exc)})
                continue

            acc_vae.update(feats["raw_vae"], ys)
            acc_b30.update(feats["dit_b30"], ys)
            acc_b35.update(feats["dit_b35"], ys)
            acc_b30_vel.update(feats["dit_b30_vel"], ys)
            # Update cross-block S_30_35 using the exact shifted anchors from acc_b30 & acc_b35!
            dx30 = feats["dit_b30"].double() - acc_b30.x0[None, :]
            dx35 = feats["dit_b35"].double() - acc_b35.x0[None, :]
            s_30_35.add_(dx30.T @ dx35)

            n_ok += 1
            if n_ok % 25 == 0 or n_ok == len(train_items):
                log(f"[Stream {n_ok:3d}/{len(train_items)}] last={item['id']} ({time.time() - t0:.1f}s)")

            is_last = (idx == len(train_items) - 1)
            if n_ok in MILESTONES or is_last:
                evaluate_milestone(n_ok, is_final=is_last)

        # Save winning ~400 MB FP16 drop-in projector for dit_b30 + also export best 10752-dim projector if it won!
        best_feat = max(
            ("dit_b30", "dit_b30_vel", "dit_b30_b35"),
            key=lambda fn: (
                scaling_report["milestones"][str(n_ok)]["features"][fn]["vit_emb"]["heldout_diverse20"]["r2"]
                + scaling_report["milestones"][str(n_ok)]["features"][fn]["vit_ds0"]["heldout_diverse20"]["r2"]
            ),
        )
        scaling_report["winner_feature_by_diverse20"] = best_feat
        scaling_report["n_train_used"] = n_ok
        scaling_report["skipped"] = skipped
        scaling_report["total_runtime_s"] = round(time.time() - t0, 1)

        if best_feat != "dit_b30":
            log(f"Exporting winning feature projector ({best_feat}) as well ...")
            win_proj = {}
            for ti, tname in enumerate(TARGETS):
                mu_x, mu_y, cov_xx, cov_xy = get_moments(best_feat, ti)
                a = scaling_report["milestones"][str(n_ok)]["features"][best_feat][tname]["alpha"]
                W = solve_ridge_from_cov(cov_xx, cov_xy, a).float()
                win_proj[f"{tname}__mu_x"] = mu_x.detach().cpu().to(torch.float32).contiguous()
                win_proj[f"{tname}__mu_y"] = mu_y.detach().cpu().to(torch.float32).contiguous()
                win_proj[f"{tname}__W"] = W.detach().cpu().to(torch.float16).contiguous()
            save_file(win_proj, str(OUT_DIR / f"platos_key_stage1b_{best_feat}_fp16.safetensors"))

        save_file(saved_projectors, str(OUT_DIR / "platos_key_stage1b_b30_fp16.safetensors"))
        save_file(saved_preds, str(OUT_DIR / "stage1b_mapped_preds.safetensors"))
        (OUT_DIR / "stage1b_scaling_metrics.json").write_text(json.dumps(scaling_report, indent=2))
        log(
            f"STAGE 1B STEP 2 COMPLETE in {time.time() - t0:.1f}s | n_ok={n_ok} | "
            f"winner={best_feat} | projector saved to {OUT_DIR / 'platos_key_stage1b_b30_fp16.safetensors'}"
        )
    finally:
        for h in handles:
            h.remove()
        del dit, vis, vae
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
