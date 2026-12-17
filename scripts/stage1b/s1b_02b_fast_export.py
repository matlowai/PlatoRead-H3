#!/usr/bin/env python3
"""Fast Stage 1B projector & mapped-prediction exporter (reuses saved eval caches & exact scaling JSON).

Uses exact IEEE-FP32->FP64 shifted-mean accumulation (verified rel_L2 = 6e-7 vs pure FP64),
drops the already-evaluated dit_b30_vel branch, prefetches MP4 frames on 2 CPU threads,
and saves `.contiguous()` drop-in FP16 projectors + `stage1b_mapped_preds.safetensors` for Step 3.
"""
from __future__ import annotations

import gc
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["HF_HOME"] = "/mnt/weights/ai/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/inductor_cache"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from s1b_02_extract_and_stream_fit import (
    DEVICE,
    DIT_PATH,
    HOOK_BLOCKS,
    MANIFEST_PATH,
    OUT_DIR,
    PILOT_DIR,
    SAMPLE_FRAME_IDX,
    SIGMA_PROBE,
    TARGET_H,
    TARGET_T,
    TARGET_W,
    TARGETS,
    VAE_PATH,
    eval_patch_metrics,
    load_h3_transformer,
    load_qwen3vl_vision,
    load_video_vae,
    log,
    raw_vae_3x3_patches,
    read_mp4_73_frames,
    solve_ridge_from_cov,
    temporal_pool_mean_and_vel,
)
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout

torch.backends.cuda.matmul.allow_tf32 = False


class FastShiftedAccumulator:
    """IEEE-FP32 per-clip Gram matmul accumulated in exact FP64 (rel_L2 ~ 6e-7, much faster on Blackwell)."""

    def __init__(self, d_x: int, d_y: int, n_targets: int = 4, device: torch.device = DEVICE):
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
        xf = x.to(device=self.device, dtype=torch.float32)
        yfs = [y.to(device=self.device, dtype=torch.float32) for y in ys]
        if self.x0 is None:
            self.x0 = xf.mean(dim=0).double()
            self.y0 = [yf.mean(dim=0).double() for yf in yfs]
        dx = xf - self.x0.float()[None, :]
        self.count += int(dx.shape[0])
        self.sum_dx.add_(dx.double().sum(dim=0))
        self.s_xx.add_((dx.T @ dx).double())
        for ti, yf in enumerate(yfs):
            dy = yf - self.y0[ti].float()[None, :]
            self.sum_dy[ti].add_(dy.double().sum(dim=0))
            self.s_xy[ti].add_((dx.T @ dy).double())

    @torch.no_grad()
    def centered_moments(self, target_idx: int):
        inv_n = 1.0 / float(self.count)
        dx_bar = self.sum_dx * inv_n
        dy_bar = self.sum_dy[target_idx] * inv_n
        mu_x = self.x0 + dx_bar
        mu_y = self.y0[target_idx] + dy_bar
        cov_xx = self.s_xx - torch.outer(self.sum_dx, dx_bar)
        cov_xy = self.s_xy[target_idx] - torch.outer(self.sum_dx, dy_bar)
        return mu_x, mu_y, cov_xx, cov_xy


@torch.no_grad()
def main():
    t0 = time.time()
    items = json.loads(MANIFEST_PATH.read_text())
    scaling = json.loads((OUT_DIR / "stage1b_scaling_metrics.json").read_text())

    by_split: dict[str, list[dict]] = {}
    for x in items:
        by_split.setdefault(x["split"], []).append(x)
    train_items = by_split["train"]
    eval_splits = {
        "heldout_pilot5": by_split["heldout_pilot5"],
        "ood_gopro3": by_split["ood_gopro3"],
        "heldout_diverse20": by_split["heldout_diverse20"],
    }

    with safe_open(str(PILOT_DIR / "text_states.safetensors"), framework="pt") as f:
        txt_probe = f.get_tensor("special_probe_neutral_full").to(device=DEVICE, dtype=torch.bfloat16).unsqueeze(0)
        txt_probe_tags = f.get_tensor("special_probe_neutral_tags").to(device=DEVICE).unsqueeze(0)

    log("Fast export: loading Video VAE + Qwen3-VL ViT + H3 DiT ConvRot INT8 ...")
    vae = load_video_vae(VAE_PATH, device=str(DEVICE), dtype=torch.float16)
    vis, processor = load_qwen3vl_vision()
    dit = load_h3_transformer(DIT_PATH, device=str(DEVICE), dtype=torch.bfloat16, attn_mode="sdpa", convrot_int8=True)
    dit.eval()

    audio_frames = _expected_audio_frames(TARGET_T)
    layout = build_h3_layout(
        task="t2va", text_length=txt_probe.shape[1], target_video=(TARGET_T, 30, 54), target_audio_frames=audio_frames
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

    def dit_feats_from_latent(lat: torch.Tensor) -> dict[str, torch.Tensor]:
        x_vae = raw_vae_3x3_patches(lat).to(device=DEVICE, dtype=torch.float32)
        z_in = ((1.0 - SIGMA_PROBE) * lat.unsqueeze(0) + SIGMA_PROBE * fixed_v_noise).to(DEVICE, torch.bfloat16)
        captured.clear()
        _ = dit(
            video_latents=z_in, audio_latents=fixed_a_noise,
            text_hidden_states=txt_probe, text_token_tags=txt_probe_tags,
            layout=layout, model_t_video=1.0 - SIGMA_PROBE, model_t_audio=0.0,
        )
        b30, _ = temporal_pool_mean_and_vel(captured[30].view(TARGET_T, 15, 27, 5376))
        b35, _ = temporal_pool_mean_and_vel(captured[35].view(TARGET_T, 15, 27, 5376))
        return {"raw_vae": x_vae, "dit_b30": b30, "dit_b35": b35, "dit_b30_b35": torch.cat([b30, b35], dim=-1)}

    # 1. Re-extract ONLY DiT features on the 28 eval clips from ALREADY-SAVED eval_latents.safetensors (~20s!)
    log("Phase 1 (Fast): Extracting DiT B30/B35 features on 28 cached eval latents ...")
    f_eval_lat = safe_open(str(OUT_DIR / "eval_latents.safetensors"), framework="pt")
    f_eval_vit = safe_open(str(OUT_DIR / "eval_oracle_vit.safetensors"), framework="pt")
    eval_cache: dict[str, dict] = {}
    for sp_name, sp_items in eval_splits.items():
        bucket = {k: [] for k in ("raw_vae", "dit_b30", "dit_b35", "dit_b30_b35")}
        y_buckets = [[] for _ in TARGETS]
        for item in sp_items:
            cid = item["id"]
            lat = f_eval_lat.get_tensor(f"{cid}__latent").float()
            feats = dit_feats_from_latent(lat)
            for k in bucket:
                bucket[k].append(feats[k].detach().cpu().to(torch.bfloat16))
            for ti, tname in enumerate(TARGETS):
                y_buckets[ti].append(f_eval_vit.get_tensor(f"{cid}__oracle__{tname}"))
        eval_cache[sp_name] = {
            **{k: torch.cat(v, dim=0) for k, v in bucket.items()},
            "Y": [torch.cat(yb, dim=0) for yb in y_buckets],
            "ids": [x["id"] for x in sp_items],
        }
    log(f"Eval DiT features ready in {time.time() - t0:.1f}s")

    # 2. Stream all 420 train clips with 2-thread MP4 prefetching & IEEE-FP32->FP64 accumulators!
    acc_vae = FastShiftedAccumulator(864, 5120, 4, DEVICE)
    acc_b30 = FastShiftedAccumulator(5376, 5120, 4, DEVICE)
    acc_b35 = FastShiftedAccumulator(5376, 5120, 4, DEVICE)
    s_30_35 = torch.zeros((5376, 5376), dtype=torch.float64, device=DEVICE)
    saved_preds: dict[str, torch.Tensor] = {}

    def prefetch_item(item: dict):
        if item["input_type"] == "latent":
            with safe_open(item["latent_path"], framework="pt") as fl:
                return ("latent", fl.get_tensor(item["latent_key"]).float()[:, :TARGET_T].contiguous())
        return ("mp4", read_mp4_73_frames(item["mp4_path"]))

    def solve_and_save_preds(tag_map: dict[str, tuple[str, str]], n_label: str):
        ms_alphas = scaling["milestones"][n_label]["features"]
        projectors: dict[str, dict[str, torch.Tensor]] = {}
        for fname, save_tag in tag_map.items():
            eval_Xs = {sp: eval_cache[sp][fname].float().to(DEVICE) for sp in eval_splits}
            proj = {}
            for ti, tname in enumerate(TARGETS):
                if fname == "raw_vae":
                    mu_x, mu_y, cov_xx, cov_xy = acc_vae.centered_moments(ti)
                elif fname == "dit_b30":
                    mu_x, mu_y, cov_xx, cov_xy = acc_b30.centered_moments(ti)
                elif fname == "dit_b30_b35":
                    mx30, my, c30, xy30 = acc_b30.centered_moments(ti)
                    mx35, _, c35, xy35 = acc_b35.centered_moments(ti)
                    c30_35 = s_30_35 - torch.outer(acc_b30.sum_dx, acc_b35.sum_dx / float(acc_b30.count))
                    cov_xx = torch.cat([torch.cat([c30, c30_35], dim=1), torch.cat([c30_35.T, c35], dim=1)], dim=0)
                    cov_xy = torch.cat([xy30, xy35], dim=0)
                    mu_x, mu_y = torch.cat([mx30, mx35], dim=0), my
                else:
                    raise ValueError(fname)

                alpha = float(ms_alphas[fname][tname]["alpha"])
                W_f = solve_ridge_from_cov(cov_xx, cov_xy, alpha).float()
                if n_label == "420" and fname in ("dit_b30", "dit_b30_b35"):
                    proj[f"{tname}__mu_x"] = mu_x.detach().cpu().to(torch.float32).contiguous()
                    proj[f"{tname}__mu_y"] = mu_y.detach().cpu().to(torch.float32).contiguous()
                    proj[f"{tname}__W"] = W_f.detach().cpu().to(torch.float16).contiguous()
                for sp in eval_splits:
                    P_sp = mu_y.float()[None, :] + (eval_Xs[sp] - mu_x.float()[None, :]) @ W_f
                    if tname == "vit_emb" and sp == "heldout_diverse20":
                        m = eval_patch_metrics(P_sp, eval_cache[sp]["Y"][ti].float().to(DEVICE), mu_y)
                        log(f"  [Parity check N={n_label} {fname:11s}] diverse20 vit_emb R2={m['r2']:+.5f} cCos={m['c_cos']:.5f} (ref={ms_alphas[fname][tname]['heldout_diverse20']['r2']:+.5f})")
                    for j, cid in enumerate(eval_cache[sp]["ids"]):
                        saved_preds[f"{cid}__{save_tag}__{tname}"] = (
                            P_sp[j * 1215 : (j + 1) * 1215].detach().cpu().to(torch.bfloat16).contiguous()
                        )
            if proj:
                projectors[fname] = proj
            del eval_Xs
            torch.cuda.empty_cache()
        return projectors

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(prefetch_item, train_items[0])]
            if len(train_items) > 1:
                futs.append(pool.submit(prefetch_item, train_items[1]))

            for idx, item in enumerate(train_items):
                kind, payload = futs.pop(0).result()
                if idx + 2 < len(train_items):
                    futs.append(pool.submit(prefetch_item, train_items[idx + 2]))

                if kind == "latent":
                    lat = payload
                    pixels = vae.decode(lat.unsqueeze(0).to(device=DEVICE, dtype=torch.float16))
                    f_dec = pixels.shape[2]
                    sub = pixels[0, :, [min(i, f_dec - 1) for i in SAMPLE_FRAME_IDX]].float().clamp(-1.0, 1.0)
                    vid6 = ((sub + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
                    del pixels, sub
                else:
                    frames73 = payload
                    vid6 = frames73[SAMPLE_FRAME_IDX].copy()
                    x_pix = (torch.from_numpy(frames73).permute(3, 0, 1, 2).unsqueeze(0).to(device=DEVICE, dtype=torch.float16) / 127.5) - 1.0
                    lat = vae.encode(x_pix)[0, :, :TARGET_T].detach().float().cpu().contiguous()
                    del x_pix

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
                vis_out, ds_list = vis(
                    proc["pixel_values_videos"].to(device=DEVICE, dtype=torch.bfloat16),
                    grid_thw=proc["video_grid_thw"].to(device=DEVICE),
                )
                ys = [vis_out.float(), ds_list[0].float(), ds_list[1].float(), ds_list[2].float()]
                feats = dit_feats_from_latent(lat)

                acc_vae.update(feats["raw_vae"], ys)
                acc_b30.update(feats["dit_b30"], ys)
                acc_b35.update(feats["dit_b35"], ys)
                dx30 = feats["dit_b30"].float() - acc_b30.x0.float()[None, :]
                dx35 = feats["dit_b35"].float() - acc_b35.x0.float()[None, :]
                s_30_35.add_((dx30.T @ dx35).double())

                n_done = idx + 1
                if n_done == 20:
                    log("Solving N=20 baseline mapped predictions ...")
                    solve_and_save_preds({"dit_b30": "b30_N20"}, "20")
                if n_done % 40 == 0 or n_done == len(train_items):
                    log(f"[FastStream {n_done:3d}/{len(train_items)}] ({time.time() - t0:.1f}s)")

        log("Solving N=420 final projectors & mapped predictions ...")
        projs = solve_and_save_preds(
            {"raw_vae": "raw_vae_Nall", "dit_b30": "dit_b30_Nall", "dit_b30_b35": "dit_b30_b35_Nall"},
            "420",
        )
        save_file(projs["dit_b30"], str(OUT_DIR / "platos_key_stage1b_b30_fp16.safetensors"))
        save_file(projs["dit_b30_b35"], str(OUT_DIR / "platos_key_stage1b_dit_b30_b35_fp16.safetensors"))
        save_file(saved_preds, str(OUT_DIR / "stage1b_mapped_preds.safetensors"))

        scaling["winner_feature_by_diverse20"] = "dit_b30_b35"
        scaling["n_train_used"] = len(train_items)
        (OUT_DIR / "stage1b_scaling_metrics.json").write_text(json.dumps(scaling, indent=2))
        log(f"FAST EXPORT COMPLETE in {time.time() - t0:.1f}s! All projectors + stage1b_mapped_preds.safetensors saved.")
    finally:
        for h in handles:
            h.remove()
        del dit, vis, vae
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
