import json
import os
import time
from pathlib import Path

os.environ["HF_HOME"] = "/mnt/weights/ai/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRITON_CACHE_DIR"] = "/tmp/triton_cache"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/tmp/inductor_cache"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from musubi_tuner.minimax_h3.model import load_h3_transformer
from musubi_tuner.minimax_h3.packing import (
    _expected_audio_frames,
    build_h3_layout,
    pack_video_rows,
)

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
DIT_PATH = Path("/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors").resolve()

HOOK_BLOCKS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 49]
TARGET_T = 22  # 5*4 + 2 = 22 latent frames (73 pixel frames @ 24 fps) - identical across ALL 28 clips (zero length confound!)
SIGMAS = [0.001, 0.30]  # clean (t=0.999) + mid-noise semantic band (t=0.70)


def extract_vae_controls(lat: torch.Tensor) -> dict[str, torch.Tensor]:
    # lat: [24, 22, 30, 54] float32
    ch_mean = lat.mean(dim=(1, 2, 3))              # [24]
    ch_std = lat.std(dim=(1, 2, 3))                # [24]
    vae_ch_stats = torch.cat([ch_mean, ch_std])    # [48]

    # Temporal-quarter channel means [4, 24] -> [96]
    edges = torch.linspace(0, lat.shape[1], 5).long()
    t4 = torch.cat([lat[:, int(edges[i]):int(edges[i+1])].mean(dim=(1, 2, 3)) for i in range(4)])

    # Coarse spacetime grid: [24, 2, 3, 5] -> [720]
    grid = F.adaptive_avg_pool3d(lat.unsqueeze(0), (2, 3, 5)).flatten()

    # Patchified [T*H/2*W/2, 96] mean + std -> [192]
    patches = pack_video_rows(lat)  # [N, 96]
    patch_stats = torch.cat([patches.mean(dim=0), patches.std(dim=0)])

    return {
        "vae_ch_stats": vae_ch_stats,
        "vae_t4": t4,
        "vae_grid": grid,
        "vae_patch_stats": patch_stats,
    }


@torch.no_grad()
def main():
    t0 = time.time()
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)

    # Load neutral text probe + uncond from Stage 1
    with safe_open(str(OUT_DIR / "text_states.safetensors"), framework="pt") as f:
        txt_probe = f.get_tensor("special_probe_neutral_full").to(device="cuda:0", dtype=torch.bfloat16).unsqueeze(0)
        txt_probe_tags = f.get_tensor("special_probe_neutral_tags").to(device="cuda:0").unsqueeze(0)

    print(f"Loading H3 DiT ConvRot INT8 from {DIT_PATH} onto cuda:0 ...")
    model = load_h3_transformer(
        DIT_PATH,
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_mode="sdpa",
        convrot_int8=True,
    )
    model.eval()
    print(f"DiT loaded in {time.time() - t0:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Build shared layout for [22, 30, 54] video + probe_neutral text
    audio_frames = _expected_audio_frames(TARGET_T)
    layout = build_h3_layout(
        task="t2va",
        text_length=txt_probe.shape[1],
        target_video=(TARGET_T, 30, 54),
        target_audio_frames=audio_frames,
    )
    txt_slice = layout.segment("text").row_slice
    vid_slice = layout.target_video_segment.row_slice
    frame_rows = layout.target_video.frame_rows  # (30//2)*(54//2) = 15*27 = 405
    print(f"Layout: total_rows={layout.row_count}, text={txt_slice}, video={vid_slice} (T={TARGET_T}, frame_rows={frame_rows}), audio_frames={audio_frames}")

    # Register forward hooks on selected DiT blocks
    captured: dict[int, torch.Tensor] = {}

    def make_hook(block_idx: int):
        def hook(_module, _inp, out):
            # out: [1, S, 5376]
            captured[block_idx] = out[0].detach()
        return hook

    handles = [model.blocks[i].register_forward_hook(make_hook(i)) for i in HOOK_BLOCKS]

    # Fixed deterministic noise (same noise across clips for fair comparison at sigma=0.30)
    gen = torch.Generator(device="cpu").manual_seed(42)
    fixed_v_noise = torch.randn((1, 24, TARGET_T, 30, 54), generator=gen, dtype=torch.float32)
    fixed_a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32)

    out_tensors = {}
    t_edges = torch.linspace(0, TARGET_T, 5).long().tolist()  # 4 temporal bins

    try:
        for idx, item in enumerate(items):
            cid = item["id"]
            with safe_open(item["latent_path"], framework="pt") as f:
                lat = f.get_tensor(item["latent_key"]).float()
            assert lat.shape[0] == 24 and lat.shape[2] == 30 and lat.shape[3] == 54, f"Bad shape {lat.shape} for {cid}"
            lat = lat[:, :TARGET_T].contiguous()  # exact [24, 22, 30, 54]

            # Save raw VAE controls
            for k, v in extract_vae_controls(lat).items():
                out_tensors[f"{cid}__{k}"] = v.cpu()

            z_clean = lat.unsqueeze(0)  # [1, 24, 22, 30, 54]

            for sigma in SIGMAS:
                sig_tag = f"s{int(round(sigma * 1000)):03d}"
                model_t = 1.0 - sigma
                # Flow matching interpolation: x_t = (1 - sigma) * z_clean + sigma * eps
                z_in = ((1.0 - sigma) * z_clean + sigma * fixed_v_noise).to(device="cuda:0", dtype=torch.bfloat16)
                a_in = fixed_a_noise.to(device="cuda:0", dtype=torch.bfloat16)

                captured.clear()
                _ = model(
                    video_latents=z_in,
                    audio_latents=a_in,
                    text_hidden_states=txt_probe,
                    text_token_tags=txt_probe_tags,
                    layout=layout,
                    model_t_video=model_t,
                    model_t_audio=0.0,  # pure noise for audio (we only have video latent!)
                )

                vid_means = []
                vid_t4s = []
                txt_readouts = []
                for b_idx in HOOK_BLOCKS:
                    h = captured[b_idx].float()  # [S, 5376]
                    v_toks = h[vid_slice]        # [T*405, 5376]
                    t_toks = h[txt_slice]        # [L_probe, 5376]
                    vid_means.append(v_toks.mean(dim=0).cpu())
                    txt_readouts.append(t_toks.mean(dim=0).cpu())

                    v_grid = v_toks.view(TARGET_T, frame_rows, -1)
                    bins = [v_grid[t_edges[q]:t_edges[q+1]].mean(dim=(0, 1)).cpu() for q in range(4)]
                    vid_t4s.append(torch.stack(bins, dim=0))

                out_tensors[f"{cid}__dit_{sig_tag}_vid_mean"] = torch.stack(vid_means, dim=0)     # [11, 5376]
                out_tensors[f"{cid}__dit_{sig_tag}_vid_t4"] = torch.stack(vid_t4s, dim=0)         # [11, 4, 5376]
                out_tensors[f"{cid}__dit_{sig_tag}_txt_readout"] = torch.stack(txt_readouts, dim=0) # [11, 5376]

            if (idx + 1) % 7 == 0 or idx == len(items) - 1:
                print(f"[{idx+1}/{len(items)}] extracted {cid} ({time.time() - t0:.1f}s elapsed)")
    finally:
        for h in handles:
            h.remove()

    out_path = OUT_DIR / "dit_activations.safetensors"
    save_file(out_tensors, str(out_path))
    print(f"Saved {len(out_tensors)} tensors to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
