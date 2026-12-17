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
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout, pack_video_rows

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
DIT_PATH = Path("/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors").resolve()

TARGET_T = 22
# Temporal bins aligned with the 6 decoded frames [0,14], [28,43], [57,71] across 22 latent frames
T_BINS = [(0, 7), (7, 15), (15, 22)]
HOOK_BLOCKS = [10, 20, 30]


def temporal_pool_3(grid_thwd: torch.Tensor) -> torch.Tensor:
    # grid_thwd: [22, 15, 27, D] -> [3, 15, 27, D] -> [1215, D]
    bins = [grid_thwd[a:b].float().mean(dim=0) for a, b in T_BINS]
    return torch.stack(bins, dim=0).reshape(1215, -1)


def raw_vae_3x3_patches(lat: torch.Tensor) -> torch.Tensor:
    # lat: [24, 22, 30, 54] -> patchify (1,2,2) -> [22, 15, 27, 96] -> temporal pool to [3, 15, 27, 96]
    # Then build 3x3 spatial neighborhood [3, 15, 27, 864] so raw VAE gets fair spatial context too!
    p = pack_video_rows(lat).view(TARGET_T, 15, 27, 96)
    p3 = torch.stack([p[a:b].float().mean(dim=0) for a, b in T_BINS], dim=0)  # [3, 15, 27, 96]
    # Unfold 3x3 over (H=15, W=27) with replicate padding
    x = p3.permute(0, 3, 1, 2)  # [3, 96, 15, 27]
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    unf = F.unfold(x, kernel_size=3)  # [3, 96*9, 15*27]
    return unf.permute(0, 2, 1).reshape(1215, 864)


@torch.no_grad()
def main():
    t0 = time.time()
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)

    with safe_open(str(OUT_DIR / "text_states.safetensors"), framework="pt") as f:
        txt_probe = f.get_tensor("special_probe_neutral_full").to(device="cuda:0", dtype=torch.bfloat16).unsqueeze(0)
        txt_probe_tags = f.get_tensor("special_probe_neutral_tags").to(device="cuda:0").unsqueeze(0)

    print(f"Loading H3 DiT ConvRot INT8 from {DIT_PATH} ...")
    model = load_h3_transformer(
        DIT_PATH, device="cuda:0", dtype=torch.bfloat16, attn_mode="sdpa", convrot_int8=True
    )
    model.eval()
    print(f"DiT loaded in {time.time() - t0:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    audio_frames = _expected_audio_frames(TARGET_T)
    layout = build_h3_layout(
        task="t2va",
        text_length=txt_probe.shape[1],
        target_video=(TARGET_T, 30, 54),
        target_audio_frames=audio_frames,
    )
    vid_slice = layout.target_video_segment.row_slice

    captured = {}
    handles = [
        model.blocks[b].register_forward_hook(lambda _m, _i, o, b=b: captured.__setitem__(b, o[0, vid_slice].detach()))
        for b in HOOK_BLOCKS
    ]

    gen = torch.Generator(device="cpu").manual_seed(42)
    fixed_v_noise = torch.randn((1, 24, TARGET_T, 30, 54), generator=gen, dtype=torch.float32)
    fixed_a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to("cuda:0", torch.bfloat16)

    sigma = 0.001
    out_tensors = {}
    try:
        for idx, item in enumerate(items):
            cid = item["id"]
            with safe_open(item["latent_path"], framework="pt") as f:
                lat = f.get_tensor(item["latent_key"]).float()[:, :TARGET_T].contiguous()

            # Raw VAE 3x3 patch control
            out_tensors[f"{cid}__vae_p3x3"] = raw_vae_3x3_patches(lat).to(torch.bfloat16).cpu()

            z_in = ((1.0 - sigma) * lat.unsqueeze(0) + sigma * fixed_v_noise).to("cuda:0", torch.bfloat16)
            captured.clear()
            _ = model(
                video_latents=z_in,
                audio_latents=fixed_a_noise,
                text_hidden_states=txt_probe,
                text_token_tags=txt_probe_tags,
                layout=layout,
                model_t_video=1.0 - sigma,
                model_t_audio=0.0,
            )
            for b in HOOK_BLOCKS:
                g = captured[b].view(TARGET_T, 15, 27, 5376)
                out_tensors[f"{cid}__dit_b{b}"] = temporal_pool_3(g).to(torch.bfloat16).cpu()

            if (idx + 1) % 7 == 0 or idx == len(items) - 1:
                print(f"[DiT {idx+1}/{len(items)}] extracted {cid} ({time.time() - t0:.1f}s)")
    finally:
        for h in handles:
            h.remove()

    out_path = OUT_DIR / "patch_dit_feats.safetensors"
    save_file(out_tensors, str(out_path))
    print(f"Saved {len(out_tensors)} tensors to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
