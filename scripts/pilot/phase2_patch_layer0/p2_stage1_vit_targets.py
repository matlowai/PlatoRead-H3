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

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from musubi_tuner.minimax_h3.video_vae import load_video_vae

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
VAE_PATH = Path("/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_video_vae_fp16.safetensors").resolve()
H3_SNAP = Path("/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe")
TAIL_DIR = Path("/mnt/weights/ai/model-packages/qwen/Qwen3-VL-32B-Instruct-tail")

TARGET_T = 22
SAMPLE_FRAME_IDX = [0, 14, 28, 43, 57, 71]  # 6 evenly-spaced frames across 73 decoded frames -> T_vit = 3


def load_qwen3vl_vision(device: str = "cuda:0", dtype: torch.dtype = torch.bfloat16) -> Qwen3VLVisionModel:
    cfg = Qwen3VLConfig.from_pretrained(str(TAIL_DIR), local_files_only=True)
    with init_empty_weights():
        vis = Qwen3VLVisionModel(cfg.vision_config)
    with open(TAIL_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k.startswith("model.visual."):
            shard_to_keys.setdefault(shard, []).append(k)
    sd = {}
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(TAIL_DIR / shard), framework="pt", device=device) as f:
            for k in keys:
                sd[k.removeprefix("model.visual.")] = f.get_tensor(k).to(dtype=dtype)
    missing, unexpected = vis.load_state_dict(sd, strict=False, assign=True)
    # Re-materialize non-persistent rotary buffer if meta
    for n, b in list(vis.named_buffers()):
        if b.device.type == "meta":
            raise RuntimeError(f"Meta buffer left in vision model: {n}")
    real_missing = [m for m in missing if "rotary" not in m]
    assert not real_missing, f"Missing visual keys: {real_missing}"
    vis.eval()
    return vis


@torch.no_grad()
def main():
    t0 = time.time()
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)

    # Step 1: Decode all 28 latents [24, 22, 30, 54] -> sample 6 frames each
    print(f"Loading MiniMax-H3 Video VAE from {VAE_PATH} ...")
    vae = load_video_vae(VAE_PATH, device="cuda:0", dtype=torch.float16)
    sampled_videos: dict[str, np.ndarray] = {}
    for idx, item in enumerate(items):
        cid = item["id"]
        with safe_open(item["latent_path"], framework="pt") as f:
            lat = f.get_tensor(item["latent_key"]).float()[:, :TARGET_T].unsqueeze(0)
        pixels = vae.decode(lat.to(device="cuda:0", dtype=torch.float16))  # [1, 3, 73, 480, 864] in [-1, 1]
        F_dec = pixels.shape[2]
        f_idx = [min(i, F_dec - 1) for i in SAMPLE_FRAME_IDX]
        sub = pixels[0, :, f_idx].float().clamp(-1.0, 1.0)
        vid_u8 = ((sub + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        sampled_videos[cid] = vid_u8  # [6, 480, 864, 3]
        if (idx + 1) % 7 == 0 or idx == len(items) - 1:
            print(f"[VAE {idx+1}/{len(items)}] decoded {cid}: F={F_dec}, sampled={vid_u8.shape} ({time.time() - t0:.1f}s)")

    del vae
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Run Qwen3-VL-32B BF16 Vision Tower + DeepStack mergers
    print("Loading Qwen3-VL-32B Vision Tower (BF16) ...")
    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    # Construct rotary_pos_emb live cleanly by instantiating visual without empty weights for tiny rotary buffer
    cfg = Qwen3VLConfig.from_pretrained(str(TAIL_DIR), local_files_only=True)
    with init_empty_weights():
        vis = Qwen3VLVisionModel(cfg.vision_config)
    with open(TAIL_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in wm.items():
        if k.startswith("model.visual."):
            shard_to_keys.setdefault(shard, []).append(k)
    sd = {}
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(TAIL_DIR / shard), framework="pt", device="cuda:0") as f:
            for k in keys:
                sd[k.removeprefix("model.visual.")] = f.get_tensor(k).to(dtype=torch.bfloat16)
    # Materialize rotary_pos_emb on cuda:0
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionRotaryEmbedding
    head_dim = cfg.vision_config.hidden_size // cfg.vision_config.num_heads
    vis.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim // 2).to("cuda:0")
    missing, unexpected = vis.load_state_dict(sd, strict=False, assign=True)
    real_missing = [m for m in missing if "rotary" not in m]
    assert not real_missing, f"Missing visual keys: {real_missing}"
    vis.eval()
    print(f"Vision tower loaded in {time.time() - t0:.1f}s; VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    out_tensors = {}
    for idx, item in enumerate(items):
        cid = item["id"]
        vid = sampled_videos[cid]
        proc = processor(
            text=["<|vision_start|><|video_pad|><|vision_end|>"],
            videos=[vid],
            video_metadata=[{
                "total_num_frames": 6, "fps": 2.0, "duration": 3.0,
                "frames_indices": list(range(6)), "height": 480, "width": 864,
            }],
            do_sample_frames=False,
            return_tensors="pt",
        )
        pv = proc["pixel_values_videos"].to(device="cuda:0", dtype=torch.bfloat16)
        grid = proc["video_grid_thw"].to(device="cuda:0")
        vis_out, deepstack_list = vis(pv, grid_thw=grid)
        assert tuple(vis_out.shape) == (1215, 5120), f"Unexpected vis_out shape {vis_out.shape}"
        assert len(deepstack_list) == 3 and tuple(deepstack_list[0].shape) == (1215, 5120)

        out_tensors[f"{cid}__vit_emb"] = vis_out.detach().cpu().to(torch.bfloat16)
        for di, ds in enumerate(deepstack_list):
            out_tensors[f"{cid}__vit_ds{di}"] = ds.detach().cpu().to(torch.bfloat16)

        if (idx + 1) % 7 == 0 or idx == len(items) - 1:
            print(f"[ViT {idx+1}/{len(items)}] encoded {cid} ({time.time() - t0:.1f}s)")

    out_path = OUT_DIR / "patch_vit_targets.safetensors"
    save_file(out_tensors, str(out_path))
    print(f"Saved {len(out_tensors)} tensors to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
