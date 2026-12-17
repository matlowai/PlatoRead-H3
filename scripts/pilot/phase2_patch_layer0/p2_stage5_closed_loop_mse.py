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

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen3VLProcessor

import musubi_tuner.minimax_h3.text_encoder as te_mod
from musubi_tuner.minimax_h3.model import load_h3_transformer
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout
from musubi_tuner.minimax_h3.text_encoder import (
    H3Presentation,
    encode_h3_presentation,
    load_h3_text_encoder,
)

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
H3_SNAP = Path("/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe")
TE_PATH = Path("/mnt/weights/ai/comfyui/models/text_encoders/minimax_h3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors").resolve()
DIT_PATH = Path("/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors").resolve()

TARGET_T = 22
EVAL_SIGMAS = [0.55, 0.70, 0.85]


@torch.no_grad()
def eval_fm_mse(model, z_clean, a_noise, text_h, text_tags, noise_list):
    audio_frames = a_noise.shape[-1]
    layout = build_h3_layout(
        task="t2va",
        text_length=text_h.shape[1],
        target_video=(TARGET_T, 30, 54),
        target_audio_frames=audio_frames,
    )
    mses = []
    for sigma, eps in zip(EVAL_SIGMAS, noise_list):
        z_t = ((1.0 - sigma) * z_clean + sigma * eps).to(device="cuda:0", dtype=torch.bfloat16)
        out = model(
            video_latents=z_t,
            audio_latents=a_noise,
            text_hidden_states=text_h,
            text_token_tags=text_tags,
            layout=layout,
            model_t_video=1.0 - sigma,
            model_t_audio=0.0,
        )
        v_pred = out.video.float().cpu()
        mses.append(F.mse_loss(v_pred, z_clean - eps).item())
    return sum(mses) / len(mses)


@torch.no_grad()
def main():
    t0 = time.time()
    te_mod.H3_REPO_ID = str(H3_SNAP)

    with open(OUT_DIR / "manifest.json") as f:
        manifest = {x["id"]: x for x in json.load(f)}
    with open(OUT_DIR / "patch_generated_prompts.json") as f:
        gen_rows = json.load(f)
    held_rows = [r for r in gen_rows if r["split"] == "heldout"]

    # Step 1: Encode all recovered text prompts through H3's 50-layer text encoder
    print("Encoding recovered prompts with H3 50-layer text encoder ...")
    processor = Qwen3VLProcessor.from_pretrained(str(H3_SNAP), subfolder="processor", local_files_only=True)
    te = load_h3_text_encoder(TE_PATH, device="cuda:0", dtype=torch.bfloat16)

    encoded: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
    method_names = ["raw_vae_control", "plato_procrustes_b30", "plato_ridge_b30", "oracle_vit_pixels"]
    for row in held_rows:
        cid = row["id"]
        for m in method_names:
            txt = row["generated"][m]
            h, tags = encode_h3_presentation(processor, te, H3Presentation(text=txt, processor_text=txt))
            encoded[(cid, m)] = (h.detach().cpu().to(torch.bfloat16), tags.detach().cpu())

    del te
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Encoded {len(encoded)} recovered prompts in {time.time() - t0:.1f}s")

    # Step 2: Evaluate closed-loop H3 DiT velocity MSE on the 5 held-out videos!
    print("Loading H3 DiT for closed-loop recovered-prompt velocity MSE ...")
    model = load_h3_transformer(DIT_PATH, device="cuda:0", dtype=torch.bfloat16, attn_mode="sdpa", convrot_int8=True)
    model.eval()
    audio_frames = _expected_audio_frames(TARGET_T)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    noise_list = [torch.randn((1, 24, TARGET_T, 30, 54), generator=gen, dtype=torch.float32) for _ in EVAL_SIGMAS]
    a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(device="cuda:0", dtype=torch.bfloat16)

    f_te = safe_open(str(OUT_DIR / "text_states.safetensors"), framework="pt")
    uncond_h = f_te.get_tensor("special_uncond_full").to("cuda:0", torch.bfloat16).unsqueeze(0)
    uncond_tags = f_te.get_tensor("special_uncond_tags").to("cuda:0").unsqueeze(0)

    print("\n" + "=" * 105)
    print("CLOSED-LOOP H3 VELOCITY MSE OF RECOVERED MULTI-SENTENCE TEXT PROMPTS (N=5 HELD-OUT, sigmas=[0.55,0.70,0.85], seed=1234)")
    print("=" * 105)

    out_rows = []
    for row in held_rows:
        cid = row["id"]
        it = manifest[cid]
        with safe_open(it["latent_path"], framework="pt") as fl:
            z_clean = fl.get_tensor(it["latent_key"]).float()[:, :TARGET_T].unsqueeze(0)

        wrong_id = "p5b_mechkick" if it["style"] == "live_action" else "p5b_bottlebreak"
        conds = {
            "uncond": (uncond_h, uncond_tags),
            "wrong_prompt": (
                f_te.get_tensor(f"{wrong_id}__raw_full").to("cuda:0", torch.bfloat16).unsqueeze(0),
                f_te.get_tensor(f"{wrong_id}__raw_tags").to("cuda:0").unsqueeze(0),
            ),
            "true_orig_prompt": (
                f_te.get_tensor(f"{cid}__raw_full").to("cuda:0", torch.bfloat16).unsqueeze(0),
                f_te.get_tensor(f"{cid}__raw_tags").to("cuda:0").unsqueeze(0),
            ),
        }
        for m in method_names:
            h, tags = encoded[(cid, m)]
            conds[m] = (h.to("cuda:0").unsqueeze(0), tags.to("cuda:0").unsqueeze(0))

        rec = {"id": cid, "style": it["style"]}
        parts = []
        for k in ["wrong_prompt", "uncond", "raw_vae_control", "plato_procrustes_b30", "plato_ridge_b30", "oracle_vit_pixels", "true_orig_prompt"]:
            ch, ct = conds[k]
            mse = eval_fm_mse(model, z_clean, a_noise, ch, ct, noise_list)
            rec[k] = mse
            parts.append(f"{k}={mse:.5f}")
        out_rows.append(rec)
        print(f"  {cid:17s} | " + " | ".join(parts))

    print("\n--- Mean across 5 held-out videos ---")
    u_mean = sum(r["uncond"] for r in out_rows) / len(out_rows)
    for k in ["wrong_prompt", "uncond", "raw_vae_control", "plato_procrustes_b30", "plato_ridge_b30", "oracle_vit_pixels", "true_orig_prompt"]:
        m = sum(r[k] for r in out_rows) / len(out_rows)
        print(f"  {k:22s}: mean_MSE={m:.5f}  (delta vs uncond = {m - u_mean:+.5f})")

    with open(OUT_DIR / "patch_closed_loop_mse.json", "w") as f:
        json.dump({"sigmas": EVAL_SIGMAS, "seed": 1234, "rows": out_rows}, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
