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

from musubi_tuner.minimax_h3.model import load_h3_transformer
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout

OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
DIT_PATH = Path("/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/minimax_h3_fl2va_pruned_int8_convrot.safetensors").resolve()
TARGET_T = 22
EVAL_SIGMAS = [0.55, 0.70, 0.85]  # High/mid semantic noise band where text conditioning drives generation!


@torch.no_grad()
def eval_fm_mse(model, z_clean, a_noise, text_h, text_tags, noise_list):
    """Paired-noise flow-matching velocity MSE across EVAL_SIGMAS."""
    audio_frames = a_noise.shape[-1]
    layout = build_h3_layout(
        task="t2va",
        text_length=text_h.shape[1],
        target_video=(TARGET_T, 30, 54),
        target_audio_frames=audio_frames,
    )
    losses = []
    for sigma, eps in zip(EVAL_SIGMAS, noise_list):
        # Flow matching: x_t = (1 - sigma) * z_clean + sigma * eps; model predicts v = z_clean - eps (or eps - z_clean; check sign!)
        # Wait: let's verify exact target velocity sign by comparing ||v_pred - (z - eps)|| vs ||v_pred - (eps - z)|| on first call!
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
        target_pos = z_clean - eps
        target_neg = eps - z_clean
        mse_pos = F.mse_loss(v_pred, target_pos).item()
        mse_neg = F.mse_loss(v_pred, target_neg).item()
        losses.append((mse_pos, mse_neg))
    return losses


def main():
    t0 = time.time()
    with open(OUT_DIR / "manifest.json") as f:
        items = json.load(f)
    held_items = [x for x in items if x["split"] == "heldout"]
    train_items = [x for x in items if x["split"] == "train"]

    print("Loading H3 DiT for closed-loop bridge verification on cuda:0 ...")
    model = load_h3_transformer(
        DIT_PATH,
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_mode="sdpa",
        convrot_int8=True,
    )
    model.eval()
    audio_frames = _expected_audio_frames(TARGET_T)

    # Paired noise across conditions (same eps per sigma per clip -> low-variance paired test!)
    gen = torch.Generator(device="cpu").manual_seed(1234)
    noise_list = [torch.randn((1, 24, TARGET_T, 30, 54), generator=gen, dtype=torch.float32) for _ in EVAL_SIGMAS]
    a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(device="cuda:0", dtype=torch.bfloat16)

    with safe_open(str(OUT_DIR / "text_states.safetensors"), framework="pt") as f_te, \
         safe_open(str(OUT_DIR / "mapped_predictions.safetensors"), framework="pt") as f_mp:

        uncond_h = f_te.get_tensor("special_uncond_full").to(device="cuda:0", dtype=torch.bfloat16).unsqueeze(0)
        uncond_tags = f_te.get_tensor("special_uncond_tags").to(device="cuda:0").unsqueeze(0)

        # Pick one wrong-style prompt as mismatched control (live-action vs anime)
        wrong_live_id = "p5b_bottlebreak"
        wrong_anime_id = "p5b_mechkick"

        # Detect velocity sign convention on first clip
        with safe_open(held_items[0]["latent_path"], framework="pt") as fl:
            z0 = fl.get_tensor(held_items[0]["latent_key"]).float()[:, :TARGET_T].unsqueeze(0)
        probe_losses = eval_fm_mse(model, z0, a_noise, uncond_h, uncond_tags, noise_list)
        sign_idx = 0 if sum(x[0] for x in probe_losses) < sum(x[1] for x in probe_losses) else 1
        print(f"Detected H3 velocity convention: {'z - eps' if sign_idx == 0 else 'eps - z'} (probe MSEs: pos={probe_losses[0][0]:.4f}, neg={probe_losses[0][1]:.4f})")

        print("\n" + "=" * 95)
        print("CLOSED-LOOP H3 BRIDGE VELOCITY MSE ON 5 HELD-OUT VIDEOS (lower = better match to H3 DiT!)")
        print(f"Evaluated at paired noise sigmas = {EVAL_SIGMAS} (seed=1234)")
        print("=" * 95)

        summary = []
        for idx, item in enumerate(held_items):
            cid = item["id"]
            with safe_open(item["latent_path"], framework="pt") as fl:
                z_clean = fl.get_tensor(item["latent_key"]).float()[:, :TARGET_T].unsqueeze(0)

            wrong_id = wrong_anime_id if item["style"] == "live_action" else wrong_live_id
            conds = {
                "uncond": (uncond_h, uncond_tags),
                "wrong_prompt": (
                    f_te.get_tensor(f"{wrong_id}__raw_full").to("cuda:0", torch.bfloat16).unsqueeze(0),
                    f_te.get_tensor(f"{wrong_id}__raw_tags").to("cuda:0").unsqueeze(0),
                ),
                "plato_procrustes_8tok": (
                    f_mp.get_tensor("procrustes_raw_chunks8_held")[idx].to("cuda:0", torch.bfloat16).unsqueeze(0),
                    torch.ones((1, 8), dtype=torch.int64, device="cuda:0"),
                ),
                "plato_ridge_8tok": (
                    f_mp.get_tensor("ridge_raw_chunks8_held")[idx].to("cuda:0", torch.bfloat16).unsqueeze(0),
                    torch.ones((1, 8), dtype=torch.int64, device="cuda:0"),
                ),
                "true_chunks8_oracle": (
                    f_te.get_tensor(f"{cid}__raw_chunks8").to("cuda:0", torch.bfloat16).unsqueeze(0),
                    torch.ones((1, 8), dtype=torch.int64, device="cuda:0"),
                ),
                "true_full_prompt_oracle": (
                    f_te.get_tensor(f"{cid}__raw_full").to("cuda:0", torch.bfloat16).unsqueeze(0),
                    f_te.get_tensor(f"{cid}__raw_tags").to("cuda:0").unsqueeze(0),
                ),
            }
            row = {"id": cid, "style": item["style"]}
            parts = []
            for cname, (ch, ct) in conds.items():
                ls = eval_fm_mse(model, z_clean, a_noise, ch, ct, noise_list)
                mean_mse = sum(x[sign_idx] for x in ls) / len(ls)
                row[cname] = mean_mse
                parts.append(f"{cname}={mean_mse:.5f}")
            summary.append(row)
            print(f"  {cid:18s} | " + " | ".join(parts))

        # Print averages and deltas vs uncond & wrong_prompt
        print("\n--- Mean across 5 held-out videos ---")
        for k in ["uncond", "wrong_prompt", "plato_procrustes_8tok", "plato_ridge_8tok", "true_chunks8_oracle", "true_full_prompt_oracle"]:
            m = sum(r[k] for r in summary) / len(summary)
            u = sum(r["uncond"] for r in summary) / len(summary)
            print(f"  {k:26s}: mean_MSE={m:.5f}  (delta vs uncond = {m - u:+.5f})")

        with open(OUT_DIR / "bridge_verify_results.json", "w") as f:
            json.dump({"sigmas": EVAL_SIGMAS, "velocity_convention": "z-eps" if sign_idx == 0 else "eps-z", "rows": summary}, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
