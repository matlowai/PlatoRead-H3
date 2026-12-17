#!/usr/bin/env python3
"""Stage 1C Step 1: Pure-MI Backprop Through MiniMax-H3 DiT (BF16) -> Layer-50 Text States c*.

STRICT ZERO-CHEAT PIPELINE (2026-12-15 Operator Ruling):
  - Sole inversion input: video latent z ([1, 24, T, H, W]).
  - ZERO ViT vision tower, ZERO pixel decode during inversion, ZERO chat prompt, ZERO LLM rewrite.
  - Fits cleanly on ONE 96 GiB Blackwell GPU (~72 GiB peak VRAM with gradient-checkpointed BF16 DiT).

Paired Experimental Arms (run identically on every clip):
  - Arm A (`armA_cold`): Pure cold-start backprop from neutral placeholder tokens passed through H3 TE
    (ZERO Plato's Key!). Measures what H3 DiT gradients alone recover from scratch.
  - Arm B (`armB_plato_warm`): Zero-pixel, zero-ViT pure Layer-50 Plato's Key warm-start
    (closed-form shifted-FP64 Ridge from DiT [B30, B35] txt_readout -> Qwen3-VL L50 `raw_chunks8`,
    fit strictly on disjoint train[0:20] text encodings) + the EXACT same H3 DiT backprop loop.
    Tests cleanly whether Plato's Key puts optimization in a better basin.

Outputs (heavy tensors on /mnt/weights/ai/platos_key_h3_stage1c/, compact JSON in repo):
  - `stage1c_l50_states.safetensors`: `c_0`, `c_star`, `grad_init` for every clip x arm
  - `stage1c_step1_metrics.json`: train & strictly held-out sigma FM MSE, cProjCos, per-token MI norms
  - Optional (`--render-ceiling`): 20-step H3 AV continuous-c* ceiling videos & contact strips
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

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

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
    load_h3_processor,
    load_h3_text_encoder,
)
from musubi_tuner.minimax_h3.video_vae import load_video_vae

from s1c_common import (
    AVAE_PATH,
    BOSFrozenState,
    DEFAULT_CLIPS,
    DEFAULT_NON_BOS_RMS,
    DIT_BF16_PATH,
    H3_SNAP,
    HELDOUT_SIGMAS,
    PILOT_DIR,
    REPO_STAGE1C_RESULTS,
    STAGE1B_DIR,
    STAGE1C_OUT_DIR,
    TE_BF16_PATH,
    TRAIN_SIGMAS,
    VVAE_PATH,
    enable_frozen_dit_grad_checkpointing,
    fit_pure_l50_ridge,
    free_gpu,
    interpolate_chunks_to_slots,
    log,
    predict_pure_l50_ridge,
    rms_manifold_penalty,
    rms_per_token,
)

# Neutral fixed-length cold-start token scaffold (64 tokens; zero video information!)
NEUTRAL_PLACEHOLDER_WORD = " scene"


def build_neutral_ids(tokenizer, seq_len: int) -> torch.Tensor:
    """Create a deterministic neutral token sequence [1, seq_len] with zero visual info."""
    # Start with a standard non-special anchor word + repeated neutral filler token
    base_ids = tokenizer("A", add_special_tokens=False).input_ids
    pad_ids = tokenizer(NEUTRAL_PLACEHOLDER_WORD, add_special_tokens=False).input_ids
    anchor = base_ids[0]
    filler = pad_ids[0]
    seq = [anchor] + [filler] * (seq_len - 1)
    return torch.tensor([seq], dtype=torch.long)


@torch.no_grad()
def prepare_initial_te_states(
    clips: list[str],
    seq_len: int,
    device: torch.device,
    out_dir: Path,
) -> dict[str, torch.Tensor]:
    """Phase 0 (short TE pass, freed before DiT loads): compute exact neutral cold-start c_0,
    blank uncond, and (evaluation-only reference) ground-truth prompt L50 states."""
    te_mod.H3_REPO_ID = str(H3_SNAP)
    processor = load_h3_processor()
    tok = processor.tokenizer
    neutral_ids = build_neutral_ids(tok, seq_len)

    log(f"Phase 0: Loading frozen Qwen3-VL BF16 (0..49) briefly to encode neutral scaffold (L={seq_len}) & eval refs ...")
    te_full = load_h3_text_encoder(TE_BF16_PATH.resolve(), device=str(device), dtype=torch.bfloat16)
    te_full.eval()

    head_lm = te_full.language_model
    pos_ids = torch.arange(0, seq_len, device=device).view(1, 1, seq_len).expand(3, 1, seq_len)
    c0_neutral = head_lm(input_ids=neutral_ids.to(device), position_ids=pos_ids, use_cache=False).last_hidden_state[0].detach().cpu().to(torch.bfloat16)
    c0_tags = torch.ones((seq_len,), dtype=torch.int64)

    h_blank, tags_blank = encode_h3_presentation(processor, te_full, H3Presentation(text=" ", processor_text=" "))
    states: dict[str, torch.Tensor] = {
        "neutral_ids": neutral_ids[0].cpu(),
        "c0_neutral": c0_neutral.contiguous(),
        "c0_tags": c0_tags.contiguous(),
        "blank_h": h_blank.detach().cpu().to(torch.bfloat16).contiguous(),
        "blank_tags": tags_blank.detach().cpu().contiguous(),
    }

    # Evaluation-only reference encodings of ground-truth captions (NEVER fed to optimizer!)
    manifest = json.loads((STAGE1B_DIR / "manifest_stage1b.json").read_text())
    by_id = {x["id"]: x for x in manifest}
    for cid in clips:
        cap = by_id.get(cid, {}).get("caption", "").strip()
        if cap:
            h_gt, t_gt = encode_h3_presentation(processor, te_full, H3Presentation(text=cap, processor_text=cap))
            states[f"eval_ref_orig__{cid}__h"] = h_gt.detach().cpu().to(torch.bfloat16).contiguous()
            states[f"eval_ref_orig__{cid}__tags"] = t_gt.detach().cpu().contiguous()

    save_file(states, str(out_dir / "stage1c_init_states.safetensors"))
    del te_full
    free_gpu()
    log(
        f"Phase 0 done | neutral tok0_rms={float(rms_per_token(c0_neutral[:1])[0]):.1f} "
        f"nonbos_rms={float(rms_per_token(c0_neutral[1:]).mean()):.2f} | TE freed cleanly"
    )
    return states


def fit_zero_pixel_platos_key_l50() -> dict[str, torch.Tensor]:
    """Fit pure Layer-50 Plato's Key (DiT [B30, B35] txt_readout -> Qwen3-VL L50 raw_chunks8).

    Strictly ZERO ViT, ZERO pixels, ZERO vision slots! Fit ONLY on disjoint train[0:20].
    """
    manifest = json.loads((STAGE1B_DIR / "manifest_stage1b.json").read_text())
    tr20 = [x["id"] for x in manifest if x["split"] == "train"][:20]
    xs, ys = [], []
    with (
        safe_open(str(PILOT_DIR / "dit_activations.safetensors"), framework="pt") as f_dit,
        safe_open(str(PILOT_DIR / "text_states.safetensors"), framework="pt") as f_txt,
    ):
        for cid in tr20:
            dk = f"{cid}__dit_s001_txt_readout"
            tk = f"{cid}__raw_chunks8"
            if dk in f_dit.keys() and tk in f_txt.keys():
                tr_blk = f_dit.get_tensor(dk).float()  # [11, 5376]; idx 6=B30, idx 7=B35
                xs.append(torch.cat((tr_blk[6], tr_blk[7]), dim=-1))
                ys.append(f_txt.get_tensor(tk).float())  # [8, 5120]
    if len(xs) < 10:
        raise RuntimeError(f"Expected >=10 disjoint train clips for pure-L50 Plato's Key, found {len(xs)}")
    X = torch.stack(xs, dim=0)  # [N, 10752]
    Y = torch.stack(ys, dim=0)  # [N, 8, 5120]
    model = fit_pure_l50_ridge(X, Y, lam=1e4)
    log(f"Fitted pure-L50 zero-pixel Plato's Key on N={X.shape[0]} disjoint train clips ({tuple(X.shape)} -> {tuple(Y.shape)})")
    return model


@torch.no_grad()
def extract_dit_b30_b35_txt_readout(
    dit,
    z_clean: torch.Tensor,
    probe_h: torch.Tensor,
    probe_tags: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Single clean DiT forward pass (sigma=0.001) to tap [B30, B35] txt_readout for Arm B warm-start."""
    _, _, T, H, W = z_clean.shape
    audio_frames = _expected_audio_frames(T)
    layout = build_h3_layout(task="t2va", text_length=probe_h.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames)
    txt_slice = layout.segment("text").row_slice

    captured: dict[int, torch.Tensor] = {}

    def _hook(b_idx: int):
        def fn(_mod, _inp, out):
            captured[b_idx] = out[0, txt_slice, :].float().mean(dim=0).detach().cpu()
        return fn

    h30 = dit.blocks[30].register_forward_hook(_hook(30))
    h35 = dit.blocks[35].register_forward_hook(_hook(35))
    try:
        gen = torch.Generator(device="cpu").manual_seed(0)
        eps = torch.randn(z_clean.shape, generator=gen, dtype=torch.float32)
        z_t = (0.999 * z_clean + 0.001 * eps).to(device=device, dtype=torch.bfloat16)
        a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        dit(
            video_latents=z_t,
            audio_latents=a_noise,
            text_hidden_states=probe_h.to(device=device, dtype=torch.bfloat16),
            text_token_tags=probe_tags.to(device=device),
            layout=layout,
            model_t_video=0.999,
            model_t_audio=0.0,
        )
    finally:
        h30.remove()
        h35.remove()
    return torch.cat((captured[30], captured[35]), dim=-1)


@torch.no_grad()
def evaluate_conditioning_on_sigmas(
    dit,
    z_clean: torch.Tensor,
    c_h: torch.Tensor,
    c_tags: torch.Tensor,
    sigmas: tuple[float, ...],
    noise_seed: int,
    device: torch.device,
    v_uncond_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[float, float, dict[str, torch.Tensor]]:
    """Evaluate FM MSE & cProjCos on fixed deterministic noise draws."""
    _, _, T, H, W = z_clean.shape
    audio_frames = _expected_audio_frames(T)
    layout = build_h3_layout(task="t2va", text_length=c_h.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames)

    gen = torch.Generator(device="cpu").manual_seed(noise_seed)
    noises = [torch.randn(z_clean.shape, generator=gen, dtype=torch.float32) for _ in sigmas]
    a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)

    c_g = c_h.to(device=device, dtype=torch.bfloat16)
    t_g = c_tags.to(device=device)

    mses, cprojs = [], []
    preds_out: dict[str, torch.Tensor] = {}
    for sigma, eps in zip(sigmas, noises):
        sk = f"{sigma:.3f}"
        z_t = ((1.0 - sigma) * z_clean + sigma * eps).to(device=device, dtype=torch.bfloat16)
        out = dit(
            video_latents=z_t,
            audio_latents=a_noise,
            text_hidden_states=c_g,
            text_token_tags=t_g,
            layout=layout,
            model_t_video=1.0 - sigma,
            model_t_audio=0.0,
        )
        v_pred = out.video.float().cpu()
        v_tgt = z_clean - eps
        mses.append(float(F.mse_loss(v_pred, v_tgt).item()))
        preds_out[sk] = v_pred
        if v_uncond_cache is not None:
            dv_p = (v_pred - v_uncond_cache[sk]).reshape(-1)
            dv_t = (v_tgt - v_uncond_cache[sk]).reshape(-1)
            denom = (dv_p.norm() * dv_t.norm()).clamp_min(1e-12)
            cprojs.append(float((torch.dot(dv_p, dv_t) / denom).item()))
        else:
            cprojs.append(0.0)
    return fmean(mses), fmean(cprojs), preds_out


def optimize_l50_via_dit_backprop(
    dit,
    z_clean: torch.Tensor,
    c_init: torch.Tensor,
    c_tags: torch.Tensor,
    *,
    steps: int,
    lr: float,
    rms_reg_weight: float,
    sigmas: tuple[float, ...],
    sigmas_per_step: int,
    log_every: int,
    prefix_freeze_len: int,
    device: torch.device,
    base_seed: int = 20261215,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    """Pure-MI exact autograd optimization of Layer-50 state c through frozen H3 DiT BF16."""
    _, _, T, H, W = z_clean.shape
    audio_frames = _expected_audio_frames(T)
    layout = build_h3_layout(task="t2va", text_length=c_init.shape[1], target_video=(T, H, W), target_audio_frames=audio_frames)

    state = BOSFrozenState.from_init(c_init.to(device), prefix_freeze_len=prefix_freeze_len)
    opt = torch.optim.AdamW([state.opt_tail], lr=lr, betas=(0.9, 0.99), eps=1e-10, weight_decay=0.0)
    t_g = c_tags.to(device=device)
    z_clean_dev = z_clean.to(device=device, dtype=torch.float32)

    # Stratified deterministic training bank: 2 fixed noise draws per sigma (8 probes total),
    # completely disjoint from HELDOUT_SIGMAS ({0.45, 0.625, 0.775}) and held-out noise seeds.
    # Reusing a fixed 8-probe bank eliminates high single-draw variance so AdamW traverses L50 space cleanly.
    bank_gen = torch.Generator(device="cpu").manual_seed(base_seed)
    probe_bank: list[tuple[float, torch.Tensor, torch.Tensor]] = []
    for rep in range(2):
        for sigma in sigmas:
            eps_cpu = torch.randn(z_clean.shape, generator=bank_gen, dtype=torch.float32)
            a_cpu = torch.randn((1, 32, 2, audio_frames), generator=bank_gen, dtype=torch.float32)
            probe_bank.append((float(sigma), eps_cpu, a_cpu))

    grad_init: torch.Tensor | None = None
    history: list[dict] = []
    n_s = max(1, min(int(sigmas_per_step), len(probe_bank)))

    for step in range(steps):
        # Cosine LR decay down to 15% of peak LR
        frac = step / max(1, steps - 1)
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_probes = [probe_bank[(step * n_s + j) % len(probe_bank)] for j in range(n_s)]
        step_sigmas = [p[0] for p in step_probes]
        fm_losses = []
        inv_n = 1.0 / len(step_probes)
        for sigma, eps_cpu, a_cpu in step_probes:
            eps = eps_cpu.to(device=device)
            a_noise = a_cpu.to(device=device, dtype=torch.bfloat16)
            z_t = ((1.0 - sigma) * z_clean_dev + sigma * eps).to(torch.bfloat16)
            v_tgt = z_clean_dev - eps

            c_cur = state.compose(dtype=torch.bfloat16)
            out = dit(
                video_latents=z_t,
                audio_latents=a_noise,
                text_hidden_states=c_cur,
                text_token_tags=t_g,
                layout=layout,
                model_t_video=1.0 - sigma,
                model_t_audio=0.0,
            )
            loss_fm = F.mse_loss(out.video.float(), v_tgt)
            fm_losses.append(float(loss_fm.detach().item()))
            (loss_fm * inv_n).backward()

        # Soft RMS manifold regularizer keeping c* reachable by Qwen3-VL Layer 50
        reg_val = 0.0
        if rms_reg_weight > 0.0:
            reg_loss = rms_reg_weight * rms_manifold_penalty(state.opt_tail, target_rms=DEFAULT_NON_BOS_RMS)
            reg_val = float(reg_loss.detach().item())
            reg_loss.backward()

        if grad_init is None:
            g_full = torch.zeros_like(c_init.float())
            g_full[:, prefix_freeze_len:, :] = state.opt_tail.grad.detach().cpu()
            grad_init = g_full

        grad_norm = float(torch.nn.utils.clip_grad_norm_([state.opt_tail], max_norm=1.0).item())
        opt.step()

        if step == 0 or (step + 1) % max(1, log_every) == 0 or step == steps - 1:
            c_now = state.compose().detach()
            non_bos_rms = rms_per_token(c_now[:, prefix_freeze_len:, :])
            tok0_rms = float(rms_per_token(c_now[:, :1, :]).item())
            rec = {
                "step": step + 1,
                "lr": round(cur_lr, 6),
                "sigmas": step_sigmas,
                "train_fm_mse": round(fmean(fm_losses), 6),
                "rms_reg": round(reg_val, 6),
                "grad_norm": round(grad_norm, 5),
                "tok0_rms": round(tok0_rms, 2),
                "nonbos_rms_mean": round(float(non_bos_rms.mean().item()), 3),
                "nonbos_rms_max": round(float(non_bos_rms.max().item()), 3),
            }
            history.append(rec)
            log(
                f"    step {step+1:3d}/{steps} (s={step_sigmas}) | train_fm={rec['train_fm_mse']:.6f} "
                f"| gnorm={rec['grad_norm']:.5f} | rms(tok0={rec['tok0_rms']:.1f}, "
                f"mean={rec['nonbos_rms_mean']:.2f}, max={rec['nonbos_rms_max']:.2f})"
            )

    c_star = state.compose().detach().cpu().to(torch.bfloat16).contiguous()
    return c_star, grad_init.contiguous(), history


@torch.no_grad()
def render_continuous_ceiling(dit, vvae, avae, c_h: torch.Tensor, c_tags: torch.Tensor, device: torch.device, seed: int = 42, steps: int = 20):
    """Render 20-step H3 AV clip directly from continuous Layer-50 state c* (pre-discretization ceiling)."""
    T, H, W = 22, 30, 54
    audio_frames = _expected_audio_frames(T)
    ch_g = c_h.to(device, torch.bfloat16)
    ct_g = c_tags.to(device)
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
        pred = dit(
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


def save_contact_strip(labeled_videos: list[tuple[str, np.ndarray]], out_jpg: Path, n_cols: int = 6) -> None:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    thumb_w, thumb_h = 288, 160
    label_w = 240
    canvas = Image.new("RGB", (label_w + n_cols * thumb_w, len(labeled_videos) * thumb_h), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (label, vid) in enumerate(labeled_videos):
        f_tot = vid.shape[0]
        idxs = [int(round(i * (f_tot - 1) / max(1, n_cols - 1))) for i in range(n_cols)]
        draw.text((12, r_idx * thumb_h + 60), label, fill=(238, 242, 248))
        for c_idx, fi in enumerate(idxs):
            im = Image.fromarray(vid[fi]).resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
            canvas.paste(im, (label_w + c_idx * thumb_w, r_idx * thumb_h))
    canvas.save(out_jpg, quality=92)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 1C Step 1: Pure-MI H3 DiT BF16 -> Layer-50 backprop")
    ap.add_argument("--clips", nargs="+", default=list(DEFAULT_CLIPS))
    ap.add_argument("--seq-len", type=int, default=64, help="Total Layer-50 conditioning length (slot 0 = frozen BOS sink)")
    ap.add_argument("--steps", type=int, default=40, help="AdamW steps per clip x arm")
    ap.add_argument("--sigmas-per-step", type=int, default=1, help="Sigmas accumulated per step (1 = cycled SGD across all 4 sigmas)")
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.45, help="Peak AdamW learning rate on Layer-50 states")
    ap.add_argument("--rms-reg", type=float, default=0.0005, help="Soft RMS manifold regularization weight")
    ap.add_argument("--prefix-freeze-len", type=int, default=1, help="Number of leading tokens frozen (1 = BOS Token-0 sink)")
    ap.add_argument("--dit-path", type=Path, default=DIT_BF16_PATH)
    ap.add_argument("--out-dir", type=Path, default=STAGE1C_OUT_DIR)
    ap.add_argument("--tag", type=str, default="", help="Optional suffix for repo JSON file (avoids parallel GPU overwrite)")
    ap.add_argument("--render-ceiling", action="store_true", help="Also render 20-step continuous c* ceiling videos")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    REPO_STAGE1C_RESULTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    log(f"Stage 1C Step 1 starting | clips={args.clips} | L={args.seq_len} | steps={args.steps} | lr={args.lr}")

    # Phase 0: Briefly load TE BF16 to compute exact neutral scaffold & eval-only refs, then release VRAM
    init_states = prepare_initial_te_states(args.clips, args.seq_len, device, args.out_dir)
    plato_l50 = fit_zero_pixel_platos_key_l50()

    # Load neutral probe embedding used by Phase-1 DiT txt_readout for Arm B warm-start
    with safe_open(str(PILOT_DIR / "text_states.safetensors"), framework="pt") as f_txt:
        probe_h = f_txt.get_tensor("special_probe_neutral_full").unsqueeze(0)
        probe_tags = f_txt.get_tensor("special_probe_neutral_tags").unsqueeze(0)

    # Phase 1: Load frozen H3 DiT BF16 ONCE with gradient checkpointing (~72 GiB peak on 96 GiB GPU)
    log(f"Phase 1: Loading frozen H3 DiT BF16 from {args.dit_path.resolve()} with gradient checkpointing ...")
    dit = load_h3_transformer(args.dit_path.resolve(), device=str(device), dtype=torch.bfloat16, attn_mode="sdpa")
    enable_frozen_dit_grad_checkpointing(dit)
    log(f"H3 DiT BF16 ready in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GiB")

    c0_neutral = init_states["c0_neutral"].unsqueeze(0)  # [1, L, 5120]
    c0_tags = init_states["c0_tags"].unsqueeze(0)        # [1, L]
    blank_h = init_states["blank_h"].unsqueeze(0)
    blank_tags = init_states["blank_tags"].unsqueeze(0)

    saved_tensors: dict[str, torch.Tensor] = {
        "neutral_ids": init_states["neutral_ids"].contiguous(),
        "c0_tags": init_states["c0_tags"].contiguous(),
    }
    clip_reports = []

    with safe_open(str(STAGE1B_DIR / "eval_latents.safetensors"), framework="pt") as f_lat:
        for idx, cid in enumerate(args.clips):
            t_c = time.time()
            z_clean = f_lat.get_tensor(f"{cid}__latent").float().unsqueeze(0)  # [1, 24, 22, 30, 54]
            log(f"=== [{idx+1}/{len(args.clips)}] {cid} | latent={tuple(z_clean.shape)} ===")

            # Held-out uncond baseline & eval-only orig prompt baseline (for honest scoring ONLY)
            blank_mse, _, v_uncond_ho = evaluate_conditioning_on_sigmas(
                dit, z_clean, blank_h, blank_tags, HELDOUT_SIGMAS, noise_seed=9900 + idx, device=device
            )
            orig_metrics = None
            if f"eval_ref_orig__{cid}__h" in init_states:
                o_mse, o_cproj, _ = evaluate_conditioning_on_sigmas(
                    dit,
                    z_clean,
                    init_states[f"eval_ref_orig__{cid}__h"].unsqueeze(0),
                    init_states[f"eval_ref_orig__{cid}__tags"].unsqueeze(0),
                    HELDOUT_SIGMAS,
                    noise_seed=9900 + idx,
                    device=device,
                    v_uncond_cache=v_uncond_ho,
                )
                orig_metrics = {"heldout_fm_mse": round(o_mse, 6), "heldout_cproj_cos": round(o_cproj, 5)}

            # Build Arm B zero-pixel pure-L50 Plato's Key warm-start (1 forward pass, ZERO ViT/pixels!)
            dit_feat = extract_dit_b30_b35_txt_readout(dit, z_clean, probe_h, probe_tags, device)
            pred_chunks8 = predict_pure_l50_ridge(plato_l50, dit_feat)  # [8, 5120]
            tail_warm = interpolate_chunks_to_slots(pred_chunks8, args.seq_len - args.prefix_freeze_len)
            # Keep exact BOS Token-0 sink from neutral encoding; place pure-L50 warm-start in slots 1..L-1
            c0_armB = torch.cat(
                (c0_neutral[:, : args.prefix_freeze_len, :].float(), tail_warm.float()),
                dim=1,
            ).to(torch.bfloat16)

            arm_results = {}
            for arm_name, c0 in (("armA_cold", c0_neutral), ("armB_plato_warm", c0_armB)):
                log(f"  -- Running {arm_name} ({args.steps} steps, sigmas={TRAIN_SIGMAS}) --")
                init_mse, init_cproj, _ = evaluate_conditioning_on_sigmas(
                    dit, z_clean, c0, c0_tags, HELDOUT_SIGMAS, noise_seed=9900 + idx, device=device, v_uncond_cache=v_uncond_ho
                )
                c_star, grad_init, hist = optimize_l50_via_dit_backprop(
                    dit,
                    z_clean,
                    c0,
                    c0_tags,
                    steps=args.steps,
                    lr=args.lr,
                    rms_reg_weight=args.rms_reg,
                    sigmas=TRAIN_SIGMAS,
                    sigmas_per_step=args.sigmas_per_step,
                    log_every=args.log_every,
                    prefix_freeze_len=args.prefix_freeze_len,
                    device=device,
                    base_seed=20261215 + idx * 1000,
                )
                ho_mse, ho_cproj, _ = evaluate_conditioning_on_sigmas(
                    dit, z_clean, c_star, c0_tags, HELDOUT_SIGMAS, noise_seed=9900 + idx, device=device, v_uncond_cache=v_uncond_ho
                )

                # Pure-MI per-token displacement & initial gradient norm attribution
                delta_tok = (c_star.float() - c0.float())[0].norm(dim=-1)  # [L]
                grad_tok = grad_init[0].norm(dim=-1)                        # [L]
                bos_drift = float((c_star[0, : args.prefix_freeze_len].float() - c0[0, : args.prefix_freeze_len].float()).abs().max().item())

                saved_tensors[f"{cid}__{arm_name}__c0"] = c0[0].detach().cpu().to(torch.bfloat16).clone().contiguous()
                saved_tensors[f"{cid}__{arm_name}__c_star"] = c_star[0].detach().cpu().to(torch.bfloat16).clone().contiguous()
                saved_tensors[f"{cid}__{arm_name}__grad_init"] = grad_init[0].detach().cpu().to(torch.float32).clone().contiguous()

                arm_results[arm_name] = {
                    "init_heldout_fm_mse": round(init_mse, 6),
                    "init_heldout_cproj_cos": round(init_cproj, 5),
                    "final_heldout_fm_mse": round(ho_mse, 6),
                    "final_heldout_cproj_cos": round(ho_cproj, 5),
                    "delta_heldout_fm_mse": round(ho_mse - init_mse, 6),
                    "bos_max_abs_drift": bos_drift,
                    "tok0_rms": round(float(rms_per_token(c_star[:, :1, :]).item()), 2),
                    "nonbos_rms_mean": round(float(rms_per_token(c_star[:, args.prefix_freeze_len :, :]).mean().item()), 3),
                    "delta_l2_per_token": [round(float(v), 3) for v in delta_tok.tolist()],
                    "grad_init_l2_per_token": [round(float(v), 5) for v in grad_tok.tolist()],
                    "history": hist,
                }
                log(
                    f"  => {arm_name} held-out FM MSE: {init_mse:.6f} -> {ho_mse:.6f} "
                    f"| cProjCos: {init_cproj:+.5f} -> {ho_cproj:+.5f} | bos_drift={bos_drift:.1e}"
                )

            clip_reports.append({
                "id": cid,
                "runtime_s": round(time.time() - t_c, 1),
                "blank_heldout_fm_mse": round(blank_mse, 6),
                "eval_ref_orig_prompt": orig_metrics,
                "arms": arm_results,
            })
            # Incremental checkpoint after every clip so completed clips are never lost!
            save_file(saved_tensors, str(args.out_dir / "stage1c_l50_states.safetensors"))

    save_file(saved_tensors, str(args.out_dir / "stage1c_l50_states.safetensors"))

    # Optional: render continuous c* ceiling clips before releasing DiT
    if args.render_ceiling:
        log("Rendering 20-step continuous c* ceiling videos for visual inspection ...")
        dit.disable_gradient_checkpointing()
        dit.eval()
        free_gpu()
        with torch.no_grad():
            vvae = load_video_vae(VVAE_PATH.resolve(), device=str(device), dtype=torch.float16)
            avae = load_audio_vae(AVAE_PATH.resolve(), device=str(device), dtype=torch.float32)
            ceil_dir = args.out_dir / "ceiling_renders"
            ceil_dir.mkdir(parents=True, exist_ok=True)
            with safe_open(str(STAGE1B_DIR / "eval_latents.safetensors"), framework="pt") as f_lat:
                for cid in args.clips:
                    z_orig = f_lat.get_tensor(f"{cid}__latent").float().unsqueeze(0).to(device, torch.float16)
                    dec_orig = vvae.decode(z_orig)[0].float().clamp(-1.0, 1.0)
                    orig_u8 = ((dec_orig + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
                    del z_orig, dec_orig
                    rows = [("1. Original Video\n(Target Latent)", orig_u8)]
                    for idx_a, arm_name in enumerate(("armA_cold", "armB_plato_warm"), start=2):
                        c_s = saved_tensors[f"{cid}__{arm_name}__c_star"].unsqueeze(0)
                        vid_u8, aud_f32 = render_continuous_ceiling(dit, vvae, avae, c_s, c0_tags, device, seed=42, steps=20)
                        write_joint_av(
                            type("AV", (), {"video": torch.from_numpy(vid_u8), "audio": aud_f32, "fps": 24, "sample_rate": 32000})(),
                            ceil_dir / f"{cid}__{idx_a:02d}_{arm_name}_cstar.mp4",
                        )
                        rows.append((f"{idx_a}. {arm_name}\nContinuous c* Ceiling", vid_u8))
                    save_contact_strip(rows, ceil_dir / f"strip_ceiling__{cid}.jpg", n_cols=6)
            del vvae, avae

    summary = {
        "stage": "stage1c_step1_dit_backprop_to_l50",
        "zero_cheat_contract": "Sole input = video latent z; frozen H3 DiT BF16 backprop -> Layer-50; zero ViT/pixels/chat/LLM",
        "config": {
            "clips": args.clips,
            "seq_len": args.seq_len,
            "steps": args.steps,
            "lr": args.lr,
            "rms_reg": args.rms_reg,
            "prefix_freeze_len": args.prefix_freeze_len,
            "train_sigmas": list(TRAIN_SIGMAS),
            "heldout_sigmas": list(HELDOUT_SIGMAS),
            "dit_path": str(args.dit_path.resolve()),
        },
        "runtime_s": round(time.time() - t0, 1),
        "clips": clip_reports,
    }
    sfx = f"_{args.tag}" if args.tag else ""
    (args.out_dir / "stage1c_step1_metrics.json").write_text(json.dumps(summary, indent=2))
    (REPO_STAGE1C_RESULTS / f"stage1c_step1_metrics{sfx}.json").write_text(json.dumps(summary, indent=2))

    del dit
    free_gpu()
    log(f"STAGE 1C STEP 1 COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
