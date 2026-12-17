#!/usr/bin/env python3
"""Shared pure-MI primitives for Stage 1C: Backprop Through MiniMax-H3 DiT -> Qwen3-VL TE.

STRICT ZERO-CHEAT CONTRACT (Durable Operator Ruling, 2026-12-15):
  - Sole inversion input: video latent z ([1, 24, T, H, W]).
  - Sole models used during inversion: frozen MiniMax-H3 DiT (BF16) and H3's own frozen
    Text Encoder (Qwen3-VL-32B Layers 0..49, BF16), plus native layers 50..63 -> norm -> lm_head
    strictly for parameter-free raw logit-lens inspection and intrinsic TE fluency NLL.
  - ZERO ViT vision tower, ZERO pixel decode at inversion time, ZERO chat/caption instruction,
    and ZERO LLM prompt rewriting/tweaking.
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# Heavy paths strictly under /mnt/weights (Standing Order #4)
H3_SNAP = Path(
    "/mnt/weights/ai/huggingface/hub/models--MiniMaxAI--MiniMax-H3/"
    "snapshots/42ed227ee7df40d41602854ae760620d6eb651fe"
)
DIT_BF16_PATH = Path(
    "/mnt/weights/ai/comfyui/models/diffusion_models/minimax_h3/"
    "minimax_h3_fl2va_pruned_bf16.safetensors"
)
TE_BF16_PATH = Path(
    "/mnt/weights/ai/comfyui/models/text_encoders/minimax_h3/"
    "qwen3vl_32b_minimax_h3_bf16.safetensors"
)
TAIL_DIR = Path("/mnt/weights/ai/model-packages/qwen/Qwen3-VL-32B-Instruct-tail")
VVAE_PATH = Path(
    "/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_video_vae_fp16.safetensors"
)
AVAE_PATH = Path(
    "/mnt/weights/ai/comfyui/models/vae/minimax_h3/minimax_h3_audio_vae_fp32.safetensors"
)

STAGE1B_DIR = Path("/mnt/weights/ai/platos_key_h3_stage1b")
PILOT_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot")
STAGE1C_OUT_DIR = Path("/mnt/weights/ai/platos_key_h3_stage1c")
REPO_STAGE1C_RESULTS = Path("/mnt/work/AI/h3-platos-key/results/stage1c_backprop_to_te")

# Optimization & strictly held-out evaluation sigma grids (Lesson 7: never judge only on train sigmas)
# Legacy v1 grids kept for backward compatibility with s1c_01/s1c_02:
TRAIN_SIGMAS: tuple[float, ...] = (0.35, 0.55, 0.70, 0.85)
HELDOUT_SIGMAS: tuple[float, ...] = (0.45, 0.625, 0.775)
# Stage 1C v2 high-noise semantic grids matching MiniMax-H3's shift=12.0 denoising schedule
# (verified: 14/20 = 70% of H3's 20-step schedule lies at sigma > 0.85, where global layout/subject forms):
STAGE1C_V2_TRAIN_SIGMAS: tuple[float, ...] = (0.82, 0.90, 0.95, 0.985)
STAGE1C_V2_HELDOUT_SIGMAS: tuple[float, ...] = (0.86, 0.93, 0.97)
DEFAULT_CLIPS: tuple[str, ...] = (
    "p5b_windowcrash",
    "anime_rooftop",
    "p5b_wolflunge",
    "vftest_p109726",
)
FLUENCY_BETAS: tuple[float, ...] = (0.0, 0.05, 0.25)

# Natural non-BOS Layer-50 RMS measured across Qwen3-VL-32B H3 text encodings (Lesson 2)
DEFAULT_NON_BOS_RMS = 3.45


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def rms_per_token(x: torch.Tensor) -> torch.Tensor:
    """Compute per-token RMS along the last dimension: [..., L, D] -> [..., L]."""
    return x.float().pow(2).mean(dim=-1).clamp_min(1e-12).sqrt()


@dataclass
class BOSFrozenState:
    """Optimizable Layer-50 text conditioning with Token-0 BOS attention sink strictly frozen.

    Lesson 2 showed Qwen3-VL Layer-50 Token-0 carries a massive attention sink (tok0_rms ~= 213)
    while non-BOS slots sit around rms ~= 3.4. Freezing c[:, :prefix_freeze_len] prevents gradients
    from corrupting the sink while optimizing c[:, prefix_freeze_len:].
    """

    prefix_frozen: torch.Tensor  # [1, P, D], detached float32 on device
    opt_tail: nn.Parameter       # [1, L - P, D], float32 trainable leaf on device

    @classmethod
    def from_init(cls, c_init: torch.Tensor, *, prefix_freeze_len: int = 1) -> "BOSFrozenState":
        if c_init.ndim != 3 or c_init.shape[0] != 1:
            raise ValueError(f"Expected c_init [1, L, D], got {tuple(c_init.shape)}")
        if not (1 <= prefix_freeze_len < c_init.shape[1]):
            raise ValueError(
                f"prefix_freeze_len must be in [1, {c_init.shape[1] - 1}], got {prefix_freeze_len}"
            )
        c_f32 = c_init.detach().float()
        prefix = c_f32[:, :prefix_freeze_len, :].contiguous().detach()
        tail = nn.Parameter(c_f32[:, prefix_freeze_len:, :].contiguous().clone())
        return cls(prefix_frozen=prefix, opt_tail=tail)

    def compose(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        out = torch.cat((self.prefix_frozen, self.opt_tail), dim=1)
        return out.to(dtype) if dtype is not None else out

    @property
    def prefix_freeze_len(self) -> int:
        return int(self.prefix_frozen.shape[1])

    @property
    def seq_len(self) -> int:
        return int(self.prefix_frozen.shape[1] + self.opt_tail.shape[1])


def rms_manifold_penalty(c_tail: torch.Tensor, target_rms: float = DEFAULT_NON_BOS_RMS) -> torch.Tensor:
    """Soft penalty keeping optimized Layer-50 non-BOS token RMS near Qwen3-VL's natural manifold."""
    tok_rms = rms_per_token(c_tail)
    return ((tok_rms - float(target_rms)) / max(float(target_rms), 1e-6)).pow(2).mean()


def enable_frozen_dit_grad_checkpointing(dit: nn.Module) -> None:
    """Freeze all DiT weights and activate gradient checkpointing for exact input-gradient backprop.

    Note: MiniMaxH3Model.forward checks `self.gradient_checkpointing and self.training`.
    We verify the DiT has zero Dropout / BatchNorm layers so `.train()` is mathematically
    identical to `.eval()` while enabling per-block activation checkpointing.
    """
    for name, mod in dit.named_modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            raise RuntimeError(f"Unexpected stochastic/BN layer in frozen DiT: {name} ({type(mod).__name__})")
    dit.requires_grad_(False)
    if hasattr(dit, "enable_gradient_checkpointing"):
        dit.enable_gradient_checkpointing(activation_cpu_offloading=False)
    dit.train()


def enable_frozen_te_grad_checkpointing(text_model: nn.Module) -> None:
    """Freeze Qwen3VLTextModel weights and enable non-reentrant gradient checkpointing on inputs_embeds."""
    text_model.requires_grad_(False)
    if hasattr(text_model, "config"):
        text_model.config.use_cache = False
        if hasattr(text_model.config, "attention_dropout"):
            text_model.config.attention_dropout = 0.0
    for mod in text_model.modules():
        if hasattr(mod, "attention_dropout") and isinstance(getattr(mod, "attention_dropout"), (int, float)):
            mod.attention_dropout = 0.0
    if hasattr(text_model, "gradient_checkpointing_enable"):
        text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    text_model.train()


def fit_pure_l50_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    *,
    lam: float = 1e3,
) -> dict[str, torch.Tensor]:
    """Exact shifted-mean FP64 Ridge regression (dual when N < D_in, primal otherwise).

    Used strictly for zero-pixel, zero-ViT pure Layer-50 Plato's Key warm-start (Arm B):
      DiT [B30, B35] txt_readout -> Qwen3-VL Layer-50 pooled/chunked text hidden states.
    """
    x = x_train.detach().double()
    y_orig_shape = y_train.shape[1:]
    y = y_train.detach().double().reshape(x.shape[0], -1)
    n, d_in = x.shape
    x_mean = x.mean(dim=0, keepdim=True)
    y_mean = y.mean(dim=0, keepdim=True)
    xc = x - x_mean
    yc = y - y_mean

    if n <= d_in:
        # Exact dual formula: W = X^T (X X^T + lam I)^{-1} Y (identically equal to primal!)
        gram = xc @ xc.T
        gram.diagonal().add_(float(lam))
        dual_alpha = torch.linalg.solve(gram, yc)
        w = xc.T @ dual_alpha
    else:
        gram = xc.T @ xc
        gram.diagonal().add_(float(lam))
        w = torch.linalg.solve(gram, xc.T @ yc)

    return {
        "W": w.contiguous(),
        "x_mean": x_mean.squeeze(0).contiguous(),
        "y_mean": y_mean.squeeze(0).contiguous(),
        "y_shape": torch.tensor(list(y_orig_shape), dtype=torch.int64),
    }


def fit_attention_sharpness_ridge(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    ridge_rel: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Exp X6 trace-normalized forward attention-sharpness weighted FP64 Ridge solver.

    Attention-sharpness-weighted Ridge (Exp X6 closed-form upgrade):
      - Normalizes positive sample/token sharpness weights w to mean 1.0 (zero backprop!).
      - Computes weighted means and scales centered design rows by sqrt(w).
      - Uses trace-normalized relative shrinkage `lam = ridge_rel * tr(Xw^T Xw) / min(N, D)`
        (preventing uniform lam=1e3 over-shrinkage blur!).
      - Uses exact dual solve when N <= D_in and exact primal solve when N > D_in.
    """
    x = x_train.detach().double()
    y_orig_shape = y_train.shape[1:]
    y = y_train.detach().double().reshape(x.shape[0], -1)
    n, d_in = x.shape

    if weights is None:
        w = torch.ones(n, dtype=torch.float64, device=x.device)
    else:
        w = weights.detach().double().reshape(-1).to(x.device).clamp_min(1e-4)
        if w.shape[0] != n:
            raise ValueError(f"Expected {n} weights, got {w.shape[0]}")
    w = w / w.mean().clamp_min(1e-12)
    w_sum = w.sum().clamp_min(1e-12)

    x_mean = (w[:, None] * x).sum(dim=0, keepdim=True) / w_sum
    y_mean = (w[:, None] * y).sum(dim=0, keepdim=True) / w_sum
    xc = x - x_mean
    yc = y - y_mean

    sqrt_w = w.sqrt()[:, None]
    xw = sqrt_w * xc
    yw = sqrt_w * yc

    # Trace-normalized relative shrinkage (Exp X6: ridge_rel ~= 0.05 avoids over-shrinkage blur)
    energy = float((xw * xw).sum().item())
    scale_dim = max(1, min(n, d_in))
    lam = max(float(ridge_rel) * energy / scale_dim, 1e-8)

    if n <= d_in:
        gram = xw @ xw.T
        gram.diagonal().add_(lam)
        dual_alpha = torch.linalg.solve(gram, yw)
        w_mat = xw.T @ dual_alpha
    else:
        gram = xw.T @ xw
        gram.diagonal().add_(lam)
        w_mat = torch.linalg.solve(gram, xw.T @ yw)

    return {
        "W": w_mat.contiguous(),
        "x_mean": x_mean.squeeze(0).contiguous(),
        "y_mean": y_mean.squeeze(0).contiguous(),
        "y_shape": torch.tensor(list(y_orig_shape), dtype=torch.int64),
        "lam": torch.tensor(lam, dtype=torch.float64),
        "ridge_rel": torch.tensor(float(ridge_rel), dtype=torch.float64),
    }


@torch.no_grad()
def compute_h3_text_attention_sharpness(
    dit: nn.Module,
    z_clean: torch.Tensor,
    c_h: torch.Tensor,
    c_tags: torch.Tensor,
    *,
    block_indices: Sequence[int] = (24, 30, 35, 40),
    sigma: float = 0.92,
    device: torch.device | str | None = None,
    seed: int = 0,
    video_chunk: int = 1024,
) -> tuple[torch.Tensor, float]:
    """Zero-backprop forward video->text attention sharpness per text token in MiniMax-H3.

    Hooks selected DiT blocks' Attention module inputs (normalized hidden_states, rotation_table)
    and computes exact video-query -> text-key attention weights in memory-bounded chunks
    (never materializing the full N x N matrix!). Each text slot receives:
      sharpness[t] = mean_{b, h, v} (p[h, v, t] * (1 - H(p[h, v]) / log(L_txt)))
    so sharply focused semantic words outweigh diffuse filler tokens (Exp X6 rule).

    Returns:
      - token_sharpness: [L_txt] float32 weights normalized to mean 1.0 over non-BOS slots
      - clip_sharpness: float scalar summary (mean normalized focus across hooked blocks)
    """
    from musubi_tuner.minimax_h3.model import _apply_rope_split_half
    from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout

    if device is None:
        device = next(dit.parameters()).device
    dev = torch.device(device)
    dit_dtype = next(dit.parameters()).dtype

    _, _, T, H_lat, W_lat = z_clean.shape
    audio_frames = _expected_audio_frames(T)
    L_txt = int(c_h.shape[1])
    layout = build_h3_layout(
        task="t2va",
        text_length=L_txt,
        target_video=(T, H_lat, W_lat),
        target_audio_frames=audio_frames,
    )
    vid_slice = layout.segment("target_video").row_slice
    txt_slice = layout.segment("text").row_slice

    n_blocks = len(dit.blocks)
    valid_blocks = [b for b in block_indices if 0 <= int(b) < n_blocks]
    if not valid_blocks:
        valid_blocks = list(range(max(0, n_blocks - 2), n_blocks))

    slot_accum = torch.zeros(L_txt, dtype=torch.float64)
    focus_accum: list[float] = []
    handles = []

    def _make_hook():
        def _pre_hook(attn_mod, inp):
            hidden_states = inp[0]
            rot_table = inp[1] if len(inp) > 1 else None
            inner_dim = attn_mod.inner_dim
            num_heads = attn_mod.num_heads
            head_dim = attn_mod.head_dim

            w_q = attn_mod.qkv_proj.weight[:inner_dim]
            w_k = attn_mod.qkv_proj.weight[inner_dim : 2 * inner_dim]

            h_txt = hidden_states[:, txt_slice, :]
            k_txt = F.linear(h_txt, w_k).reshape(1, L_txt, num_heads, head_dim)
            k_txt = attn_mod.k_norm(k_txt)
            if rot_table is not None:
                k_txt = _apply_rope_split_half(k_txt, rot_table[:, txt_slice])
            k_txt_f = k_txt[0].float().permute(1, 2, 0).contiguous()  # [H, D_h, L_txt]

            h_vid = hidden_states[:, vid_slice, :]
            n_vid = int(h_vid.shape[1])
            rot_vid = rot_table[:, vid_slice] if rot_table is not None else None
            inv_sqrt_d = 1.0 / (head_dim ** 0.5)
            log_l = float(torch.log(torch.tensor(max(L_txt, 2), dtype=torch.float64)).item())

            blk_slots = torch.zeros(L_txt, dtype=torch.float64)
            blk_focus = 0.0
            for start in range(0, n_vid, video_chunk):
                end = min(n_vid, start + video_chunk)
                q_chunk = F.linear(h_vid[:, start:end, :], w_q).reshape(1, end - start, num_heads, head_dim)
                q_chunk = attn_mod.q_norm(q_chunk)
                if rot_vid is not None:
                    q_chunk = _apply_rope_split_half(q_chunk, rot_vid[:, start:end])
                q_f = q_chunk[0].float().permute(1, 0, 2)  # [H, chunk, D_h]
                logits = torch.matmul(q_f, k_txt_f) * inv_sqrt_d  # [H, chunk, L_txt]
                probs = F.softmax(logits, dim=-1)
                ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)  # [H, chunk]
                focus = (1.0 - ent / log_l).clamp(0.0, 1.0)  # [H, chunk]
                weighted_p = probs * focus.unsqueeze(-1)  # [H, chunk, L_txt]
                blk_slots += weighted_p.sum(dim=(0, 1)).double().cpu()
                blk_focus += float(focus.sum().double().item())

            denom = max(1, num_heads * n_vid)
            slot_accum.add_(blk_slots / denom)
            focus_accum.append(blk_focus / denom)

        return _pre_hook

    for b_idx in valid_blocks:
        handles.append(dit.blocks[b_idx].attn.register_forward_pre_hook(_make_hook()))

    try:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        eps = torch.randn(z_clean.shape, generator=gen, dtype=torch.float32)
        z_t = ((1.0 - sigma) * z_clean.float() + sigma * eps).to(device=dev, dtype=dit_dtype)
        a_noise = torch.randn((1, 32, 2, audio_frames), generator=gen, dtype=torch.float32).to(device=dev, dtype=dit_dtype)
        dit(
            video_latents=z_t,
            audio_latents=a_noise,
            text_hidden_states=c_h.to(device=dev, dtype=dit_dtype),
            text_token_tags=c_tags.to(device=dev),
            layout=layout,
            model_t_video=1.0 - float(sigma),
            model_t_audio=0.0,
        )
    finally:
        for h in handles:
            h.remove()

    raw = (slot_accum / max(1, len(valid_blocks))).float().clamp_min(1e-6)
    if L_txt > 1:
        tail_mean = raw[1:].mean().clamp_min(1e-6)
        normed = raw / tail_mean
    else:
        normed = raw / raw.mean().clamp_min(1e-6)
    clip_sharp = float(sum(focus_accum) / max(1, len(focus_accum)))
    return normed.contiguous(), clip_sharp


def cfg_directional_velocity_loss(
    v_pred: torch.Tensor,
    v_tgt: torch.Tensor,
    v_uncond: torch.Tensor,
    *,
    cfg_scale: float = 5.0,
    cos_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """CFG-amplified directional flow-matching loss for Stage 1C v2.

    Precomputing v_uncond once per (sigma, eps) isolates the exact text-steering velocity
    delta `dv_pred = v_pred - v_uncond` and applies `cfg_scale` symmetrically to both
    prediction and target (`v_cfg_pred = v_uncond + cfg_scale * dv_pred`,
    `v_cfg_tgt = v_uncond + cfg_scale * dv_tgt`), boosting text gradient SNR while
    guaranteeing the exact minimum sits at `v_pred == v_tgt` (full-strength steering
    instead of `1 / cfg_scale` shrinkage):
      L = MSE(v_uncond + cfg_scale * dv_pred, v_uncond + cfg_scale * dv_tgt)
          - cos_weight * cos(dv_pred, v_tgt - v_uncond)
    """
    vp = v_pred.float()
    vt = v_tgt.float()
    vu = v_uncond.detach().float()
    dv_pred = vp - vu
    dv_tgt = vt - vu
    scale = float(cfg_scale)
    v_cfg_pred = vu + scale * dv_pred
    v_cfg_tgt = vu + scale * dv_tgt
    loss_cfg_mse = F.mse_loss(v_cfg_pred, v_cfg_tgt)

    p_flat = dv_pred.reshape(-1)
    t_flat = dv_tgt.reshape(-1)
    denom = (p_flat.norm() * t_flat.norm()).clamp_min(1e-12)
    cproj_cos = torch.dot(p_flat, t_flat) / denom
    total = loss_cfg_mse - float(cos_weight) * cproj_cos
    return total, loss_cfg_mse, cproj_cos


def init_diverse_allowed_ids(
    vocab_size: int,
    seq_len: int,
    *,
    prefix_ids: Sequence[int],
    allowed_mask: torch.Tensor | None = None,
    seed: int = 20261217,
) -> torch.Tensor:
    """Create a non-repetitive discrete initialization [1, seq_len] avoiding the 'scene scene' trap."""
    if len(prefix_ids) >= seq_len:
        raise ValueError(f"prefix_ids length {len(prefix_ids)} must be < seq_len {seq_len}")
    if allowed_mask is not None:
        pool = torch.nonzero(allowed_mask.detach().cpu(), as_tuple=False).reshape(-1)
    else:
        pool = torch.arange(vocab_size, dtype=torch.long)
    # Exclude prefix IDs from sampling pool when possible to prevent repetition
    prefix_set = set(int(x) for x in prefix_ids)
    if pool.numel() > seq_len + len(prefix_set):
        keep = torch.tensor([int(x) not in prefix_set for x in pool.tolist()], dtype=torch.bool)
        pool = pool[keep]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_tail = seq_len - len(prefix_ids)
    perm = torch.randperm(pool.numel(), generator=gen)[:n_tail]
    tail_ids = pool[perm]
    full = torch.cat((torch.tensor(list(prefix_ids), dtype=torch.long), tail_ids), dim=0)
    return full.unsqueeze(0).contiguous()


@dataclass
class StraightThroughPEZState:
    """Always-on-manifold Straight-Through Discrete PEZ state with frozen BOS Token-0.

    Forward pass projects `soft_tail` onto exact nearest allowed vocabulary embeddings via
    cosine similarity so the Text Encoder ALWAYS receives 100% real discrete Qwen3-VL tokens
    (making off-manifold gibberish states mathematically impossible), while straight-through
    estimation routes exact chain-rule gradients `dL/dE` directly into `soft_tail` for
    simultaneous multi-token updates across all editable positions.
    """

    prefix_ids: torch.Tensor   # [1, P], long, frozen
    soft_tail: nn.Parameter    # [1, L - P, D], float32 trainable leaf
    target_rms: float

    @classmethod
    def from_token_ids(
        cls,
        init_ids: torch.Tensor,
        embed_weight: torch.Tensor,
        *,
        prefix_freeze_len: int = 1,
        jitter_std: float = 0.0,
        seed: int = 0,
    ) -> "StraightThroughPEZState":
        ids = init_ids.detach().long()
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.shape[0] != 1 or not (1 <= prefix_freeze_len < ids.shape[1]):
            raise ValueError(f"Invalid init_ids {tuple(ids.shape)} for prefix_freeze_len={prefix_freeze_len}")
        dev = embed_weight.device
        ids = ids.to(dev)
        with torch.no_grad():
            e_init = F.embedding(ids, embed_weight).float()
            # Natural vocabulary RMS scale for soft norm tether
            vocab_rms = float(embed_weight.detach().float().pow(2).mean().clamp_min(1e-12).sqrt().item())
            tail = e_init[:, prefix_freeze_len:, :].clone()
            if jitter_std > 0.0:
                gen = torch.Generator(device="cpu").manual_seed(seed)
                noise = torch.randn(tail.shape, generator=gen, dtype=torch.float32).to(dev) * (jitter_std * vocab_rms)
                tail = tail + noise
        return cls(
            prefix_ids=ids[:, :prefix_freeze_len].contiguous().detach(),
            soft_tail=nn.Parameter(tail.contiguous()),
            target_rms=vocab_rms,
        )

    def project_and_compose(
        self,
        embed_weight: torch.Tensor,
        *,
        allowed_mask: torch.Tensor | None = None,
        embed_weight_normed: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project soft_tail -> exact nearest allowed vocab tokens and return (e_ste, full_ids)."""
        dev = embed_weight.device
        with torch.no_grad():
            if embed_weight_normed is None:
                w_norm = F.normalize(embed_weight.detach().float(), dim=-1, eps=1e-12)
            else:
                w_norm = embed_weight_normed
            q_norm = F.normalize(self.soft_tail.detach().float()[0], dim=-1, eps=1e-12)  # [L-P, D]
            sims = q_norm @ w_norm.T  # [L-P, V]
            if allowed_mask is not None:
                sims[:, ~allowed_mask.to(dev)] = float("-inf")
            tail_ids = sims.argmax(dim=-1).unsqueeze(0)  # [1, L-P]
            full_ids = torch.cat((self.prefix_ids.to(dev), tail_ids), dim=1)
            e_prefix = F.embedding(self.prefix_ids.to(dev), embed_weight).float().detach()
            e_disc_tail = F.embedding(tail_ids, embed_weight).float().detach()

        # Exact 0-ULP straight-through estimator: forward is BIT-IDENTICAL to e_disc_tail, backward == identity
        e_tail_ste = e_disc_tail + (self.soft_tail - self.soft_tail.detach())
        e_full = torch.cat((e_prefix, e_tail_ste), dim=1)
        if out_dtype is not None:
            e_full = e_full.to(out_dtype)
        return e_full, full_ids

    @torch.no_grad()
    def renormalize_soft_tail_(self, blend: float = 0.0) -> None:
        """Keep soft_tail token RMS aligned to vocabulary RMS so cosine projection stays responsive."""
        cur_rms = self.soft_tail.data.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        scaled = self.soft_tail.data * (self.target_rms / cur_rms)
        if blend > 0.0:
            self.soft_tail.data.mul_(blend).add_(scaled, alpha=1.0 - blend)
        else:
            self.soft_tail.data.copy_(scaled)


def predict_pure_l50_ridge(model_dict: dict[str, torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Apply fitted shifted-mean FP64 Ridge map to one or more DiT feature vectors."""
    squeeze = x.ndim == 1
    xf = x.detach().double().unsqueeze(0) if squeeze else x.detach().double()
    xc = xf - model_dict["x_mean"].to(xf)
    pred = xc @ model_dict["W"].to(xf) + model_dict["y_mean"].to(xf)
    y_shape = tuple(int(v) for v in model_dict["y_shape"].tolist())
    pred = pred.reshape(xf.shape[0], *y_shape)
    return pred[0] if squeeze else pred


def interpolate_chunks_to_slots(chunks: torch.Tensor, num_slots: int) -> torch.Tensor:
    """Smoothly expand [K, D] Layer-50 chunk states to [1, num_slots, D] via linear interpolation."""
    if chunks.ndim != 2:
        raise ValueError(f"Expected chunks [K, D], got {tuple(chunks.shape)}")
    # [1, D, K] -> interpolate along length -> [1, num_slots, D]
    x = chunks.float().T.unsqueeze(0)
    out = F.interpolate(x, size=num_slots, mode="linear", align_corners=True)
    return out.squeeze(0).T.unsqueeze(0).contiguous()


def build_allowed_vocab_mask(tokenizer, vocab_size: int, device: torch.device) -> torch.Tensor:
    """Return boolean mask [vocab_size] permitting only clean non-special text tokens."""
    mask = torch.ones(vocab_size, dtype=torch.bool)
    # Exclude Qwen3-VL special/vision/control IDs (>= 151643) and explicit special_ids
    if vocab_size > 151643:
        mask[151643:] = False
    if tokenizer is not None:
        for sid in getattr(tokenizer, "all_special_ids", []) or []:
            if 0 <= int(sid) < vocab_size:
                mask[int(sid)] = False
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            val = getattr(tokenizer, attr, None)
            if val is not None and 0 <= int(val) < vocab_size:
                mask[int(val)] = False
    return mask.to(device)


def compute_gcg_swap_scores(
    grad_e: torch.Tensor,
    cur_e: torch.Tensor,
    embed_weight: torch.Tensor,
    *,
    allowed_mask: torch.Tensor | None = None,
    prefix_freeze_len: int = 1,
) -> torch.Tensor:
    """Exact first-order Taylor loss-reduction score for discrete single-token swaps.

    score[i, v] = -(W[v] - E[i])^T grad_E[i]  (higher = larger predicted decrease in loss).
    Positions < prefix_freeze_len and disallowed vocab IDs are masked to -inf.
    """
    if grad_e.ndim == 3:
        grad_e = grad_e[0]
    if cur_e.ndim == 3:
        cur_e = cur_e[0]
    L, D = grad_e.shape
    V = embed_weight.shape[0]
    if cur_e.shape != (L, D) or embed_weight.shape[1] != D:
        raise ValueError("Shape mismatch in compute_gcg_swap_scores")

    # Compute in float32 for precision on small gradient differences
    g = grad_e.float()
    e = cur_e.float()
    w = embed_weight.float()
    # score[i, v] = -g[i] @ w[v]^T + (g[i] . e[i])
    scores = -(g @ w.T) + (g * e).sum(dim=-1, keepdim=True)  # [L, V]
    if prefix_freeze_len > 0:
        scores[:prefix_freeze_len, :] = float("-inf")
    if allowed_mask is not None:
        scores[:, ~allowed_mask.to(scores.device)] = float("-inf")
    return scores


def propose_gcg_candidates(
    token_ids: torch.Tensor,
    swap_scores: torch.Tensor,
    *,
    num_candidates: int = 16,
    topk_per_pos: int = 4,
    prefix_freeze_len: int = 1,
) -> list[tuple[int, int, float, torch.Tensor]]:
    """Select top single-token swap proposals across all editable positions."""
    ids_1d = token_ids[0] if token_ids.ndim == 2 else token_ids
    L, V = swap_scores.shape
    k = min(topk_per_pos, V)
    top_vals, top_toks = torch.topk(swap_scores, k=k, dim=-1)  # [L, k]

    proposals: list[tuple[float, int, int]] = []
    for pos in range(prefix_freeze_len, L):
        cur_id = int(ids_1d[pos].item())
        for j in range(k):
            val = float(top_vals[pos, j].item())
            tid = int(top_toks[pos, j].item())
            if tid == cur_id or not (val > float("-inf")):
                continue
            proposals.append((val, pos, tid))

    proposals.sort(key=lambda x: x[0], reverse=True)
    out: list[tuple[int, int, float, torch.Tensor]] = []
    for val, pos, tid in proposals[:num_candidates]:
        cand = ids_1d.clone()
        cand[pos] = tid
        out.append((pos, tid, val, cand.unsqueeze(0)))
    return out


def dual_device_chain_step(
    te_forward_fn: Callable[[torch.Tensor], torch.Tensor],
    dit_loss_fn: Callable[[torch.Tensor], torch.Tensor],
    inputs_embeds: torch.Tensor,
    *,
    dit_device: torch.device | str,
    aux_loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    """Exact cross-device chain rule: TE on te_device <-> DiT on dit_device.

    Transfers ONLY c (~1 MB) forward and g_H3 = dL_H3/dc (~1 MB) backward,
    calling `c_te.backward(g_H3)` to produce the exact end-to-end gradient dL_H3/dE
    with zero intermediate surrogate! Supports both leaf `inputs_embeds` (GCG-Lite)
    and non-leaf STE tensors (StraightThroughPEZState).
    """
    te_device = inputs_embeds.device
    dit_dev = torch.device(dit_device)

    if inputs_embeds.is_leaf:
        if inputs_embeds.grad is not None:
            inputs_embeds.grad.zero_()
    else:
        inputs_embeds.retain_grad()

    # 1. Forward TE on te_device
    c_te = te_forward_fn(inputs_embeds)

    # 2. Forward & backward DiT on dit_device (only c crosses device boundary!)
    c_dit = c_te.detach().to(dit_dev).requires_grad_(True)
    dit_loss = dit_loss_fn(c_dit)
    dit_loss.backward()
    g_h3 = c_dit.grad.detach().to(device=te_device, dtype=torch.float32)

    # 3. Exact chain rule back into TE in FP32 inner-product precision (+ optional intrinsic TE NLL aux loss)
    aux_val = 0.0
    if aux_loss_fn is not None:
        aux_loss = aux_loss_fn(c_te)
        aux_val = float(aux_loss.detach().item())
        combined = (c_te.float() * g_h3).sum() + aux_loss.float()
        combined.backward()
    else:
        c_te.backward(g_h3.to(dtype=c_te.dtype))

    grad_e = inputs_embeds.grad.detach().clone()
    return float(dit_loss.detach().item()), aux_val, grad_e, c_te.detach()


@torch.no_grad()
def init_ids_from_logit_lens_dedup(
    c_state: torch.Tensor,
    tail_lm: nn.Module,
    lm_head: nn.Module,
    allowed_mask: torch.Tensor,
    *,
    prefix_ids: Sequence[int],
    max_repeat: int = 1,
    topk: int = 32,
) -> torch.Tensor:
    """Parameter-free deduplicated raw L63 logit-lens discrete initializer (avoids comma-collapse)."""
    dev = next(lm_head.parameters()).device
    dtype = next(lm_head.parameters()).dtype
    c = c_state.to(device=dev, dtype=dtype)
    L = int(c.shape[1])
    pos_ids = torch.arange(0, L, device=dev).view(1, 1, L).expand(3, 1, L)
    h63 = tail_lm(inputs_embeds=c, position_ids=pos_ids, use_cache=False).last_hidden_state
    logits = lm_head(h63)[0].float()  # [L, V]
    logits[:, ~allowed_mask.to(dev)] = float("-inf")

    k = min(int(topk), int(logits.shape[-1]))
    top_ids = torch.topk(logits, k=k, dim=-1).indices.cpu().tolist()  # [L, k]

    out = list(int(x) for x in prefix_ids)
    counts: dict[int, int] = {}
    for pid in out:
        counts[pid] = counts.get(pid, 0) + 1

    for pos in range(len(out), L):
        chosen = top_ids[pos][0]
        for cand in top_ids[pos]:
            if counts.get(cand, 0) < max_repeat:
                chosen = cand
                break
        out.append(int(chosen))
        counts[int(chosen)] = counts.get(int(chosen), 0) + 1

    return torch.tensor([out], dtype=torch.long)


@torch.no_grad()
def run_raw_logit_lens(
    c_state: torch.Tensor,
    tail_lm: nn.Module,
    lm_head: nn.Module,
    tokenizer,
    *,
    topk: int = 5,
) -> dict:
    """Parameter-free raw MI logit-lens readout on a Layer-50 state c_state [1, L, 5120].

    ZERO chat/caption instruction prompt! Runs both:
      - l50_direct: lm_head(tail_lm.norm(c_state))
      - l63_causal: lm_head(tail_lm(inputs_embeds=c_state, use_cache=False).last_hidden_state)
    """
    device = next(lm_head.parameters()).device
    dtype = next(lm_head.parameters()).dtype
    c = c_state.to(device=device, dtype=dtype)
    L = c.shape[1]
    pos_ids = torch.arange(0, L, device=device).view(1, 1, L).expand(3, 1, L)

    logits_l50 = lm_head(tail_lm.norm(c))[0]  # [L, V]
    h63 = tail_lm(inputs_embeds=c, position_ids=pos_ids, use_cache=False).last_hidden_state
    logits_l63 = lm_head(h63)[0]  # [L, V]

    def _summarize(logits: torch.Tensor) -> dict:
        probs = F.softmax(logits.float(), dim=-1)
        vals, idxs = torch.topk(probs, k=topk, dim=-1)
        greedy_ids = idxs[:, 0].tolist()
        decoded = tokenizer.decode(greedy_ids, skip_special_tokens=True) if tokenizer is not None else ""
        slots = []
        for pos in range(L):
            slots.append([
                {
                    "id": int(idxs[pos, j].item()),
                    "tok": tokenizer.decode([int(idxs[pos, j].item())]) if tokenizer is not None else str(int(idxs[pos, j].item())),
                    "prob": round(float(vals[pos, j].item()), 4),
                }
                for j in range(topk)
            ])
        return {
            "greedy_ids": greedy_ids,
            "greedy_text": decoded.replace("\n", " ").strip(),
            "mean_top1_prob": round(float(vals[:, 0].mean().item()), 4),
            "slots_preview_first16": slots[:16],
        }

    return {
        "l50_direct": _summarize(logits_l50),
        "l63_causal": _summarize(logits_l63),
    }


def te_intrinsic_nll_from_h50(
    h50: torch.Tensor,
    token_ids: torch.Tensor,
    tail_lm: nn.Module,
    lm_head: nn.Module,
) -> torch.Tensor:
    """Differentiable causal next-token NLL through frozen Qwen3-VL tail (50..63 -> norm -> lm_head).

    Measures intrinsic TE text fluency directly from h50 without any chat wrapper or external LLM.
    """
    L = h50.shape[1]
    device = h50.device
    pos_ids = torch.arange(0, L, device=device).view(1, 1, L).expand(3, 1, L)
    h63 = tail_lm(inputs_embeds=h50, position_ids=pos_ids, use_cache=False).last_hidden_state
    logits = lm_head(h63)  # [1, L, V]
    # Standard causal shift: logits[:, :-1] predicts token_ids[:, 1:]
    shift_logits = logits[:, :-1, :].float().reshape(-1, logits.shape[-1])
    shift_labels = token_ids[:, 1:].reshape(-1).to(device)
    return F.cross_entropy(shift_logits, shift_labels)


def load_qwen3vl_tail_bf16(
    tail_dir: Path = TAIL_DIR,
    *,
    device: str | torch.device = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = False,
):
    """Load Qwen3-VL-32B layers 50..63 + final RMSNorm + lm_head in BF16 (weights frozen)."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    full_cfg = Qwen3VLConfig.from_pretrained(str(tail_dir), local_files_only=True)
    tail_cfg = full_cfg.text_config
    tail_cfg.num_hidden_layers = 14
    tail_cfg.use_cache = False
    tail_cfg.attention_dropout = 0.0

    with init_empty_weights():
        tail_lm = Qwen3VLTextModel(tail_cfg)
        lm_head = nn.Linear(tail_cfg.hidden_size, tail_cfg.vocab_size, bias=False, dtype=dtype)

    wm = json.loads((tail_dir / "model.safetensors.index.json").read_text())["weight_map"]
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
    dev_str = str(device)
    for shard, keys in sorted(shard_to_keys.items()):
        with safe_open(str(tail_dir / shard), framework="pt", device=dev_str) as f:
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

    tail_sd["embed_tokens.weight"] = torch.empty((1, tail_cfg.hidden_size), dtype=dtype, device=dev_str)
    tail_lm.embed_tokens = nn.Embedding(1, tail_cfg.hidden_size, device="meta")
    tail_lm.load_state_dict(tail_sd, strict=False, assign=True)
    lm_head.load_state_dict({"weight": lm_head_weight}, strict=True, assign=True)
    tail_lm.requires_grad_(False)
    lm_head.requires_grad_(False)
    if gradient_checkpointing:
        enable_frozen_te_grad_checkpointing(tail_lm)
    else:
        tail_lm.eval()
    lm_head.eval()
    return tail_lm, lm_head
