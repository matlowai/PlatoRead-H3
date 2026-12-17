#!/usr/bin/env python3
"""Fast CPU unit tests verifying Stage 1C Pure-MI Backprop-to-TE autograd, math, and zero-cheat guardrails.

Tests real `MiniMaxH3Model` (tiny config) and real `Qwen3VLTextModel` (tiny config) autograd with
gradient checkpointing enabled, BOS Token-0 freeze invariants, exact dual-device chain rule parity,
dual vs. primal Ridge equivalence, GCG-Lite discrete coordinate descent, and zero-cheat code checks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from musubi_tuner.minimax_h3.model import MiniMaxH3Config, MiniMaxH3Model
from musubi_tuner.minimax_h3.packing import _expected_audio_frames, build_h3_layout
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

from s1c_common import (
    BOSFrozenState,
    STAGE1C_V2_HELDOUT_SIGMAS,
    STAGE1C_V2_TRAIN_SIGMAS,
    StraightThroughPEZState,
    cfg_directional_velocity_loss,
    compute_gcg_swap_scores,
    compute_h3_text_attention_sharpness,
    dual_device_chain_step,
    enable_frozen_dit_grad_checkpointing,
    enable_frozen_te_grad_checkpointing,
    fit_attention_sharpness_ridge,
    fit_pure_l50_ridge,
    init_diverse_allowed_ids,
    init_ids_from_logit_lens_dedup,
    interpolate_chunks_to_slots,
    predict_pure_l50_ridge,
    propose_gcg_candidates,
    rms_manifold_penalty,
    run_raw_logit_lens,
    te_intrinsic_nll_from_h50,
)
from s1c_03_e2e_dit_to_te_backprop import (
    build_stratified_uncond_probe_bank,
    optimize_discrete_e2e_pez_step_loop,
)


def _tiny_h3_model() -> MiniMaxH3Model:
    torch.manual_seed(7)
    cfg = MiniMaxH3Config(
        in_channels=24,
        audio_in_channels=32,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=2,
        attention_head_dim=32,
        ffn_hidden_size=128,
        text_dim=32,
        token_refiner_num_layers=1,
        time_embed_dim=64,
        time_embed_hidden_size=64,
        timestep_input_dim=32,
        rope_inv_freq_len=5,  # 5*3 = 15 pairs <= head_dim//2 = 16
    )
    model = MiniMaxH3Model(cfg, attn_mode="torch", dtype=torch.float32, device="cpu")
    with torch.no_grad():
        inv_freq = 1.0 / (10000.0 ** (torch.arange(cfg.rope_inv_freq_len, dtype=torch.float32) / cfg.rope_inv_freq_len))
        model.rope.inv_freq.copy_(inv_freq)
    return model


def _tiny_qwen3vl_te(vocab_size: int = 128, hidden_size: int = 32, num_layers: int = 2) -> Qwen3VLTextModel:
    torch.manual_seed(11)
    cfg = Qwen3VLTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        attention_dropout=0.0,
        use_cache=False,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
    )
    te = Qwen3VLTextModel(cfg)
    te.norm = nn.Identity()  # Exact H3 Layer-50 pre-norm convention
    return te


def test_real_minimax_h3_dit_checkpointed_autograd_and_finite_diff():
    """Verify real MiniMaxH3Model checkpointed backward matches non-checkpointed AND finite differences."""
    dit = _tiny_h3_model()
    T, H, W = 2, 4, 4
    audio_frames = _expected_audio_frames(T)
    L = 6
    layout = build_h3_layout(task="t2va", text_length=L, target_video=(T, H, W), target_audio_frames=audio_frames)

    torch.manual_seed(42)
    z_t = torch.randn(1, 24, T, H, W, dtype=torch.float32)
    a_t = torch.randn(1, 32, 2, audio_frames, dtype=torch.float32)
    v_tgt = torch.randn_like(z_t)
    tags = torch.ones((1, L), dtype=torch.int64)
    c_base = torch.randn(1, L, 32, dtype=torch.float32)

    # 1) Non-checkpointed exact gradient
    dit.requires_grad_(False)
    dit.disable_gradient_checkpointing()
    dit.eval()
    c1 = c_base.clone().requires_grad_(True)
    out1 = dit(
        video_latents=z_t, audio_latents=a_t, text_hidden_states=c1, text_token_tags=tags,
        layout=layout, model_t_video=0.45, model_t_audio=0.0,
    )
    loss1 = F.mse_loss(out1.video, v_tgt)
    loss1.backward()
    g_nockpt = c1.grad.detach().clone()
    assert g_nockpt.abs().max().item() > 1e-6, "DiT text gradient vanished!"

    # 2) Checkpointed frozen DiT gradient via Stage 1C helper
    enable_frozen_dit_grad_checkpointing(dit)
    c2 = c_base.clone().requires_grad_(True)
    out2 = dit(
        video_latents=z_t, audio_latents=a_t, text_hidden_states=c2, text_token_tags=tags,
        layout=layout, model_t_video=0.45, model_t_audio=0.0,
    )
    loss2 = F.mse_loss(out2.video, v_tgt)
    loss2.backward()
    g_ckpt = c2.grad.detach().clone()

    assert torch.allclose(g_ckpt, g_nockpt, atol=1e-5, rtol=1e-4), (
        f"Checkpointed vs non-checkpointed DiT grad mismatch: max={(g_ckpt - g_nockpt).abs().max().item()}"
    )

    # 3) Finite-difference spot check on 4 random coordinates
    eps = 1e-3
    for pos, ch in ((1, 3), (2, 17), (4, 0), (5, 31)):
        with torch.no_grad():
            cp = c_base.clone()
            cp[0, pos, ch] += eps
            cm = c_base.clone()
            cm[0, pos, ch] -= eps
            lp = F.mse_loss(
                dit(video_latents=z_t, audio_latents=a_t, text_hidden_states=cp, text_token_tags=tags, layout=layout, model_t_video=0.45, model_t_audio=0.0).video,
                v_tgt,
            ).item()
            lm = F.mse_loss(
                dit(video_latents=z_t, audio_latents=a_t, text_hidden_states=cm, text_token_tags=tags, layout=layout, model_t_video=0.45, model_t_audio=0.0).video,
                v_tgt,
            ).item()
        fd = (lp - lm) / (2 * eps)
        ag = float(g_ckpt[0, pos, ch].item())
        assert abs(fd - ag) <= 1e-3 * max(1.0, abs(ag)) + 2e-4, f"FD mismatch at ({pos},{ch}): fd={fd} ag={ag}"


def test_real_qwen3vl_te_checkpointed_autograd():
    """Verify real Qwen3VLTextModel checkpointed backward through inputs_embeds matches non-checkpointed."""
    te = _tiny_qwen3vl_te(vocab_size=128, hidden_size=32, num_layers=2)
    L = 8
    pos_ids = torch.arange(0, L).view(1, 1, L).expand(3, 1, L)
    torch.manual_seed(123)
    e_base = torch.randn(1, L, 32, dtype=torch.float32)
    target = torch.randn(1, L, 32, dtype=torch.float32)

    te.requires_grad_(False)
    te.eval()
    e1 = e_base.clone().requires_grad_(True)
    h1 = te(inputs_embeds=e1, position_ids=pos_ids, use_cache=False).last_hidden_state
    F.mse_loss(h1, target).backward()
    g1 = e1.grad.detach().clone()
    assert g1.abs().max().item() > 1e-6

    enable_frozen_te_grad_checkpointing(te)
    e2 = e_base.clone().requires_grad_(True)
    h2 = te(inputs_embeds=e2, position_ids=pos_ids, use_cache=False).last_hidden_state
    F.mse_loss(h2, target).backward()
    g2 = e2.grad.detach().clone()

    assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-4)


def test_bos_token0_sink_freeze_invariant():
    """Verify BOS Token-0 sink (rms ~= 213) stays bit-identical across AdamW steps with zero grad leakage."""
    torch.manual_seed(5)
    c0 = torch.randn(1, 10, 32) * 3.4
    c0[:, 0, :] = torch.randn(1, 32) * 213.0
    bos_orig = c0[:, :1, :].clone()

    state = BOSFrozenState.from_init(c0, prefix_freeze_len=1)
    opt = torch.optim.AdamW([state.opt_tail], lr=0.1)
    tgt = torch.zeros_like(c0)

    for _ in range(5):
        opt.zero_grad()
        c_cur = state.compose()
        loss = F.mse_loss(c_cur, tgt) + 0.01 * rms_manifold_penalty(state.opt_tail, target_rms=3.45)
        loss.backward()
        opt.step()

    c_final = state.compose().detach()
    assert torch.equal(c_final[:, :1, :], bos_orig), "BOS Token-0 sink drifted!"
    assert not torch.allclose(c_final[:, 1:, :], c0[:, 1:, :]), "Non-BOS slots failed to update!"


def test_exact_dual_device_chain_rule_parity():
    """Verify decoupled `c_te.backward(g_H3)` matches single-graph `L_H3(DiT(TE(E))).backward()` to < 1e-6."""
    te = _tiny_qwen3vl_te(vocab_size=64, hidden_size=32, num_layers=2)
    enable_frozen_te_grad_checkpointing(te)
    dit = _tiny_h3_model()
    enable_frozen_dit_grad_checkpointing(dit)

    T, H, W = 2, 4, 4
    audio_frames = _expected_audio_frames(T)
    L = 6
    layout = build_h3_layout(task="t2va", text_length=L, target_video=(T, H, W), target_audio_frames=audio_frames)
    pos_ids = torch.arange(0, L).view(1, 1, L).expand(3, 1, L)

    torch.manual_seed(99)
    z_t = torch.randn(1, 24, T, H, W)
    a_t = torch.randn(1, 32, 2, audio_frames)
    v_tgt = torch.randn_like(z_t)
    tags = torch.ones((1, L), dtype=torch.int64)
    e0 = torch.randn(1, L, 32)

    # Single-graph exact reference
    e_ref = e0.clone().requires_grad_(True)
    c_ref = te(inputs_embeds=e_ref, position_ids=pos_ids, use_cache=False).last_hidden_state
    out_ref = dit(
        video_latents=z_t, audio_latents=a_t, text_hidden_states=c_ref, text_token_tags=tags,
        layout=layout, model_t_video=0.5, model_t_audio=0.0,
    )
    loss_ref = F.mse_loss(out_ref.video, v_tgt)
    loss_ref.backward()
    g_ref = e_ref.grad.detach().clone()

    # Decoupled dual-device chain rule (simulated on CPU)
    e_dual = e0.clone().requires_grad_(True)

    def te_fn(x):
        return te(inputs_embeds=x, position_ids=pos_ids, use_cache=False).last_hidden_state

    def dit_fn(c):
        out = dit(
            video_latents=z_t, audio_latents=a_t, text_hidden_states=c, text_token_tags=tags,
            layout=layout, model_t_video=0.5, model_t_audio=0.0,
        )
        return F.mse_loss(out.video, v_tgt)

    loss_dual, aux_val, g_dual, _ = dual_device_chain_step(te_fn, dit_fn, e_dual, dit_device="cpu")
    assert aux_val == 0.0
    assert abs(loss_dual - float(loss_ref.item())) < 1e-6
    assert (g_dual - g_ref).abs().max().item() < 1e-6


def test_dual_vs_primal_fp64_ridge_exact_equivalence():
    """Verify dual Ridge (N < D) matches primal Ridge to < 1e-10 and chunk interpolation shape."""
    torch.manual_seed(17)
    N, D_in, K, D_out = 12, 80, 4, 16
    X = torch.randn(N, D_in, dtype=torch.float64)
    Y = torch.randn(N, K, D_out, dtype=torch.float64)
    lam = 50.0

    fit_dual = fit_pure_l50_ridge(X, Y, lam=lam)
    # Direct primal formula
    xc = X - X.mean(dim=0, keepdim=True)
    yc = Y.reshape(N, -1) - Y.reshape(N, -1).mean(dim=0, keepdim=True)
    w_primal = torch.linalg.solve(xc.T @ xc + lam * torch.eye(D_in, dtype=torch.float64), xc.T @ yc)

    assert (fit_dual["W"] - w_primal).abs().max().item() < 1e-10
    pred = predict_pure_l50_ridge(fit_dual, X[0])
    assert pred.shape == (K, D_out)
    interp = interpolate_chunks_to_slots(pred, 15)
    assert interp.shape == (1, 15, D_out)


def test_gcg_lite_discrete_swap_descent_and_bos_protection():
    """Verify GCG-Lite swap scoring strictly decreases discrete loss and NEVER mutates BOS Token-0."""
    te = _tiny_qwen3vl_te(vocab_size=64, hidden_size=32, num_layers=1)
    enable_frozen_te_grad_checkpointing(te)
    L = 6
    pos_ids = torch.arange(0, L).view(1, 1, L).expand(3, 1, L)

    torch.manual_seed(33)
    target_ids = torch.tensor([[5, 12, 23, 7, 41, 19]], dtype=torch.long)
    cur_ids = torch.tensor([[5, 2, 3, 4, 8, 9]], dtype=torch.long)
    with torch.no_grad():
        c_star = te(input_ids=target_ids, position_ids=pos_ids, use_cache=False).last_hidden_state

    allowed = torch.ones(64, dtype=torch.bool)
    allowed[60:] = False  # Simulate special tokens

    def _loss(ids):
        h = te(input_ids=ids, position_ids=pos_ids, use_cache=False).last_hidden_state
        return float(F.mse_loss(h[:, 1:, :], c_star[:, 1:, :]).item())

    start_loss = _loss(cur_ids)
    for _ in range(12):
        e = te.embed_tokens(cur_ids).detach().requires_grad_(True)
        h = te(inputs_embeds=e, position_ids=pos_ids, use_cache=False).last_hidden_state
        F.mse_loss(h[:, 1:, :], c_star[:, 1:, :]).backward()
        scores = compute_gcg_swap_scores(
            e.grad.detach(), e.detach(), te.embed_tokens.weight, allowed_mask=allowed, prefix_freeze_len=1
        )
        cands = propose_gcg_candidates(cur_ids, scores, num_candidates=12, topk_per_pos=4, prefix_freeze_len=1)
        best_l = _loss(cur_ids)
        best_ids = cur_ids
        for pos, tid, _gain, cid_t in cands:
            assert pos >= 1, "BOS slot 0 was proposed for swap!"
            assert tid < 60, "Disallowed special token was proposed!"
            lv = _loss(cid_t)
            if lv < best_l:
                best_l = lv
                best_ids = cid_t
        cur_ids = best_ids

    end_loss = _loss(cur_ids)
    assert int(cur_ids[0, 0].item()) == 5, "BOS Token-0 mutated!"
    assert end_loss < start_loss * 0.5, f"GCG-Lite failed to descend cleanly: {start_loss:.4f} -> {end_loss:.4f}"


def test_raw_logit_lens_and_intrinsic_te_nll_differentiable():
    """Verify raw parameter-free logit lens and differentiable TE intrinsic NLL through tail."""
    tail = _tiny_qwen3vl_te(vocab_size=64, hidden_size=32, num_layers=1)
    tail.norm = nn.RMSNorm(32)
    lm_head = nn.Linear(32, 64, bias=False)
    tail.requires_grad_(False)
    lm_head.requires_grad_(False)

    c = torch.randn(1, 6, 32, requires_grad=True)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    nll = te_intrinsic_nll_from_h50(c, ids, tail, lm_head)
    nll.backward()
    assert c.grad is not None and c.grad.abs().max().item() > 1e-6

    lens = run_raw_logit_lens(c.detach(), tail, lm_head, tokenizer=None, topk=3)
    assert len(lens["l50_direct"]["greedy_ids"]) == 6
    assert len(lens["l63_causal"]["greedy_ids"]) == 6


def test_zero_cheat_guardrails_in_stage1c_source():
    """Static guardrail: Stage 1C scripts must never import or invoke VLM chat-caption or LLM-tweak cheats."""
    forbidden = (
        "apply_one_clause_tweak_llm",
        "USER_INSTRUCTION",
        "<|vision_start|>",
        "<|video_pad|>",
        "<|im_start|>user",
        "oracle_vit_pixels",
    )
    for fname in (
        "s1c_common.py",
        "s1c_01_dit_backprop_to_l50.py",
        "s1c_02_te_backprop_to_tokens.py",
        "s1c_03_e2e_dit_to_te_backprop.py",
    ):
        src = (THIS_DIR / fname).read_text()
        for bad in forbidden:
            assert bad not in src, f"Zero-cheat guardrail violated in {fname}: found forbidden token {bad!r}"


def test_safetensors_save_clones_shared_c0(tmp_path):
    """Regression test: multi-clip saved_tensors sharing c0_neutral must clone cleanly for safetensors.save_file."""
    from safetensors.torch import save_file

    c0 = torch.randn(1, 8, 16, dtype=torch.bfloat16)
    saved = {}
    for cid in ("clip_a", "clip_b"):
        saved[f"{cid}__armA_cold__c0"] = c0[0].detach().cpu().to(torch.bfloat16).clone().contiguous()
    out_file = tmp_path / "test_states.safetensors"
    save_file(saved, str(out_file))
    assert out_file.exists() and out_file.stat().st_size > 0


def test_attention_sharpness_weighted_ridge_dual_primal_and_noise_rejection():
    """Verify Exp X6 sharpness-weighted Ridge dual==primal equivalence & noise rejection."""
    torch.manual_seed(2026)
    N, D_in, K, D_out = 14, 60, 4, 12
    X = torch.randn(N, D_in, dtype=torch.float64)
    Y = torch.randn(N, K, D_out, dtype=torch.float64)
    W_sample = torch.linspace(0.2, 5.0, N, dtype=torch.float64)

    fit_dual = fit_attention_sharpness_ridge(X, Y, weights=W_sample, ridge_rel=0.05)

    # Exact manual primal check using the exact same normalized weights & trace-scaled lambda
    w = W_sample / W_sample.mean()
    x_m = (w[:, None] * X).sum(0, keepdim=True) / w.sum()
    y_flat = Y.reshape(N, -1)
    y_m = (w[:, None] * y_flat).sum(0, keepdim=True) / w.sum()
    xw = w.sqrt()[:, None] * (X - x_m)
    yw = w.sqrt()[:, None] * (y_flat - y_m)
    lam = float(fit_dual["lam"].item())
    w_primal = torch.linalg.solve(xw.T @ xw + lam * torch.eye(D_in, dtype=torch.float64), xw.T @ yw)
    assert (fit_dual["W"] - w_primal).abs().max().item() < 1e-10

    # Noise rejection check: 16 clean high-sharpness rows + 16 noisy low-sharpness rows
    torch.manual_seed(77)
    D_s, D_y = 8, 4
    w_true = torch.randn(D_s, D_y, dtype=torch.float64)
    x_clean = torch.randn(16, D_s, dtype=torch.float64)
    y_clean = x_clean @ w_true
    x_noisy = torch.randn(16, D_s, dtype=torch.float64)
    y_noisy = x_noisy @ w_true + 8.0 * torch.randn(16, D_y, dtype=torch.float64)
    x_all = torch.cat((x_clean, x_noisy), dim=0)
    y_all = torch.cat((y_clean, y_noisy), dim=0)
    sharp_w = torch.cat((torch.full((16,), 10.0), torch.full((16,), 0.05))).double()

    fit_unif = fit_attention_sharpness_ridge(x_all, y_all, weights=None, ridge_rel=0.05)
    fit_sharp = fit_attention_sharpness_ridge(x_all, y_all, weights=sharp_w, ridge_rel=0.05)

    x_test = torch.randn(32, D_s, dtype=torch.float64)
    y_test = x_test @ w_true
    mse_unif = F.mse_loss(predict_pure_l50_ridge(fit_unif, x_test), y_test).item()
    mse_sharp = F.mse_loss(predict_pure_l50_ridge(fit_sharp, x_test), y_test).item()
    assert mse_sharp < mse_unif * 0.25, f"Sharpness weighting failed to reject noisy rows: {mse_sharp:.4f} vs {mse_unif:.4f}"


def test_real_h3_forward_text_attention_sharpness_hook():
    """Verify forward video->text attention sharpness hook on real tiny MiniMaxH3Model (chunk-invariant & leak-free)."""
    dit = _tiny_h3_model()
    dit.eval()
    T, H, W, L = 2, 4, 4, 6
    torch.manual_seed(19)
    z_clean = torch.randn(1, 24, T, H, W)
    c_h = torch.randn(1, L, 32)
    c_tags = torch.ones((1, L), dtype=torch.int64)

    w_full, s_full = compute_h3_text_attention_sharpness(
        dit, z_clean, c_h, c_tags, block_indices=(0, 1), sigma=0.92, device="cpu", seed=3, video_chunk=1024
    )
    w_chunk, s_chunk = compute_h3_text_attention_sharpness(
        dit, z_clean, c_h, c_tags, block_indices=(0, 1), sigma=0.92, device="cpu", seed=3, video_chunk=3
    )

    assert w_full.shape == (L,)
    assert torch.isfinite(w_full).all() and (w_full > 0).all()
    assert abs(float(w_full[1:].mean().item()) - 1.0) < 1e-5
    assert 0.0 <= s_full <= 1.0
    assert torch.allclose(w_full, w_chunk, atol=1e-6, rtol=1e-5)
    assert abs(s_full - s_chunk) < 1e-6
    for blk in dit.blocks:
        assert len(blk.attn._forward_pre_hooks) == 0, "Leaked forward pre-hook on DiT block!"


def test_cfg_directional_velocity_loss_gradient_and_scaling():
    """Verify CFG-amplified directional velocity loss matches finite diff & boosts conditioning grad."""
    torch.manual_seed(55)
    v_uncond = torch.randn(1, 4, 2, 2, 2)
    v_tgt = torch.randn_like(v_uncond)
    v_base = v_uncond + 0.1 * torch.randn_like(v_uncond)

    v1 = v_base.clone().requires_grad_(True)
    loss_cfg5, _, _ = cfg_directional_velocity_loss(v1, v_tgt, v_uncond, cfg_scale=5.0, cos_weight=0.5)
    loss_cfg5.backward()
    g5 = v1.grad.detach().clone()

    v2 = v_base.clone().requires_grad_(True)
    loss_cfg1, _, _ = cfg_directional_velocity_loss(v2, v_tgt, v_uncond, cfg_scale=1.0, cos_weight=0.0)
    loss_cfg1.backward()
    g1 = v2.grad.detach().clone()
    assert g5.norm().item() > g1.norm().item() * 3.0, "CFG directional loss did not amplify conditioning gradient!"

    # Finite difference spot check (eps=1e-3 avoids fp32 cancellation on ~25x CFG-scaled MSE)
    eps = 1e-3
    vp = v_base.clone()
    vp.view(-1)[7] += eps
    vm = v_base.clone()
    vm.view(-1)[7] -= eps
    lp = cfg_directional_velocity_loss(vp, v_tgt, v_uncond, cfg_scale=5.0, cos_weight=0.5)[0].item()
    lm = cfg_directional_velocity_loss(vm, v_tgt, v_uncond, cfg_scale=5.0, cos_weight=0.5)[0].item()
    fd = (lp - lm) / (2 * eps)
    ag = float(g5.view(-1)[7].item())
    assert abs(fd - ag) <= 1e-3 * max(1.0, abs(ag)) + 1e-4

    # Moving toward v_tgt along dv_tgt drives cProjCos -> +1
    _, _, cos_aligned = cfg_directional_velocity_loss(v_uncond + 0.2 * (v_tgt - v_uncond), v_tgt, v_uncond, cfg_scale=5.0, cos_weight=0.5)
    assert float(cos_aligned.item()) > 0.9999


def test_cfg_directional_velocity_loss_exact_minimum_at_v_tgt_not_shrunk():
    """Regression test: exact global minimum MUST sit at vp == vt, NOT dv_pred == dv_tgt / cfg_scale."""
    torch.manual_seed(56)
    cfg_scale = 5.0
    cos_weight = 0.5
    v_uncond = torch.randn(1, 4, 2, 2, 2)
    v_tgt = v_uncond + torch.randn_like(v_uncond)
    dv_tgt = v_tgt - v_uncond

    # Exact target vp == vt achieves zero CFG MSE, +1 cosine, and zero gradient
    v_exact = v_tgt.clone().requires_grad_(True)
    tot_exact, mse_exact, cos_exact = cfg_directional_velocity_loss(
        v_exact, v_tgt, v_uncond, cfg_scale=cfg_scale, cos_weight=cos_weight
    )
    tot_exact.backward()
    assert float(mse_exact.item()) == 0.0
    assert abs(float(cos_exact.item()) - 1.0) < 1e-6
    assert abs(float(tot_exact.item()) - (-cos_weight)) < 1e-6
    assert float(v_exact.grad.abs().max().item()) < 1e-6

    # Old buggy 1/cfg_scale shrunk point MUST have strictly higher loss and non-zero gradient pulling toward v_tgt
    v_shrunk = (v_uncond + dv_tgt / cfg_scale).clone().requires_grad_(True)
    tot_shrunk, mse_shrunk, cos_shrunk = cfg_directional_velocity_loss(
        v_shrunk, v_tgt, v_uncond, cfg_scale=cfg_scale, cos_weight=cos_weight
    )
    tot_shrunk.backward()
    assert float(mse_shrunk.item()) > 1.0
    assert float(tot_shrunk.item()) > float(tot_exact.item()) + 1.0
    assert abs(float(cos_shrunk.item()) - 1.0) < 1e-6
    # Negative gradient step (-grad) must align positively with +dv_tgt (pushing toward full-strength v_tgt)
    assert float(torch.dot(-v_shrunk.grad.reshape(-1), dv_tgt.reshape(-1)).item()) > 0.0

    # Sweep alpha along ray v_uncond + alpha * dv_tgt: unique strict minimum at alpha == 1.0
    ray_losses = {}
    for alpha in (0.1, 0.2, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0):
        tot_a, _, _ = cfg_directional_velocity_loss(
            v_uncond + alpha * dv_tgt, v_tgt, v_uncond, cfg_scale=cfg_scale, cos_weight=cos_weight
        )
        ray_losses[alpha] = float(tot_a.item())
    best_alpha = min(ray_losses, key=ray_losses.get)
    assert best_alpha == 1.0, f"Expected minimum at alpha=1.0 (vp==vt), got {best_alpha}: {ray_losses}"
    assert ray_losses[1.0] < ray_losses[0.2] - 1.0


def test_straight_through_pez_exact_forward_discrete_and_backward_ste():
    """Verify PEZ forward is bit-identical to real discrete tokens & STE gradients match soft_tail exactly."""
    torch.manual_seed(101)
    V, D, L = 64, 32, 8
    embed_w = torch.randn(V, D) * 0.2
    allowed = torch.ones(V, dtype=torch.bool)
    allowed[56:] = False

    init_ids = init_diverse_allowed_ids(V, L, prefix_ids=[5], allowed_mask=allowed, seed=42)
    pez = StraightThroughPEZState.from_token_ids(init_ids, embed_w, prefix_freeze_len=1, jitter_std=0.15, seed=7)
    e_full, full_ids = pez.project_and_compose(embed_w, allowed_mask=allowed)
    e_full.retain_grad()

    # Forward is BIT-IDENTICAL to discrete vocabulary embeddings!
    e_exact_disc = F.embedding(full_ids, embed_w)
    assert torch.equal(e_full.detach(), e_exact_disc), "PEZ forward is NOT bit-identical to discrete embeddings!"
    assert int(full_ids[0, 0].item()) == 5, "BOS Token-0 mutated!"
    assert (full_ids[0, 1:] < 56).all(), "Disallowed special token selected by PEZ!"

    # Backward STE identity into soft_tail
    target = torch.randn_like(e_full)
    F.mse_loss(e_full, target).backward()
    assert pez.soft_tail.grad is not None
    assert torch.allclose(pez.soft_tail.grad, e_full.grad[:, 1:, :], atol=1e-6)


def test_diverse_init_and_dedup_logit_lens_no_repetition_trap():
    """Verify diverse init has zero duplicates and dedup logit lens breaks constant-comma collapse."""
    V, L = 64, 12
    allowed = torch.ones(V, dtype=torch.bool)
    allowed[60:] = False
    ids = init_diverse_allowed_ids(V, L, prefix_ids=[3], allowed_mask=allowed, seed=9)
    assert ids.shape == (1, L)
    assert int(ids[0, 0].item()) == 3
    assert len(set(ids[0, 1:].tolist())) == L - 1, "Diverse cold init produced repeated tokens!"

    # Adversarial constant-comma tail: every position has identical input hidden vector
    tail = _tiny_qwen3vl_te(vocab_size=V, hidden_size=32, num_layers=1)
    tail.norm = nn.RMSNorm(32)
    lm_head = nn.Linear(32, V, bias=False)
    c_const = torch.ones(1, L, 32)
    dedup_ids = init_ids_from_logit_lens_dedup(
        c_const, tail, lm_head, allowed, prefix_ids=[3], max_repeat=1, topk=24
    )
    assert dedup_ids.shape == (1, L)
    assert int(dedup_ids[0, 0].item()) == 3
    assert len(set(dedup_ids[0].tolist())) == L, "Dedup logit lens failed to break constant-token collapse!"
    assert (dedup_ids[0, 1:] < 60).all()


def test_e2e_dual_device_pez_step_loop_descends_real_tiny_h3_and_te():
    """Smoke + math test running exact Stage 1C v2 PEZ + GCG-polish loop on real tiny H3 DiT + Qwen3-VL TE."""
    dit = _tiny_h3_model()
    enable_frozen_dit_grad_checkpointing(dit)
    te = _tiny_qwen3vl_te(vocab_size=64, hidden_size=32, num_layers=1)
    enable_frozen_te_grad_checkpointing(te)
    tail = _tiny_qwen3vl_te(vocab_size=64, hidden_size=32, num_layers=1)
    tail.norm = nn.RMSNorm(32)
    tail.requires_grad_(False)
    tail.eval()
    lm_head = nn.Linear(32, 64, bias=False)
    lm_head.requires_grad_(False)
    lm_head.eval()

    T, H, W, L = 2, 4, 4, 8
    audio_frames = _expected_audio_frames(T)
    layout = build_h3_layout(task="t2va", text_length=L, target_video=(T, H, W), target_audio_frames=audio_frames)
    pos_ids = torch.arange(0, L).view(1, 1, L).expand(3, 1, L)
    c_tags = torch.ones((1, L), dtype=torch.int64)

    torch.manual_seed(314)
    z_clean = torch.randn(1, 24, T, H, W)
    blank_h = torch.zeros(1, 2, 32)
    blank_tags = torch.ones((1, 2), dtype=torch.int64)
    probe_bank = build_stratified_uncond_probe_bank(
        dit, z_clean, blank_h, blank_tags, STAGE1C_V2_TRAIN_SIGMAS[:2], repeats=1, base_seed=7, device=torch.device("cpu")
    )
    assert len(probe_bank) == 2
    assert all(0.80 <= float(p["sigma"]) < 1.0 for p in probe_bank)
    assert all(0.80 < s < 1.0 for s in STAGE1C_V2_HELDOUT_SIGMAS)

    allowed = torch.ones(64, dtype=torch.bool)
    allowed[58:] = False
    init_ids = init_diverse_allowed_ids(64, L, prefix_ids=[4], allowed_mask=allowed, seed=12)
    embed_w = te.embed_tokens.weight
    embed_w_normed = F.normalize(embed_w.detach().float(), dim=-1, eps=1e-12)

    res = optimize_discrete_e2e_pez_step_loop(
        init_ids=init_ids,
        head_lm=te,
        tail_lm=tail,
        lm_head=lm_head,
        embed_w=embed_w,
        embed_w_normed=embed_w_normed,
        allowed_mask=allowed,
        dit=dit,
        z_clean_dit=z_clean,
        probe_bank=probe_bank,
        layout=layout,
        pos_ids_te=pos_ids,
        c_tags_dit=c_tags,
        dit_dev=torch.device("cpu"),
        te_dev=torch.device("cpu"),
        steps=6,
        sigmas_per_step=1,
        pez_lr=0.35,
        cfg_scale=5.0,
        cos_weight=0.5,
        beta_fluency=0.05,
        prefix_freeze_len=1,
        polish_gcg_steps=2,
        num_candidates=6,
    )
    best_ids = res["best_ids"]
    assert int(best_ids[0, 0].item()) == 4, "BOS Token-0 drifted in E2E PEZ loop!"
    assert (best_ids[0, 1:] < 58).all(), "Disallowed special token escaped PEZ loop!"
    assert res["best_fullbank_tot"] <= res["init_fullbank_tot"] + 1e-6
    assert res["unique_discrete_states"] >= 2, "PEZ failed to explore multiple discrete token states!"
    assert res["perplexity"] > 0.0 and torch.isfinite(res["best_h50"]).all()
