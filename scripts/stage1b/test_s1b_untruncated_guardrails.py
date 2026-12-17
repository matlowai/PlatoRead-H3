#!/usr/bin/env python3
"""CPU-only guardrail & batched-decode parity tests for Stage 1B untruncated v2."""
from __future__ import annotations

import pathlib
import sys
import pytest
import torch
import torch.nn as nn
from transformers import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import s1b_03_decode_rerank_and_closeloop as s1b


def test_default_max_new_tokens_never_truncated_at_96():
    assert s1b.DEFAULT_MAX_NEW_TOKENS >= 512
    args = s1b.parse_args([])
    assert args.max_new_tokens == s1b.DEFAULT_MAX_NEW_TOKENS
    assert args.max_new_tokens >= 512


def test_refuses_low_max_new_tokens_cap():
    with pytest.raises(ValueError, match="max-new-tokens=96"):
        s1b.main(["--max-new-tokens", "96", "--preflight-only"])


def test_user_instruction_not_artificially_compressed():
    low = s1b.USER_INSTRUCTION.lower()
    assert "concise" not in low
    assert "2 to 4" not in low
    assert "start to finish" in low
    assert "[shot 1]" in low


def test_repeat_loop_and_shot2_helpers():
    normal = list(range(60))
    assert not s1b._has_exact_repeat_loop(normal, span=16, repeats=3)
    block = list(range(100, 116))
    looped = [1, 2, 3] + block + block + block
    assert s1b._has_exact_repeat_loop(looped, span=16, repeats=3)
    txt, trimmed = s1b._trim_after_shot2("[Shot 1] A wolf leaps across snow. [Shot 2] Cut to sunrise.")
    assert trimmed is True
    assert txt == "[Shot 1] A wolf leaps across snow."


def test_generation_telemetry_summary_counts_cutoffs_accurately():
    metas = [
        {"gen_tokens": 180, "hit_eos": True, "cutoff": False, "repeat_loop": False},
        {"gen_tokens": 310, "hit_eos": True, "cutoff": False, "repeat_loop": False},
        {"gen_tokens": 1024, "hit_eos": False, "cutoff": True, "repeat_loop": False},
    ]
    t = s1b.summarize_generation_telemetry(metas, max_new_tokens_cap=1024)
    assert t["total_decodes"] == 3
    assert t["max_gen_tokens"] == 1024
    assert t["min_gen_tokens"] == 180
    assert t["cutoffs"] == 1
    assert t["mean_gen_tokens"] == pytest.approx((180 + 310 + 1024) / 3, abs=0.05)


class _DummyHeadWrapper:
    def __init__(self, lm: Qwen3VLTextModel):
        self.language_model = lm

    def get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).view(1, 1, L).expand(3, B, L).contiguous()
        deltas = torch.zeros((B, 1), dtype=torch.long, device=input_ids.device)
        return pos, deltas


class _DummyTok:
    eos_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return " " + " ".join(f"t{i}" for i in ids)


def test_batched_b4_decode_matches_single_b1_decode_exact():
    """Verify batched B=4 decoding produces identical outputs to running B=1 four times."""
    torch.manual_seed(7)
    cfg = Qwen3VLTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
    )
    head_lm = Qwen3VLTextModel(cfg).eval()
    tail_lm = Qwen3VLTextModel(cfg).eval()
    tail_lm.rotary_emb = head_lm.rotary_emb
    lm_head = nn.Linear(32, 64, bias=False).eval()
    # Bias token 0 (EOS) slightly so tiny random model hits EOS quickly within <= 260 steps or runs cleanly
    head_full = _DummyHeadWrapper(head_lm)
    tok = _DummyTok()

    vid_tok = 63
    input_ids_1d = torch.tensor([[1, 2, vid_tok, vid_tok, vid_tok, vid_tok, 3, 4]], dtype=torch.long)
    v_list = [torch.randn(4, 32) for _ in range(4)]
    ds_lists = [[torch.randn(4, 32), torch.randn(4, 32)] for _ in range(4)]
    cfgs = [(0.0, 0.9, 0)] * 4

    # Use max_new_tokens=256 (minimum allowed) and force EOS quickly by making token 0 large on a specific bias
    with torch.no_grad():
        lm_head.weight[0] = lm_head.weight[0] + 0.25

    batched = s1b.generate_batch_from_vision_slots(
        head_full, tail_lm, lm_head, tok, input_ids_1d, v_list, ds_lists, cfgs,
        max_new_tokens=256, video_token_id=vid_tok, video_grid_thw=torch.tensor([[1, 2, 2]]),
    )
    singles = [
        s1b.generate_batch_from_vision_slots(
            head_full, tail_lm, lm_head, tok, input_ids_1d, [v_list[i]], [ds_lists[i]], [cfgs[i]],
            max_new_tokens=256, video_token_id=vid_tok, video_grid_thw=torch.tensor([[1, 2, 2]]),
        )[0]
        for i in range(4)
    ]
    for i in range(4):
        assert batched[i][0] == singles[i][0], f"Batch row {i} diverged from B=1!"
        assert batched[i][1]["gen_tokens"] == singles[i][1]["gen_tokens"]


def test_stage1b_cached_assets_preflight_ready_on_blackforge():
    cache_dir = pathlib.Path("/mnt/weights/ai/platos_key_h3_stage1b")
    if not cache_dir.exists():
        pytest.skip("Local /mnt/weights cache not mounted")
    pf = s1b.run_preflight(cache_dir, showcase_only=False)
    assert pf["all_paths_and_keys_verified"] is True
    assert pf["n_eval_clips"] == 16
    assert pf["showcase_ids"] == ["p5b_windowcrash", "anime_rooftop", "p5b_wolflunge", "rapidata_0087"]
