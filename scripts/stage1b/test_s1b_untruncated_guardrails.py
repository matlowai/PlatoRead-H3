#!/usr/bin/env python3
"""CPU-only guardrail tests for Stage 1B untruncated v2 decoder & preflight."""
from __future__ import annotations

import pathlib
import sys
import pytest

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


def test_generation_telemetry_summary_counts_cutoffs_accurately():
    metas = [
        {"gen_tokens": 180, "hit_eos": True, "cutoff": False},
        {"gen_tokens": 310, "hit_eos": True, "cutoff": False},
        {"gen_tokens": 1024, "hit_eos": False, "cutoff": True},
    ]
    t = s1b.summarize_generation_telemetry(metas, max_new_tokens_cap=1024)
    assert t["total_decodes"] == 3
    assert t["max_gen_tokens"] == 1024
    assert t["min_gen_tokens"] == 180
    assert t["cutoffs"] == 1
    assert t["mean_gen_tokens"] == pytest.approx((180 + 310 + 1024) / 3, abs=0.05)


def test_stage1b_cached_assets_preflight_ready_on_blackforge():
    cache_dir = pathlib.Path("/mnt/weights/ai/platos_key_h3_stage1b")
    if not cache_dir.exists():
        pytest.skip("Local /mnt/weights cache not mounted")
    pf = s1b.run_preflight(cache_dir, showcase_only=False)
    assert pf["all_paths_and_keys_verified"] is True
    assert pf["n_eval_clips"] == 16
    assert pf["showcase_ids"] == ["p5b_windowcrash", "anime_rooftop", "p5b_wolflunge", "rapidata_0087"]
