#!/usr/bin/env python3
"""Stage 1B Step 0: Fetch balanced multi-domain HD video corpus onto /mnt/weights.

Downloads strictly onto /mnt/weights/ai/platos_key_h3_stage1b/raw_videos/:
  1. TIGER-Lab/VideoFeedback real-world videos (`real/videos_real_train.zip` ~770 MB + `real/videos_real_test.zip` ~16 MB)
  2. Rapidata/text-2-video-human-preferences-veo2: 1 video per unique prompt prefix (up to 180 unique prompts, ~350 MB)
     plus its metadata parquet so every Rapidata clip carries its exact prompt text!
"""
from __future__ import annotations

import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["HF_HOME"] = "/mnt/weights/ai/huggingface"
os.environ["OMP_NUM_THREADS"] = "8"

from huggingface_hub import HfApi, hf_hub_download

OUT_ROOT = Path("/mnt/weights/ai/platos_key_h3_stage1b/raw_videos")
REAL_DIR = OUT_ROOT / "videofeedback_real"
RAPIDATA_DIR = OUT_ROOT / "rapidata_veo2"


def fetch_videofeedback_real() -> dict:
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split, fname in (("train", "real/videos_real_train.zip"), ("test", "real/videos_real_test.zip")):
        target_dir = REAL_DIR / split
        existing = list(target_dir.rglob("*.mp4")) if target_dir.exists() else []
        if len(existing) >= (10 if split == "test" else 100):
            print(f"[VideoFeedback/{split}] already extracted: {len(existing)} mp4s")
            summary[split] = len(existing)
            continue
        t0 = time.time()
        print(f"[VideoFeedback/{split}] downloading {fname} ...")
        zpath = hf_hub_download(
            repo_id="TIGER-Lab/VideoFeedback",
            repo_type="dataset",
            filename=fname,
            local_dir=str(REAL_DIR / "_zips"),
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(target_dir)
        mp4s = list(target_dir.rglob("*.mp4"))
        print(f"[VideoFeedback/{split}] extracted {len(mp4s)} mp4s in {time.time() - t0:.1f}s")
        summary[split] = len(mp4s)
    return summary


def fetch_rapidata_unique(max_prompts: int = 180) -> int:
    RAPIDATA_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # Download parquet metadata if present so we have exact prompt strings
    data_files = list(api.list_repo_tree("Rapidata/text-2-video-human-preferences-veo2", path_in_repo="data", repo_type="dataset"))
    for f in data_files:
        if f.path.endswith(".parquet"):
            hf_hub_download(
                repo_id="Rapidata/text-2-video-human-preferences-veo2",
                repo_type="dataset",
                filename=f.path,
                local_dir=str(RAPIDATA_DIR),
            )

    # Pick 1 crisp video per unique prompt prefix (prefer alpha/veo2, then ray2, then hunyuan, then pika)
    vfiles = list(api.list_repo_tree("Rapidata/text-2-video-human-preferences-veo2", path_in_repo="videos", repo_type="dataset"))
    by_prompt: dict[str, list[str]] = {}
    for f in vfiles:
        if not f.path.endswith(".mp4"):
            continue
        stem = Path(f.path).name
        pid = stem.split("_")[0]
        by_prompt.setdefault(pid, []).append(f.path)

    def _pref_rank(p: str) -> int:
        n = Path(p).name.lower()
        for idx, tag in enumerate(("alpha", "veo", "ray2", "sora", "kling", "hunyuan", "pika")):
            if tag in n:
                return idx
        return 99

    chosen = []
    for pid in sorted(by_prompt.keys())[:max_prompts]:
        cands = sorted(by_prompt[pid], key=_pref_rank)
        chosen.append(cands[0])

    print(f"[Rapidata] fetching {len(chosen)} unique-prompt HD mp4s (out of {len(by_prompt)} prompt groups) ...")
    t0 = time.time()

    def _dl(rel_path: str) -> str:
        return hf_hub_download(
            repo_id="Rapidata/text-2-video-human-preferences-veo2",
            repo_type="dataset",
            filename=rel_path,
            local_dir=str(RAPIDATA_DIR),
        )

    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_dl, p) for p in chosen]
        for fut in as_completed(futs):
            _ = fut.result()
            done += 1
            if done % 30 == 0 or done == len(chosen):
                print(f"  [Rapidata] {done}/{len(chosen)} downloaded ({time.time() - t0:.1f}s)")
    return done


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    vf = fetch_videofeedback_real()
    rp = fetch_rapidata_unique(max_prompts=180)
    meta = {"videofeedback_real": vf, "rapidata_unique_mp4s": rp}
    (OUT_ROOT / "fetch_summary.json").write_text(json.dumps(meta, indent=2))
    print("DONE:", json.dumps(meta))


if __name__ == "__main__":
    main()
