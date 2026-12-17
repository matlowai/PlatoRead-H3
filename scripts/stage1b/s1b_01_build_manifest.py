#!/usr/bin/env python3
"""Stage 1B Step 1: Build a balanced, leak-free multi-domain manifest (~420 train + 16 val + 28 test clips).

Strictly enforces:
  - Exact preservation of the 20-video Phase 2 pilot train split as train[0:20] so N=20 is an exact sanity check.
  - Exact preservation of heldout_pilot5 (5 clips) and ood_gopro3 (3 clips) for apples-to-apples scaling curves.
  - Brand-new unseen heldout_diverse20 (10 Rapidata HD 24fps + 10 VideoFeedback real-world test clips).
  - Zero duplicate IDs, zero file-path overlap, and zero scene-family leakage across splits.
"""
from __future__ import annotations

import glob
import json
import random
from collections import Counter
from pathlib import Path

import cv2

PILOT_MANIFEST = Path("/mnt/weights/ai/platos_key_h3_pilot/manifest.json")
STAGE1B_DIR = Path("/mnt/weights/ai/platos_key_h3_stage1b")
RAW_DIR = STAGE1B_DIR / "raw_videos"

RUN_G_JSONL = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/run_g_dataset_flow/train_864x480_124.jsonl")
SHOWCASE_DIR = Path("/mnt/weights/ai/datasets/h3_motion_clock_phase2/showcase_720p_champions/clips")
RYS_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot/overnight_20261214/renders_rys")
PART2_VIDS_DIR = Path("/mnt/weights/ai/platos_key_h3_pilot/hf_upload_h3_accel_20261214/videos")

TARGET_TRAIN_TOTAL = 420
TARGET_VF_REAL_TRAIN_MIN_FRAMES = 24


def probe_mp4(path: Path) -> tuple[int, int, int, float] | None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None or w < 320 or h < 240 or n < 16:
        return None
    return w, h, n, fps


def main():
    STAGE1B_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261214)

    pilot = json.load(PILOT_MANIFEST.open())
    pilot_ids = {x["id"] for x in pilot}
    blocked_families = {
        "p5b_windowcrash", "p5b_wavepier", "p5b_wallrunanime", "p5b_wolflunge",
        "anime_rooftop", "E033", "S2_N01", "S2_N06",
    }

    # 1. Exact pilot splits (latent-backed)
    train_pilot20 = []
    heldout_pilot5 = []
    ood_gopro3 = []
    for x in pilot:
        rec = {
            "id": x["id"],
            "source": x["source"],
            "domain": "h3_pilot_" + x.get("style", "mixed"),
            "input_type": "latent",
            "latent_path": x["latent_path"],
            "latent_key": x["latent_key"],
            "caption": x.get("caption", ""),
        }
        if x["split"] == "train":
            rec["split"] = "train"
            train_pilot20.append(rec)
        elif x["split"] == "heldout":
            rec["split"] = "heldout_pilot5"
            heldout_pilot5.append(rec)
        elif x["split"] == "ood":
            rec["split"] = "ood_gopro3"
            ood_gopro3.append(rec)

    assert len(train_pilot20) == 20 and len(heldout_pilot5) == 5 and len(ood_gopro3) == 3

    # 2. Local curated diverse H3/24fps native MP4s (strictly disjoint from pilot IDs!)
    local_pool = []
    seen_local = set(pilot_ids) | blocked_families

    if RUN_G_JSONL.is_file():
        for line in RUN_G_JSONL.open():
            row = json.loads(line)
            vp = Path(row["video_path"])
            if "__rg_native_flow__" not in vp.name or not vp.is_file():
                continue
            fam = vp.name.split("__")[0]
            if fam in seen_local:
                continue
            info = probe_mp4(vp)
            if info is None or info[2] < 48:
                continue
            seen_local.add(fam)
            local_pool.append({
                "id": f"rung_{fam}",
                "source": "h3_run_g_native",
                "domain": "local_24fps_real",
                "input_type": "mp4",
                "mp4_path": str(vp),
                "caption": row.get("caption", ""),
                "meta_whnf": list(info),
            })

    if SHOWCASE_DIR.is_dir():
        for vp in sorted(SHOWCASE_DIR.glob("*__01_base_25st.mp4")):
            fam = vp.name.split("__")[0]
            if fam in seen_local or "rooftop" in fam.lower():
                continue
            info = probe_mp4(vp)
            if info is None or info[2] < 48:
                continue
            seen_local.add(fam)
            local_pool.append({
                "id": f"h3show_{fam}",
                "source": "h3_showcase_720p",
                "domain": "h3_native_720p",
                "input_type": "mp4",
                "mp4_path": str(vp),
                "caption": "",
                "meta_whnf": list(info),
            })

    if RYS_DIR.is_dir():
        for vp in sorted(RYS_DIR.glob("*__base.mp4")):
            fam = vp.name.replace("__base.mp4", "")
            if fam in seen_local:
                continue
            info = probe_mp4(vp)
            if info is None or info[2] < 48:
                continue
            seen_local.add(fam)
            local_pool.append({
                "id": f"h3phys_{fam}",
                "source": "h3_physics_base",
                "domain": "h3_native_physics",
                "input_type": "mp4",
                "mp4_path": str(vp),
                "caption": "",
                "meta_whnf": list(info),
            })

    if PART2_VIDS_DIR.is_dir():
        for vp in sorted(PART2_VIDS_DIR.glob("*__base_20st_dense.mp4")):
            fam = vp.name.replace("__base_20st_dense.mp4", "")
            if fam in seen_local:
                continue
            info = probe_mp4(vp)
            if info is None or info[2] < 48:
                continue
            seen_local.add(fam)
            local_pool.append({
                "id": f"h3p2_{fam}",
                "source": "h3_part2_720p",
                "domain": "h3_native_720p",
                "input_type": "mp4",
                "mp4_path": str(vp),
                "caption": "",
                "meta_whnf": list(info),
            })

    rng.shuffle(local_pool)
    val_local = local_pool[:2]
    train_local = local_pool[2:]

    # 3. Rapidata Veo2/Alpha HD 24fps unique-prompt clips
    rapidata_mp4s = sorted((RAW_DIR / "rapidata_veo2" / "videos").glob("*.mp4"))
    rapidata_valid = []
    for vp in rapidata_mp4s:
        info = probe_mp4(vp)
        if info is None or info[2] < 48 or info[0] < 640:
            continue
        pid = vp.name.split("_")[0]
        rapidata_valid.append({
            "id": f"rapidata_{pid}",
            "source": "rapidata_veo2_hd",
            "domain": "gen_hd_24fps",
            "input_type": "mp4",
            "mp4_path": str(vp),
            "caption": "",
            "meta_whnf": list(info),
        })
    # Last 10 prompt IDs -> heldout_diverse20; preceding 4 -> internal val; rest -> train!
    test_rapidata = rapidata_valid[-10:]
    val_rapidata = rapidata_valid[-14:-10]
    train_rapidata = rapidata_valid[:-14]

    # 4. VideoFeedback real-world test clips (10 clean >= 24f clips for heldout_diverse20)
    vf_test_all = sorted(glob.glob(str(RAW_DIR / "videofeedback_real" / "test" / "**" / "*.mp4"), recursive=True))
    rng.shuffle(vf_test_all)
    test_vf_real = []
    for p_str in vf_test_all:
        vp = Path(p_str)
        info = probe_mp4(vp)
        if info is None or info[2] < TARGET_VF_REAL_TRAIN_MIN_FRAMES or info[0] < 640:
            continue
        test_vf_real.append({
            "id": f"vftest_{vp.stem}",
            "source": "videofeedback_real_test",
            "domain": "realworld_camera",
            "input_type": "mp4",
            "mp4_path": str(vp),
            "caption": "",
            "meta_whnf": list(info),
        })
        if len(test_vf_real) >= 10:
            break

    # 5. VideoFeedback real-world train clips (10 for val + enough to reach TARGET_TRAIN_TOTAL = 420!)
    n_vf_train_needed = max(0, TARGET_TRAIN_TOTAL - len(train_pilot20) - len(train_local) - len(train_rapidata))
    vf_train_all = sorted(glob.glob(str(RAW_DIR / "videofeedback_real" / "train" / "**" / "*.mp4"), recursive=True))
    rng.shuffle(vf_train_all)
    vf_picked = []
    test_stems = {Path(x["mp4_path"]).stem for x in test_vf_real}
    for p_str in vf_train_all:
        vp = Path(p_str)
        if vp.stem in test_stems:
            continue
        info = probe_mp4(vp)
        if info is None or info[2] < TARGET_VF_REAL_TRAIN_MIN_FRAMES or info[0] < 640:
            continue
        vf_picked.append({
            "id": f"vftrain_{vp.stem}",
            "source": "videofeedback_real_train",
            "domain": "realworld_camera",
            "input_type": "mp4",
            "mp4_path": str(vp),
            "caption": "",
            "meta_whnf": list(info),
        })
        if len(vf_picked) >= n_vf_train_needed + 10:
            break

    val_vf_real = vf_picked[:10]
    train_vf_real = vf_picked[10 : 10 + n_vf_train_needed]

    # Interleave train_local, train_rapidata, train_vf_real proportionally after train_pilot20
    # so EVERY scaling milestone N=50, 100, 200, 300, 420 is balanced across all domains!
    rng.shuffle(train_local)
    rng.shuffle(train_rapidata)
    rng.shuffle(train_vf_real)

    buckets = [train_local, train_rapidata, train_vf_real]
    totals = [len(b) for b in buckets]
    idxs = [0, 0, 0]
    interleaved = []
    total_extra = sum(totals)
    for _ in range(total_extra):
        # Pick bucket with smallest fractional progress (smooth proportional round-robin)
        best_b = min(
            (bi for bi in range(len(buckets)) if idxs[bi] < totals[bi]),
            key=lambda bi: idxs[bi] / max(1, totals[bi]),
        )
        rec = buckets[best_b][idxs[best_b]]
        rec["split"] = "train"
        interleaved.append(rec)
        idxs[best_b] += 1

    train_all = train_pilot20 + interleaved
    val_internal = []
    for rec in val_local + val_rapidata + val_vf_real:
        rec["split"] = "val_internal"
        val_internal.append(rec)
    heldout_diverse20 = []
    for rec in test_rapidata + test_vf_real:
        rec["split"] = "heldout_diverse20"
        heldout_diverse20.append(rec)

    all_items = train_all + val_internal + heldout_pilot5 + ood_gopro3 + heldout_diverse20

    # Strict leak & uniqueness assertions
    ids = [x["id"] for x in all_items]
    assert len(ids) == len(set(ids)), "Duplicate clip ID detected!"
    paths = [x.get("mp4_path") or x.get("latent_path") for x in all_items]
    assert len(paths) == len(set(paths)), "Duplicate media path across splits!"

    out_path = STAGE1B_DIR / "manifest_stage1b.json"
    out_path.write_text(json.dumps(all_items, indent=2))

    print(f"Saved Stage 1B manifest to {out_path} ({len(all_items)} total clips)")
    print("\nSplit counts:")
    for sp, cnt in Counter(x["split"] for x in all_items).items():
        print(f"  {sp:20s}: {cnt:4d}")
    print("\nTrain domain breakdown:")
    for dom, cnt in Counter(x["domain"] for x in train_all).items():
        print(f"  {dom:24s}: {cnt:4d} ({100*cnt/len(train_all):5.1f}%)")
    print("\nTrain cumulative domain mix at milestones:")
    for m in (20, 50, 100, 200, 300, len(train_all)):
        c = Counter(x["domain"] for x in train_all[:m])
        print(f"  N={m:3d}: {dict(c)}")


if __name__ == "__main__":
    main()
