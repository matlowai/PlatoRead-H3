#!/usr/bin/env bash
# Fast 2-Process Stage 1B Untruncated Rerun (Native BF16 Qwen3-VL + Per-Clip/Per-Video Disk Flush)
#   Process 1 (--phase a):  BF16 Qwen3-VL-32B batched B=8 (~8-10x faster than NVFP4) -> flushes
#                           each clip immediately to disk -> EXITS (100% VRAM & host RAM reclaimed!)
#   Process 2 (--phase bc): H3 DiT ConvRot INT8 + VAEs -> flushes each score, each individual MP4,
#                           each 3-row strip, and each 1728x720 SBS + 2s prompt-card MP4 ONE AT A TIME!
#
# Usage:
#   GPU=1 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh
#   GPU=1 SHOWCASE_ONLY=1 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh
#   PREFLIGHT_ONLY=1 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh
set -euo pipefail

GPU="${GPU:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TE_PRECISION="${TE_PRECISION:-bf16}"
CACHE_DIR="${CACHE_DIR:-/mnt/weights/ai/platos_key_h3_stage1b}"
OUT_DIR="${OUT_DIR:-/mnt/weights/ai/platos_key_h3_stage1b/rerun_untruncated}"
REPO_RESULTS="${REPO_RESULTS:-/mnt/work/AI/PlatoRead-H3/results}"
PY="${PY:-/mnt/work/AI/musubi-tuner/.venv/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONPATH="${PYTHONPATH:-/mnt/work/AI/musubi-tuner/src}"

COMMON_ARGS=(
  --cache-dir "${CACHE_DIR}"
  --out-dir "${OUT_DIR}"
  --repo-results-dir "${REPO_RESULTS}"
  --te-precision "${TE_PRECISION}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
)
if [[ "${SHOWCASE_ONLY:-0}" == "1" ]]; then
  COMMON_ARGS+=(--showcase-only)
fi

if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec "${PY}" "${SCRIPT_DIR}/s1b_03_decode_rerank_and_closeloop.py" "${COMMON_ARGS[@]}" --preflight-only "$@"
fi

export CUDA_VISIBLE_DEVICES="${GPU}"

echo "=== [Process 1/2] Phase A: Native ${TE_PRECISION} Qwen3-VL-32B Batched B=8 Decode (Per-Clip Disk Flush) ==="
"${PY}" "${SCRIPT_DIR}/s1b_03_decode_rerank_and_closeloop.py" "${COMMON_ARGS[@]}" --phase a "$@"

echo "=== [Process 2/2] Phase B+C: H3 DiT Judge & Per-Video Incremental Render + SBS 2s Prompt Cards ==="
exec "${PY}" "${SCRIPT_DIR}/s1b_03_decode_rerank_and_closeloop.py" "${COMMON_ARGS[@]}" --phase bc "$@"
