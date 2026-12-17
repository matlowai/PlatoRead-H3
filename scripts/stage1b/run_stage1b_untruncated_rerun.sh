#!/usr/bin/env bash
# One-command Stage 1B Untruncated Rerun (max_new_tokens=1024, EOS-terminated, zero retraining!)
# Reuses precomputed 420-video mapped predictions on /mnt/weights/ai/platos_key_h3_stage1b/.
#
# Usage:
#   GPU=0 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh
#   GPU=1 SHOWCASE_ONLY=1 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh   # fast ~8-10 min 4-clip mode
#   PREFLIGHT_ONLY=1 bash scripts/stage1b/run_stage1b_untruncated_rerun.sh        # CPU-only disk/key check
set -euo pipefail

GPU="${GPU:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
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

EXTRA_ARGS=()
if [[ "${SHOWCASE_ONLY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--showcase-only)
fi
if [[ "${PREFLIGHT_ONLY:-0}" == "1" ]]; then
  export CUDA_VISIBLE_DEVICES=""
  EXTRA_ARGS+=(--preflight-only)
else
  export CUDA_VISIBLE_DEVICES="${GPU}"
fi

exec "${PY}" "${SCRIPT_DIR}/s1b_03_decode_rerank_and_closeloop.py" \
  --cache-dir "${CACHE_DIR}" \
  --out-dir "${OUT_DIR}" \
  --repo-results-dir "${REPO_RESULTS}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  "${EXTRA_ARGS[@]}" "$@"
