#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"
if [ -n "${PYTHONPATH:-}" ]; then
  export PYTHONPATH="$REPO_ROOT/inference/navsim/navsim:$PYTHONPATH"
else
  export PYTHONPATH="$REPO_ROOT/inference/navsim/navsim"
fi

NAVSIM_PYTHON=/mnt/vdb1/yingyan.li/miniconda3/envs/navsim/bin/python
EXPERIMENT_PATH=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/logs/qwen25vl_fast_3b_lat_grpo/infer_checkpoint-500
METRIC_CACHE_PATH=data/navsim/metric_cache/test

"$NAVSIM_PYTHON" \
  inference/navsim/navsim/navsim/planning/script/run_pdm_score.py \
  train_test_split=navtest \
  agent=emu_vla_agent \
  agent.experiment_path="$EXPERIMENT_PATH" \
  experiment_name="$EXPERIMENT_PATH" \
  metric_cache_path="$METRIC_CACHE_PATH"
