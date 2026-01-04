#!/usr/bin/env bash
set -euo pipefail

DATA_PATH=/mnt/nvme0n1p1/shuyao.shang/VLA_Emu_Huawei/b2d_data
LAT_PATH=/mnt/nvme0n1p1/shuyao.shang/VLA_Emu_Huawei/logs/train_b2d_lat_200k

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

echo "[gen_dyn_b2d] NGPUS=${NGPUS}"

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_b2d_pickle_gen.py \
  --data_path "${DATA_PATH}" \
  --lat-path "${LAT_PATH}" \
  --device cuda
