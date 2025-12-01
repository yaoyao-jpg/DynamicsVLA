#!/usr/bin/env bash
set -euo pipefail

INPUT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data.pkl
OUTPUT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data_w_lat_video.pkl

LAT_PATH=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_nuplan_lat_video_300k

IMAGES_ROOT=/mnt/vdb1/weisong.liu/data/nuplan/images

NGPUS=8

echo "Running with NGPUS=${NGPUS}"

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_nuplan_video_pickle_gen.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --lat-path "${LAT_PATH}" \
  --images-root "${IMAGES_ROOT}" \
  --device cuda
