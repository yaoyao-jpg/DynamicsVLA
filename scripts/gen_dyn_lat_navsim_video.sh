#!/usr/bin/env bash
set -euo pipefail

INPUT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl
OUTPUT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_video_lat_4s.pkl

LAT_PATH=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_nuplan_lat_video_300k

IMAGES_ROOT=/mnt/vdb1/weisong.liu/data/nuplan/images

NGPUS=8

echo "[gen_dyn_navsim] NGPUS=${NGPUS}"

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_navsim_video_pickle_gen.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --lat-path "${LAT_PATH}" \
  --images-root "${IMAGES_ROOT}" \
  --device cuda

