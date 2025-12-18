#!/usr/bin/env bash
set -euo pipefail

INPUT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl
OUTPUT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl

LAT_PATH=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_lat_200k_size_128_num_8_w_bev_reg

IMAGES_ROOT=/mnt/vdb1/weisong.liu/data/nuplan/images

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

echo "[gen_dyn_navsim] NGPUS=${NGPUS}"

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_navsim_pickle_gen_4s.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --lat-path "${LAT_PATH}" \
  --images-root "${IMAGES_ROOT}" \
  --device cuda
