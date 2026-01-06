#!/usr/bin/env bash
set -euo pipefail

CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"
export PYTHONPATH=${CODE_DIR}/inference/navsim/navsim:$PYTHONPATH

python inference/inference_compare_w_fut_dec.py \
  --model_dir /mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_lat_200k_size_128_num_8_w_bev_reg \
  --test_data_pkl ${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_lat_4s.pkl \
  --output_dir /mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/compare_w_fut_dec \
  --token_json_path /mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_base_2dyna_1s_size_128_num_8_w_bev_reg_w_dual_query_l40/json_output \
  --baseline_csv /mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/exp/train_navsim_ar_10k/2025.11.08.10.03.36/2025.11.08.10.07.46.csv \
  --ours_csv /mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/exp/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_8k_checkpoint-8000/2026.01.05.13.09.11/2026.01.05.13.12.48.csv \
  --baseline_img_dir /mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_ar_vava_10k/json_output \
  --ours_img_dir /mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_base_2dyna_1s_size_128_num_8_w_bev_reg_w_dual_query_l40/json_output \
  --dynamic_len 8 \
  --device cuda
