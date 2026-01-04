#!/usr/bin/env bash

NGPUS=1
export CUDA_VISIBLE_DEVICES=0

use_l40=False

if [ "$use_l40" == "True" ]; then
  CODE_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
else
  CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'
fi

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg_dual_codebook.pkl"

use_fut_num=2
num_latent_tokens=8
dyna_latent_size=128

EXP_NAME=train_navsim_base_2dyna_${use_fut_num}s_size_${dyna_latent_size}_num_${num_latent_tokens}_w_bev_reg_w_dual_query
DATA_TYPE=navsim_2dyna_query

OUTPUT_DIR="logs/${EXP_NAME}/latency"

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"
export PYTHONPATH=${CODE_DIR}/inference/navsim/navsim:$PYTHONPATH

python inference/inference_navsim_base_vava_test_time.py \
  --emu_hub logs/${EXP_NAME} \
  --output_dir ${OUTPUT_DIR} \
  --train_meta_pkl ${DATAPATH} \
  --data_type ${DATA_TYPE} \
  --num_latent_tokens ${num_latent_tokens} \
  --use_fut_num ${use_fut_num} \
  --dyna_latent_size ${dyna_latent_size} \
  --num_random_samples 50 \
  --warmup_iterations 10 \
  --max_new_tokens 50
