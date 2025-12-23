#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23501

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'
METRIC_CACHE_ROOT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/metric_cache/trainval

NORM_STATS_PATH="${CODE_DIR}/configs/normalizer_navsim_trainval/norm_stats.json"
DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl"
OUTPUT_PKL="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg_w_token_filter_case.pkl"

EXP_NAME=train_navsim_base_filter_case
DATA_TYPE=navsim_2dyna_query
EMU_HUB=${CODE_DIR}/logs/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query
OUTPUT_DIR=${CODE_DIR}/logs/${EXP_NAME}

use_fut_num=2
num_latent_tokens=8
dyna_latent_size=128
max_new_tokens=$((num_latent_tokens * use_fut_num + 15 + 3))

export PYTHONPATH="${CODE_DIR}/inference/navsim/navsim:${CODE_DIR}/reference/Emu3:${CODE_DIR}/train"


# rollout + filter tokens with non-1.0 rewards
torchrun --nproc_per_node=${NGPUS} \
     --master_port=${MASTER_PORT} \
     --master_addr=${MASTER_ADDR} \
     inference/inference_navsim_base_vava_filter_case.py \
     --emu_hub ${EMU_HUB} \
     --output_dir ${OUTPUT_DIR} \
     --train_meta_pkl ${DATAPATH} \
     --data_type ${DATA_TYPE} \
     --num_latent_tokens ${num_latent_tokens} \
     --use_fut_num ${use_fut_num} \
     --dyna_latent_size ${dyna_latent_size} \
     --metric_cache_root ${METRIC_CACHE_ROOT} \
     --norm_stats_path ${NORM_STATS_PATH} \
     --output_pkl ${OUTPUT_PKL} \
     --num_rollouts 8 \
     --max_action_tokens 15 \
     --max_new_tokens ${max_new_tokens} \
     --temperature 1.0
