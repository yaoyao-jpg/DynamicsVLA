#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23501

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Update these paths before running, or override them via environment variables.
CODE_DIR="${CODE_DIR:-/the/path/to/DynamicsVLA}"
DATA_DIR="${DATA_DIR:-/the/path/to/DynamicsVLA}"
PRETRAINED_ROOT="${PRETRAINED_ROOT:-${DATA_DIR}/pretrained_models}"
LOG_ROOT="${LOG_ROOT:-${CODE_DIR}/logs}"

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl"
DRIVEVLA_W0_PATH="${PRETRAINED_ROOT}/train_nuplan_6va_v0.2_multi_node"
ACTION_TOKENIZER_PATH="${PRETRAINED_ROOT}/fast"
VQ_ROOT="${DATA_DIR}/data/nuplan/processed_data/vq_codes_low_res_corrected_merge"
BEV_ROOT="${DATA_DIR}/data/navsim/BEV_maps"

use_fut_num=2
num_latent_tokens=8
dyna_latent_size=128

EXP_NAME=train_navsim_base_2dyna_${use_fut_num}s_size_${dyna_latent_size}_num_${num_latent_tokens}_w_bev_reg_w_dual_query
DATA_TYPE=navsim_2dyna_query

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"
export PYTHONPATH=${CODE_DIR}/inference/navsim/navsim:$PYTHONPATH

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=1 \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train/train_base.py \
    --model_name_or_path ${DRIVEVLA_W0_PATH} \
    --model_config_path ${CODE_DIR}/configs/base_fast_video.json \
    --data_type ${DATA_TYPE} \
    --num_latent_tokens ${num_latent_tokens} \
    --use_fut_num ${use_fut_num} \
    --actions_format fast \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --deepspeed scripts/sft/zero3.json \
    --output_dir ${LOG_ROOT}/${EXP_NAME} \
    --learning_rate 1e-4 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path ${DATAPATH} \
    --vq_root ${VQ_ROOT} \
    --bev_root ${BEV_ROOT} \
    --max_steps 4300 \
    --dataloader_num_workers 12 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 100 \
    --per_device_train_batch_size 6 \
    --max_position_embeddings 1500 \
    --seed 0 \
    --logging_steps 10 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 1 \
    --save_strategy no \
    --eval_strategy no \
    --report_to tensorboard \


# inference
torchrun --nproc_per_node=${NGPUS} \
     --master_port=${MASTER_PORT} \
     --master_addr=${MASTER_ADDR} \
     inference/inference_navsim_base_vava.py \
     --project_root ${CODE_DIR} \
     --data_root ${DATA_DIR} \
     --emu_hub ${LOG_ROOT}/${EXP_NAME} \
     --output_dir ${LOG_ROOT}/${EXP_NAME}/json_output \
     --train_meta_pkl ${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl \
     --data_type ${DATA_TYPE} \
     --num_latent_tokens ${num_latent_tokens} \
     --use_fut_num ${use_fut_num} \
     --dyna_latent_size ${dyna_latent_size} \


# NAVSIM metric
CACHE_PATH="${CACHE_PATH:-${DATA_DIR}/data/navsim/metric_cache/test_cache/metric_cache}"

python inference/navsim/navsim/navsim/planning/script/run_pdm_score.py \
   train_test_split=navtest \
   agent=emu_vla_agent \
   agent.experiment_path=${LOG_ROOT}/${EXP_NAME}/json_output \
   experiment_name=${EXP_NAME} \
   metric_cache_path=$CACHE_PATH
