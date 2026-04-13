#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23522

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Update these paths before running, or override them via environment variables.
CODE_DIR="${CODE_DIR:-/the/path/to/DynamicsVLA}"
DATA_DIR="${DATA_DIR:-/the/path/to/DynamicsVLA}"
PRETRAINED_ROOT="${PRETRAINED_ROOT:-${DATA_DIR}/pretrained_models}"
LOG_ROOT="${LOG_ROOT:-${CODE_DIR}/logs}"
METRIC_CACHE_ROOT="${METRIC_CACHE_ROOT:-${DATA_DIR}/data/navsim/metric_cache/trainval}"

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl"
ACTION_TOKENIZER_PATH="${PRETRAINED_ROOT}/fast"
NORM_STATS_PATH="${CODE_DIR}/configs/normalizer_navsim_trainval/norm_stats.json"
SFT_CKPT_PATH="${LOG_ROOT}/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query"

EXP_NAME=train_navsim_dyn_grpo
DATA_TYPE=navsim_2dyna_query

use_fut_num=2
num_latent_tokens=8
dyna_latent_size=128

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"
export PYTHONPATH=${CODE_DIR}/inference/navsim/navsim:$PYTHONPATH

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=1 \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train/train_base_grpo.py \
    --model_name_or_path ${SFT_CKPT_PATH} \
    --model_config_path ${CODE_DIR}/configs/base_fast_video.json \
    --data_type ${DATA_TYPE} \
    --num_latent_tokens ${num_latent_tokens} \
    --use_fut_num ${use_fut_num} \
    --dyna_latent_size ${dyna_latent_size} \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir ${LOG_ROOT}/${EXP_NAME} \
    --learning_rate 5e-6 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-8 \
    --max_grad_norm 0.5 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path ${DATAPATH} \
    --norm_stats_path ${NORM_STATS_PATH} \
    --metric_cache_root ${METRIC_CACHE_ROOT} \
    --max_steps 6000 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 500 \
    --per_device_train_batch_size 6 \
    --max_position_embeddings 1800 \
    --logging_steps 5 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 6 \
    --save_strategy no \
    --report_to tensorboard \
    --num_generations 8 \
    --beta 0.001 \
    --use_vllm False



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
