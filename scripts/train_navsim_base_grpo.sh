#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23521

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

use_l40=False

if [ "$use_l40" == "True" ]; then
  CODE_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
  METRIC_CACHE_ROOT=/sda1/shuyao_shang/navsim_workspace/exp/metric_cache_trainval
else
  CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'
  METRIC_CACHE_ROOT=/mnt/vdb1/yingyan.li/navsim/cache/test_cache/metric_cache
fi

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_token.pkl"
ACTION_TOKENIZER_PATH="${DATA_DIR}/pretrained_models/fast"
NORM_STATS_PATH="${CODE_DIR}/configs/normalizer_navsim_trainval/norm_stats.json"

EXP_NAME=train_navsim_base_grpo
DATA_TYPE=navsim_vava

# vLLM server endpoints
VLLM_SERVER_HOST=0.0.0.0
VLLM_SERVER_PORT=8000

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
    --model_name_or_path ${DATA_DIR}/logs/train_navsim_base_vava_4k_wo_v_loss \
    --model_config_path ${CODE_DIR}/configs/base_fast_video.json \
    --data_type ${DATA_TYPE} \
    --actions True \
    --actions_format fast \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --use_previous_actions True \
    --deepspeed scripts/sft/zero3.json \
    --output_dir logs/${EXP_NAME} \
    --learning_rate 8e-5 \
    --null_prompt_prob 0.15 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path ${DATAPATH} \
    --norm_stats_path ${NORM_STATS_PATH} \
    --metric_cache_root ${METRIC_CACHE_ROOT} \
    --max_steps 4300 \
    --dataloader_num_workers 12 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 100 \
    --per_device_train_batch_size 6 \
    --frames 1 \
    --action_frames 8 \
    --max_position_embeddings 1450 \
    --seed 42 \
    --logging_steps 10 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 1 \
    --save_strategy no \
    --save_steps 20000000 \
    --eval_strategy no \
    --eval_steps 40000000 \
    --per_device_eval_batch_size 4 \
    --eval_accumulation_steps 1 \
    --report_to tensorboard \
    --num_generations 8 \
    --max_completion_length 15 \
#    --use_vllm True \
#    --vllm_mode server \
#    --vllm_server_host ${VLLM_SERVER_HOST} \
#    --vllm_server_port ${VLLM_SERVER_PORT} \
#    --vllm_server_timeout 240 \
#    --scale_rewards group

# Set VLLM_SERVER_BASE_URL instead of host/port to override:
# export VLLM_SERVER_BASE_URL="http://localhost:8000"
