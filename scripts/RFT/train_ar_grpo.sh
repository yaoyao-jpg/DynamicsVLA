#!/usr/bin/env bash

set -euo pipefail

# Distributed setup
WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23456
NGPUS=8

# Data and resources
DATAPATH='/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl'
ACTION_TOKENIZER_PATH='/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/fast'
NORM_STATS_PATH='/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/normalizer_navsim_trainval/norm_stats.json'

# Experiment
EXP_NAME=train_navsim_ar_grpo

export PYTHONPATH=$(pwd)
export PYTHONPATH="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/reference/Emu3:$PYTHONPATH"

#torchrun \
#  --nproc_per_node=${NGPUS} \
#  --nnodes=1 \
#  --node_rank=${RANK} \
#  --master_addr=${MASTER_ADDR} \
#  --master_port=${MASTER_PORT} \
#  train/train_ar_grpo.py \
#  --model_name_or_path /mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_navsim_ar_vava_fixed_10k \
#  --pretrain_vlm_path /mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_nuplan_6va_v0.2_multi_node \
#  --model_config_path /mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/pi0_fast_video.json \
#  --deepspeed scripts/sft/zero3_offload.json \
#  --output_dir logs/${EXP_NAME} \
#  --learning_rate  5e-6 \
#  --null_prompt_prob 0.15 \
#  --weight_decay 0.1 \
#  --min_learning_rate 1e-8 \
#  --max_grad_norm 0.5 \
#  --adam_beta1 0.9 \
#  --adam_beta2 0.999 \
#  --adam_epsilon 1e-6 \
#  --bf16 True \
#  --tf32 True \
#  --data_path ${DATAPATH} \
#  --freeze_vlm True \
#  --max_steps 6000 \
#  --dataloader_num_workers 12 \
#  --lr_scheduler_type cosine_with_min_lr \
#  --warmup_steps 100 \
#  --per_device_train_batch_size 2 \
#  --frames 1 \
#  --action_frames 8 \
#  --max_position_embeddings 1400 \
#  --seed 0 \
#  --logging_steps 10 \
#  --gradient_checkpointing True \
#  --gradient_accumulation_steps 4 \
#  --save_strategy steps \
#  --save_steps 4000 \
#  --evaluation_strategy no \
#  --report_to tensorboard \
#  --actions_format fast \
#  --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
#  --norm_stats_path ${NORM_STATS_PATH} \
#  --grpo_sample_time 8 \
#  --kl_coeff 0.01


# inference
torchrun --nproc_per_node=${NGPUS} inference/vla/inference_action_navsim_ar_vava.py \
     --emu_hub logs/${EXP_NAME}/checkpoint-4000 \
     --output_dir logs/${EXP_NAME}/checkpoint-4000/json_output \
     --test_data_pkl /mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl
