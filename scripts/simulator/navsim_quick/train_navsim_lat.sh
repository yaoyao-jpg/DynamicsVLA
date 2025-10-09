#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23457
NGPUS=8

DATAPATH='/sda1/shuyao_shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_100sample.pkl'
EXP_NAME=train_navsim_lat_vqvae_debug

export PYTHONPATH=$(pwd)
export PYTHONPATH="/sda1/shuyao_shang/VLA_Emu_Huawei/reference/Emu3:$PYTHONPATH"

torchrun \
   --nproc_per_node=${NGPUS} \
   --nnodes=1 \
   --node_rank=${RANK} \
   --master_addr=${MASTER_ADDR} \
   --master_port=${MASTER_PORT} \
   train/train_lat.py \
   --model_name_or_path /sda1/shuyao_shang/VLA_Emu_Huawei/logs/train_nuplan_6va_v0.2_multi_node \
   --model_config_path /sda1/shuyao_shang/VLA_Emu_Huawei/configs/moe_fast_video.json \
   --deepspeed scripts/sft/zero3_offload.json \
   --output_dir logs/${EXP_NAME} \
   --learning_rate 1e-4 \
   --weight_decay 0.1 \
   --max_grad_norm 5.0 \
   --adam_beta1 0.9 \
   --adam_beta2 0.95 \
   --adam_epsilon 1e-6 \
   --bf16 True \
   --tf32 True \
   --data_path ${DATAPATH} \
   --max_steps 10000 \
   --dataloader_num_workers 12 \
   --lr_scheduler_type cosine \
   --warmup_steps 50 \
   --per_device_train_batch_size 6 \
   --frames 1 \
   --max_position_embeddings 1500 \
   --seed 0 \
   --logging_steps 5 \
   --gradient_checkpointing True \
   --gradient_accumulation_steps 1 \
   --save_strategy steps \
   --save_steps 5000 \
   --evaluation_strategy steps \
   --eval_steps 400 \
   --per_device_eval_batch_size 4 \
   --eval_accumulation_steps 1 \
   --driving True \
   --report_to tensorboard \

# Note: No inference stage here, as requested.
