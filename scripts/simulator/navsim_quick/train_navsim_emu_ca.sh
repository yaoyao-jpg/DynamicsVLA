#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23456
NGPUS=1

DATAPATH='/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl'
EXP_NAME=train_navsim_emu_ca

export PYTHONPATH=$(pwd)
export PYTHONPATH="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/reference/Emu3:$PYTHONPATH"

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=1 \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train/train_moe_ca.py \
    --model_name_or_path /mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/Emu3-Stage1 \
    --model_config_path /mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/moe_fast_video.json \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir logs/${EXP_NAME} \
    --learning_rate 5e-5 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path ${DATAPATH} \
    --freeze_vlm False \
    --max_steps 10000 \
    --dataloader_num_workers 12 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 50 \
    --per_device_train_batch_size 12 \
    --frames 1 \
    --action_frames 8 \
    --action_dim 3 \
    --pre_action_frames 3 \
    --max_position_embeddings 600 \
    --seed 0 \
    --logging_steps 10 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 1 \
    --save_strategy steps \
    --save_steps 5000 \
    --evaluation_strategy steps \
    --eval_steps 400 \
    --per_device_eval_batch_size 4 \
    --eval_accumulation_steps 1 \
    --report_to tensorboard \

## inference
 torchrun --nproc_per_node=${NGPUS} inference/vla/inference_action_navsim_ca.py \
     --emu_hub logs/${EXP_NAME} \
     --output_dir logs/${EXP_NAME}/json_output \
     --test_data_pkl /mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl
