#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23456
NGPUS=8

<<<<<<< HEAD
DATAPATH='/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/meta/navsim_emu_vla_trainval.pkl'
ACTION_TOKENIZER_PATH="/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/pretrained_models/fast"
EXP_NAME=navsim_774_min_lr1e5

export PYTHONPATH=$(pwd)
export PYTHONPATH="/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/reference/Emu3:$PYTHONPATH"
=======
DATAPATH='/mnt/vdb1/yingyan.li/repo/OmniSim/data/navsim/processed_data/meta/navsim_emu_vla_trainval.pkl'
ACTION_TOKENIZER_PATH="/mnt/vdb1/yingyan.li/repo/OmniSim/pretrained_models/fast"
EXP_NAME=navsim_774_previous_action_at_last

export PYTHONPATH=$(pwd)
export PYTHONPATH="/mnt/vdb1/yingyan.li/repo/OmniSim/reference/Emu3:$PYTHONPATH"
>>>>>>> origin_gitee/main

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=1 \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train/train_moe.py \
<<<<<<< HEAD
    --model_name_or_path /mnt/nvme0n1p1/yingyan.li/repo/OmniSim/pretrained_models/Emu3-Stage1 \
    --model_config_path /mnt/nvme0n1p1/yingyan.li/repo/OmniSim/configs/moe_fast_video.json \
=======
    --model_name_or_path /mnt/vdb1/yingyan.li/repo/OmniSim/pretrained_models/Emu3-Stage1 \
    --model_config_path /mnt/vdb1/yingyan.li/repo/OmniSim/configs/moe_fast_video.json \
>>>>>>> origin_gitee/main
    --actions_format fast \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir logs/${EXP_NAME} \
    --learning_rate 2e-4 \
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
    --max_steps 4000 \
    --dataloader_num_workers 12 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 50 \
    --per_device_train_batch_size 6 \
    --frames 1 \
    --action_frames 8 \
    --max_position_embeddings 2500 \
    --seed 42 \
    --logging_steps 10 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 1 \
    --save_strategy steps \
    --save_steps 6000 \
    --eval_strategy no \
    --apply_loss_on_only_vision True \
    --apply_loss_on_only_action False \
    --actions True \
    --use_gripper False \
    --driving True \
    --evaluation_strategy steps \
    --eval_steps 400 \
    --per_device_eval_batch_size 4 \
    --eval_accumulation_steps 1 \
    --use_previous_actions True \
    --report_to wandb tensorboard \

# inference
torchrun --nproc_per_node=${NGPUS} inference/vla/inference_action_navsim_with_previous_action.py \
    --emu_hub logs/${EXP_NAME} \
    --output_dir logs/${EXP_NAME}/json_output \
    --train_meta_pkl /mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/meta/navsim_emu_vla_test.pkl
