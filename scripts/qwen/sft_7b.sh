#!/bin/bash

# Distributed training configuration
NPROC_PER_NODE=${NPROC_PER_NODE:-$(nvidia-smi --list-gpus | wc -l)}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

# DeepSpeed configuration
deepspeed=./scripts/qwen/deepseed/zero3.json

# Model configuration
llm=pretrained_models/qwen2.5-vl/Qwen/Qwen2.5-VL-7B-Instruct  # Using HuggingFace model ID
max_pixels=147456

# Training hyperparameters
lr=2e-4
batch_size=6
grad_accum_steps=1
max_steps=4000

# Training entry point
entry_file=train/train_qwen_vla.py

# Dataset configuration (replace with public dataset names)
data_path=data/navsim/processed_data/meta/navsim_emu_vla_raw_img_trainval.pkl

# Output configuration
run_name="qwen25vl_fast_${max_pixels}_${max_steps}"
output_dir=./logs/${run_name}

# Training arguments
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path "${llm}" \
    --tune_mm_vision False \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --bf16 \
    --tf32 True \
    --output_dir ${output_dir} \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size ${batch_size} \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --eval_strategy no \
    --save_strategy "steps" \
    --save_steps 2000 \
    --save_total_limit 1 \
    --learning_rate ${lr} \
    --weight_decay 0.1 \
    --warmup_steps 50 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --model_max_length 8192 \
    --max_pixels ${max_pixels} \
    --gradient_checkpointing True \
    --dataloader_num_workers 12 \
    --max_steps ${max_steps} \
    --eval_accumulation_steps 1 \
    --seed 42 \
    --run_name ${run_name} \
    --report_to wandb \
    --use_actions True \
    --actions_format fast \
    --action_tokenizer_path pretrained_models/fast \
    --action_dim 3 \
    --use_previous_actions True \
    --cur_frame_idx 3 \
    --future_nums 8 \
    --data_path ${data_path} \

"

# Launch training
torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}