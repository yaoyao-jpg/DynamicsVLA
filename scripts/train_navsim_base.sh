#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23456

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl"
ACTION_TOKENIZER_PATH="${DATA_DIR}/pretrained_models/fast"
EXP_NAME=train_navsim_base_vava_4k

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"

torchrun \
   --nproc_per_node=${NGPUS} \
   --nnodes=1 \
   --node_rank=${RANK} \
   --master_addr=${MASTER_ADDR} \
   --master_port=${MASTER_PORT} \
   train/train_base.py \
   --model_name_or_path ${DATA_DIR}/logs/train_nuplan_6va_v0.2_multi_node \
   --model_config_path ${CODE_DIR}/configs/moe_fast_video.json \
   --actions_format fast \
   --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
   --deepspeed scripts/sft/zero3.json \
   --output_dir logs/${EXP_NAME} \
   --learning_rate 5e-5 \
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
   --freeze_vlm False \
   --max_steps 4000 \
   --dataloader_num_workers 12 \
   --lr_scheduler_type cosine_with_min_lr \
   --warmup_steps 100 \
   --per_device_train_batch_size 6 \
   --frames 1 \
   --action_frames 8 \
   --max_position_embeddings 1400 \
   --seed 0 \
   --logging_steps 5 \
   --gradient_checkpointing True \
   --gradient_accumulation_steps 1 \
   --save_strategy no \
   --save_steps 50000000 \
   --eval_strategy no \
   --apply_loss_on_only_vision True \
   --apply_loss_on_only_action False \
   --actions True \
   --use_gripper False \
   --driving True \
   --evaluation_strategy steps \
   --eval_steps 500 \
   --per_device_eval_batch_size 4 \
   --eval_accumulation_steps 1 \
   --use_previous_actions True \
   --action_dim 3 \
   --action_loss_weight 1.0 \
   --report_to tensorboard \
   --resolution 18,32 \
   --action_hz 2 \
   --pre_action_frames 3 \
   --va_pair_num 6 \
   --data_type nuplan_6va \
   --vq_root ${VQ_ROOT} \


# inference
 torchrun --nproc_per_node=${NGPUS} inference/inference_navsim_ar_vava.py \
      --emu_hub logs/${EXP_NAME} \
      --output_dir logs/${EXP_NAME}/json_output \
      --test_data_pkl ${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl \
