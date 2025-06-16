WORLD_SIZE=${WORLD_SIZE:-1}
RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-23456}
NGPUS=8

DATAPATH='/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/modified_libero_rlds/processed_data/meta/libero_all_norm.pkl'
ACTION_TOKENIZER_PATH="/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/pretrained_models/fast"
EXP_NAME="WORLD_MODEL_VLA_SIMULATOR_LIBERO_IMG_GRIPPER_SPATIAL_DEBUG"

export PYTHONPATH=$(pwd)
export PYTHONPATH=/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/reference/Emu3:$PYTHONPATH

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=1 \
    --node_rank=${RANK} \
    train/train_moe.py \
    --model_name_or_path /mnt/nvme0n1p1/yingyan.li/repo/OmniSim/pretrained_models/Emu3-Stage1 \
    --model_config_path /mnt/nvme0n1p1/yingyan.li/repo/OmniSim/configs/moe_fast_video.json \
    --actions_format "fast" \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir "logs/"${EXP_NAME} \
    --learning_rate 8e-5 \
    --null_prompt_prob 0.15 \
    --weight_decay 0.1 \
    --min_learning_rate 5e-6 \
    --max_grad_norm 5.0 \
    --adam_beta1 0.9 \
    --adam_beta2 0.95 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path ${DATAPATH} \
    --max_steps 8000 \
    --dataloader_num_workers 16 \
    --lr_scheduler_type "cosine_with_min_lr" \
    --warmup_steps 50 \
    --per_device_train_batch_size 6 \
    --frames 1 \
    --action_frames 10 \
    --max_position_embeddings 1600 \
    --seed 42 \
    --logging_steps 10 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 2 \
    --save_strategy steps \
    --save_steps 2000 \
    --eval_strategy no \
    --apply_loss_on_only_vision False \
    --apply_loss_on_only_action True \
    --actions True \
    --use_gripper True \
<<<<<<< HEAD
=======
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
>>>>>>> origin/main
    --report_to wandb tensorboard \



    # --model_name_or_path /mnt/nvme0n1p1/yingyan.li/repo/OmniSim/logs/ckpts/WORLD_MODEL_POSTTRAIN_VIDEO \