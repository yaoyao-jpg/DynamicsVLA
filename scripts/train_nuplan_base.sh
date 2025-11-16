NGPUS=8

REPO_ROOT="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei"
DATA_ROOT="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei"

DATAPATH="${DATA_ROOT}/data/nuplan/processed_data/meta/nuplan_processed_data_w_lat.pkl"
VQ_ROOT="${DATA_ROOT}/data/nuplan/processed_data/vq_codes_low_res_corrected_merge"
ACTION_TOKENIZER_PATH="${DATA_ROOT}/pretrained_models/fast"
NORMALIZER_PATH="${DATA_ROOT}/configs/normalizer_nuplan"
MODEL_PATH="${DATA_ROOT}/pretrained_models/Emu3-Stage1"

CONFIG_PATH="${REPO_ROOT}/configs/base_fast_video.json"
DEEPSPEED_CONFIG="${REPO_ROOT}/scripts/sft/zero3_offload.json"

echo "Repository root: $REPO_ROOT"

# Check data paths
echo "Checking data paths..."
if [ -d "$DATAPATH" ]; then
    echo "Data directory: OK"
else
    echo "Data directory: NOT FOUND - $DATAPATH"
fi

if [ -d "$ACTION_TOKENIZER_PATH" ]; then
    echo "Action tokenizer: OK"
else
    echo "Action tokenizer: NOT FOUND - $ACTION_TOKENIZER_PATH"
fi

if [ -d "$NORMALIZER_PATH" ]; then
    echo "Normalizer config: OK"
else
    echo "Normalizer config: NOT FOUND - $NORMALIZER_PATH"
fi

if [ -d "$VQ_ROOT" ]; then
    echo "VQ codes directory: OK"
else
    echo "VQ codes directory: NOT FOUND - $VQ_ROOT"
fi

if [ -d "$MODEL_PATH" ]; then
    echo "Model path: OK"
else
    echo "Model path: NOT FOUND - $MODEL_PATH"
fi

if [ -f "$CONFIG_PATH" ]; then
    echo "Config file: OK"
else
    echo "Config file: NOT FOUND - $CONFIG_PATH"
fi

if [ -f "$DEEPSPEED_CONFIG" ]; then
    echo "DeepSpeed config: OK"
else
    echo "DeepSpeed config: NOT FOUND - $DEEPSPEED_CONFIG"
fi


# 设置Python路径
export PYTHONPATH=$REPO_ROOT
export PYTHONPATH="${REPO_ROOT}/reference/Emu3:$PYTHONPATH"

EXP_NAME=train_nuplan_6vda

torchrun \
    --nproc_per_node=${NGPUS} \
    train/train_base.py \
    --model_name_or_path ${MODEL_PATH} \
    --model_config_path ${CONFIG_PATH} \
    --actions_format fast \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --deepspeed ${DEEPSPEED_CONFIG} \
    --attn_type fa2 \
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
    --data_type nuplan_6vda \
    --vq_root ${VQ_ROOT} \
    --max_steps 8000 \
    --dataloader_num_workers 16 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 400 \
    --per_device_train_batch_size 4 \
    --frames 1 \
    --action_frames 8 \
    --max_position_embeddings 3700 \
    --seed 42 \
    --logging_steps 5 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 3 \
    --save_strategy no \
    --save_steps 4000000 \
    --save_only_model False \
    --eval_strategy no \
    --apply_loss_on_only_vision True \
    --apply_loss_on_only_action False \
    --actions True \
    --use_gripper False \
    --driving True \
    --evaluation_strategy no \
    --eval_steps 4050 \
    --per_device_eval_batch_size 4 \
    --eval_accumulation_steps 1 \
    --use_previous_actions True \
    --resolution 18,32 \
    --action_hz 2 \
    --pre_action_frames 3 \
    --va_pair_num 6 \
    --report_to tensorboard \

echo "Training completed"
