#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"
export TOKENIZERS_PARALLELISM=false
if [ -n "${PYTHONPATH:-}" ]; then
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/inference/navsim/navsim:$PYTHONPATH"
else
  export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/inference/navsim/navsim"
fi

DEEPSPEED_CONFIG=./reference/Qwen2.5-VL/qwen-vl-finetune/scripts/zero2.json
MODEL_PATH=./pretrained_models/Qwen2.5-VL-7B-Instruct
REFERENCE_CONFIG_PATH=./pretrained_models/Qwen2.5-VL-7B-Instruct
ACTION_TOKENIZER_PATH=./pretrained_models/fast

TRAIN_DATA_PATH=./data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl
TRAIN_DATA_ROOT=./data/nuplan/images
NORM_STATS_PATH=./configs/normalizer_navsim_trainval/norm_stats.json
METRIC_CACHE_ROOT=./data/navsim/metric_cache/train

RUN_NAME=qwen25vl_fast_7b_lat_grpo
OUTPUT_DIR=./logs/$RUN_NAME

PER_DEVICE_TRAIN_BATCH_SIZE=24
GRAD_ACCUM_STEPS=1
LEARNING_RATE=1e-6
MIN_LEARNING_RATE=1e-7
MAX_STEPS=4000
SAVE_STEPS=500
SAVE_TOTAL_LIMIT=10
MODEL_MAX_LENGTH=8192
MAX_PIXELS=147456
NUM_WORKERS=8
SEED=42

CUR_FRAME_IDX=3
FUTURE_NUMS=8
ACTION_DIM=3
USE_PREVIOUS_ACTIONS=True
MAX_ACTION_TOKENS=15
NUM_GENERATIONS=8
GRPO_BETA=0.001
USE_VLLM=False

torchrun \
  --nproc_per_node 8 \
  --master_addr 127.0.0.1 \
  --master_port 23450 \
  train/train_qwen_vla_grpo.py \
  --deepspeed "$DEEPSPEED_CONFIG" \
  --model_name_or_path "$MODEL_PATH" \
  --tune_mm_vision True \
  --tune_mm_mlp True \
  --tune_mm_llm True \
  --dataset_type navsim2va_lat \
  --model_type qwen2.5vl \
  --data_root "$TRAIN_DATA_ROOT" \
  --bf16 True \
  --tf32 True \
  --output_dir "$OUTPUT_DIR" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRAD_ACCUM_STEPS" \
  --eval_strategy no \
  --save_strategy steps \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --save_on_each_node True \
  --learning_rate "$LEARNING_RATE" \
  --min_learning_rate "$MIN_LEARNING_RATE" \
  --weight_decay 1e-3 \
  --warmup_steps 200 \
  --max_grad_norm 1.0 \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --adam_epsilon 1e-6 \
  --lr_scheduler_type cosine_with_min_lr \
  --logging_steps 10 \
  --model_max_length "$MODEL_MAX_LENGTH" \
  --max_pixels "$MAX_PIXELS" \
  --gradient_checkpointing True \
  --dataloader_num_workers "$NUM_WORKERS" \
  --max_steps "$MAX_STEPS" \
  --seed "$SEED" \
  --run_name "$RUN_NAME" \
  --report_to tensorboard \
  --use_actions True \
  --actions_format fast \
  --action_tokenizer_path "$ACTION_TOKENIZER_PATH" \
  --action_dim "$ACTION_DIM" \
  --use_previous_actions "$USE_PREVIOUS_ACTIONS" \
  --cur_frame_idx "$CUR_FRAME_IDX" \
  --future_nums "$FUTURE_NUMS" \
  --data_path "$TRAIN_DATA_PATH" \
  --norm_stats_path "$NORM_STATS_PATH" \
  --metric_cache_root "$METRIC_CACHE_ROOT" \
  --max_action_tokens "$MAX_ACTION_TOKENS" \
  --num_generations "$NUM_GENERATIONS" \
  --beta "$GRPO_BETA" \
  --use_vllm "$USE_VLLM"

if [[ -f "$REFERENCE_CONFIG_PATH" ]]; then
  for ckpt in "$OUTPUT_DIR"/checkpoint-*; do
    [[ -d "$ckpt" ]] || continue
    cp -f "$REFERENCE_CONFIG_PATH" "$ckpt/config.json"
  done
fi
