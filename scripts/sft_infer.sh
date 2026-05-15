#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"
export TOKENIZERS_PARALLELISM=false
if [ -n "${PYTHONPATH:-}" ]; then
  export PYTHONPATH="$REPO_ROOT:$PYTHONPATH"
else
  export PYTHONPATH="$REPO_ROOT"
fi

MODEL_PATH=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/logs/qwen25vl_3b_lat
IMAGE_PROCESSOR=$MODEL_PATH
OUTPUT_DIR=$MODEL_PATH/json_output

TEST_DATA_PATH=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl
ACTION_TOKENIZER_PATH=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/pretrained_models/fast
TOKEN_YAML=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/data/navsim/processed_data/scene_files/scene_filter/navtest.yaml
NORM_STATS_PATH=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/configs/normalizer_navsim_trainval/norm_stats.json
RAW_IMG_ROOT=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/data/navsim/sensor_blobs/test
PATH_REPLACE_FROM=/mnt/vdb1/yingyan.li/repo/VLA
PATH_REPLACE_TO=/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen
IMAGE_CAM_SUBDIR=CAM_F0

CUR_FRAME_IDX=3
FUTURE_NUMS=8
ACTION_DIM=3
MODEL_MAX_LENGTH=1400

mkdir -p "$OUTPUT_DIR"

torchrun \
  --nproc_per_node 8 \
  --master_addr 127.0.0.1 \
  --master_port 23450 \
  inference/qwen/navsim/infer_qwen_vla_2va_bev_lat_query.py \
  --qwen_hub "$MODEL_PATH" \
  --image_processor "$IMAGE_PROCESSOR" \
  --output_dir "$OUTPUT_DIR" \
  --test_data_pkl "$TEST_DATA_PATH" \
  --action_tokenizer_path "$ACTION_TOKENIZER_PATH" \
  --token_yaml "$TOKEN_YAML" \
  --norm_stats_path "$NORM_STATS_PATH" \
  --cur_frame_idx "$CUR_FRAME_IDX" \
  --future_nums "$FUTURE_NUMS" \
  --action_dim "$ACTION_DIM" \
  --model_max_length "$MODEL_MAX_LENGTH" \
  --path_replace_from "$PATH_REPLACE_FROM" \
  --path_replace_to "$PATH_REPLACE_TO" \
  --image_cam_subdir "$IMAGE_CAM_SUBDIR" \
  --raw_img_root "$RAW_IMG_ROOT" \
  --use_previous_actions \
  --bf16 \
  --save_gt
