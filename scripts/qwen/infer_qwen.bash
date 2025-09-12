#!/usr/bin/env bash
set -euo pipefail

# One-click inference runner for Qwen-VL VLA
# Configure via env vars or edit defaults below.

# GPUs to use
GPUS=${GPUS:-8}

# Key paths (override via env if needed)
QWEN_HUB=${QWEN_HUB:-/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/qwen25vl-451584}
OUTPUT_DIR=${OUTPUT_DIR:-/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/qwen25vl-451584/json_output}
TEST_PKL=${TEST_PKL:-/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_raw_img_test.pkl}
ACTION_TOKENIZER=${ACTION_TOKENIZER:-/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/fast}
TOKEN_YAML=${TOKEN_YAML:-data/navsim/processed_data/scene_files/scene_filter/navtest.yaml}
NORM_STATS=${NORM_STATS:-/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/normalizer_navsim_trainval/norm_stats.json}

# Inference knobs
CUR_IDX=${CUR_IDX:-3}
FUTURE_NUMS=${FUTURE_NUMS:-8}
ACTION_DIM=${ACTION_DIM:-3}
MODEL_MAX_LEN=${MODEL_MAX_LEN:-1400}
USE_PREV=${USE_PREV:-1}
BF16=${BF16:-1}
SAVE_GT=${SAVE_GT:-1}
# Optional path remap for absolute paths inside dataset
PATH_REPLACE_FROM=${PATH_REPLACE_FROM:-/home/yingyan.li/repo/VLA_Emu_Huawei}
PATH_REPLACE_TO=${PATH_REPLACE_TO:-/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei}
# Optional camera subdir to insert before image basename
IMAGE_CAM_SUBDIR=${IMAGE_CAM_SUBDIR:-CAM_F0}

mkdir -p "${OUTPUT_DIR}"

CMD=(
  torchrun --nproc_per_node="${GPUS}" inference/qwen/infer_qwen_vla.py \
    --qwen_hub "${QWEN_HUB}" \
    --output_dir "${OUTPUT_DIR}" \
    --test_data_pkl "${TEST_PKL}" \
    --action_tokenizer_path "${ACTION_TOKENIZER}" \
    --token_yaml "${TOKEN_YAML}" \
    --norm_stats_path "${NORM_STATS}" \
    --cur_frame_idx "${CUR_IDX}" \
    --future_nums "${FUTURE_NUMS}" \
    --action_dim "${ACTION_DIM}" \
    --model_max_length "${MODEL_MAX_LEN}" \
    --path_replace_from "${PATH_REPLACE_FROM}" \
    --path_replace_to "${PATH_REPLACE_TO}" \
    --image_cam_subdir "${IMAGE_CAM_SUBDIR}"
)

if [[ "${USE_PREV}" == "1" ]]; then
  CMD+=(--use_previous_actions)
fi
if [[ "${BF16}" == "1" ]]; then
  CMD+=(--bf16)
fi
if [[ "${SAVE_GT}" == "1" ]]; then
  CMD+=(--save_gt)
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
