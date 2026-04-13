#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23457

# set GPU
NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Update these paths before running, or override them via environment variables.
CODE_DIR="${CODE_DIR:-/the/path/to/DynamicsVLA}"
DATA_DIR="${DATA_DIR:-/the/path/to/DynamicsVLA}"
PRETRAINED_ROOT="${PRETRAINED_ROOT:-${DATA_DIR}/pretrained_models}"
LOG_ROOT="${LOG_ROOT:-${CODE_DIR}/logs}"
IMAGES_ROOT="${IMAGES_ROOT:-${DATA_DIR}/data/nuplan/images}"

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_token.pkl"
BEV_ROOT="${DATA_DIR}/data/navsim/BEV_maps"
DRIVEVLA_W0_PATH="${PRETRAINED_ROOT}/train_nuplan_6va_v0.2_multi_node"
EXP_NAME=train_navsim_lat_200k_size_128_num_8_w_bev_reg

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"

torchrun \
  --nproc_per_node=${NGPUS} \
  --nnodes=1 \
  --node_rank=${RANK} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  train/train_lat.py \
  --model_name_or_path ${DRIVEVLA_W0_PATH} \
  --model_config_path ${CODE_DIR}/configs/lat_fast_video_raw_image.json \
  --bev_model_config_path ${CODE_DIR}/configs/lat_fast_video_raw_bev.json \
  --output_dir ${LOG_ROOT}/${EXP_NAME} \
  --learning_rate 1e-4 \
  --weight_decay 0.1 \
  --max_grad_norm 5.0 \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --adam_epsilon 1e-6 \
  --bf16 True \
  --tf32 True \
  --data_path ${DATAPATH} \
  --raw_image_root ${IMAGES_ROOT} \
  --bev_root ${BEV_ROOT} \
  --max_steps 200000 \
  --dataloader_num_workers 12 \
  --lr_scheduler_type cosine \
  --warmup_steps 1000 \
  --per_device_train_batch_size 32 \
  --max_position_embeddings 1500 \
  --seed 0 \
  --logging_steps 100 \
  --gradient_checkpointing False \
  --gradient_accumulation_steps 1 \
  --save_strategy no \
  --eval_strategy steps \
  --eval_steps 5000 \
  --per_device_eval_batch_size 4 \
  --report_to tensorboard \
  --ddp_find_unused_parameters false \

# Generate pickles
NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

LAT_PATH=${LOG_ROOT}/${EXP_NAME}

INPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_token.pkl
OUTPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_navsim_pickle_gen_4s.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --lat-path "${LAT_PATH}" \
  --images-root "${IMAGES_ROOT}"

INPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_token.pkl
OUTPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_navsim_pickle_gen_4s.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --lat-path "${LAT_PATH}" \
  --images-root "${IMAGES_ROOT}"
