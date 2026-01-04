#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23457

# 设置GPU
NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_token.pkl"
BEV_ROOT="${DATA_DIR}/data/navsim/BEV_maps"
EXP_NAME=train_navsim_lat_200k_size_128_num_8_w_bev_reg_dual_codebook
DATA_TYPE=image

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"

torchrun \
  --nproc_per_node=${NGPUS} \
  --nnodes=1 \
  --node_rank=${RANK} \
  --master_addr=${MASTER_ADDR} \
  --master_port=${MASTER_PORT} \
  train/train_lat.py \
  --model_name_or_path ${DATA_DIR}/logs/train_nuplan_6va_v0.2_multi_node \
  --model_config_path ${CODE_DIR}/configs/lat_fast_video_raw_image.json \
  --bev_model_config_path ${CODE_DIR}/configs/lat_fast_video_raw_bev.json \
  --output_dir logs/${EXP_NAME} \
  --learning_rate 1e-4 \
  --weight_decay 0.1 \
  --max_grad_norm 5.0 \
  --adam_beta1 0.9 \
  --adam_beta2 0.95 \
  --adam_epsilon 1e-6 \
  --bf16 True \
  --tf32 True \
  --data_path ${DATAPATH} \
  --data_type ${DATA_TYPE} \
  --bev_root ${BEV_ROOT} \
  --max_steps 200000 \
  --dataloader_num_workers 12 \
  --lr_scheduler_type cosine \
  --warmup_steps 1000 \
  --per_device_train_batch_size 64 \
  --frames 1 \
  --max_position_embeddings 1500 \
  --seed 0 \
  --logging_steps 100 \
  --gradient_checkpointing False \
  --gradient_accumulation_steps 1 \
  --save_strategy no \
  --save_steps 50000 \
  --eval_strategy steps \
  --eval_steps 5000 \
  --per_device_eval_batch_size 4 \
  --eval_accumulation_steps 1 \
  --driving True \
  --report_to tensorboard \
  --ddp_find_unused_parameters false \

# 生成pickle
NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

LAT_PATH=${CODE_DIR}/logs/${EXP_NAME}
IMAGES_ROOT=/mnt/vdb1/weisong.liu/data/nuplan/images

INPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_token.pkl
OUTPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg_dual_codebook.pkl

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_navsim_pickle_gen_4s.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --lat-path "${LAT_PATH}" \
  --images-root "${IMAGES_ROOT}" \
  --device cuda

INPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_token.pkl
OUTPUT=${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg_dual_codebook.pkl

torchrun --nproc_per_node=${NGPUS} \
  tools/pickle_gen/dyn_lat_navsim_pickle_gen_4s.py \
  --input "${INPUT}" \
  --output "${OUTPUT}" \
  --lat-path "${LAT_PATH}" \
  --images-root "${IMAGES_ROOT}" \
  --device cuda

# Inference

#if [ "$DATA_TYPE" == "bev" ]; then
#   python inference/inference_lat_bev.py \
#     --model_dir logs/${EXP_NAME} \
#     --test_data_pkl ${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_token.pkl \
#     --output_dir logs/${EXP_NAME}/vis_recon_test \
#     --bev_root ${BEV_ROOT} \
#     --bev_future_offset 2 \
#     --bev_num_classes 7 \
#  #   --force_vq_codes "117,0,46,24,12,13,40,23" \
#  #   --test_performance \
#else
#  python inference/inference_lat_bev.py \
#     --model_dir logs/${EXP_NAME} \
#     --test_data_pkl ${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_token.pkl \
#     --output_dir logs/${EXP_NAME}/vis_recon_test \
#     --use_bev \
#     --bev_root ${BEV_ROOT} \
#     --bev_model_config_path ${CODE_DIR}/configs/lat_fast_video_raw_bev.json \
#     --bev_future_offset 2 \
#     --bev_num_classes 7 \
#     --split_by_direction \
#  #   --force_vq_codes "117,0,46,24,12,13,40,23" \
#  #   --test_performance \
#fi



