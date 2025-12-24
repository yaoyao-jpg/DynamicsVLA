#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23522

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

use_l40=False

if [ "$use_l40" == "True" ]; then
  CODE_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
  METRIC_CACHE_ROOT=/sda1/shuyao_shang/navsim_workspace/exp/metric_cache_trainval
else
  CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'
  METRIC_CACHE_ROOT=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/metric_cache/trainval
fi

DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg_w_token_filter_case.pkl"
ACTION_TOKENIZER_PATH="${DATA_DIR}/pretrained_models/fast"
NORM_STATS_PATH="${CODE_DIR}/configs/normalizer_navsim_trainval/norm_stats.json"

EXP_NAME=train_navsim_base_grpo_debug
DATA_TYPE=navsim_2dyna_query

use_fut_num=2
num_latent_tokens=8
dyna_latent_size=128
max_completion_length=$((num_latent_tokens * use_fut_num + 15 + 3))

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"
export PYTHONPATH=${CODE_DIR}/inference/navsim/navsim:$PYTHONPATH

torchrun \
    --nproc_per_node=${NGPUS} \
    --nnodes=1 \
    --node_rank=${RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    train/train_base_grpo.py \
    --model_name_or_path ${CODE_DIR}/logs/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query \
    --model_config_path ${CODE_DIR}/configs/base_fast_video.json \
    --data_type ${DATA_TYPE} \
    --num_latent_tokens ${num_latent_tokens} \
    --use_fut_num ${use_fut_num} \
    --dyna_latent_size ${dyna_latent_size} \
    --actions True \
    --actions_format fast \
    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
    --use_previous_actions True \
    --deepspeed scripts/sft/zero3_offload.json \
    --output_dir logs/${EXP_NAME} \
    --learning_rate 5e-6 \
    --null_prompt_prob 0.15 \
    --weight_decay 0.1 \
    --min_learning_rate 1e-8 \
    --max_grad_norm 0.5 \
    --adam_beta1 0.9 \
    --adam_beta2 0.999 \
    --adam_epsilon 1e-6 \
    --bf16 True \
    --tf32 True \
    --data_path ${DATAPATH} \
    --norm_stats_path ${NORM_STATS_PATH} \
    --metric_cache_root ${METRIC_CACHE_ROOT} \
    --max_steps 4000 \
    --dataloader_num_workers 0 \
    --lr_scheduler_type cosine_with_min_lr \
    --warmup_steps 500 \
    --per_device_train_batch_size 2 \
    --frames 1 \
    --action_frames 8 \
    --max_position_embeddings 1800 \
    --logging_steps 10 \
    --gradient_checkpointing True \
    --gradient_accumulation_steps 6 \
    --save_strategy no \
    --report_to tensorboard \
    --num_generations 8 \
    --max_completion_length ${max_completion_length} \
    --beta 0.01 \
    --use_vllm False



## inference
#torchrun --nproc_per_node=${NGPUS} \
#     --master_port=${MASTER_PORT} \
#     --master_addr=${MASTER_ADDR} \
#     inference/inference_navsim_base_vava.py \
#     --emu_hub logs/${EXP_NAME} \
#     --output_dir logs/${EXP_NAME}/json_output \
#     --train_meta_pkl ${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl \
#     --data_type ${DATA_TYPE} \
#     --num_latent_tokens ${num_latent_tokens} \
#     --use_fut_num ${use_fut_num} \
#     --dyna_latent_size ${dyna_latent_size} \
#
#
# # NAVSIM metric
#/mnt/vdb1/yingyan.li/anaconda3/envs/navsim/bin/python inference/navsim/navsim/navsim/planning/script/run_pdm_score.py \
#   train_test_split=navtest \
#   agent=emu_vla_agent \
#   agent.experiment_path=${CODE_DIR}/logs/${EXP_NAME}/json_output \
#   experiment_name=${EXP_NAME} \
#   metric_cache_path=/mnt/vdb1/yingyan.li/navsim/cache/test_cache/metric_cache
