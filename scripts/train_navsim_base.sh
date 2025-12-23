#!/usr/bin/env bash

WORLD_SIZE=1
RANK=0
MASTER_ADDR=127.0.0.1
MASTER_PORT=23501

NGPUS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

use_l40=False

if [ "$use_l40" == "True" ]; then
  CODE_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/sda1/shuyao_shang/VLA_Emu_Huawei'
  CACHE_PATH=/sda1/shuyao_shang/navsim_workspace/exp/metric_cache_v1
  CODE_PATH=/sda1/shuyao_shang/VLA_Emu_Huawei
  PYTHON_NAVSIM_PATH=/sda1/shuyao_shang/miniconda3/envs/navsim/bin/python
else
  CODE_DIR='/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei'
  DATA_DIR='/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei'
  CACHE_PATH=/mnt/vdb1/yingyan.li/navsim/cache/test_cache/metric_cache
  CODE_PATH=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei
  PYTHON_NAVSIM_PATH=/mnt/vdb1/yingyan.li/anaconda3/envs/navsim/bin/python
fi


DATAPATH="${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl"
ACTION_TOKENIZER_PATH="${DATA_DIR}/pretrained_models/fast"

use_fut_num=2

num_latent_tokens=8
dyna_latent_size=128

EXP_NAME=train_navsim_base_2dyna_${use_fut_num}s_size_${dyna_latent_size}_num_${num_latent_tokens}_w_bev_reg_w_dual_query
DATA_TYPE=navsim_2dyna_query

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"
export PYTHONPATH=${CODE_DIR}/inference/navsim/navsim:$PYTHONPATH

#torchrun \
#    --nproc_per_node=${NGPUS} \
#    --nnodes=1 \
#    --node_rank=${RANK} \
#    --master_addr=${MASTER_ADDR} \
#    --master_port=${MASTER_PORT} \
#    train/train_base.py \
#    --model_name_or_path ${DATA_DIR}/logs/train_nuplan_6va_v0.2_multi_node \
#    --model_config_path ${CODE_DIR}/configs/base_fast_video.json \
#    --data_type ${DATA_TYPE} \
#    --num_latent_tokens ${num_latent_tokens} \
#    --use_fut_num ${use_fut_num} \
#    --actions_format fast \
#    --action_tokenizer_path ${ACTION_TOKENIZER_PATH} \
#    --deepspeed scripts/sft/zero3.json \
#    --output_dir logs/${EXP_NAME} \
#    --learning_rate 8e-5 \
#    --null_prompt_prob 0.15 \
#    --weight_decay 0.1 \
#    --min_learning_rate 1e-6 \
#    --max_grad_norm 5.0 \
#    --adam_beta1 0.9 \
#    --adam_beta2 0.95 \
#    --adam_epsilon 1e-6 \
#    --bf16 True \
#    --tf32 True \
#    --data_path ${DATAPATH} \
#    --max_steps 4300 \
#    --dataloader_num_workers 12 \
#    --lr_scheduler_type cosine_with_min_lr \
#    --warmup_steps 100 \
#    --per_device_train_batch_size 6 \
#    --frames 1 \
#    --action_frames 8 \
#    --max_position_embeddings 1500 \
#    --seed 42 \
#    --logging_steps 10 \
#    --gradient_checkpointing True \
#    --gradient_accumulation_steps 1 \
#    --save_strategy no \
#    --save_steps 20000000 \
#    --apply_loss_on_only_vision True \
#    --apply_loss_on_only_action False \
#    --actions True \
#    --use_gripper False \
#    --driving True \
#    --eval_strategy no \
#    --eval_steps 40000000 \
#    --per_device_eval_batch_size 4 \
#    --eval_accumulation_steps 1 \
#    --use_previous_actions True \
#    --report_to tensorboard \


 # inference
  torchrun --nproc_per_node=${NGPUS} \
       --master_port=${MASTER_PORT} \
       --master_addr=${MASTER_ADDR} \
       inference/inference_navsim_base_vava.py \
       --emu_hub logs/${EXP_NAME} \
       --output_dir logs/${EXP_NAME}/json_output \
       --train_meta_pkl ${DATA_DIR}/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl \
       --data_type ${DATA_TYPE} \
       --num_latent_tokens ${num_latent_tokens} \
       --use_fut_num ${use_fut_num} \
       --dyna_latent_size ${dyna_latent_size} \


 # NAVSIM metric
 ${PYTHON_NAVSIM_PATH} inference/navsim/navsim/navsim/planning/script/run_pdm_score.py \
   train_test_split=navtest \
   agent=emu_vla_agent \
   agent.experiment_path=${CODE_PATH}/logs/${EXP_NAME}/json_output \
   experiment_name=${EXP_NAME} \
   metric_cache_path=$CACHE_PATH
