use_l40=False
export HYDRA_FULL_ERROR=1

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

export PYTHONPATH=$(pwd)
export PYTHONPATH="${CODE_DIR}/reference/Emu3:$PYTHONPATH"
export PYTHONPATH=${CODE_DIR}/inference/navsim/navsim:$PYTHONPATH

${PYTHON_NAVSIM_PATH} inference/navsim/navsim/navsim/planning/script/run_pdm_score_for_BEV_npy.py \
  train_test_split=navtrain \
  experiment_name=GenBEV \
  agent=emu_vla_agent \
  agent.experiment_path=${CODE_PATH}/logs/${EXP_NAME}/json_output \
  metric_cache_path=$CACHE_PATH \
  +bev_output_dir=/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/BEV_maps
