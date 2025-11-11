export PYTHONPATH=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/inference/navsim/navsim:$PYTHONPATH
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=/mnt/vdb1/yingyan.li/navsim/cache/test_cache/metric_cache

exp_name=train_navsim_ar_dyn_lat_vava_10k

/mnt/vdb1/yingyan.li/anaconda3/envs/navsim/bin/python inference/navsim/navsim/navsim/planning/script/run_pdm_score.py \
  train_test_split=$TRAIN_TEST_SPLIT \
  agent=emu_vla_agent \
  agent.experiment_path=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_ar_dyn_lat_vava_10k/json_output \
  experiment_name=$exp_name \
  metric_cache_path=$CACHE_PATH