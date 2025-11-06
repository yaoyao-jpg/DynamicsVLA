export PYTHONPATH=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/inference/navsim/navsim:$PYTHONPATH
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/exp/metric_cache_test

exp_name=train_navsim_ar_moe_pre

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage.py \
  train_test_split=$TRAIN_TEST_SPLIT \
  agent=emu_vla_agent \
  agent.experiment_path=/mnt/nvme0n1p1/yingyan.li/repo/VLA/logs3/train_navsim_vava/vava_json_output \
  experiment_name=$exp_name \
  metric_cache_path=$CACHE_PATH