export PYTHONPATH=/sda1/shuyao_shang/VLA_Emu_Huawei/inference/navsim/navsim:$PYTHONPATH
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=/sda1/shuyao_shang/navsim_workspace/exp/metric_cache_test

exp_name=train_navsim_qformer_anchor_vava_sym_kl

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage.py \
  train_test_split=$TRAIN_TEST_SPLIT \
  agent=emu_vla_agent \
  agent.experiment_path=/sda1/shuyao_shang/VLA_Emu_Huawei/logs/$exp_name/json_output \
  experiment_name=$exp_name \
  metric_cache_path=$CACHE_PATH