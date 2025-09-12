export PYTHONPATH=/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/inference/navsim/navsim:$PYTHONPATH

# 执行推理脚本
python inference/navsim/navsim/navsim/planning/script/run_pdm_score.py \
  train_test_split=navtest \
  agent=emu_vla_agent \
  agent.experiment_path=/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_navsim_ar_grpo/checkpoint-4000/json_output \
  experiment_name=train_navsim_ar_grpo/checkpoint-4000/json_output \
  metric_cache_path=/mnt/vdb1/shuyao.shang/data/navsim_workspace/exp/metric_cache \
