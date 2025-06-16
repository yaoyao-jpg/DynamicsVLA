torchrun --nproc_per_node=8 inference/vla/inference_action_navsim.py \
    --emu_hub "logs/navsim_single_frame_quick_baseline_4k_lr_2e4_vision_loss" \
    --output_dir "logs/navsim_single_frame_quick_baseline_4k_lr_2e4_vision_loss/json_output_4k" \
    --train_meta_pkl "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/meta/navsim_emu_vla_test.pkl"

