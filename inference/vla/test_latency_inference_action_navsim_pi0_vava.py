import os, sys, yaml, json, pickle, argparse
import torch
# import torch.distributed as dist
import numpy as np
import torch.nn.functional as F
# from tqdm import tqdm
from torch.utils.data import DataLoader
# from torch.utils.data.distributed import DistributedSampler
import time

# project root
project_root = "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei"

# Add the 'train' directory for importing DataArguments
train_dir = os.path.join(project_root, 'train')
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)

# Add the 'reference/Emu3' directory for Emu3 models
emu3_path = os.path.join(project_root, "reference", "Emu3")
if emu3_path not in sys.path:
    sys.path.insert(0, emu3_path)

from transformers import AutoProcessor
from emu3.mllm import Emu3Tokenizer, Emu3Pi0, Emu3Pi0Config
from train_pi0 import DataArguments # Import from training script
from datasets import Emu3DrivingVAVADataset # Import from training script


class TorchTimer(object):
    class NamedTimer(object):
        def __init__(self, name, print_freq, logger=None):
            self.name = name
            self.time_cost = 0
            self.begin_time = 0
            self.exe_counter = 0
            self.print_freq = print_freq
            self.logger = logger
            self.last_avg_time = 0

        def reset(self):
            self.time_cost = 0
            self.exe_counter = 0

        def __enter__(self):
            if self.print_freq > 0:
                torch.cuda.synchronize()
                self.begin_time = time.time()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            if self.print_freq == -1:
                return

            torch.cuda.synchronize()
            self.time_cost += time.time() - self.begin_time
            self.exe_counter += 1
            if self.exe_counter % self.print_freq == 0:
                avg_time_ms = self.time_cost / self.exe_counter * 1000
                self.last_avg_time = avg_time_ms
                if self.logger is not None:
                    self.logger.info('Average time cost of {}: {:.4}ms'.format(self.name, avg_time_ms))
                else:
                    print('Average time cost of {}: {:.4}ms'.format(self.name, avg_time_ms))
                self.reset()

    def __init__(self, print_freq=10, logger=None):
        self.timer_dict = {}
        self.print_freq = print_freq
        self.logger = logger

    def timing(self, name, freq=None):
        print_freq = freq if freq is not None else self.print_freq
        if name not in self.timer_dict:
            self.timer_dict[name] = TorchTimer.NamedTimer(name, print_freq, self.logger)
        return self.timer_dict[name]


def parse_args():
    parser = argparse.ArgumentParser(description="Inference script for Emu3Pi0 with VAVA dataset format.")
    parser.add_argument("--emu_hub", default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_navsim_pi0_vava_test_latency", type=str, help="Path to the trained Emu3Pi0 model hub.")
    # parser.add_argument("--output_dir", required=True, type=str, help="Directory to save inference results.")
    parser.add_argument("--test_data_pkl", default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl", type=str, help="Path to the test data meta pickle file.")
    # parser.add_argument("--token_yaml", type=str, default="data/navsim/processed_data/scene_files/scene_filter/navtest.yaml"
    #                     , help="Path to the token YAML file for naming outputs.")
    parser.add_argument("--num_inference_steps", type=int, default=4, help="Number of Pi0 inference steps.")
    parser.add_argument("--num_workers", type=int, default=12, help="Number of dataloader workers.")
    return parser.parse_args()


# def setup_distributed():
#     dist.init_process_group(backend='nccl')
#     rank = dist.get_rank()
#     world_size = dist.get_world_size()
#     return rank, world_size


def main():
    args = parse_args()
    # rank, world_size = setup_distributed()
    rank = 0
    device = f"cuda:{rank}"

    warmup_iterations = 10
    num_data_points = 10
    iterations_per_data = 10

    # ========================================================================================
    # 1. Create DataArguments to EXACTLY match training configuration
    # ========================================================================================
    data_args = DataArguments(
        data_path=args.test_data_pkl,
        actions=True,
        driving=True,
        use_previous_actions=True,
        actions_format="fast",
        action_tokenizer_path="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/fast",
        frames=1,
        action_frames=8,
        action_dim=3,
        cur_frame_idx=3,
        pre_action_frames=3,
        video_format=None,
        use_flip=False
    )

    # ========================================================================================
    # 2. Load Tokenizer and Dataset (Identical to training)
    # ========================================================================================
    vlm_model_path_for_tokenizer = "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_nuplan_6va_v0.2_multi_node"
    tokenizer = Emu3Tokenizer.from_pretrained(
        vlm_model_path_for_tokenizer,
        model_max_length=1400,
        padding_side="right",
        use_fast=False,
    )

    dataset = Emu3DrivingVAVADataset(data_args, tokenizer=tokenizer)
    
    # ========================================================================================
    # 3. Setup DataLoader with DistributedSampler
    # ========================================================================================
    # sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    dataloader = DataLoader(
        dataset,
        batch_size=1, # Hardcoded batch size
        # sampler=sampler,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=getattr(dataset, 'collate_fn', None)
    )

    # ========================================================================================
    # 4. Load Model
    # ========================================================================================
    model_config = Emu3Pi0Config.from_pretrained(os.path.join(args.emu_hub, "config.json"))
    model, loading_info = Emu3Pi0.from_pretrained(
        args.emu_hub,
        config=model_config,
        pretrain_vlm_path=vlm_model_path_for_tokenizer,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        output_loading_info=True
    )
    if rank == 0:
        print("Missing keys:", loading_info["missing_keys"])
        print("Unexpected keys:", loading_info["unexpected_keys"])
        print("Mismatched sizes:", loading_info.get("mismatched_keys", "N/A"))
        
    model = model.to(device).eval()

    # ========================================================================================
    # 5. Latency Test Setup
    # ========================================================================================
    timer = TorchTimer(print_freq=iterations_per_data)
    data_iterator = iter(dataloader)

    # --- Warm-up using the first data sample ---
    print("Warming up...")
    try:
        warmup_batch = next(data_iterator)
    except StopIteration:
        print("Dataset is empty, cannot run latency test.")
        return

    for key, value in warmup_batch.items():
        if isinstance(value, torch.Tensor):
            warmup_batch[key] = value.to(device)

    with torch.no_grad():
        for _ in range(warmup_iterations):
            _ = model.sample_actions_with_kv_cache(
                input_ids=warmup_batch["input_ids"],
                attention_mask=warmup_batch["attention_mask"],
                pre_action=warmup_batch["pre_action"].to(torch.bfloat16),
                cmd=warmup_batch["cmd"].to(torch.bfloat16),
                num_inference_steps=args.num_inference_steps,
                action_frames=data_args.action_frames,
                action_dim=data_args.action_dim,
            )
    print("Warm-up finished.")


    # ========================================================================================
    # 6. Main Inference Loop
    # ========================================================================================
    total_latencies = []
    action_sampler_timer = timer.timing('model.sample_actions')
    
    print(f"Running timing for {num_data_points} data points, with {iterations_per_data} iterations each...")
    for i in range(num_data_points):
        print(f"--- Testing data point {i+1}/{num_data_points} ---")
        try:
            batch = next(data_iterator)
        except StopIteration:
            print(f"Warning: Dataset only has {i} samples. Stopping test early.")
            break

        # Move all tensors in the batch to the correct device
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)
        
        with torch.no_grad():
            for _ in range(iterations_per_data):
                with action_sampler_timer:
                    _ = model.sample_actions(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        pre_action=batch["pre_action"].to(torch.bfloat16),
                        cmd=batch["cmd"].to(torch.bfloat16),
                        num_inference_steps=args.num_inference_steps,
                        action_frames=data_args.action_frames,
                        action_dim=data_args.action_dim,
                    )
        
        total_latencies.append(action_sampler_timer.last_avg_time)
    
    if total_latencies:
        final_avg_latency = np.mean(total_latencies)
        print("\n--- Final Result ---")
        print(f"Final average latency across {len(total_latencies)} data points: {final_avg_latency:.4f}ms")
    
    print("Latency test finished.")


if __name__ == "__main__":
    main()
