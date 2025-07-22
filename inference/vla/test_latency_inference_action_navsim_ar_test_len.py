import os, sys, yaml, json, pickle, argparse
import torch
# import torch.distributed as dist
import numpy as np
from transformers import (
    AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor, LogitsProcessor
)
import time
from tqdm import tqdm

import warnings
warnings.filterwarnings("ignore")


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

from emu3.mllm import Emu3MoE, Emu3Tokenizer, Emu3AutoRegressive
from emu3.mllm.processing_emu3 import Emu3Processor
# from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emu_hub", default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_nuplan_6va_v0.2_multi_node", type=str)
    parser.add_argument("--train_meta_pkl", default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl", type=str)
    parser.add_argument("--input_num_frame", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei", help="Directory to save latency results.")
    return parser.parse_args()


# def setup_distributed():
#     dist.init_process_group(backend='nccl')
#     rank = dist.get_rank()
#     world_size = dist.get_world_size()
#     return rank, world_size


class ActionIDConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        self.allowed_token_ids = allowed_token_ids

    def __call__(self, input_ids, scores):
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if scores.ndim == 2:
            mask[:, self.allowed_token_ids] = True
        else:
            mask[self.allowed_token_ids] = True
        scores[~mask] = -float("inf")
        return scores


def wrap_action_sequence(tokenizer, action_ids) -> torch.Tensor:
    """
    Wraps a sequence of action token IDs with special tokens (beginning and end).

    Args:
        action_ids (List[int]): The sequence of action token IDs.

    Returns:
        torch.Tensor: A tensor containing the wrapped sequence.
    """
    # Encode the beginning and end action tokens
    action_begin = tokenizer.encode(tokenizer.boa_token)[0]
    action_end = tokenizer.encode(tokenizer.eoa_token)[0]

    # Wrap the action sequence
    wrapped_action = [action_begin] + action_ids + [action_end]

    # Convert to a PyTorch tensor
    return torch.tensor(wrapped_action, dtype=torch.long)


def main():
    args = parse_args()

    CONFIG = {
        "emu_hub": args.emu_hub,
        "train_meta_pkl": args.train_meta_pkl,

        "vq_hub": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/Emu3-Stage1",
        "vision_hub": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/Emu3-VisionTokenizer",
        "fast_tokenizer": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/fast",
        "norm_config": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/normalizer_navsim_trainval/norm_stats_relative.json",
        "token_yaml": "data/navsim/processed_data/scene_files/scene_filter/navtest.yaml",
    }

    # Latency test settings
    num_frames = args.input_num_frame
    warmup_iterations = 10
    num_random_samples = 10
    max_L = 2

    # rank, world_size = setup_distributed()
    rank = 0
    device = f"cuda:{rank}"

    with open(CONFIG["train_meta_pkl"], 'rb') as f:
        train_meta = pickle.load(f)

    # Load AR model with pretrain_vlm_path (assuming the emu_hub contains a trained AR model)
    # NOTE: You may need to adjust the vlm_model_name_or_path based on your setup
    from train.train_ar import load_model
    from transformers import HfArgumentParser
    from train.train_ar import ModelArguments, DataArguments, TrainingArguments
    
    # Parse model config (simplified for testing)
    parser = HfArgumentParser([ModelArguments, DataArguments, TrainingArguments])
    model_args = ModelArguments(
        model_name_or_path=CONFIG["emu_hub"],
        vlm_model_name_or_path="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/Emu3-MoE",
    )
    
    model = load_model(model_args)
    model = model.to(device).eval()
    print(f"Loaded Emu3AutoRegressive model from: {CONFIG['emu_hub']}")

    GENERATION_CONFIG = GenerationConfig(
        pad_token_id=model.config.pad_token_id,
        bos_token_id=model.config.bos_token_id,
        eos_token_id=151845,
        do_sample=False,
    )

    tokenizer = Emu3Tokenizer.from_pretrained(CONFIG["vq_hub"], use_fast=False)
    image_processor = AutoImageProcessor.from_pretrained(CONFIG["vision_hub"], trust_remote_code=True)
    image_tokenizer = AutoModel.from_pretrained(CONFIG["vision_hub"], trust_remote_code=True).to(device).eval()
    processor = Emu3Processor(image_processor, image_tokenizer, tokenizer)
    action_tokenizer = AutoProcessor.from_pretrained(CONFIG["fast_tokenizer"], trust_remote_code=True)

    last_token_id = tokenizer.pad_token_id - 1
    allowed_token_ids = list(range(last_token_id - action_tokenizer.vocab_size, last_token_id + 1)) + [151845]
    logits_processor = [ActionIDConstraintLogitsProcessor(allowed_token_ids)]
    kwargs = dict(mode='VLA', padding="longest")

    # --- Data Selection ---
    if len(train_meta) < num_random_samples:
        raise ValueError(f"Need at least {num_random_samples} samples in meta file, but found {len(train_meta)}.")
    
    all_indices = list(range(len(train_meta)))
    np.random.shuffle(all_indices)
    selected_indices = all_indices[:num_random_samples]
    print(f"Randomly selected {num_random_samples} data points for benchmarking.")

    # --- Warm-up ---
    print("Warming up...")
    warmup_idx = selected_indices[0]
    task_data = train_meta[warmup_idx]
    image_list = task_data['image']
    action_list = task_data['action']
    text = task_data['text']
    cur_idx = 3

    video_code = [torch.from_numpy(np.load(img.replace("/home/yingyan.li/repo/VLA_Emu_Huawei",
                                                       "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei"))) for img in
                  image_list[cur_idx - 2 * (num_frames - 1):cur_idx + 1:2]]
    video_code = torch.stack(video_code, dim=1).to(device)
    input_text = text[cur_idx]

    pos_inputs = processor.video_process(
        text=input_text, video_tokens=video_code, gripper_tokens=None,
        context_frames=num_frames, frames=1, return_tensors="pt", **kwargs
    )
    # remove bos in pos_inputs
    pos_inputs['input_ids'] = pos_inputs.input_ids[:, 1:]
    pos_inputs['attention_mask'] = pos_inputs.attention_mask[:, 1:]
    pos_inputs['token_type_ids'] = pos_inputs.token_type_ids[:, 1:]

    pre_image_list = task_data['pre_1s_image']
    pre_action_list = task_data['pre_1s_action']
    pre_text = task_data['pre_1s_text']

    pre_video_code = [torch.from_numpy(np.load(img.replace("/home/yingyan.li/repo/VLA_Emu_Huawei",
                                                           "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei")).reshape(
        1, 18, 32)) for img in pre_image_list[cur_idx - 2 * (num_frames - 1):cur_idx + 1:2]]
    pre_video_code = torch.stack(pre_video_code, dim=1).to(device)
    pre_input_text = pre_text[cur_idx]

    pre_pos_inputs = processor.video_process(
        text=pre_input_text, video_tokens=pre_video_code, gripper_tokens=None,
        context_frames=num_frames, frames=1, return_tensors="pt", **kwargs
    )

    use_previous_actions = True
    if use_previous_actions:
        # append previous actions to the previous index input
        pre_previous_actions = np.array(pre_action_list[0:cur_idx])
        pre_previous_action_ids = action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [last_token_id - id for id in pre_previous_action_ids]

        # pre_previous_action_sample = wrap_action_sequence(tokenizer, pre_previous_action_ids).unsqueeze(0)
        pre_previous_action_sample = torch.tensor(pre_previous_action_ids).unsqueeze(0)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        # remove boa to the end
        pre_pos_inputs.input_ids = torch.cat(
            [pre_pos_inputs.input_ids[:, :-1], pre_previous_action_sample, pre_pos_inputs.input_ids[:, -1:]],
            dim=-1)
        pre_pos_inputs.attention_mask = torch.cat([pre_previous_action_mask, pre_pos_inputs.attention_mask], dim=-1)

        # append selected action to the previous index input and the first action just need two waypoints
        pre_selected_actions = np.array(pre_action_list[cur_idx:cur_idx + 2])
        pre_selected_action_ids = action_tokenizer(pre_selected_actions)[0]
        pre_selected_action_ids = [last_token_id - id for id in pre_selected_action_ids]
        # remove boa in selected_action
        pre_selected_action_sample = wrap_action_sequence(tokenizer, pre_selected_action_ids)[1:].unsqueeze(0)
        pre_selected_action_mask = torch.ones_like(pre_selected_action_sample, dtype=torch.long)
        # append selected_action to sample at the end
        pre_pos_inputs.input_ids = torch.cat([pre_pos_inputs.input_ids, pre_selected_action_sample], dim=-1)
        pre_pos_inputs.attention_mask = torch.cat([pre_pos_inputs.attention_mask, pre_selected_action_mask], dim=-1)

        # process previous actions
        previous_actions = action_list[0:cur_idx]
        # action_id  fast encoding
        previous_action_ids = action_tokenizer(previous_actions)[0]
        previous_action_ids = [last_token_id - id for id in previous_action_ids]
        # 3. append action_id to sample at the begin
        # previous_action_sample = wrap_action_sequence(tokenizer, previous_action_ids).unsqueeze(0)
        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long).unsqueeze(0)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)

        pos_inputs.input_ids = torch.cat(
            [pos_inputs.input_ids[:, :-1], previous_action_sample, pos_inputs.input_ids[:, -1:]], dim=-1)
        pos_inputs.attention_mask = torch.cat([pos_inputs.attention_mask, previous_action_mask], dim=-1)

        # for key, _ in pos_inputs.items():
        #     pos_inputs[key] = torch.cat([pre_pos_inputs[key], pos_inputs[key]], dim=-1)
        pos_inputs.input_ids = torch.cat([pre_pos_inputs.input_ids, pos_inputs.input_ids], dim=-1)
        pos_inputs.attention_mask = torch.cat([pre_pos_inputs.attention_mask, pos_inputs.attention_mask], dim=-1)
        pos_inputs.token_type_ids = torch.cat([pre_pos_inputs.token_type_ids, pos_inputs.token_type_ids], dim=-1)
    
    # Prepare pre_action and cmd for AR model
    norm_cfg = json.load(open(CONFIG["norm_config"], 'r'))
    
    # Extract pre_action (normalized previous actions)
    pre_action_frames = 3  # Assuming 3 frames as in the model config
    if len(pre_action_list) >= pre_action_frames:
        pre_actions = np.array(pre_action_list[-pre_action_frames:])
    else:
        # Pad with zeros if not enough previous actions
        pre_actions = np.zeros((pre_action_frames, 3))
        if len(pre_action_list) > 0:
            pre_actions[:len(pre_action_list)] = np.array(pre_action_list)
    
    pre_action_tensor = torch.tensor(pre_actions, dtype=torch.float32, device=device).unsqueeze(0)
    
    # Create a dummy cmd (4-dimensional command vector)
    cmd_tensor = torch.zeros(1, 4, dtype=torch.float32, device=device)

    # Run warmup iterations
    for _ in range(warmup_iterations):
        _ = model.sample_actions_with_kv_cache(
            input_ids=pos_inputs.input_ids.to(device),
            attention_mask=pos_inputs.attention_mask.to(device),
            pre_action=pre_action_tensor,
            cmd=cmd_tensor,
            max_new_tokens=max_L, # Warm up with max length
        )
    print("Warm-up finished.\n")

    # --- Benchmarking loop ---
    latency_by_L = {}

    pbar = tqdm(range(1, max_L + 1), desc="Benchmarking L")
    for L in pbar:
        total_time_for_L = 0.0

        # For AR model, we don't use GenerationConfig but control via max_new_tokens
        # Iterate over the SAME 50 random samples for each L
        for data_idx in selected_indices:
            # Prepare data for this specific sample
            task_data = train_meta[data_idx]
            image_list = task_data['image']
            action_list = task_data['action']
            text = task_data['text']
            cur_idx = 3

            video_code = [torch.from_numpy(np.load(img.replace("/home/yingyan.li/repo/VLA_Emu_Huawei",
                                                                "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei"))) for img in
                          image_list[cur_idx - 2 * (num_frames - 1):cur_idx + 1:2]]
            video_code = torch.stack(video_code, dim=1).to(device)
            input_text = text[cur_idx]

            pos_inputs = processor.video_process(
                text=input_text, video_tokens=video_code, gripper_tokens=None,
                context_frames=num_frames, frames=1, return_tensors="pt", **kwargs
            )
            # remove bos in pos_inputs
            pos_inputs['input_ids'] = pos_inputs.input_ids[:, 1:]
            pos_inputs['attention_mask'] = pos_inputs.attention_mask[:, 1:]
            pos_inputs['token_type_ids'] = pos_inputs.token_type_ids[:, 1:]

            pre_image_list = task_data['pre_1s_image']
            pre_action_list = task_data['pre_1s_action']
            pre_text = task_data['pre_1s_text']

            pre_video_code = [torch.from_numpy(np.load(img.replace("/home/yingyan.li/repo/VLA_Emu_Huawei",
                                                                   "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei")).reshape(
                1, 18, 32)) for img in pre_image_list[cur_idx - 2 * (num_frames - 1):cur_idx + 1:2]]
            pre_video_code = torch.stack(pre_video_code, dim=1).to(device)
            pre_input_text = pre_text[cur_idx]

            pre_pos_inputs = processor.video_process(
                text=pre_input_text, video_tokens=pre_video_code, gripper_tokens=None,
                context_frames=num_frames, frames=1, return_tensors="pt", **kwargs
            )

            use_previous_actions = True
            if use_previous_actions:
                # append previous actions to the previous index input
                pre_previous_actions = np.array(pre_action_list[0:cur_idx])
                pre_previous_action_ids = action_tokenizer(pre_previous_actions)[0]
                pre_previous_action_ids = [last_token_id - id for id in pre_previous_action_ids]

                # pre_previous_action_sample = wrap_action_sequence(tokenizer, pre_previous_action_ids).unsqueeze(0)
                pre_previous_action_sample = torch.tensor(pre_previous_action_ids).unsqueeze(0)
                pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
                # remove boa to the end
                pre_pos_inputs.input_ids = torch.cat(
                    [pre_pos_inputs.input_ids[:, :-1], pre_previous_action_sample, pre_pos_inputs.input_ids[:, -1:]],
                    dim=-1)
                pre_pos_inputs.attention_mask = torch.cat([pre_previous_action_mask, pre_pos_inputs.attention_mask], dim=-1)

                # append selected action to the previous index input and the first action just need two waypoints
                pre_selected_actions = np.array(pre_action_list[cur_idx:cur_idx + 2])
                pre_selected_action_ids = action_tokenizer(pre_selected_actions)[0]
                pre_selected_action_ids = [last_token_id - id for id in pre_selected_action_ids]
                # remove boa in selected_action
                pre_selected_action_sample = wrap_action_sequence(tokenizer, pre_selected_action_ids)[1:].unsqueeze(0)
                pre_selected_action_mask = torch.ones_like(pre_selected_action_sample, dtype=torch.long)
                # append selected_action to sample at the end
                pre_pos_inputs.input_ids = torch.cat([pre_pos_inputs.input_ids, pre_selected_action_sample], dim=-1)
                pre_pos_inputs.attention_mask = torch.cat([pre_pos_inputs.attention_mask, pre_selected_action_mask], dim=-1)

                # process previous actions
                previous_actions = action_list[0:cur_idx]
                # action_id  fast encoding
                previous_action_ids = action_tokenizer(previous_actions)[0]
                previous_action_ids = [last_token_id - id for id in previous_action_ids]
                # 3. append action_id to sample at the begin
                # previous_action_sample = wrap_action_sequence(tokenizer, previous_action_ids).unsqueeze(0)
                previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long).unsqueeze(0)
                previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)

                pos_inputs.input_ids = torch.cat(
                    [pos_inputs.input_ids[:, :-1], previous_action_sample, pos_inputs.input_ids[:, -1:]], dim=-1)
                pos_inputs.attention_mask = torch.cat([pos_inputs.attention_mask, previous_action_mask], dim=-1)

                # for key, _ in pos_inputs.items():
                #     pos_inputs[key] = torch.cat([pre_pos_inputs[key], pos_inputs[key]], dim=-1)
                pos_inputs.input_ids = torch.cat([pre_pos_inputs.input_ids, pos_inputs.input_ids], dim=-1)
                pos_inputs.attention_mask = torch.cat([pre_pos_inputs.attention_mask, pos_inputs.attention_mask], dim=-1)
                pos_inputs.token_type_ids = torch.cat([pre_pos_inputs.token_type_ids, pos_inputs.token_type_ids], dim=-1)
            
            # Prepare pre_action and cmd for this sample
            pre_action_frames = 3  # Assuming 3 frames as in the model config
            if len(pre_action_list) >= pre_action_frames:
                sample_pre_actions = np.array(pre_action_list[-pre_action_frames:])
            else:
                # Pad with zeros if not enough previous actions
                sample_pre_actions = np.zeros((pre_action_frames, 3))
                if len(pre_action_list) > 0:
                    sample_pre_actions[:len(pre_action_list)] = np.array(pre_action_list)
            
            sample_pre_action_tensor = torch.tensor(sample_pre_actions, dtype=torch.float32, device=device).unsqueeze(0)
            sample_cmd_tensor = torch.zeros(1, 4, dtype=torch.float32, device=device)
            
            # Time the generate call
            torch.cuda.synchronize()
            start_time = time.time()

            _ = model.sample_actions_with_kv_cache(
                input_ids=pos_inputs.input_ids.to(device),
                attention_mask=pos_inputs.attention_mask.to(device),
                pre_action=sample_pre_action_tensor,
                cmd=sample_cmd_tensor,
                max_new_tokens=L,
            )
            
            torch.cuda.synchronize()
            end_time = time.time()
            total_time_for_L += (end_time - start_time)
        
        # Calculate and store average latency for this L
        avg_ms = (total_time_for_L / num_random_samples) * 1000
        latency_by_L[L] = avg_ms
        pbar.set_postfix_str(f"L={L}, latency={avg_ms:.2f}ms")

    # --- Save results ---
    print(latency_by_L)
    output_path = os.path.join(args.output_dir, "latency_by_L_ar_with_kv_cache.txt")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("# L\tavg_latency_ms (Emu3AutoRegressive with KV-cache)\n")
        for L, ms in latency_by_L.items():
            f.write(f"{L}\t{ms:.4f}\n")
            
    print(f"\nAll done! AR model with KV-cache results saved to {output_path}")


if __name__ == "__main__":
    main()