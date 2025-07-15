import os, sys, yaml, json, pickle, argparse
import torch
# import torch.distributed as dist
import numpy as np
from transformers import (
    AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor, LogitsProcessor
)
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

from emu3.mllm import Emu3MoE, Emu3Tokenizer
from emu3.mllm.processing_emu3 import Emu3Processor
# from tqdm import tqdm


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--emu_hub", default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_nuplan_6va_v0.2_multi_node", type=str)
    parser.add_argument("--train_meta_pkl", default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s.pkl", type=str)
    parser.add_argument("--input_num_frame", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/output_test")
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

    action_predict_frame = 8
    num_frames = args.input_num_frame
    warmup_iterations = 10
    num_data_points = 30
    iterations_per_data = 10

    # rank, world_size = setup_distributed()
    rank = 0
    device = f"cuda:{rank}"

    with open(CONFIG["train_meta_pkl"], 'rb') as f:
        train_meta = pickle.load(f)

    model = Emu3MoE.from_pretrained(CONFIG["emu_hub"],
                                    torch_dtype=torch.bfloat16,
                                    attn_implementation="sdpa",
                                    trust_remote_code=True,
                                    ).to(device).eval()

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

    timer = TorchTimer(print_freq=iterations_per_data)

    # --- Warm-up using the first data sample ---
    print("Warming up...")
    task_data = train_meta[0]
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

    for _ in range(warmup_iterations):
        _ = model.generate(
            pos_inputs.input_ids.to(device),
            GENERATION_CONFIG,
            max_new_tokens=50,
            logits_processor=logits_processor,
            attention_mask=pos_inputs.attention_mask.to(device),
        )
    print("Warm-up finished.")

    total_latencies = []
    generate_timer = timer.timing('model.generate')

    print(f"Running timing for {num_data_points} data points, with {iterations_per_data} iterations each...")
    # 随机打乱train_meta
    np.random.shuffle(train_meta)
    for i in range(num_data_points):
        print(f"--- Testing data point {i+1}/{num_data_points} (train_meta index {i}) ---")
        task_data = train_meta[i]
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

        for _ in range(iterations_per_data):
            with generate_timer:
                _ = model.generate(
                    pos_inputs.input_ids.to(device),
                    GENERATION_CONFIG,
                    max_new_tokens=50,
                    logits_processor=logits_processor,
                    attention_mask=pos_inputs.attention_mask.to(device),
                )
        total_latencies.append(generate_timer.last_avg_time)

    final_avg_latency = np.mean(total_latencies)
    print("\n--- Final Result ---")
    print(f"Final average latency across {num_data_points} data points: {final_avg_latency:.4f}ms")
    print("Latency test finished.")


if __name__ == "__main__":
    main()