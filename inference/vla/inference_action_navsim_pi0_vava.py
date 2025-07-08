import os, sys, yaml, json, pickle, argparse
import torch
import torch.distributed as dist
import numpy as np

# 设置PYTHONPATH
current_dir = os.getcwd()
emu3_path = "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/reference/Emu3"
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if emu3_path not in sys.path:
    sys.path.insert(0, emu3_path)

from transformers import (
    AutoModel, AutoImageProcessor, AutoProcessor
)
from emu3.mllm import Emu3MoE, Emu3Tokenizer, Emu3Pi0, Emu3Pi0Config
from emu3.mllm.processing_emu3 import Emu3Processor
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emu_hub", required=True, type=str, help="Path to Emu3Pi0 model hub")
    parser.add_argument("--output_dir", required=True, type=str, help="Output directory for results")
    parser.add_argument("--train_meta_pkl", required=True, type=str, help="Path to training meta pickle file")
    parser.add_argument("--action_frames", type=int, default=8, help="Number of action frames to predict")
    parser.add_argument("--action_dim", type=int, default=3, help="Action dimension")
    parser.add_argument("--num_inference_steps", type=int, default=10, help="Number of Pi0 inference steps")
    return parser.parse_args()


def setup_distributed():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size


def random_frames_to_tensor(image_path, pickle_raw_prefix, local_prefix):
    """简化版本的 random_frames_to_tensor"""
    if not image_path.startswith("/mnt"):  # lidar
        real_image_path = os.path.join(local_prefix, image_path)
    else:
        real_image_path = image_path.replace(pickle_raw_prefix, local_prefix)
    
    frame_data = np.load(real_image_path)
    if len(frame_data.shape) == 2:
        frame_data = np.expand_dims(frame_data, axis=0)
    
    return torch.from_numpy(frame_data)


def format_video_prompt(video_tokens, tokenizer, visual_token_pattern):
    """模仿数据集的 format_video_prompt 方法"""
    frames, h, w = video_tokens.shape
    videostr = to_videostr(video_tokens, visual_token_pattern)
    
    video_prompt = (
        tokenizer.boi_token +
        f"{frames}*{h}*{w}" +
        tokenizer.img_token +
        videostr +
        tokenizer.eof_token +
        tokenizer.eoi_token
    )
    
    return video_prompt


def to_videostr(video_tokens, visual_token_pattern):
    """模仿数据集的 to_videostr 方法"""
    frame_str_list = []
    for frame in video_tokens:
        frame_token_str = [
            visual_token_pattern.format(token_id=token_id)
            for token_id in frame.flatten()
        ]
        frame_str = "".join(frame_token_str)
        frame_str_list.append(frame_str)
    videostr = "<|eof|>".join(frame_str_list)  # 使用eof_token连接帧
    return videostr


def wrap_action_sequence(action_ids, tokenizer):
    """模仿数据集的 wrap_action_sequence 方法"""
    action_begin = tokenizer.encode(tokenizer.boa_token)[0]
    action_end = tokenizer.encode(tokenizer.eoa_token)[0]
    
    wrapped_action = [action_begin] + action_ids + [action_end]
    return torch.tensor(wrapped_action, dtype=torch.long)


def append_action_to_sample(sample, action_ids, tokenizer):
    """模仿数据集的 append_action_to_sample 方法"""
    action_sample = wrap_action_sequence(action_ids, tokenizer)
    action_mask = torch.ones_like(action_sample, dtype=torch.long)
    for key, value in zip(["input_ids", "attention_mask"], [action_sample, action_mask]):
        sample[key] = torch.cat([sample[key], value], dim=-1)
    return sample


def pad_tensor(tensor, max_length, pad_value):
    """模仿数据集的 pad_tensor 方法"""
    current_length = tensor.shape[-1]
    if current_length < max_length:
        pad_length = max_length - current_length
        padding = torch.full((pad_length,), fill_value=pad_value, dtype=tensor.dtype)
        tensor = torch.cat([tensor, padding], dim=-1)
    return tensor


def main():
    args = parse_args()

    CONFIG = {
        "emu_hub": args.emu_hub,
        "output_dir": args.output_dir,
        "train_meta_pkl": args.train_meta_pkl,

        "vq_hub": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/Emu3-Stage1",
        "vision_hub": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/Emu3-VisionTokenizer",
        "fast_tokenizer": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/fast",
        "norm_config": "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/normalizer_navsim_trainval/norm_stats.json",
        "token_yaml": "data/navsim/processed_data/scene_files/scene_filter/navtest.yaml",
    }

    action_predict_frame = args.action_frames
    action_dim = args.action_dim
    num_inference_steps = args.num_inference_steps
    frames_num = 8
    use_previous_actions = True
    actions_format = "fast"
    apply_loss_on_only_action = True
    ignore_index = -100
    
    # 路径配置
    pickle_raw_prefix = '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/'
    local_prefix = '/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/'
    visual_token_pattern = "<|visual token {token_id:0>6d}|>"
    
    DEBUG = True

    rank, world_size = setup_distributed()
    device = f"cuda:{rank}"

    with open(CONFIG["train_meta_pkl"], 'rb') as f:
        train_meta = pickle.load(f)

    with open(CONFIG["token_yaml"], 'r') as f:
        token_list = yaml.safe_load(f)['tokens']

    norm_cfg = json.load(open(CONFIG["norm_config"], 'r'))
    action_low = torch.tensor(norm_cfg['norm_stats']['libero']['q01']).to(device)
    action_high = torch.tensor(norm_cfg['norm_stats']['libero']['q99']).to(device)

    # 加载 Emu3Pi0 模型配置
    pi0_config = Emu3Pi0Config.from_pretrained(os.path.join(CONFIG["emu_hub"], "config.json"))

    # 直接加载完整的 Emu3Pi0 模型（包含 VLM 和 Action Expert）
    model, loading_info = Emu3Pi0.from_pretrained(
        CONFIG["emu_hub"],
        config=pi0_config,
        pretrain_vlm_path="/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_navsim_790",
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        output_loading_info=True
    )

    print("Missing keys:", loading_info["missing_keys"])
    print("Unexpected keys:", loading_info["unexpected_keys"])
    print("Mismatched sizes:", loading_info.get("mismatched_keys", "N/A"))

    # 设置推理相关配置
    model.action_frames = action_predict_frame
    model.action_sample_steps = num_inference_steps
    model = model.to(device).eval()

    # 初始化 tokenizer（与训练代码保持一致）
    tokenizer = Emu3Tokenizer.from_pretrained(
        CONFIG["vq_hub"], 
        model_max_length=2400,
        padding_side="right",
        use_fast=False,
    )
    action_tokenizer = AutoProcessor.from_pretrained(CONFIG["fast_tokenizer"], trust_remote_code=True)

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # 为当前 rank 分配的 index 子集
    total_tasks = list(range(rank, len(train_meta), world_size))
    pbar = tqdm(total=len(total_tasks), desc=f"Rank {rank}", position=rank)

    # 随机打乱任务顺序
    # np.random.shuffle(total_tasks)

    for local_idx, idx in enumerate(total_tasks):
        task_data = train_meta[idx]
        token_name = token_list[idx]

        image_list = task_data['image']
        action_list = task_data['action']
        text = task_data['text']
        cur_idx = 3
        
        # 模仿数据集的处理方式
        prompt = text[cur_idx]
        action = action_list
        
        # 获取image tokens
        image_path = image_list[cur_idx]
        image_tokens = random_frames_to_tensor(image_path, pickle_raw_prefix, local_prefix)
        
        # 获取当前帧的action
        action_tokens = torch.tensor(action[cur_idx:cur_idx + frames_num], dtype=torch.float)
        
        # 处理action ids (fast format)
        action_ids = action_tokenizer(action_tokens)[0]
        last_vocab_idx = tokenizer.pad_token_id - 1
        action_ids = [last_vocab_idx - id for id in action_ids]
        
        # 构造input（模仿数据集方式）
        image_prompt = format_video_prompt(image_tokens, tokenizer, visual_token_pattern)
        input_text = tokenizer.bos_token + prompt + image_prompt
        
        sample = tokenizer(
            input_text,
            padding=False,
            return_token_type_ids=False,
            return_tensors="pt",
        )

        for k, v in sample.items():
            sample[k] = v.squeeze(0)
        
        # 添加previous actions (use_previous_actions=True)
        if use_previous_actions:
            previous_actions = action[0:cur_idx]
            previous_action_ids = action_tokenizer(previous_actions)[0]
            previous_action_ids = [last_vocab_idx - id for id in previous_action_ids]
            previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
            previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
            
            for key, value in zip(["input_ids", "attention_mask"], [previous_action_sample, previous_action_mask]):
                sample[key] = torch.cat([sample[key], value], dim=-1)
        
        # 添加当前action (actions_format="fast")
        sample = append_action_to_sample(sample, action_ids, tokenizer)
        
        # padding
        sample = tokenizer.pad(
            sample,
            padding="max_length",
            return_tensors="pt"
        )
        
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        # 使用 Pi0 模型的 sample_actions 方法生成动作
        # res = model.forward(
        #     action = torch.tensor(action_list[cur_idx:cur_idx + action_predict_frame]).unsqueeze(0).to(device).to(torch.bfloat16),
        #     input_ids=sample["input_ids"].unsqueeze(0).to(device),
        #     attention_mask=sample["attention_mask"].unsqueeze(0).to(device),
        # )
        with torch.no_grad():
            action = model.sample_actions(
                input_ids=sample["input_ids"].unsqueeze(0).to(device),
                attention_mask=sample["attention_mask"].unsqueeze(0).to(device),
                num_inference_steps=num_inference_steps,
                action_frames=action_predict_frame,
                action_dim=action_dim,
            )
            # action shape: [batch_size, action_frames, action_dim]
            action = action.squeeze(0)  # 移除 batch 维度

        # 反标准化动作
        action_denorm = 0.5 * (action + 1) * (action_high - action_low) + action_low

        output_dict = {
            "action": action_denorm.cpu().numpy().tolist()
        }

        if DEBUG:
            gt_action = torch.tensor(action_list[cur_idx:cur_idx + action_predict_frame]).to(device)
            gt_action_denorm = 0.5 * (gt_action + 1) * (action_high - action_low) + action_low
            output_dict["action_gt_denorm"] = gt_action_denorm.cpu().numpy().tolist()

        output_path = os.path.join(CONFIG["output_dir"], f"{token_name}.json")
        with open(output_path, "w") as f:
            json.dump(output_dict, f, indent=4)

        pbar.set_postfix_str(f"Saved {token_name}.json")
        pbar.update(1)

    pbar.close()

    dist.barrier()
    if rank == 0:
        print("All processes done.")


if __name__ == "__main__":
    main()
