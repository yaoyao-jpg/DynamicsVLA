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
    num_inference_steps = args.num_inference_steps  # Pi0 推理步数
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

    pi0_config = Emu3Pi0Config.from_pretrained(os.path.join(CONFIG["emu_hub"], "config.json"))

    # 加载预训练的 VLM（结构 + 权重）
    pretrained_vlm, loading_info = Emu3MoE.from_pretrained(
        "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/logs/train_navsim_790",
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16 ,
        output_loading_info=True
    )

    # 直接加载完整的 Emu3Pi0 模型（包含 VLM 和 Action Expert）
    model, loading_info = Emu3Pi0.from_pretrained(
        CONFIG["emu_hub"],
        config=pi0_config,
        vlm=pretrained_vlm,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        output_loading_info=True
    )
    
    print("Emu3Pi0 Loading info:")
    print("Missing keys:", loading_info.get("missing_keys", []))
    print("Unexpected keys:", loading_info.get("unexpected_keys", []))
    
    # 设置推理相关配置
    model.action_frames = action_predict_frame
    model.action_sample_steps = num_inference_steps
    
    model = model.to(device).eval()

    # 初始化 tokenizer（与训练代码保持一致）
    tokenizer = Emu3Tokenizer.from_pretrained(
        CONFIG["vq_hub"], 
        model_max_length=getattr(model.config, 'max_position_embeddings', 2048),
        padding_side="right",
        use_fast=False,
    )
    image_processor = AutoImageProcessor.from_pretrained(CONFIG["vision_hub"], trust_remote_code=True)
    image_tokenizer = AutoModel.from_pretrained(CONFIG["vision_hub"], trust_remote_code=True).to(device).eval()
    processor = Emu3Processor(image_processor, image_tokenizer, tokenizer)
    action_tokenizer = AutoProcessor.from_pretrained(CONFIG["fast_tokenizer"], trust_remote_code=True)

    kwargs = dict(mode='Action_Expert', padding="longest")
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # 为当前 rank 分配的 index 子集
    total_tasks = list(range(rank, len(train_meta), world_size))
    pbar = tqdm(total=len(total_tasks), desc=f"Rank {rank}", position=rank)
    
    for local_idx, idx in enumerate(total_tasks):
        task_data = train_meta[idx]
        token_name = token_list[idx]

        image_list = task_data['image']
        action_list = task_data['action']
        text = task_data['text']
        cur_idx = 3
        
        image_path = image_list[cur_idx].replace("/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/", "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/")
        video_code = torch.tensor(np.load(image_path)).unsqueeze(0).to(device)
        input_text = text[cur_idx]

        pos_inputs = processor.video_process(
            text=input_text, video_tokens=video_code, gripper_tokens=None,
            context_frames=1, frames=1, return_tensors="pt", **kwargs
        )

        use_previous_actions = True
        if use_previous_actions:
            # 1. actions -> action_id
            previous_actions = action_list[0:cur_idx]
            # 2. action_id fast encoding
            previous_action_ids = action_tokenizer(previous_actions)[0]
            last_token_id = tokenizer.pad_token_id - 1
            previous_action_ids = [last_token_id - id for id in previous_action_ids]
            # 3. append action_id to sample at the begin
            previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long).unsqueeze(0)
            previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)

            # Action_Expert模式下，最后7个token固定是：[BOA] + [5个dummy tokens] + [EOA]
            # 将 previous actions 插入到最后7个token之前：[Text/Image] + [Previous actions] + [BOA + 5个dummy + EOA]
            pos_inputs.input_ids = torch.cat([
                pos_inputs.input_ids[:, :-7],        # Text/Image 部分（除了最后7个token）
                previous_action_sample,              # Previous actions
                pos_inputs.input_ids[:, -7:]         # BOA + 5个dummy tokens + EOA（最后7个token）
            ], dim=-1)
            pos_inputs.attention_mask = torch.cat([
                pos_inputs.attention_mask[:, :-7],   # Text/Image attention mask
                previous_action_mask,                # Previous actions attention mask  
                pos_inputs.attention_mask[:, -7:]    # BOA + dummy tokens + EOA attention mask
            ], dim=-1)

        # 使用 Pi0 模型的 sample_actions 方法生成动作
        with torch.no_grad():
            action = model.sample_actions(
                input_ids=pos_inputs.input_ids.to(device),
                attention_mask=pos_inputs.attention_mask.to(device),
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
