import os, sys, yaml, json, pickle, argparse
import torch
import torch.distributed as dist
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import GenerationConfig, AutoProcessor, LogitsProcessor


# project_root = "/sda1/shuyao_shang/VLA_Emu_Huawei"
# data_root = "/sda1/shuyao_shang/VLA_Emu_Huawei"
project_root = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei"
data_root = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei"


train_dir = os.path.join(project_root, "train")
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)

# Add the 'reference/Emu3' directory for Emu3 models
emu3_path = os.path.join(project_root, "reference", "Emu3")
if emu3_path not in sys.path:
    sys.path.insert(0, emu3_path)

from emu3.mllm import Emu3Base, Emu3Tokenizer
from train_base import DataArguments
from driving_datasets import Emu3Driving_Navsim_2VA_Dataset, Emu3Driving_Navsim_2VA_Query_Dataset, Emu3Driving_Navsim_2VDynA_Dataset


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emu_hub", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--train_meta_pkl", required=True, type=str)
    parser.add_argument("--input_num_frame", type=int, default=1)
    parser.add_argument("--data_type", type=str, default="navsim_vava")
    return parser.parse_args()


def setup_distributed():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size


def main():
    args = parse_args()

    CONFIG = {
        "emu_hub": args.emu_hub,
        "output_dir": args.output_dir,
        "train_meta_pkl": args.train_meta_pkl,
        "vq_hub": f"{data_root}/pretrained_models/Emu3-Stage1",
        "vision_hub": f"{data_root}/pretrained_models/Emu3-VisionTokenizer",
        "fast_tokenizer": f"{data_root}/pretrained_models/fast",
        "norm_config": f"{data_root}/configs/normalizer_navsim_trainval/norm_stats.json",
        "token_yaml": f"{data_root}/data/navsim/processed_data/scene_files/scene_filter/navtest.yaml",
    }

    action_predict_frame = 8
    DEBUG = True

    rank, world_size = setup_distributed()
    device = f"cuda:{rank}"

    with open(CONFIG["token_yaml"], "r") as f:
        token_list = yaml.safe_load(f)["tokens"]

    norm_cfg = json.load(open(CONFIG["norm_config"], "r"))
    action_low = torch.tensor(norm_cfg["norm_stats"]["libero"]["q01"]).to(device)
    action_high = torch.tensor(norm_cfg["norm_stats"]["libero"]["q99"]).to(device)

    model = (
        Emu3Base.from_pretrained(
            CONFIG["emu_hub"],
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        .to(device)
        .eval()
    )

    tokenizer = Emu3Tokenizer.from_pretrained(CONFIG["vq_hub"], model_max_length=1400, use_fast=False)
    action_tokenizer = AutoProcessor.from_pretrained(
        CONFIG["fast_tokenizer"], trust_remote_code=True
    )

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # Build DataArguments and Dataset (matching training navsim_vava setup)
    data_args = DataArguments(
        data_path=CONFIG["train_meta_pkl"],
        actions=True,
        driving=True,
        use_previous_actions=True,
        actions_format="fast",
        action_tokenizer_path=CONFIG["fast_tokenizer"],
        frames=1,
        action_frames=action_predict_frame,
        cur_frame_idx=3,
        data_type=args.data_type,
        use_flip=False
    )

    action_vocab_size = 2048
    dyn_vocab_size = 128

    last_act_token_id = tokenizer.pad_token_id - 1
    last_dynamic_token_id = last_act_token_id - action_vocab_size

    boa_token_id = tokenizer.encode(tokenizer.boa_token)[0]
    eoa_token_id = tokenizer.encode(tokenizer.eoa_token)[0]
    bod_token_id = tokenizer.encode(tokenizer.bod_token)[0]
    eod_token_id = tokenizer.encode(tokenizer.eod_token)[0]

    dyn_allowed_token_ids = list(range(last_dynamic_token_id - dyn_vocab_size  + 1, last_dynamic_token_id + 1)) + [eod_token_id]
    act_allowed_token_ids = list(range(last_act_token_id - action_vocab_size + 1, last_act_token_id + 1)) + [eoa_token_id]

    dyn_logits_processor = [ActionIDConstraintLogitsProcessor(dyn_allowed_token_ids)]
    act_logits_processor = [ActionIDConstraintLogitsProcessor(act_allowed_token_ids)]

    Dyn_GENERATION_CONFIG = GenerationConfig(
        pad_token_id=model.config.pad_token_id,
        bos_token_id=bod_token_id,
        eos_token_id=eod_token_id,
        do_sample=False,
    )

    Act_GENERATION_CONFIG = GenerationConfig(
        pad_token_id=model.config.pad_token_id,
        bos_token_id=boa_token_id,
        eos_token_id=eoa_token_id,
        do_sample=False,
    )

    max_dyn_tokens_between = 8  # bod→eod section allows at most 8 tokens before <eod>

    if data_args.data_type == "navsim_2dyna":
        dataset = Emu3Driving_Navsim_2VDynA_Dataset(data_args, tokenizer=tokenizer)
    else:
        raise NotImplementedError

    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=False
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=12,
        pin_memory=True,
        collate_fn=getattr(dataset, "collate_fn", None),
    )

    rank_indices = list(sampler)
    pbar = tqdm(
        zip(dataloader, rank_indices),
        total=len(rank_indices),
        desc=f"Rank {rank}",
        position=rank,
    )

    for batch, original_idx in pbar:
        # Move tensors to device
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)

        input_ids = batch["input_ids"]  # [1, L]
        attention_mask = batch["attention_mask"]  # [1, L]

        ids_1d = input_ids[0]
        mask_1d = attention_mask[0]

        # Find marker positions and cut at the second <bod> (inclusive)
        boa_positions = (ids_1d == boa_token_id).nonzero(as_tuple=False).flatten()
        if boa_positions.numel() != 2:
            raise ValueError
        bod_positions = (ids_1d == bod_token_id).nonzero(as_tuple=False).flatten()
        if bod_positions.numel() != 2:
            raise ValueError
        cut_idx = bod_positions[1].item()

        prompt_ids = ids_1d[: cut_idx + 1].unsqueeze(0)
        prompt_mask = mask_1d[: cut_idx + 1].unsqueeze(0)

        # Stage 1: generate dynamics from second <bod> to <eod> with dyn-specific constraints
        dyn_outputs = model.generate(
            prompt_ids,
            generation_config=Dyn_GENERATION_CONFIG,
            min_new_tokens=max_dyn_tokens_between,
            max_new_tokens=max_dyn_tokens_between + 1,
            logits_processor=dyn_logits_processor,
            attention_mask=prompt_mask,
            do_sample=False,
            eos_token_id=eod_token_id,
        )
        dyn_generated = dyn_outputs[:, prompt_ids.shape[1] :]  # new tokens only
        if dyn_generated.size(1) != max_dyn_tokens_between + 1:
            print(f"Warning: dyn_generated has less than 8 tokens between <bod> and <eod>, now is {dyn_generated.size(1)}")
        if dyn_generated.size(1) == 0 or dyn_generated[0, -1].item() != eod_token_id:
            dyn_generated = torch.cat([dyn_generated, torch.tensor([[eod_token_id]], device=device)], dim=1)
            print("Warning: dyn_generated does not end with <eod>, added it")

        # Stage 2: append <boa> and generate actions to <eoa> with action-specific constraints
        boa_token = torch.tensor([[boa_token_id]], device=device)
        act_prompt_ids = torch.cat([prompt_ids, dyn_generated, boa_token], dim=1)
        act_prompt_mask = torch.ones_like(act_prompt_ids, dtype=prompt_mask.dtype, device=device)

        act_outputs = model.generate(
            act_prompt_ids,
            generation_config=Act_GENERATION_CONFIG,
            max_new_tokens=50,
            logits_processor=act_logits_processor,
            attention_mask=act_prompt_mask,
            do_sample=False,
            eos_token_id=eoa_token_id,
        )

        # Drop the prompt and final <eoa> if present
        outputs = act_outputs[:, act_prompt_ids.shape[1] :]
        if outputs.size(1) > 0 and outputs[0, -1].item() == eoa_token_id:
            outputs = outputs[:, :-1]

        processed_outputs = torch.tensor(last_act_token_id, device=outputs.device) - outputs
        processed_output_list = processed_outputs.cpu().numpy().tolist()

        action = torch.from_numpy(
            action_tokenizer.decode(
                processed_output_list,
                time_horizon=action_predict_frame,
                action_dim=3,
            )[0]
        ).to(device)

        action_denorm = 0.5 * (action + 1) * (action_high - action_low) + action_low

        token_name = token_list[original_idx]
        output_dict = {"action": action_denorm.cpu().numpy().tolist()}

        if DEBUG:
            gt_action = batch["action"].squeeze(0)
            gt_action_denorm = (
                0.5 * (gt_action + 1) * (action_high - action_low) + action_low
            )
            output_dict["action_gt_denorm"] = gt_action_denorm.cpu().numpy().tolist()

            action_gt_id = action_tokenizer(gt_action.cpu())
            action_gt_decode = action_tokenizer.decode(
                action_gt_id,
                time_horizon=action_predict_frame,
                action_dim=3,
            )
            action_gt_decode = torch.tensor(action_gt_decode, device=device)[0]
            gt_action_denorm_decode = (
                0.5 * (action_gt_decode + 1) * (action_high - action_low) + action_low
            )
            output_dict["action_gt_denorm_decode"] = (
                gt_action_denorm_decode.cpu().numpy().tolist()
            )

        output_path = os.path.join(CONFIG["output_dir"], f"{token_name}.json")
        with open(output_path, "w") as f:
            json.dump(output_dict, f, indent=4)

        pbar.set_postfix_str(f"Saved {token_name}.json")

    pbar.close()

    dist.barrier()
    if rank == 0:
        print("All processes done.")


if __name__ == "__main__":
    main()
