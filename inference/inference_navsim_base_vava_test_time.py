import os
import sys
import argparse
import time
import warnings

import numpy as np
import torch
from tqdm import tqdm
from transformers import GenerationConfig, AutoProcessor, LogitsProcessor

warnings.filterwarnings("ignore")

# project_root and data_root should match inference_navsim_base_vava.py
project_root = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei"
data_root = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei"

train_dir = os.path.join(project_root, "train")
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)

emu3_path = os.path.join(project_root, "reference", "Emu3")
if emu3_path not in sys.path:
    sys.path.insert(0, emu3_path)

from emu3.mllm import Emu3Tokenizer
from emu3.mllm.modeling_emu3 import Emu3Base, Emu3BaseQuery
from train_base import DataArguments
from driving_datasets import (
    Emu3Driving_Navsim_2VA_Dataset,
    Emu3Driving_Navsim_2VA_Query_Dataset,
    Emu3Driving_Navsim_2VDynA_Dataset,
    Emu3Driving_Navsim_2VDynA_Query_Dataset,
)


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


class NavsimDynActionGrammarLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        *,
        bod_id: int,
        eod_id: int,
        boa_id: int,
        eoa_id: int,
        dyn_start: int,
        dyn_end: int,
        action_start: int,
        action_end: int,
        expected_dyn_tokens: int,
        max_action_tokens: int,
        min_action_tokens: int = 1,
    ):
        self.bod_id = int(bod_id)
        self.eod_id = int(eod_id)
        self.boa_id = int(boa_id)
        self.eoa_id = int(eoa_id)

        self.expected_dyn_tokens = int(expected_dyn_tokens)
        self.max_action_tokens = int(max_action_tokens)
        self.min_action_tokens = int(min_action_tokens)

        self._dyn_ids = torch.arange(int(dyn_start), int(dyn_end) + 1, dtype=torch.long)
        self._act_ids = torch.arange(int(action_start), int(action_end) + 1, dtype=torch.long)

    def _keep_only(self, row_scores: torch.Tensor, allowed: torch.Tensor):
        keep = row_scores.index_select(0, allowed)
        row_scores.fill_(float("-inf"))
        row_scores.index_copy_(0, allowed, keep)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        B = scores.size(0)
        device = scores.device
        dyn_ids = self._dyn_ids.to(device)
        act_ids = self._act_ids.to(device)
        eoa_only = torch.tensor([self.eoa_id], device=device, dtype=torch.long)

        for b in range(B):
            ids = input_ids[b]
            bod_pos = (ids == self.bod_id).nonzero(as_tuple=False)
            if bod_pos.numel() == 0:
                continue
            last_bod = int(bod_pos[-1].item())
            after_bod = int(ids.numel() - last_bod - 1)

            if after_bod < self.expected_dyn_tokens:
                self._keep_only(scores[b], dyn_ids)
                continue

            if after_bod == self.expected_dyn_tokens:
                self._keep_only(scores[b], torch.tensor([self.eod_id], device=device, dtype=torch.long))
                continue

            if after_bod == self.expected_dyn_tokens + 1:
                self._keep_only(scores[b], torch.tensor([self.boa_id], device=device, dtype=torch.long))
                continue

            boa_pos = (ids == self.boa_id).nonzero(as_tuple=False)
            if boa_pos.numel() == 0:
                self._keep_only(scores[b], torch.tensor([self.boa_id], device=device, dtype=torch.long))
                continue

            last_boa = int(boa_pos[-1].item())
            tail = ids[last_boa + 1 :]

            if (tail == self.eoa_id).any():
                continue

            act_count = int(tail.numel())
            if act_count >= self.max_action_tokens:
                self._keep_only(scores[b], eoa_only)
                continue

            if act_count < self.min_action_tokens:
                self._keep_only(scores[b], act_ids)
                continue

            allowed = torch.cat([act_ids, eoa_only], dim=0)
            self._keep_only(scores[b], allowed)

        return scores


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emu_hub", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--train_meta_pkl", required=True, type=str)
    parser.add_argument("--data_type", type=str, default="navsim_2dyna_query")
    parser.add_argument("--num_latent_tokens", type=int, default=8)
    parser.add_argument("--use_fut_num", type=int, default=2)
    parser.add_argument("--dyna_latent_size", type=int, default=128)
    parser.add_argument("--num_random_samples", type=int, default=50)
    parser.add_argument("--warmup_iterations", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_prompt(sample, data_type, boa_token_id, bod_token_id):
    input_ids = sample["input_ids"]
    attention_mask = sample["attention_mask"]

    if input_ids.dim() == 2:
        ids_1d = input_ids[0]
        mask_1d = attention_mask[0]
    else:
        ids_1d = input_ids
        mask_1d = attention_mask

    if "dyn" in data_type:
        bod_positions = (ids_1d == bod_token_id).nonzero(as_tuple=False).flatten()
        if bod_positions.numel() != 1:
            raise ValueError("Expected exactly one <bod> token in prompt.")
        cut_idx = bod_positions[0].item()
    else:
        boa_positions = (ids_1d == boa_token_id).nonzero(as_tuple=False).flatten()
        if boa_positions.numel() != 2:
            raise ValueError("Expected exactly two <boa> tokens in prompt.")
        cut_idx = boa_positions[1].item()

    prompt_ids = ids_1d[: cut_idx + 1].unsqueeze(0)
    prompt_mask = mask_1d[: cut_idx + 1].unsqueeze(0)
    return prompt_ids, prompt_mask


def main():
    args = parse_args()

    config = {
        "emu_hub": args.emu_hub,
        "output_dir": args.output_dir,
        "train_meta_pkl": args.train_meta_pkl,
        "vq_hub": f"{data_root}/pretrained_models/Emu3-Stage1",
        "fast_tokenizer": f"{data_root}/pretrained_models/fast",
    }

    device = "cuda:0"

    data_args = DataArguments(
        data_path=config["train_meta_pkl"],
        actions=True,
        driving=True,
        use_previous_actions=True,
        actions_format="fast",
        action_tokenizer_path=config["fast_tokenizer"],
        frames=1,
        action_frames=8,
        cur_frame_idx=3,
        data_type=args.data_type,
        use_flip=False,
        num_latent_tokens=args.num_latent_tokens,
        use_fut_num=args.use_fut_num,
    )

    if data_args.data_type == "navsim_2dyna_query":
        model = (
            Emu3BaseQuery.from_pretrained(
                config["emu_hub"],
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
            .to(device)
            .eval()
        )
    else:
        model = (
            Emu3Base.from_pretrained(
                config["emu_hub"],
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
            .to(device)
            .eval()
        )

    tokenizer = Emu3Tokenizer.from_pretrained(config["vq_hub"], model_max_length=1400, use_fast=False)
    action_tokenizer = AutoProcessor.from_pretrained(config["fast_tokenizer"], trust_remote_code=True)

    last_token_id = tokenizer.pad_token_id - 1
    V = int(action_tokenizer.vocab_size)
    dyna_latent_size = int(args.dyna_latent_size)

    boa_token_id = tokenizer.encode(tokenizer.boa_token)[0]
    bod_token_id = tokenizer.encode(tokenizer.bod_token)[0]
    eod_token_id = tokenizer.encode(tokenizer.eod_token)[0]
    eoa_token_id = tokenizer.encode(tokenizer.eoa_token)[0]

    action_start = last_token_id - V + 1
    action_end = last_token_id
    dyn_end = action_start - 1
    dyn_start = dyn_end - dyna_latent_size + 1

    expected_dyn_tokens = int(args.num_latent_tokens * args.use_fut_num)

    if "dyn" in data_args.data_type:
        logits_processor = [
            NavsimDynActionGrammarLogitsProcessor(
                bod_id=bod_token_id,
                eod_id=eod_token_id,
                boa_id=boa_token_id,
                eoa_id=eoa_token_id,
                dyn_start=dyn_start,
                dyn_end=dyn_end,
                action_start=action_start,
                action_end=action_end,
                expected_dyn_tokens=expected_dyn_tokens,
                max_action_tokens=15,
                min_action_tokens=2,
            )
        ]
    else:
        allowed_token_ids = list(range(action_start, action_end + 1)) + [eoa_token_id]
        logits_processor = [ActionIDConstraintLogitsProcessor(allowed_token_ids)]

    if data_args.data_type in ("navsim", "navsim_vava"):
        dataset = Emu3Driving_Navsim_2VA_Dataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "navsim_vava_query":
        dataset = Emu3Driving_Navsim_2VA_Query_Dataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "navsim_2dyna":
        dataset = Emu3Driving_Navsim_2VDynA_Dataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "navsim_2dyna_query":
        dataset = Emu3Driving_Navsim_2VDynA_Query_Dataset(data_args, tokenizer=tokenizer)
    else:
        raise NotImplementedError

    if len(dataset) < args.num_random_samples:
        raise ValueError(
            f"Need at least {args.num_random_samples} samples, but found {len(dataset)}."
        )

    rng = np.random.default_rng(args.seed)
    selected_indices = rng.permutation(len(dataset))[: args.num_random_samples]
    prompts = []
    for idx in selected_indices:
        sample = dataset[idx]
        prompt_ids, prompt_mask = build_prompt(sample, data_args.data_type, boa_token_id, bod_token_id)
        prompts.append((prompt_ids, prompt_mask))

    generation_config = GenerationConfig(
        pad_token_id=model.config.pad_token_id,
        bos_token_id=model.config.bos_token_id,
        eos_token_id=eoa_token_id,
        do_sample=False,
    )

    print("Warming up...")
    warmup_prompt_ids, warmup_prompt_mask = prompts[0]
    with torch.inference_mode():
        for _ in range(args.warmup_iterations):
            _ = model.generate(
                input_ids=warmup_prompt_ids.to(device),
                generation_config=generation_config,
                max_new_tokens=args.max_new_tokens,
                logits_processor=logits_processor,
                attention_mask=warmup_prompt_mask.to(device),
            )
    print("Warm-up finished.\n")

    latency_by_L = {}
    pbar = tqdm(range(1, args.max_new_tokens + 1), desc="Benchmarking L")
    with torch.inference_mode():
        for L in pbar:
            total_time_for_L = 0.0
            tmp_gen_cfg = GenerationConfig(**generation_config.to_diff_dict())
            tmp_gen_cfg.eos_token_id = -1

            for prompt_ids, prompt_mask in prompts:
                torch.cuda.synchronize()
                start_time = time.time()

                _ = model.generate(
                    input_ids=prompt_ids.to(device),
                    generation_config=tmp_gen_cfg,
                    max_new_tokens=L,
                    logits_processor=logits_processor,
                    attention_mask=prompt_mask.to(device),
                )

                torch.cuda.synchronize()
                total_time_for_L += time.time() - start_time

            avg_ms = (total_time_for_L / len(prompts)) * 1000
            latency_by_L[L] = avg_ms
            pbar.set_postfix_str(f"L={L}, latency={avg_ms:.2f}ms")

    os.makedirs(config["output_dir"], exist_ok=True)
    output_path = os.path.join(config["output_dir"], "latency_by_L.txt")
    with open(output_path, "w") as f:
        f.write("# L\tavg_latency_ms\n")
        for L, ms in latency_by_L.items():
            f.write(f"{L}\t{ms:.4f}\n")

    print(f"\nAll done! Results saved to {output_path}")


if __name__ == "__main__":
    main()
