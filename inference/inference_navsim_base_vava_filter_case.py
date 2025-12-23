import os, sys

CODE_DIR = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei"
NAVSIM_ROOT = os.path.join(CODE_DIR, "inference", "navsim", "navsim")

# Hard-pin navsim to expected source tree
if NAVSIM_ROOT not in sys.path:
    sys.path.insert(0, NAVSIM_ROOT)

# Optional: hard-pin other local deps as well (keeps things consistent)
EMU3_ROOT = os.path.join(CODE_DIR, "reference", "Emu3")
TRAIN_ROOT = os.path.join(CODE_DIR, "train")
for p in [EMU3_ROOT, TRAIN_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Debug once per process (can remove later)
try:
    import navsim
    if int(os.environ.get("RANK", "0")) == 0:
        print("[DEBUG] navsim:", navsim.__file__)
except Exception as e:
    print("[DEBUG] import navsim failed early:", repr(e))


import argparse
import json
import os
import pickle
import sys
from collections import defaultdict
from itertools import chain

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import AutoProcessor, GenerationConfig, LogitsProcessor

import warnings
warnings.filterwarnings("ignore")

import os
import os.path as osp
import json
import lzma
import pickle
import pathlib
from dataclasses import dataclass, field, asdict
from typing import Optional, List

project_root = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei"
data_root = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei"

from navsim.common.dataclasses import Trajectory
from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

# Locate repo roots (train / reference)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))

from emu3.mllm import Emu3Tokenizer, Emu3Base, Emu3BaseQuery, Emu3MoEConfig
from transformers.generation.logits_process import LogitsProcessorList

from train_base import DataArguments  # noqa: E402


train_dir = os.path.join(project_root, "train")
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)

from driving_datasets import (  # noqa: E402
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

class NavsimPDMReward:
    """
    TRL reward callable that mirrors Emu3AutoRegressive_GRPO's rollout/reward logic.

    - Extracts FAST action ids between <boa>/<eoa> from generated completion_ids.
    - Decodes to trajectory, denormalizes with norm_stats, converts to absolute SE2.
    - Looks up Navsim metric cache via token and computes PDM score as reward in [0, 1].
    """

    def __init__(
        self,
        tokenizer: Emu3Tokenizer,
        action_tokenizer_path: str,
        norm_stats_path: str,
        norm_stats_domain: str,
        metric_cache_root: str,
        action_frames: int,
        action_dim: int,
        max_action_tokens: int,
    ):
        self.tokenizer = tokenizer
        self.action_proc = AutoProcessor.from_pretrained(action_tokenizer_path, trust_remote_code=True)
        self.last_vocab_idx = tokenizer.pad_token_id - 1
        self.eoa_id = getattr(tokenizer, "eoa_token_id", 151845)
        self.boa_id = getattr(tokenizer, "boa_token_id", tokenizer.encode(tokenizer.boa_token)[0])
        self.allowed_start = self.last_vocab_idx - int(self.action_proc.vocab_size) + 1
        self.max_action_tokens = max_action_tokens
        self.action_frames = action_frames
        self.action_dim = action_dim

        with open(norm_stats_path, "r") as f:
            cfg = json.load(f)
        stats = cfg["norm_stats"][norm_stats_domain]
        self.action_low = torch.tensor(stats["q01"], dtype=torch.float32)
        self.action_high = torch.tensor(stats["q99"], dtype=torch.float32)

        self.metric_loader = MetricCacheLoader(pathlib.Path(metric_cache_root))
        sampling = TrajectorySampling(time_horizon=4, interval_length=0.1)
        self.simulator = PDMSimulator(sampling)
        self.scorer = PDMScorer(sampling, PDMScorerConfig())
        self.cache_dict = {}

    @staticmethod
    def _relative_to_absolute_se2(rel_traj: torch.Tensor) -> torch.Tensor:
        """
        Convert relative SE2 trajectories to absolute coordinates per sample.
        rel_traj: [N, H, 3] with (dx, dy, dyaw) in local frame of previous timestep
        returns: [N, H, 3] absolute (x, y, yaw) with initial pose (0,0,0)
        """
        if rel_traj.numel() == 0:
            return rel_traj
        N, H, D = rel_traj.shape
        assert D == 3, "Expected action_dim=3 for SE2 trajectory"
        abs_traj = torch.zeros_like(rel_traj)
        for i in range(N):
            x = 0.0
            y = 0.0
            yaw = 0.0
            for t in range(H):
                dx, dy, dyaw = rel_traj[i, t]
                cos_y = torch.cos(torch.tensor(yaw, dtype=rel_traj.dtype, device=rel_traj.device))
                sin_y = torch.sin(torch.tensor(yaw, dtype=rel_traj.dtype, device=rel_traj.device))
                gdx = cos_y * dx - sin_y * dy
                gdy = sin_y * dx + cos_y * dy
                x = x + float(gdx)
                y = y + float(gdy)
                yaw = float(((yaw + float(dyaw)) + 3.141592653589793) % (2 * 3.141592653589793) - 3.141592653589793)
                abs_traj[i, t, 0] = x
                abs_traj[i, t, 1] = y
                abs_traj[i, t, 2] = yaw
        return abs_traj

    def _decode_completion(self, ids: List[int]) -> Optional[torch.Tensor]:
        if ids is None or len(ids) == 0:
            return None
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        ids = [int(t) for t in ids]

        if self.boa_id in ids:
            start_idx = ids.index(self.boa_id) + 1
        else:
            return None

        action_band = []
        for t in ids[start_idx:]:
            if t == self.eoa_id:
                break
            if self.allowed_start <= t <= self.last_vocab_idx:
                action_band.append(int(t))
            if len(action_band) >= self.max_action_tokens:
                break

        if len(action_band) == 0:
            return None

        fast_ids = [int(self.last_vocab_idx - t) for t in action_band]
        decoded = self.action_proc.decode(
            [fast_ids],
            time_horizon=self.action_frames,
            action_dim=self.action_dim,
        )
        traj_norm = torch.tensor(decoded, dtype=torch.float32)
        traj_world = 0.5 * (traj_norm + 1.0) * (self.action_high - self.action_low) + self.action_low
        traj_world = self._relative_to_absolute_se2(traj_world)
        return traj_world

    def _load_cache(self, token_hex: str):
        path = self.metric_loader.metric_cache_paths.get(token_hex)
        if path is None:
            return None
        with lzma.open(path, "rb") as f:
            cache = pickle.load(f)
        return cache

    def __call__(self, prompts, completions, completion_ids, token, **kwargs):
        rewards = []
        for ids, tok in zip(completion_ids, token):
            traj_world = self._decode_completion(ids)
            if traj_world is None:
                rewards.append(0.0)
                continue
            cache = self._load_cache(tok)
            if cache is None:
                raise ValueError(f"{tok} is None in metric cache.")
            traj_tensor = traj_world[0] if traj_world.dim() == 3 else traj_world
            traj = Trajectory(traj_tensor.cpu().numpy())
            pdm_result = pdm_score(
                metric_cache=cache,
                model_trajectory=traj,
                future_sampling=self.simulator.proposal_sampling,
                simulator=self.simulator,
                scorer=self.scorer,
            )
            rewards.append(float(asdict(pdm_result)["score"]))
        return rewards

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emu_hub", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--train_meta_pkl", required=True, type=str)
    parser.add_argument("--metric_cache_root", required=True, type=str)
    parser.add_argument("--norm_stats_path", required=True, type=str)
    parser.add_argument("--output_pkl", required=True, type=str)
    parser.add_argument("--data_type", type=str, default="navsim_vava")
    parser.add_argument("--num_latent_tokens", type=int, default=0)
    parser.add_argument("--use_fut_num", type=int, default=0)
    parser.add_argument("--dyna_latent_size", type=int, default=0)
    parser.add_argument("--num_rollouts", type=int, default=8)
    parser.add_argument("--max_action_tokens", type=int, default=15)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--norm_stats_domain", type=str, default="libero")
    parser.add_argument("--num_workers", type=int, default=8)
    return parser.parse_args()


def setup_distributed():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size


def main():
    args = parse_args()

    torch.set_grad_enabled(False)

    CONFIG = {
        "emu_hub": args.emu_hub,
        "train_meta_pkl": args.train_meta_pkl,
        "vq_hub": f"{data_root}/pretrained_models/Emu3-Stage1",
        "fast_tokenizer": f"{data_root}/pretrained_models/fast",
    }

    action_predict_frame = 8  # rollout horizon

    rank, world_size = setup_distributed()
    device = f"cuda:{rank}"

    tokenizer = Emu3Tokenizer.from_pretrained(CONFIG["vq_hub"], model_max_length=1400, use_fast=False)
    action_tokenizer = AutoProcessor.from_pretrained(CONFIG["fast_tokenizer"], trust_remote_code=True)

    model_cls = Emu3BaseQuery if args.data_type == "navsim_2dyna_query" else Emu3Base
    model = (
        model_cls.from_pretrained(
            CONFIG["emu_hub"],
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        .to(device)
        .eval()
    )

    eoa_token_id = getattr(tokenizer, "eoa_token_id", tokenizer.encode(tokenizer.eoa_token)[0])
    boa_token_id = tokenizer.encode(tokenizer.boa_token)[0]
    bod_token_id = tokenizer.encode(tokenizer.bod_token)[0]

    generation_config = GenerationConfig(
        pad_token_id=model.config.pad_token_id,
        bos_token_id=model.config.bos_token_id,
        eos_token_id=eoa_token_id,
        do_sample=True,
        temperature=args.temperature,
    )
    expected_dyn_tokens = args.num_latent_tokens * args.use_fut_num if "dyn" in args.data_type else 0
    if "dyn" in args.data_type:
        min_new_tokens = args.max_action_tokens + expected_dyn_tokens + 3
    else:
        min_new_tokens = args.max_action_tokens + 2
    max_new_tokens = max(args.max_new_tokens, min_new_tokens)

    last_token_id = tokenizer.pad_token_id - 1
    dyna_latent_size = args.dyna_latent_size

    if "dyn" in args.data_type:
        allowed_token_ids = list(
            range(last_token_id - action_tokenizer.vocab_size - dyna_latent_size + 1, last_token_id + 1)
        ) + [
            eoa_token_id,
            tokenizer.encode(tokenizer.eod_token)[0],
            tokenizer.encode(tokenizer.fut_token)[0],
            boa_token_id,
        ]
    else:
        allowed_token_ids = list(range(last_token_id - action_tokenizer.vocab_size + 1, last_token_id + 1)) + [
            eoa_token_id
        ]

    logits_processor = [ActionIDConstraintLogitsProcessor(allowed_token_ids)]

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
        use_flip=False,
        num_latent_tokens=args.num_latent_tokens,
        use_fut_num=args.use_fut_num,
    )

    if data_args.data_type == "navsim" or data_args.data_type == "navsim_vava":
        dataset = Emu3Driving_Navsim_2VA_Dataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "navsim_vava_query":
        dataset = Emu3Driving_Navsim_2VA_Query_Dataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "navsim_2dyna":
        dataset = Emu3Driving_Navsim_2VDynA_Dataset(data_args, tokenizer=tokenizer)
    elif data_args.data_type == "navsim_2dyna_query":
        dataset = Emu3Driving_Navsim_2VDynA_Query_Dataset(data_args, tokenizer=tokenizer)
    else:
        raise NotImplementedError(f"Unsupported data_type {data_args.data_type}")

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=getattr(dataset, "collate_fn", None),
    )

    reward_fn = NavsimPDMReward(
        tokenizer=tokenizer,
        action_tokenizer_path=CONFIG["fast_tokenizer"],
        norm_stats_path=args.norm_stats_path,
        norm_stats_domain=args.norm_stats_domain,
        metric_cache_root=args.metric_cache_root,
        action_frames=action_predict_frame,
        action_dim=3,
        max_action_tokens=args.max_action_tokens,
    )
    reward_fn.__name__ = reward_fn.__class__.__name__

    os.makedirs(args.output_dir, exist_ok=True)

    rank_indices = list(sampler)
    pbar = tqdm(
        zip(dataloader, rank_indices),
        total=len(rank_indices),
        desc=f"Rank {rank}",
        position=rank,
    )

    local_bad_indices = []
    local_reward_log = {}

    for batch, original_idx in pbar:
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device, non_blocking=True)

        token_hex = dataset.data[original_idx].get("token", None)
        if token_hex is None:
            raise ValueError("Missing token in data.")

        input_ids = batch["input_ids"]  # [1, L]
        attention_mask = batch["attention_mask"]  # [1, L]

        ids_1d = input_ids[0]
        mask_1d = attention_mask[0]

        boa_positions = (ids_1d == boa_token_id).nonzero(as_tuple=False).flatten()
        if boa_positions.numel() < 2:
            raise ValueError("Expected two <boa> tokens in the prompt.")

        if "dyn" in data_args.data_type:
            bod_positions = (ids_1d == bod_token_id).nonzero(as_tuple=False).flatten()
            if bod_positions.numel() != 1:
                raise ValueError("Dynamic sample missing <bod>.")
            cut_idx = bod_positions[0].item()
        else:
            cut_idx = boa_positions[1].item()

        prompt_ids = ids_1d[: cut_idx + 1].unsqueeze(0)
        prompt_mask = mask_1d[: cut_idx + 1].unsqueeze(0)

        outputs = model.generate(
            prompt_ids,
            generation_config=generation_config,
            max_new_tokens=max_new_tokens,
            logits_processor=logits_processor,
            attention_mask=prompt_mask,
            num_return_sequences=args.num_rollouts,
            do_sample=True,
            temperature=args.temperature,
        )

        generated_tokens = outputs[:, prompt_ids.shape[1] :]
        completion_ids = [seq.tolist() for seq in generated_tokens]

        rewards = reward_fn(
            prompts=None,
            completions=None,
            completion_ids=completion_ids,
            token=[token_hex] * len(completion_ids),
        )
        rewards = np.array(rewards)

        reward_range = rewards.max() - rewards.min()
        reward_std = rewards.std()

        if reward_range > 0.05 and reward_std > 0.01:
            local_bad_indices.append(original_idx)
            local_reward_log[token_hex] = rewards.tolist()
        elif np.isclose(rewards.min(), 0.0):
            local_bad_indices.append(original_idx)
            local_reward_log[token_hex] = rewards.tolist()
            print(f"All rewards are 0.0 for token {token_hex}, rewards is {rewards}.")

        pbar.set_postfix_str(f"rew_min={min(rewards):.3f} max={max(rewards):.3f} keep={len(local_bad_indices)}")

    pbar.close()
    dist.barrier()

    # 1) each rank writes its own bad indices to disk
    rank_indices_path = os.path.join(args.output_dir, f"rank_{rank}_bad_indices.pkl")
    with open(rank_indices_path, "wb") as f:
        pickle.dump(local_bad_indices, f)

    # 2) save per-rank reward trace for debugging (keep your existing logic)
    rank_log_path = os.path.join(args.output_dir, f"rank_{rank}_bad_rewards.json")
    with open(rank_log_path, "w") as f:
        json.dump(local_reward_log, f, indent=2)

    # Ensure all ranks have finished writing files
    dist.barrier()

    # 3) rank0 merges all ranks' indices and writes filtered dataset
    if rank == 0:
        merged = set()
        for r in range(world_size):
            p = os.path.join(args.output_dir, f"rank_{r}_bad_indices.pkl")
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing bad indices file from rank {r}: {p}")
            with open(p, "rb") as f:
                merged.update(pickle.load(f))

        all_bad_indices = sorted(merged)

        out_dir = os.path.dirname(args.output_pkl)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        filtered_data = [dataset.data[i] for i in all_bad_indices]
        with open(args.output_pkl, "wb") as f:
            pickle.dump(filtered_data, f)

        print(f"Saved {len(filtered_data)} samples to {args.output_pkl}")

    dist.barrier()
    if rank == 0:
        print("All processes done.")


if __name__ == "__main__":
    main()
