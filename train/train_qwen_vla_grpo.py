#!/usr/bin/env python3
"""
Unified training script for Qwen-VL VLA model
Combines Qwen-VL's multimodal capabilities with VLA action prediction
"""
import os
import sys
import logging
import pathlib
import pickle
from pathlib import Path
import torch
import torch.nn as nn
import transformers
from transformers import HfArgumentParser
import random
import numpy as np
from typing import Dict, Optional, List

# Add paths to import Qwen-VL components
qwen_vl_path = Path(__file__).parent.parent / "reference" / "Qwen2.5-VL" / "qwen-vl-finetune"
custom_qwen_model_path = Path(__file__).parent.parent / "reference" / "Qwen2.5-VL" / "model"
sys.path.append(str(qwen_vl_path))
sys.path.insert(0, str(custom_qwen_model_path))

# Ensure trainer monkey patches (optimizer grouping, print helpers) are applied
import qwenvl.train.trainer  # noqa: F401

# Optional utilities from trainer
from qwenvl.train.trainer import replace_qwen2_vl_attention_class  # noqa: F401

from modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from transformers import AutoTokenizer, AutoProcessor

import transformers.trainer as _trainer
from transformers.utils import import_utils as _iu

## GRPO ##
import warnings
from collections import defaultdict
from types import MethodType
import os.path as osp
import json
import lzma
import copy
from dataclasses import dataclass, field, asdict

from trl import GRPOTrainer
from transformers.generation.logits_process import LogitsProcessorList
from transformers.generation.logits_process import LogitsProcessor

from inference.navsim.navsim.navsim.common.dataclasses import Trajectory
from inference.navsim.navsim.navsim.common.dataloader import MetricCacheLoader
from inference.navsim.navsim.navsim.evaluate.pdm_score import pdm_score
from inference.navsim.navsim.navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
    PDMScorer,
    PDMScorerConfig,
)
from inference.navsim.navsim.navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
from navsim.visualization.plots import BEV_PLOT_CONFIG, TRAJECTORY_CONFIG, configure_bev_ax, configure_ax
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


def _skip_check():
    return None
 
_iu.check_torch_load_is_safe = _skip_check
_trainer.check_torch_load_is_safe = _skip_check

from qwenvl.dataset.data_qwen_vla import (
    LazySupervisedNavsim2VA_Lat_GRPO_Dataset
)
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    GRPOTrainingArguments,
)

# Import VLA-specific components
sys.path.append(str(qwen_vl_path / "qwenvl" / "utils"))
from token_utils import smart_load_model_and_tokenizer, prepare_action_tokenizer_mapping, check_and_add_vla_tokens

local_rank = None

def rank0_print(*args):
    if local_rank == 0:
        print(*args)

def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)

def setup_vla_model_and_tokenizer(model_args, training_args):
    """
    Complete VLA model setup: load model, configure training parameters, and set up tokenizer
    """
    
    model_type = getattr(model_args, "model_type", "qwen2.5vl")
    # Load tokenizer first
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        attn_implementation="flash_attention_2",
        torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        trust_remote_code=True,
    )
    
    tokenizer, model, _ = check_and_add_vla_tokens(tokenizer, model)
    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path, use_fast=True, padding_side='left')
    image_processor = processor.image_processor
    # image_processor = AutoProcessor.from_pretrained(model_args.model_name_or_path).image_processor

    bev_token_id = tokenizer.encode('<bev_query>')[0]
    lat_token_id = tokenizer.encode('<lat_query>')[0]
    model.bev_query_id = bev_token_id
    model.lat_query_id = lat_token_id

    # Set tokenizer parameters
    tokenizer.model_max_length = training_args.model_max_length
    tokenizer.padding_side = "right"
    
    # Configure model for training
    model.config.use_cache = False
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    
    # Configure which parts of the model to train
    # Vision encoder
    if getattr(model_args, 'tune_mm_vision', True):
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
        rank0_print("Vision encoder: TRAINABLE")
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False
        rank0_print("Vision encoder: FROZEN")
    
    # Vision-language connector (merger)
    if getattr(model_args, 'tune_mm_mlp', True):
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
        rank0_print("Vision-language merger: TRAINABLE")
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False
        rank0_print("Vision-language merger: FROZEN")
    
    # Language model
    if getattr(model_args, 'tune_mm_llm', True):
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
        rank0_print("Language model: TRAINABLE")
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False
        rank0_print("Language model: FROZEN")
    
    return model, tokenizer, image_processor, model_type, processor

def setup_vla_data_args(data_args, image_processor, model_type):
    """Setup data arguments for VLA training"""
    # Standard Qwen-VL data args
    data_args.image_processor = image_processor
    data_args.model_type = model_type
    if hasattr(data_args, 'max_pixels'):
        data_args.image_processor.max_pixels = getattr(data_args, 'max_pixels', 1280*28*28)
    if hasattr(data_args, 'min_pixels'):
        data_args.image_processor.min_pixels = getattr(data_args, 'min_pixels', 256*28*28)
        
    data_args.image_processor.size = {
        "longest_edge": data_args.max_pixels,
        "shortest_edge": data_args.min_pixels
    }
    
    # VLA-specific args (with defaults)
    data_args.use_actions = getattr(data_args, 'use_actions', True)
    data_args.actions_format = getattr(data_args, 'actions_format', 'fast')
    data_args.action_tokenizer_path = getattr(data_args, 'action_tokenizer_path', None)
    data_args.action_dim = getattr(data_args, 'action_dim', 3)  # steering, acceleration, braking
    
    # Driving-specific args
    data_args.use_previous_actions = getattr(data_args, 'use_previous_actions', False)
    data_args.cur_frame_idx = getattr(data_args, 'cur_frame_idx', 3)
    
    rank0_print(f"VLA Data Config:")
    rank0_print(f"  - use_actions: {data_args.use_actions}")
    rank0_print(f"  - actions_format: {data_args.actions_format}")
    rank0_print(f"  - action_tokenizer_path: {data_args.action_tokenizer_path}")
    rank0_print(f"  - action_dim: {data_args.action_dim}")
    
    return data_args

def setup_vla_processor(processor, tokenizer, image_processor, data_args):
    """Setup VLA processor with tokenizer and image processor"""
    chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    pr_tokenizer = copy.deepcopy(tokenizer)
    pr_tokenizer.apply_chat_template(chat_template, tokenize=False, add_generation_prompt=True)
    processor.tokenizer = pr_tokenizer
    image_processor.max_pixels = data_args.max_pixels
    image_processor.min_pixels = data_args.min_pixels
    processor.image_processor = image_processor
    return processor


class NavsimDynActionGrammarLogitsProcessor(LogitsProcessor):
    """
    Enforce grammar (variable-length action):
      (<bod> if not present)
      dyn_token x expected_dyn_tokens
      <eod>
      <boa>
      action_token x <= max_action_tokens
      <eoa> (model decides when to stop, after min_action_tokens)
    """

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
        min_action_tokens: int = 3,
    ):
        self.bod_id = int(bod_id)
        self.eod_id = int(eod_id)
        self.boa_id = int(boa_id)
        self.eoa_id = int(eoa_id)

        assert dyn_start <= dyn_end
        assert action_start <= action_end
        self.expected_dyn_tokens = int(expected_dyn_tokens)
        self.max_action_tokens = int(max_action_tokens)
        self.min_action_tokens = int(min_action_tokens)

        self._dyn_ids = torch.arange(dyn_start, dyn_end + 1, dtype=torch.long)
        self._act_ids = torch.arange(action_start, action_end + 1, dtype=torch.long)

    def _keep_only(self, row_scores: torch.Tensor, allowed: torch.Tensor):
        keep = row_scores.index_select(0, allowed)
        row_scores.fill_(float("-inf"))
        row_scores.index_copy_(0, allowed, keep)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        B = scores.size(0)
        device = scores.device
        dyn_ids = self._dyn_ids.to(device)
        act_ids = self._act_ids.to(device)
        eoa_tensor = torch.tensor([self.eoa_id], device=device, dtype=torch.long)

        for b in range(B):
            ids = input_ids[b]

            # 1) ensure <bod> exists (optional safety)
            bod_pos = (ids == self.bod_id).nonzero(as_tuple=False)
            if bod_pos.numel() == 0:
                allowed = torch.tensor([self.bod_id], device=device, dtype=torch.long)
                self._keep_only(scores[b], allowed)
                continue

            last_bod = int(bod_pos[-1].item())
            after_bod = int(ids.numel() - last_bod - 1)

            # 2) dyn tokens (exactly expected_dyn_tokens)
            if after_bod < self.expected_dyn_tokens:
                self._keep_only(scores[b], dyn_ids)
                continue

            # 3) force <eod>
            if after_bod == self.expected_dyn_tokens:
                allowed = torch.tensor([self.eod_id], device=device, dtype=torch.long)
                self._keep_only(scores[b], allowed)
                continue

            # 4) force <boa>
            if after_bod == self.expected_dyn_tokens + 1:
                allowed = torch.tensor([self.boa_id], device=device, dtype=torch.long)
                self._keep_only(scores[b], allowed)
                continue

            # 5) action segment (variable-length, allow <eoa>)
            boa_pos = (ids == self.boa_id).nonzero(as_tuple=False)
            if boa_pos.numel() == 0:
                allowed = torch.tensor([self.boa_id], device=device, dtype=torch.long)
                self._keep_only(scores[b], allowed)
                continue

            last_boa = int(boa_pos[-1].item())
            tail = ids[last_boa + 1 :]  # tokens after <boa>

            # If already ended, do not interfere
            if (tail == self.eoa_id).any():
                continue

            act_count = int(tail.numel())

            # Hard cap: if too long, force <eoa>
            if act_count >= self.max_action_tokens:
                self._keep_only(scores[b], eoa_tensor)
                continue

            # Before minimum length: disallow <eoa>
            if act_count < self.min_action_tokens:
                self._keep_only(scores[b], act_ids)
                continue

            # Normal action stage: allow action vocab + <eoa>
            allowed = torch.cat([act_ids, eoa_tensor], dim=0)
            self._keep_only(scores[b], allowed)

        return scores


class NavsimGrammarLogitsProcessor(LogitsProcessor):
    """
    Enforce grammar (variable-length action):
      <boa>
      action_token x <= max_action_tokens
      <eoa> (model decides when to stop, after min_action_tokens)
    """

    def __init__(
        self,
        *,
        boa_id: int,
        eoa_id: int,
        action_start: int,
        action_end: int,
        max_action_tokens: int,
        min_action_tokens: int = 3,
    ):
        self.boa_id = int(boa_id)
        self.eoa_id = int(eoa_id)

        assert action_start <= action_end
        self.max_action_tokens = int(max_action_tokens)
        self.min_action_tokens = int(min_action_tokens)

        self._act_ids = torch.arange(action_start, action_end + 1, dtype=torch.long)

    def _keep_only(self, row_scores: torch.Tensor, allowed: torch.Tensor):
        keep = row_scores.index_select(0, allowed)
        row_scores.fill_(float("-inf"))
        row_scores.index_copy_(0, allowed, keep)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        B = scores.size(0)
        device = scores.device
        act_ids = self._act_ids.to(device)
        boa_tensor = torch.tensor([self.boa_id], device=device, dtype=torch.long)
        eoa_tensor = torch.tensor([self.eoa_id], device=device, dtype=torch.long)

        for b in range(B):
            ids = input_ids[b]
            # breakpoint()

            boa_pos = (ids == self.boa_id).nonzero(as_tuple=False)
            if boa_pos.numel() == 1:
                # 1) must start with <boa>
                self._keep_only(scores[b], boa_tensor)
                continue

            last_boa = int(boa_pos[-1].item())
            tail = ids[last_boa + 1 :]  # tokens after last <boa>

            # If already ended, do not interfere
            if (tail == self.eoa_id).any():
                continue

            act_count = int(tail.numel())

            # 2) force <eoa> if too long
            if act_count >= self.max_action_tokens:
                self._keep_only(scores[b], eoa_tensor)
                continue

            # 3) before min length: only allow actions
            if act_count < self.min_action_tokens:
                self._keep_only(scores[b], act_ids)
                continue

            # 4) normal: allow actions + <eoa>
            allowed = torch.cat([act_ids, eoa_tensor], dim=0)
            self._keep_only(scores[b], allowed)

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
        tokenizer,
        action_tokenizer_path: str,
        norm_stats_path: str,
        metric_cache_root: str,
        action_frames: int,
        action_dim: int,
        max_action_tokens: int,
    ):
        self.tokenizer = tokenizer
        self.action_proc = AutoProcessor.from_pretrained(action_tokenizer_path, trust_remote_code=True)
        self.last_vocab_idx = tokenizer.pad_token_id - 1
        self.eoa_id = tokenizer.encode("<action_end>")[0]
        self.allowed_start = self.last_vocab_idx - int(self.action_proc.vocab_size) + 1
        self.boa_id = tokenizer.encode("<action_start>")[0]
        self.max_action_tokens = max_action_tokens
        self.action_frames = action_frames
        self.action_dim = action_dim

        with open(norm_stats_path, "r") as f:
            cfg = json.load(f)
        stats = cfg["norm_stats"]["libero"]
        self.action_low = torch.tensor(stats["q01"], dtype=torch.float32)
        self.action_high = torch.tensor(stats["q99"], dtype=torch.float32)

        self.metric_loader = MetricCacheLoader(pathlib.Path(metric_cache_root))
        sampling = TrajectorySampling(time_horizon=4, interval_length=0.1)
        self.simulator = PDMSimulator(sampling)
        self.scorer = PDMScorer(sampling, PDMScorerConfig())
        self.cache_dict = {}

        self.show_case = False
        if self.show_case:
            import os
            os.environ["NUPLAN_MAP_VERSION"] = "nuplan-maps-v1.0"
            os.environ["NUPLAN_MAPS_ROOT"] = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/maps"
            os.environ["NAVSIM_EXP_ROOT"] = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/exp"
            os.environ["NAVSIM_DEVKIT_ROOT"] = "/mnt/vdb1/shuyao_shang/navsim"
            os.environ["OPENSCENE_DATA_ROOT"] = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim"
            from hydra.core.global_hydra import GlobalHydra
            GlobalHydra.instance().clear()
            from pathlib import Path
            import hydra
            from hydra.utils import instantiate
            from hydra import initialize_config_dir, compose
            from hydra.utils import instantiate
            from navsim.common.dataloader import SceneLoader
            from navsim.common.dataclasses import SceneFilter, SensorConfig

            SPLIT = "trainval"
            FILTER = "navtrain"
            config_dir = "/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/inference/navsim/navsim/navsim/planning/script/config/common/train_test_split/scene_filter"
            with initialize_config_dir(config_dir=config_dir, version_base=None):
                cfg = compose(config_name=FILTER)  # FILTER = "navtrain"
            scene_filter = instantiate(cfg)
            openscene_data_root = Path(os.getenv("OPENSCENE_DATA_ROOT"))

            self.scene_loader = SceneLoader(
                openscene_data_root / f"navsim_logs/{SPLIT}",
                openscene_data_root / f"sensor_blobs/{SPLIT}",
                scene_filter,
                sensor_config=SensorConfig.build_all_sensors(),
            )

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

        # 必须从 <boa> 后开始读取 action 段，否则认为无效
        if self.boa_id in ids:
            start_idx = ids.index(self.boa_id) + 1
            # print(f"warning: ==============={start_idx}==========================")
            # print(f"================{ids}=============")
        else:
            return None

        # 只收集 action vocab 区间内的 token，遇到 <eoa> 或达到上限就停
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
        if token_hex in self.cache_dict:
            return self.cache_dict[token_hex]
        path = self.metric_loader.metric_cache_paths.get(token_hex)
        if path is None:
            return None
        path = path.replace("/mnt/vdb1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/metric_cache/train", "/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/data/navsim/metric_cache/train")
        with lzma.open(path, "rb") as f:
            cache = pickle.load(f)
        self.cache_dict[token_hex] = cache
        return cache

    def _save_token_trajectories_2x2(self, tok, traj_rew_list, experiment_path):
        """
        将同一个 token 的最多 4 条轨迹按 2x2 画在一张图里并保存。
        traj_rew_list: List[(traj_np or None, reward)]
        """

        # scene / human trajectory
        scene = self.scene_loader.get_scene_from_token(tok)
        trajectory_sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
        human_trajectory = scene.get_future_trajectory(trajectory_sampling.num_poses)

        frame_idx = scene.scene_metadata.num_history_frames - 1
        scene_token = scene.scene_metadata.initial_token

        # 2x2 子图
        base_w, base_h = BEV_PLOT_CONFIG["figure_size"]
        fig, axes = plt.subplots(2, 2, figsize=(base_w * 2, base_h * 2))
        axes = axes.flatten()

        # 取前 4 条（不足 4 条就少画几格）
        to_plot = traj_rew_list[:4]

        for i, ax in enumerate(axes):
            traj_np, rew = to_plot[i]
            add_configured_bev_on_ax(ax, scene.map_api, scene.frames[frame_idx])
            add_trajectory_to_bev_ax(ax, human_trajectory, TRAJECTORY_CONFIG["human"])
            agent_traj = Trajectory(traj_np)
            add_trajectory_to_bev_ax(ax, agent_traj, TRAJECTORY_CONFIG["agent"])
            configure_bev_ax(ax)
            configure_ax(ax)
            ax.set_title(f"reward={rew:.4f}")

        out_path = os.path.join(experiment_path, f"{scene_token}.png")
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    def __call__(self, prompts, completions, completion_ids, token, **kwargs):
        rewards = []
        # 按 token 收集 (traj_np, reward)
        traj_reward_by_tok = defaultdict(list)

        for ids, tok in zip(completion_ids, token):
            traj_world = self._decode_completion(ids)
            if traj_world is None:
                rewards.append(0.0)
                print("warning: traj_world is None!")
                continue
            cache = self._load_cache(tok)
            if cache is None:
                raise ValueError(f"{tok} is None in metric cache.")
            traj_tensor = traj_world[0] if traj_world.dim() == 3 else traj_world
            traj_np = traj_tensor.detach().cpu().numpy()
            traj_obj = Trajectory(traj_np)
            pdm_result = pdm_score(
                metric_cache=cache,
                model_trajectory=traj_obj,
                future_sampling=self.simulator.proposal_sampling,
                simulator=self.simulator,
                scorer=self.scorer,
            )
            rew = float(asdict(pdm_result)["score"])
            rewards.append(rew)
            traj_reward_by_tok[tok].append((traj_np, rew, ids))

        # for tok, traj_rew_list in traj_reward_by_tok.items():
        #     rews = [r for (_, r, _) in traj_rew_list]
        #     ids = [i for (_, _, i) in traj_rew_list]
        #     print("------------------------------------")
        #     print(f"{tok}:{rews}")
        #     for i in ids:
        #         print(i)
        #     print("------------------------------------")

        # 2) show：把某个 token 的 4 条轨迹按 2x2 保存到一张图
        if self.show_case:
            experiment_path = "/mnt/nvme0n1p1/yingyan.li/repo/ross_qwen/vis_case"
            for tok, traj_rew_list in traj_reward_by_tok.items():
                rews = [r for (_, r) in traj_rew_list]
                print(f"{tok}:{rews}")
                if len(rews) == 0 or max(rews) != 0.0:
                    continue
                self._save_token_trajectories_2x2(
                    tok=tok,
                    traj_rew_list=traj_rew_list,
                    experiment_path=experiment_path,
                )

        return rewards

class NavsimFormatReward:
    """
    Format reward for dyn tokens + <eod><boa>...<eoa> (prompt ends with <bod>).
    """

    def __init__(
        self,
        tokenizer,
        action_tokenizer_path: str,
        dynamic_vocab_size: int,
        expected_dyn_tokens: int,
    ):
        self.tokenizer = tokenizer
        self.action_proc = AutoProcessor.from_pretrained(action_tokenizer_path, trust_remote_code=True)
        self.last_vocab_idx = tokenizer.pad_token_id - 1
        self.allowed_start = self.last_vocab_idx - int(self.action_proc.vocab_size) + 1
        self.pad_id = tokenizer.pad_token_id
        self.eod_id = getattr(tokenizer, "eod_token_id", tokenizer.encode(tokenizer.eod_token)[0])
        self.boa_id = getattr(tokenizer, "boa_token_id", tokenizer.encode(tokenizer.boa_token)[0])
        self.eoa_id = getattr(tokenizer, "eoa_token_id", tokenizer.encode(tokenizer.eoa_token)[0])
        self.dynamic_end = self.allowed_start - 1
        self.dynamic_start = self.dynamic_end - dynamic_vocab_size + 1
        self.expected_dyn_tokens = expected_dyn_tokens

    def _format_reward(self, completion_ids) -> float:
        if completion_ids is None:
            return 0.0
        if isinstance(completion_ids, torch.Tensor):
            ids = completion_ids.tolist()
        else:
            ids = list(completion_ids)
        ids = [int(t) for t in ids]

        # 去掉末尾 PAD，避免 <eoa> 判断被 padding 干扰
        while len(ids) > 0 and ids[-1] == self.pad_id:
            ids.pop()

        # 结构：dyn_tokens * N + <eod> + <boa> + ... + <eoa>
        if len(ids) < self.expected_dyn_tokens + 3:
            return 0.0
        if ids[-1] != self.eoa_id:
            return 0.0
        if self.eod_id not in ids:
            return 0.0
        eod_idx = ids.index(self.eod_id)
        if eod_idx != self.expected_dyn_tokens:
            return 0.0
        if eod_idx + 1 >= len(ids) or ids[eod_idx + 1] != self.boa_id:
            return 0.0

        # 动态 token 必须全部落在动态 vocab 区间内
        dyn_ids = ids[:eod_idx]
        for t in dyn_ids:
            if t < self.dynamic_start or t > self.dynamic_end:
                return 0.0

        return 1.0

    def __call__(self, prompts, completions, completion_ids, token=None, **kwargs):
        for ids, tok in zip(completion_ids, token):
            rew = self._format_reward(ids)
            print(f"tok:{tok}: ids:{ids}. rew:{rew}")
        return [self._format_reward(ids) for ids in completion_ids]

class ActionIDConstraintLogitsProcessor:
    """Mask logits to allow only FAST action-token ids (plus <eoa>)."""

    def __init__(self, allowed_token_ids: List[int]):
        self.allowed_token_ids = allowed_token_ids

    def __call__(self, input_ids, scores):
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if scores.ndim == 2:
            mask[:, self.allowed_token_ids] = True
        else:
            mask[self.allowed_token_ids] = True
        scores[~mask] = -float("inf")
        return scores

def get_dataset_split(data_args, tokenizer):
    if data_args.dataset_type != "navsim2va_lat":
        raise ValueError(
            f"Unsupported dataset_type for this training entrypoint: {data_args.dataset_type}. "
            "Only 'navsim2va_lat' is supported."
        )
    data_module = LazySupervisedNavsim2VA_Lat_GRPO_Dataset(tokenizer=tokenizer, data_args=data_args)
    split = data_module.train_test_split(test_size=0.01, seed=42)
    return split["train"], split["test"]


def train():

    global local_rank
    
    # Parse arguments
    parser = HfArgumentParser((ModelArguments, DataArguments, GRPOTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if training_args.min_learning_rate is not None:
        if getattr(training_args, "lr_scheduler_kwargs", None) is None:
            training_args.lr_scheduler_kwargs = {}
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate
    
    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    seed = training_args.seed
    # Python 随机库
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # PyTorch GPU（多卡）
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # 禁用CuDNN的随机性优化
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    
    # Setup model and tokenizer (includes all training configuration)
    model, tokenizer, image_processor, model_type, processor = setup_vla_model_and_tokenizer(model_args, training_args)
    model.tokenizer = tokenizer
    processor = setup_vla_processor(processor, tokenizer, image_processor, data_args)
    # Setup data
    data_args = setup_vla_data_args(data_args, image_processor, model_type)
    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)
 
    last_vocab_idx = tokenizer.pad_token_id - 1
    V = 2048  # fast vocab size
    eoa_id = tokenizer.encode("<action_end>")[0]
    boa_id = tokenizer.encode("<action_start>")[0]
    print(eoa_id)
    print(boa_id)

    start_id = int(last_vocab_idx - V + 1)
    end_id = int(last_vocab_idx + 1)
    allowed_ids = list(range(start_id, end_id))
    allowed_ids.append(eoa_id)

    # Reward
    pdm_reward_fn = NavsimPDMReward(
        tokenizer=tokenizer,
        action_tokenizer_path=data_args.action_tokenizer_path,
        norm_stats_path=data_args.norm_stats_path,
        metric_cache_root=data_args.metric_cache_root,
        action_frames=8,
        action_dim=data_args.action_dim,
        max_action_tokens=data_args.max_action_tokens,
    )
    reward_funcs = [pdm_reward_fn]

    # TRL 需要 __name__
    for rf in reward_funcs:
        rf.__name__ = rf.__class__.__name__

    # generation configs: ensure action rollout stops at <eoa>
    gen_kwargs = {}
    gen_kwargs.setdefault("eos_token_id", eoa_id)
    gen_kwargs.setdefault("pad_token_id", tokenizer.pad_token_id)
    training_args.generation_kwargs = gen_kwargs

    def _generate_with_action_constraint(self, *args, logits_processor=None, **kwargs):
        # 兼容用户传入 / TRL 未来可能传入 logits_processor
        lp = LogitsProcessorList()
        if logits_processor is not None:
            # logits_processor 可能是 list 或 LogitsProcessorList
            lp = LogitsProcessorList(list(logits_processor))

        # if data_args.data_type == "navsim_2dyna_query":
        lp.append(
            NavsimGrammarLogitsProcessor(
                boa_id=boa_id,
                eoa_id=eoa_id,
                action_start=start_id,
                action_end=end_id-1,
                max_action_tokens=15,
                min_action_tokens=3,
            )
        )
        # else:
        # 非 query 任务：保留你原来的 action-only 约束（可选）
        # start_id = int(last_vocab_idx - V + 1)
        # end_id = int(last_vocab_idx + 1)
        # allowed_ids = list(range(start_id, end_id)) + [eoa_id]
        # lp.append(ActionIDConstraintLogitsProcessor(allowed_ids))

        return type(self).generate(self, *args, logits_processor=lp, **kwargs)

    # 绑定到当前 model 实例
    model.generate = MethodType(_generate_with_action_constraint, model)

    min_completion = data_args.max_action_tokens


    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
    )
    
    # Start training
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        rank0_print("Checkpoint found, resuming training...")
        trainer.train(resume_from_checkpoint=True)
    else:
        rank0_print("Starting training from scratch...")
        trainer.train()
    
    trainer.save_state()
    
    # Save image processor
    if hasattr(data_args, 'image_processor'):
        data_args.image_processor.save_pretrained(training_args.output_dir)
    
    # Save tokenizer (with new VLA tokens)
    tokenizer.save_pretrained(training_args.output_dir)
    
    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    rank0_print("="*50)
    rank0_print("Training completed successfully!")
    rank0_print(f"Model saved to: {training_args.output_dir}")
    rank0_print("="*50)

if __name__ == "__main__":
    train()
