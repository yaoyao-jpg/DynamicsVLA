import warnings
from collections import defaultdict
from types import MethodType

warnings.filterwarnings("ignore")

import os
import os.path as osp
import json
import lzma
import pickle
import pathlib
from dataclasses import dataclass, field, asdict
from typing import Optional, List
from pprint import pformat
from transformers import GenerationConfig

import torch
from transformers import HfArgumentParser, AutoProcessor
from trl import GRPOTrainer, GRPOConfig

from driving_datasets import Emu3Driving_Navsim_2VA_GRPO_Dataset, Emu3Driving_Navsim_2VDynA_Query_GRPO_Dataset

import sys

# Locate repo roots (train / reference)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))

from emu3.mllm import Emu3Tokenizer, Emu3Base, Emu3BaseQuery, Emu3MoEConfig
from emu3.mllm.modeling_emu3 import Emu3AutoRegressive_GRPO, ActionIDConstraintLogitsProcessor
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


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="BAAI/Emu3-Gen")
    model_config_path: Optional[str] = field(default="pretrain/Emu3-Base")


@dataclass
class DataArguments:
    data_path: Optional[str] = field(default=None)
    null_prompt_prob: float = field(default=0.05)
    apply_loss_on_only_vision: bool = field(default=True)
    apply_loss_on_only_text: bool = field(default=False)
    apply_loss_on_only_action: bool = field(default=False)
    ignore_index: int = field(default=-100)
    visual_token_pattern: str = field(default="<|visual token {token_id:0>6d}|>")
    codebook_size: Optional[int] = field(default=32768)
    frames: int = field(default=4)
    VL: bool = field(default=False)
    actions: bool = field(default=True)
    actions_format: str = field(default="fast")
    action_frames: int = field(default=8)
    use_gripper: bool = field(default=False)
    action_tokenizer_path: Optional[str] = field(default=None)
    video_format: str = field(default=None)
    random_frame_sampling: bool = field(default=True)
    raw_image: bool = field(default=False)
    post_training: bool = field(default=False)
    datasets_weight: bool = field(default=False)
    without_text: bool = field(default=False)
    real_robot: bool = field(default=False)
    driving: bool = field(default=True)
    use_previous_actions: bool = field(default=True)
    use_only_lidar: bool = field(default=False)
    use_lidar_and_image: bool = field(default=False)
    use_flip: bool = field(default=False)
    cur_frame_idx: int = field(default=3)
    data_type: str = field(default="navsim_vava")
    pre_action_frames: int = field(default=3)
    num_latent_tokens: int = field(default=8)
    use_fut_num: int = field(default=2)
    dyna_latent_size: int = field(default=128)
    format_reward_weight: float = field(default=1.0)
    # GRPO-specific extras
    norm_stats_path: Optional[str] = field(default=None)
    norm_stats_domain: str = field(default="libero")
    metric_cache_root: Optional[str] = field(default=None)
    action_dim: int = field(default=3)
    max_action_tokens: int = field(default=15)


@dataclass
class TrainingArguments(GRPOConfig):
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    attn_type: Optional[str] = field(default="fa2")
    image_area: Optional[int] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    max_prompt_length: int | None = field(
        default=1800,
        metadata={
            "help": "Maximum length of the prompt. If the prompt is longer than this value, it will be truncated left."
        },
    )
    from_scratch: bool = field(default=False)
    dataloader_num_workers: Optional[int] = field(default=0)
    max_completion_length: Optional[int] = field(default=15)
    temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature for sampling. The higher the temperature, the more random the completions."},
    )
    top_p: float = field(
        default=0.95,
        metadata={
            "help": "Float that controls the cumulative probability of the top tokens to consider. Must be in (0, 1]. "
            "Set to 1.0 to consider all tokens."
        },
    )
    top_k: int | None = field(
        default=None,
        metadata={
            "help": "Number of highest probability vocabulary tokens to keep for top-k-filtering. If `None`, "
            "top-k-filtering is disabled and all tokens are considered."
        },
    )
    min_p: float | None = field(
        default=None,
        metadata={
            "help": "Minimum token probability, which will be scaled by the probability of the most likely token. It "
            "must be a value between 0.0 and 1.0. Typical values are in the 0.01-0.2 range."
        },
    )
    # reward相关
    scale_rewards: str = field(
        default="none",
        metadata={
            "help": "Specifies the scaling strategy for rewards. Supported values are: "
            "`True` or `group'` (default): rewards are scaled by the standard deviation within each group, ensuring "
            "unit variance within a group. "
            "`'batch'`: rewards are scaled by the standard deviation across the entire batch, as recommended in the "
            "PPO Lite paper. "
            "`False` or `'none'`: no scaling is applied. The Dr. GRPO paper recommends not scaling rewards, as "
            "scaling by the standard deviation introduces a question-level difficulty bias."
        },
    )
    loss_type: str = field(
        default="grpo",
        metadata={
            "help": "Specifies the loss formulation to use. Supported values are 'grpo', 'dapo', 'bnpo', and "
            "'dr_grpo'. "
            "'grpo': Aggregates token-level losses by normalizing over sequence length. Not recommended due to length "
            "bias—this approach tends to prefer shorter completions with positive advantages and longer ones with "
            "negative advantages. "
            "'dapo' (default): Aggregates token-level losses by normalizing with the number of active token in the "
            "global accumulated batch. This method was introduced in the DAPO paper to eliminate length bias. "
            "'dr_grpo': Aggregates token-level losses by normalizing with a global constant. This method was "
            "introduced in the Dr. GRPO paper to eliminate length bias. The value of the constant corresponds to "
            "`max_completion_length`. "
            "'bnpo': Aggregates token-level losses by normalizing with the number of active token in the local batch. "
            "Note that normalization is performed over the local batch only, so results may slightly vary depending "
            "on the local batch size, despite a constant effective batch size. When using "
            "`per_device_train_batch_size==1`, the loss is equivalent to the GRPO loss."
        },
    )


def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )
    for f in fields:
        cross_update(model_config, args, f)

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
        self.allowed_start = self.last_vocab_idx - int(self.action_proc.vocab_size) + 1
        self.boa_id = getattr(tokenizer, "boa_token_id", tokenizer.encode(tokenizer.boa_token)[0])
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

        self.show_case = False
        if self.show_case:
            import os
            os.environ["NUPLAN_MAP_VERSION"] = "nuplan-maps-v1.0"
            os.environ["NUPLAN_MAPS_ROOT"] = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/maps"
            os.environ["NAVSIM_EXP_ROOT"] = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/exp"
            os.environ["NAVSIM_DEVKIT_ROOT"] = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/inference/navsim/navsim"
            os.environ["OPENSCENE_DATA_ROOT"] = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim"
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
            config_dir = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/inference/navsim/navsim/navsim/planning/script/config/common/train_test_split/scene_filter"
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
            traj_reward_by_tok[tok].append((traj_np, rew))

        # for tok, traj_rew_list in traj_reward_by_tok.items():
        #     rews = [r for (_, r) in traj_rew_list]
        #     print(f"{tok}:{rews}")

        # 2) show：把某个 token 的 4 条轨迹按 2x2 保存到一张图
        if self.show_case:
            experiment_path = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/vis_case"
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
        tokenizer: Emu3Tokenizer,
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


def get_dataset_split(data_args, tokenizer):
    if data_args.data_type == "navsim_2dyna_query":
        full_dataset = Emu3Driving_Navsim_2VDynA_Query_GRPO_Dataset(data_args, tokenizer=tokenizer)
    else:
        full_dataset = Emu3Driving_Navsim_2VA_GRPO_Dataset(data_args, tokenizer=tokenizer)
    split = full_dataset.train_test_split(test_size=0.01, seed=42)
    return split["train"], split["test"]


def train():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if data_args.data_path is None:
        raise ValueError("data_path must be provided for GRPO training.")
    if data_args.action_tokenizer_path is None:
        raise ValueError("action_tokenizer_path is required for GRPO reward decoding.")
    if data_args.norm_stats_path is None or data_args.metric_cache_root is None:
        raise ValueError("norm_stats_path and metric_cache_root are required for PDM reward computation.")

    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    model_config = Emu3MoEConfig.from_pretrained(model_args.model_config_path)
    update_configs(model_config, training_args, ["image_area", "max_position_embeddings"])
    if training_args.min_learning_rate is not None:
        if getattr(training_args, "lr_scheduler_kwargs", None) is None:
            training_args.lr_scheduler_kwargs = {}
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate

    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="left",
        use_fast=False,
    )
    # 让后续 tokenizer(...) 默认不再返回 token_type_ids
    if hasattr(tokenizer, "model_input_names") and "token_type_ids" in tokenizer.model_input_names:
        tokenizer.model_input_names.remove("token_type_ids")

    model_cls = Emu3BaseQuery if data_args.data_type == "navsim_2dyna_query" else Emu3Base
    model = model_cls.from_pretrained(
        model_args.model_name_or_path,
        config=model_config,
        attn_implementation="flash_attention_2" if training_args.attn_type == "fa2" else "sdpa",
        torch_dtype=torch.bfloat16 if training_args.bf16 else None,
    )
    model.config.max_action_tokens = data_args.max_action_tokens
    if hasattr(model, "use_bev_loss"):
        model.use_bev_loss = False
    if hasattr(model, "use_lat_loss"):
        model.use_lat_loss = False
    if hasattr(model, "use_img_loss"):
        model.use_img_loss = False

    # Action processor for vocab band / logits constraint
    action_proc = AutoProcessor.from_pretrained(data_args.action_tokenizer_path, trust_remote_code=True)
    last_vocab_idx = tokenizer.pad_token_id - 1
    V = int(action_proc.vocab_size)
    eoa_id = getattr(tokenizer, "eoa_token_id", tokenizer.encode(tokenizer.eoa_token)[0])
    if data_args.data_type == "navsim_2dyna_query":
        dyn_size = int(data_args.dyna_latent_size)
        start_id = int(last_vocab_idx - V - dyn_size + 1)
        end_id = int(last_vocab_idx + 1)
        allowed_ids = list(range(start_id, end_id))
        boa_id = getattr(tokenizer, "boa_token_id", tokenizer.encode(tokenizer.boa_token)[0])
        eod_id = getattr(tokenizer, "eod_token_id", tokenizer.encode(tokenizer.eod_token)[0])
        allowed_ids.extend([eoa_id, boa_id, eod_id])
        # Action processor for vocab band / logits constraint
        action_proc = AutoProcessor.from_pretrained(data_args.action_tokenizer_path, trust_remote_code=True)
        last_vocab_idx = tokenizer.pad_token_id - 1
        V = int(action_proc.vocab_size)

        eoa_id = getattr(tokenizer, "eoa_token_id", tokenizer.encode(tokenizer.eoa_token)[0])

        # ====== 语法约束所需 token ids ======
        bod_id = getattr(tokenizer, "bod_token_id", tokenizer.encode(tokenizer.bod_token)[0])
        eod_id = getattr(tokenizer, "eod_token_id", tokenizer.encode(tokenizer.eod_token)[0])
        boa_id = getattr(tokenizer, "boa_token_id", tokenizer.encode(tokenizer.boa_token)[0])

        # ====== action/dyn vocab band（与你现有映射保持一致）=====
        action_start = int(last_vocab_idx - V + 1)
        action_end = int(last_vocab_idx)

        expected_dyn_tokens = int(data_args.num_latent_tokens * data_args.use_fut_num)  # 你这里就是 16
        dyn_size = int(data_args.dyna_latent_size)  # 你这里是 128
        dyn_end = action_start - 1
        dyn_start = dyn_end - dyn_size + 1

        # generation configs: stop at <eoa>
        training_args.generation_kwargs = {
            "eos_token_id": eoa_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
    else:
        start_id = int(last_vocab_idx - V + 1)
        end_id = int(last_vocab_idx + 1)
        allowed_ids = list(range(start_id, end_id))
        allowed_ids.append(eoa_id)

    # dataset
    data_args.driving = True
    data_args.actions = True
    data_args.actions_format = "fast"
    data_args.use_previous_actions = True
    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)

    expected_dyn_tokens = data_args.num_latent_tokens * data_args.use_fut_num

    # reward
    pdm_reward_fn = NavsimPDMReward(
        tokenizer=tokenizer,
        action_tokenizer_path=data_args.action_tokenizer_path,
        norm_stats_path=data_args.norm_stats_path,
        norm_stats_domain=data_args.norm_stats_domain,
        metric_cache_root=data_args.metric_cache_root,
        action_frames=data_args.action_frames,
        action_dim=data_args.action_dim,
        max_action_tokens=data_args.max_action_tokens,
    )
    reward_funcs = [pdm_reward_fn]

    # if data_args.data_type == "navsim_2dyna_query":
    #     format_reward_fn = NavsimFormatReward(
    #         tokenizer=tokenizer,
    #         action_tokenizer_path=data_args.action_tokenizer_path,
    #         dynamic_vocab_size=data_args.dyna_latent_size,
    #         expected_dyn_tokens=expected_dyn_tokens,
    #     )
    #     reward_funcs.append(format_reward_fn)
    #     if training_args.reward_weights is None:
    #         training_args.reward_weights = [1.0, data_args.format_reward_weight]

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

        if data_args.data_type == "navsim_2dyna_query":
            lp.append(
                NavsimDynActionGrammarLogitsProcessor(
                    bod_id=bod_id,
                    eod_id=eod_id,
                    boa_id=boa_id,
                    eoa_id=eoa_id,
                    dyn_start=dyn_start,
                    dyn_end=dyn_end,
                    action_start=action_start,
                    action_end=action_end,
                    expected_dyn_tokens=expected_dyn_tokens,
                    max_action_tokens=data_args.max_action_tokens,
                    min_action_tokens=3,
                )
            )
        else:
            # 非 query 任务：保留你原来的 action-only 约束（可选）
            start_id = int(last_vocab_idx - V + 1)
            end_id = int(last_vocab_idx + 1)
            allowed_ids = list(range(start_id, end_id)) + [eoa_id]
            lp.append(ActionIDConstraintLogitsProcessor(allowed_ids))

        return type(self).generate(self, *args, logits_processor=lp, **kwargs)

    # 绑定到当前 model 实例
    model.generate = MethodType(_generate_with_action_constraint, model)

    min_completion = data_args.max_action_tokens
    if data_args.data_type == "navsim_2dyna_query":
        min_completion = data_args.max_action_tokens + expected_dyn_tokens + 3
    if training_args.max_completion_length is None or training_args.max_completion_length < min_completion:
        training_args.max_completion_length = min_completion
    if training_args.max_prompt_length is None:
        training_args.max_prompt_length = training_args.max_position_embeddings or tokenizer.model_max_length


    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    train()
