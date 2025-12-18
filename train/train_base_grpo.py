import warnings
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

import torch
from transformers import HfArgumentParser, AutoProcessor
from trl import GRPOTrainer, GRPOConfig

from driving_datasets import Emu3Driving_Navsim_2VA_GRPO_Dataset, Emu3Driving_Navsim_2VA_Dataset

import sys

# Locate repo roots (train / reference)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))

from emu3.mllm import Emu3Tokenizer, Emu3Base, Emu3MoEConfig
from emu3.mllm.modeling_emu3 import Emu3AutoRegressive_GRPO, ActionIDConstraintLogitsProcessor
from transformers.generation.logits_process import LogitsProcessorList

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
        default=1600,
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
        default=1.0,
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


def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )
    for f in fields:
        cross_update(model_config, args, f)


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

        action_band = []
        for t in ids:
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


def get_dataset_split(data_args, tokenizer):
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

    model = Emu3Base.from_pretrained(
        model_args.model_name_or_path,
        config=model_config,
        attn_implementation="flash_attention_2" if training_args.attn_type == "fa2" else "sdpa",
        torch_dtype=torch.bfloat16 if training_args.bf16 else None,
    )
    model.config.max_action_tokens = data_args.max_action_tokens

    # Action processor for vocab band / logits constraint
    action_proc = AutoProcessor.from_pretrained(data_args.action_tokenizer_path, trust_remote_code=True)
    last_vocab_idx = tokenizer.pad_token_id - 1
    V = int(action_proc.vocab_size)
    start_id = int(last_vocab_idx - V + 1)
    end_id = int(last_vocab_idx + 1)
    allowed_ids = list(range(start_id, end_id))
    eoa_id = getattr(tokenizer, "eoa_token_id", tokenizer.encode(tokenizer.eoa_token)[0])
    allowed_ids.append(eoa_id)

    # dataset
    data_args.driving = True
    data_args.actions = True
    data_args.actions_format = "fast"
    data_args.use_previous_actions = True
    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)

    # reward
    reward_fn = NavsimPDMReward(
        tokenizer=tokenizer,
        action_tokenizer_path=data_args.action_tokenizer_path,
        norm_stats_path=data_args.norm_stats_path,
        norm_stats_domain=data_args.norm_stats_domain,
        metric_cache_root=data_args.metric_cache_root,
        action_frames=data_args.action_frames,
        action_dim=data_args.action_dim,
        max_action_tokens=data_args.max_action_tokens,
    )

    # TRL 需要 __name__
    reward_fn.__name__ = reward_fn.__class__.__name__

    # generation configs: ensure action rollout stops at <eoa>
    gen_kwargs = {"do_sample":True}
    gen_kwargs.setdefault("eos_token_id", eoa_id)
    gen_kwargs.setdefault("pad_token_id", tokenizer.pad_token_id)
    # gen_kwargs.setdefault("do_sample", True)
    training_args.generation_kwargs = gen_kwargs

    def _generate_with_action_constraint(self, *args, logits_processor=None, **kwargs):
        # 兼容用户传入 / TRL 未来可能传入 logits_processor
        lp = LogitsProcessorList()
        if logits_processor is not None:
            # logits_processor 可能是 list 或 LogitsProcessorList
            lp = LogitsProcessorList(list(logits_processor))

        lp.append(ActionIDConstraintLogitsProcessor(allowed_ids))
        return type(self).generate(self, *args, logits_processor=lp, **kwargs)

    # 绑定到当前 model 实例
    model.generate = MethodType(_generate_with_action_constraint, model)

    training_args.max_completion_length = data_args.max_action_tokens
    if training_args.max_prompt_length is None:
        training_args.max_prompt_length = training_args.max_position_embeddings or tokenizer.model_max_length


    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward_fn],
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
