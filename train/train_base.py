import warnings

warnings.filterwarnings("ignore")

import os
import os.path as osp
import torch
from dataclasses import dataclass, field
from typing import Optional, List
import pathlib
import transformers as tf
from driving_datasets import Emu3SFTDataset
from transformers.trainer_utils import IntervalStrategy
import sys

# 获取当前脚本的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录(即包含train和reference的目录)
parent_dir = os.path.dirname(current_dir)
# 添加reference/Emu3路径到sys.path
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))
from emu3.mllm import Emu3Config, Emu3Tokenizer, Emu3ForCausalLM, Emu3Base, Emu3MoEConfig
from emu3.mllm.modeling_emu3 import Emu3Base, Emu3BaseQuery
from transformers import AutoModel, Trainer
from transformers import TrainerCallback

from driving_datasets import (Emu3DrivingDataset, Emu3Driving_Navsim_2VA_Dataset, Emu3DrivingNuplan6VDynADataset,
                              Emu3Driving_Navsim_2VA_Query_Dataset, Emu3Driving_Navsim_2VDynA_Dataset,
                              Emu3Driving_Navsim_2VDynA_interleave_Dataset, Emu3Driving_Navsim_2VDynA_Query_Dataset)
from torch.utils.data import WeightedRandomSampler, DataLoader

import deepspeed
import torch.distributed as dist
import torch

@torch.no_grad()
def _reinit_module_rank0_then_sync(model, module):
    params = [p for p in module.parameters(recurse=True) if p is not None]
    if not params:
        return

    # 兼容 ZeRO-3 已经分片/或尚未分片两种情况：统一用 GatheredParameters
    with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
        if (not dist.is_initialized()) or dist.get_rank() == 0:
            module.apply(model._init_weights)

    # GatheredParameters 在 ZeRO-3 下是 collective；这里额外 barrier 只是防止后续立刻读写
    if dist.is_initialized():
        dist.barrier()

@torch.no_grad()
def reinit_bev_head_before_engine(model):
    targets = [
        model.fut_proj,
        model.bev_proj, model.bev_proj_bn,
        model.bev_block_16, model.bev_block_32_64, model.bev_block_64_128,
        model.bev_block_128_256,
        model.bev_cls,
        model.lat_head,
    ]
    for m in targets:
        _reinit_module_rank0_then_sync(model, m)

def assert_finite_params(model):
    bad = []
    for n, p in model.named_parameters():
        if p is not None and (not torch.isfinite(p).all()):
            bad.append(n)
    if bad:
        raise RuntimeError("Non-finite params:\n" + "\n".join(bad[:50]))

class ReinitBEVHeadCallback(TrainerCallback):
    def on_init_end(self, args, state, control, **kwargs):
        m = kwargs["model"]
        real = getattr(m, "module", m)

        reinit_bev_head_before_engine(real)
        assert_finite_params(real)
        return control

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
    actions: bool = field(default=False)
    actions_format: str = field(default="openvla")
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
    driving: bool = field(default=False)
    use_previous_actions: bool = field(default=False)
    use_only_lidar: bool = field(default=False)
    use_lidar_and_image: bool = field(default=False)
    use_flip: bool = field(default=False)
    cur_frame_idx: int = field(default=3)
    data_type: str = field(default="navsim")
    vq_root: str = field(default="/mnt/nvme0n1p1/bing.zhan/repo/OmniSim/data/nuplan/processed_data/vq_codes")
    resolution: str = field(default="18,32")
    pre_action_frames: int = field(default=3)
    action_hz: float = field(default=2)
    va_pair_num: int = field(default=6)
    num_latent_tokens: int = field(default=None)
    use_fut_num: int = field(default=None)


@dataclass
class TrainingArguments(tf.TrainingArguments):
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    attn_type: Optional[str] = field(default="fa2")
    image_area: Optional[int] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    from_scratch: bool = field(default=False)
    dataloader_num_workers: Optional[int] = field(default=0)
    per_device_eval_batch_size: Optional[int] = field(default=1)
    eval_accumulation_steps: Optional[int] = field(default=1)


def load_model(data_args, model_args, model_config, training_args):
    """
    Load model based on whether to train from scratch or fine-tune from a pre-trained model.
    """
    if data_args.data_type == "navsim_2dyna_query":
        model = Emu3BaseQuery.from_pretrained(
            model_args.model_name_or_path,
            config=model_config,
            attn_implementation="flash_attention_2" if training_args.attn_type == "fa2" else "sdpa",
            torch_dtype=torch.bfloat16,
        )
        return model

    return Emu3Base.from_pretrained(
        model_args.model_name_or_path,
        config=model_config,
        attn_implementation="flash_attention_2" if training_args.attn_type == "fa2" else "sdpa",
        torch_dtype=torch.bfloat16,
    )


def get_dataset_split(data_args, tokenizer):
    if data_args.data_type == "nuplan_6vda":
        full_dataset = Emu3DrivingNuplan6VDynADataset(data_args, tokenizer=tokenizer)
        split = full_dataset.train_test_split(test_size=0.01, seed=42)
        return split["train"], split["test"]
    elif data_args.data_type == "navsim_vava":
        full_dataset = Emu3Driving_Navsim_2VA_Dataset(data_args, tokenizer=tokenizer)
        split = full_dataset.train_test_split(test_size=0.01, seed=42)
        return split["train"], split["test"]
    elif data_args.data_type == "navsim_vava_query":
        full_dataset = Emu3Driving_Navsim_2VA_Query_Dataset(data_args, tokenizer=tokenizer)
        split = full_dataset.train_test_split(test_size=0.01, seed=42)
        return split["train"], split["test"]
    elif data_args.data_type == "navsim_2dyna":
        full_dataset = Emu3Driving_Navsim_2VDynA_Dataset(data_args, tokenizer=tokenizer)
        split = full_dataset.train_test_split(test_size=0.01, seed=42)
        return split["train"], split["test"]
    elif data_args.data_type == "navsim_2dyna_interleave":
        full_dataset = Emu3Driving_Navsim_2VDynA_interleave_Dataset(data_args, tokenizer=tokenizer)
        split = full_dataset.train_test_split(test_size=0.01, seed=42)
        return split["train"], split["test"]
    elif data_args.data_type == "navsim_2dyna_query":
        full_dataset = Emu3Driving_Navsim_2VDynA_Query_Dataset(data_args, tokenizer=tokenizer)
        split = full_dataset.train_test_split(test_size=0.01, seed=42)
        return split["train"], split["test"]
    else:
        raise NotImplementedError


def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )

    for f in fields:
        cross_update(model_config, args, f)


def train():
    # Parse arguments
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Set environment variable for WANDB logging
    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Load model configuration and tokenizer
    model_config = Emu3MoEConfig.from_pretrained(model_args.model_config_path)
    update_configs(model_config, training_args, ["image_area", "max_position_embeddings"])
    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate
    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # Initialize model
    model = load_model(data_args, model_args, model_config, training_args)

    # Initialize dataset
    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)

    # Setup Trainer
    trainer = tf.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        callbacks=[ReinitBEVHeadCallback()],
    )

    # Check if resuming from checkpoint
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save model and training state
    trainer.save_state()
    torch.cuda.synchronize()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    train()
