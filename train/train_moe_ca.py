import warnings
warnings.filterwarnings("ignore")

import os
import os.path as osp
import torch
from dataclasses import dataclass, field
from typing import Optional, List
import pathlib
import transformers as tf
import sys

# Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))

from emu3.mllm import Emu3Tokenizer, Emu3MoEConfig, Emu3CA
from driving_datasets import Emu3DrivingVAVA_CADataset


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="BAAI/Emu3-Gen")
    model_config_path: Optional[str] = field(default="configs/moe_fast_video.json")


@dataclass
class DataArguments:
    data_path: Optional[str] = field(default=None)
    ignore_index: int = field(default=-100)
    visual_token_pattern: str = field(default="<|visual token {token_id:0>6d}|>")
    codebook_size: Optional[int] = field(default=32768)
    frames: int = field(default=1)
    driving: bool = field(default=True)
    use_flip: bool = field(default=False)
    cur_frame_idx: int = field(default=3)
    action_frames: int = field(default=8)
    action_dim: int = field(default=3)
    pre_action_frames: int = field(default=3)
    # Number of command classes (one-hot length); must match dataset prompt2vec
    cmd_dim: int = field(default=4)
    random_frame_sampling: bool = field(default=True)
    raw_image: bool = field(default=False)
    VL: bool = field(default=False)
    post_training: bool = field(default=False)
    actions: bool = field(default=False)
    actions_format: str = field(default="openvla")
    use_gripper: bool = field(default=False)
    video_format: str = field(default=None)
    use_previous_actions: bool = field(default=True)

@dataclass
class TrainingArguments(tf.TrainingArguments):
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    dataloader_num_workers: Optional[int] = field(default=0)
    evaluation_strategy: str = field(default="steps")
    eval_steps: Optional[int] = field(default=1000)
    per_device_eval_batch_size: Optional[int] = field(default=1)
    eval_accumulation_steps: Optional[int] = field(default=1)
    freeze_vlm: bool = field(default=False)


def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )
    for f in fields:
        cross_update(model_config, args, f)


def load_model(model_args, model_config, training_args):
    # Carry action/state dims into config for the head
    if not hasattr(model_config, 'action_dim'):
        model_config.action_dim = 3
    if not hasattr(model_config, 'action_frames'):
        model_config.action_frames = 8
    if not hasattr(model_config, 'pre_action_frames'):
        model_config.pre_action_frames = 3
    if not hasattr(model_config, 'cmd_dim'):
        model_config.cmd_dim = 4

    model = Emu3CA(config=model_config, pretrain_vlm_path=model_args.model_name_or_path)
    if training_args.freeze_vlm:
        print("Freezing VLM parameters...")
        model.freeze_vlm()
    return model


def get_dataset_split(data_args, tokenizer):
    full_dataset = Emu3DrivingVAVA_CADataset(data_args, tokenizer=tokenizer)
    split = full_dataset.train_test_split(test_size=0.05, seed=42)
    return split["train"], split["test"]


def train():
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Load model configuration and tokenizer
    model_config = Emu3MoEConfig.from_pretrained(model_args.model_config_path)
    # Align critical fields between dataset args and model config to avoid shape mismatches
    # Especially important: action_dim, action_frames, pre_action_frames, and cmd_dim
    update_configs(model_config, data_args, [
        "max_position_embeddings",
        "action_dim",
        "action_frames",
        "pre_action_frames",
        "cmd_dim",
    ])
    if training_args.bf16:
        model_config.torch_dtype = torch.bfloat16

    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    model = load_model(model_args, model_config, training_args)

    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)

    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate

    trainer = tf.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    torch.cuda.synchronize()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    train()
