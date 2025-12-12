import warnings
warnings.filterwarnings("ignore")

import os
import os.path as osp
import torch
from dataclasses import dataclass, field
from typing import Optional, List
import pathlib
import transformers as tf
import torch.distributed as dist

# datasets
from driving_datasets import Emu3DrivingVAVA_AR_Dataset

import sys

# Paths: add reference/Emu3 to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))

from emu3.mllm import Emu3Pi0Config, Emu3Tokenizer
from emu3.mllm.modeling_emu3 import Emu3AutoRegressive, Emu3AutoRegressive_GRPO
from transformers import AutoModelForCausalLM
from collections import defaultdict
from transformers import TrainerCallback


class GRPOTrainer(tf.Trainer):
    """
    无回调。训练时在每个 optimizer step 输出一次你在 forward 里写的 _last_logs 的均值。
    如需每个 micro-step 都输出，见标注处。
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._acc_sum = defaultdict(float)
        self._acc_n = 0
        self._micro_in_accum = 0  # 当前累积里的 micro-step 计数

    def _log_mean_and_reset(self):
        if self._acc_n == 0:
            return
        mean_logs = {k: (s / float(self._acc_n)) for k, s in self._acc_sum.items()}

        # 仅主进程写
        acc = getattr(self, "accelerator", None)
        is_main = acc.is_main_process if acc is not None else self.is_world_process_zero()
        if is_main:
            self.log(mean_logs)

        self._acc_sum.clear()
        self._acc_n = 0

    def training_step(self, model, inputs):
        loss = super().training_step(model, inputs)

        # 累积 forward 写入的 _last_logs
        logs = getattr(model, "_last_logs", None)
        if logs:
            for k, v in logs.items():
                try:
                    self._acc_sum[k] += float(v)
                except Exception:
                    pass
            self._acc_n += 1

        # -------如果你还想“每个 micro-step 也打一条”，解除下面两行注释-------
        # acc = getattr(self, "accelerator", None)
        # (acc.is_main_process if acc is not None else self.is_world_process_zero()) and self.log({"_micro_seen": True, **(logs or {})})

        # 统计当前累积内的 micro-step，并在到达 optimizer step 时输出
        self._micro_in_accum += 1
        gas = max(1, int(self.args.gradient_accumulation_steps))
        if self._micro_in_accum % gas == 0:
            self._log_mean_and_reset()

        return loss



@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="BAAI/Emu3-Gen")
    model_config_path: Optional[str] = field(default="pretrain/Emu3-Base")
    pretrain_vlm_path: Optional[str] = field(default=None)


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
    action_dim: int = field(default=3)
    pre_action_frames: int = field(default=3)
    # GRPO-specific
    norm_stats_path: Optional[str] = field(default=None)
    norm_stats_domain: str = field(default="libero")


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
    evaluation_strategy: str = field(default="no")
    per_device_eval_batch_size: Optional[int] = field(default=1)
    eval_accumulation_steps: Optional[int] = field(default=1)
    # AR / VLA
    train_action_only: bool = field(default=False)
    action_loss_weight: float = field(default=1.0)
    freeze_vlm: bool = field(default=True)
    # GRPO
    grpo_sample_time: int = field(default=8)
    kl_coeff: float = field(default=0.01)


def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )
    for f in fields:
        cross_update(model_config, args, f)


def get_dataset(data_args, tokenizer):
    # Use AR-tailored dataset for driving: emits vlm_input_ids + action_input_ids + pre_action/cmd
    return Emu3DrivingVAVA_AR_Dataset(data_args, tokenizer=tokenizer)


def train():
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Load config from checkpoint
    model_config = Emu3Pi0Config.from_pretrained(os.path.join(model_args.model_name_or_path, "config.json"))
    if training_args.bf16:
        model_config.torch_dtype = torch.bfloat16
        model_config.vlm_config.torch_dtype = torch.bfloat16
        model_config.action_config.torch_dtype = torch.bfloat16

    # tokenizer for VLM
    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # Load base AR model
    base_model, loading_info = Emu3AutoRegressive.from_pretrained(
        model_args.model_name_or_path,
        config=model_config,
        pretrain_vlm_path=model_args.pretrain_vlm_path,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16 if training_args.bf16 else None,
        trust_remote_code=True,
        output_loading_info=True,
    )
    print("Missing keys in Emu3AutoRegressive:", loading_info.get("missing_keys"))
    print("Unexpected keys in Emu3AutoRegressive:", loading_info.get("unexpected_keys"))
    print("Mismatched sizes in Emu3AutoRegressive:", loading_info.get("mismatched_keys"))

    # Enable gradient checkpointing on the base policy model if requested
    if getattr(training_args, "gradient_checkpointing", False):
        try:
            base_model.gradient_checkpointing_enable()
            print("[GRPO] Enabled gradient checkpointing on base policy model.")
        except Exception as e:
            print(f"[GRPO] Failed to enable gradient checkpointing on base model: {e}")

    # Load ref AR model
    ref_model, loading_info = Emu3AutoRegressive.from_pretrained(
        model_args.model_name_or_path,
        config=model_config,
        pretrain_vlm_path=model_args.pretrain_vlm_path,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16 if training_args.bf16 else None,
        trust_remote_code=True,
        output_loading_info=True,
    )
    print("Missing keys in ref Emu3AutoRegressive:", loading_info.get("missing_keys"))
    print("Unexpected keys in ref Emu3AutoRegressive:", loading_info.get("unexpected_keys"))
    print("Mismatched sizes in ref Emu3AutoRegressive:", loading_info.get("mismatched_keys"))

    model = Emu3AutoRegressive_GRPO(
        model=base_model,
        ref_model=ref_model,
        model_config=model_config,
        action_tokenizer_path=data_args.action_tokenizer_path,
        norm_stats_path=data_args.norm_stats_path,
        norm_stats_domain=data_args.norm_stats_domain,
        grpo_sample_time=training_args.grpo_sample_time,
        kl_coeff=training_args.kl_coeff,
    )

    if training_args.freeze_vlm:
        print("[GRPO] Freezing VLM parameters...")
        model.freeze_vlm()

    # dataset
    data_args.driving = True
    data_args.actions = True
    data_args.actions_format = "fast"
    train_dataset = get_dataset(data_args, tokenizer)

    # trainer
    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )

    # lr schedule floor
    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_state()
    torch.cuda.synchronize()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    train()
