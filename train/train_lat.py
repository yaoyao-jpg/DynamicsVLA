import warnings
warnings.filterwarnings("ignore")

import os
import os.path as osp
import pathlib
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

import torch
import transformers as tf
from torch.utils.data import Subset

# Local imports (dataset + tokenizer)
import sys

# Add reference/Emu3 to path to load tokenizer, mirroring train_ar.py
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))

from emu3.mllm import Emu3Tokenizer  # noqa: E402
from emu3.mllm import Emu3Config, Emu3LatentActionTokenizer
from datasets import Emu3Driving_LatentActionTokenizer_Dataset  # noqa: E402


class LATTrainer(tf.Trainer):
    """
    Trainer that averages and logs model._last_logs (e.g., total_loss, ce_loss, vq_loss)
    once per optimizer step, mimicking GRPOTrainer behavior.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from collections import defaultdict
        self._acc_sum = defaultdict(float)
        self._acc_n = 0
        self._micro_in_accum = 0
        # Eval aggregation
        self._eval_acc_sum = defaultdict(float)
        self._eval_n = 0

    def _log_mean_and_reset(self):
        if self._acc_n == 0:
            return
        mean_logs = {k: (s / float(self._acc_n)) for k, s in self._acc_sum.items()}
        acc = getattr(self, "accelerator", None)
        is_main = acc.is_main_process if acc is not None else self.is_world_process_zero()
        if is_main:
            self.log(mean_logs)
        self._acc_sum.clear()
        self._acc_n = 0

    def training_step(self, model, inputs):
        loss = super().training_step(model, inputs)

        logs = getattr(model, "_last_logs", None)
        if logs:
            for k, v in logs.items():
                try:
                    self._acc_sum[k] += float(v)
                except Exception:
                    pass
            self._acc_n += 1

        self._micro_in_accum += 1
        gas = max(1, int(self.args.logging_steps * self.args.gradient_accumulation_steps))
        if self._micro_in_accum % gas == 0:
            self._log_mean_and_reset()

        return loss

    @property
    def label_names(self):
        """
        Force evaluation to compute loss even without explicit 'labels' in inputs.
        Returning an empty list makes HF Trainer treat eval batches as having labels
        and call compute_loss(model, inputs), which fetches model outputs['loss'].
        """
        return []

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Use default behavior for forward/eval
        loss, logits, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        # Aggregate model._last_logs for eval metrics (e.g., ce_loss, vq_loss)
        logs = getattr(model, "_last_logs", None)
        if logs:
            for k, v in logs.items():
                try:
                    self._eval_acc_sum[k] += float(v)
                except Exception:
                    pass
            self._eval_n += 1
        return loss, logits, labels

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix: str = "eval"):
        # Reset eval aggregators
        self._eval_acc_sum.clear()
        self._eval_n = 0
        metrics = super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)
        # Append averaged internal logs (e.g., ce_loss) to metrics
        if self._eval_n > 0:
            for k, s in self._eval_acc_sum.items():
                metrics[f"{metric_key_prefix}_{k}"] = s / float(self._eval_n)
        # Log combined metrics for consistency
        self.log(metrics)
        return metrics


@dataclass
class ModelArguments:
    """Arguments for model/tokenizer loading."""
    model_name_or_path: Optional[str] = field(default="BAAI/Emu3-Gen")
    model_config_path: Optional[str] = field(default=None)  # If provided, load config from here


@dataclass
class DataArguments:
    """Arguments specific to data and dataset construction."""
    data_path: Optional[str] = field(default=None)
    null_prompt_prob: float = field(default=0.05)
    apply_loss_on_only_vision: bool = field(default=True)
    apply_loss_on_only_text: bool = field(default=False)
    apply_loss_on_only_action: bool = field(default=False)
    ignore_index: int = field(default=-100)
    visual_token_pattern: str = field(default="<|visual token {token_id:0>6d}|>")
    codebook_size: Optional[int] = field(default=32768)
    frames: int = field(default=1)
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
    action_dim: int = field(default=3)  # Action dimension for Pi0 model
    pre_action_frames: int = field(default=3)


@dataclass
class TrainingArguments(tf.TrainingArguments):
    """HF Trainer training arguments with sensible defaults for this task."""
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    attn_type: Optional[str] = field(default="fa2")
    image_area: Optional[int] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    from_scratch: bool = field(default=False)
    dataloader_num_workers: Optional[int] = field(default=0)
    evaluation_strategy: str = field(default="steps")  # or "epoch"
    eval_steps: Optional[int] = field(default=1000)     # 每 1000 step 验证一次
    per_device_eval_batch_size: Optional[int] = field(default=1)
    eval_accumulation_steps: Optional[int] = field(default=1)


def get_dataset(data_args: DataArguments, tokenizer: Emu3Tokenizer):
    if not data_args.driving:
        raise NotImplementedError("Only driving dataset is supported for latent action tokenizer training.")
    return Emu3Driving_LatentActionTokenizer_Dataset(data_args, tokenizer=tokenizer)


def get_dataset_split(full_dataset, test_size: float = 0.05, seed: int = 42) -> Tuple[Subset, Subset]:
    if hasattr(full_dataset, "train_test_split"):
        split = full_dataset.train_test_split(test_size=test_size, seed=seed)
        return split["train"], split["test"]

    # Generic split if dataset has no built-in splitter
    size = len(full_dataset)
    indices = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    split_idx = int(size * (1 - test_size))
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    return Subset(full_dataset, train_indices), Subset(full_dataset, val_indices)

def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )

    for f in fields:
        cross_update(model_config, args, f)

def load_model(model_config: Emu3Config, model_name_or_path: str) -> Emu3LatentActionTokenizer:
    return Emu3LatentActionTokenizer(config=model_config, pretrain_vlm_path=model_name_or_path)

def train():
    # Parse arguments
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Logging directory configuration
    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Load tokenizer
    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # Dataset
    full_dataset = get_dataset(data_args, tokenizer)
    train_dataset, eval_dataset = get_dataset_split(full_dataset)

    # Load Model configuration (Emu3Config)
    if model_args.model_config_path:
        model_config = Emu3Config.from_pretrained(model_args.model_config_path)
    else:
        model_config = Emu3Config.from_pretrained(model_args.model_name_or_path)

    # Update selected fields from training args/data args
    update_configs(model_config, training_args, ["image_area", "max_position_embeddings"]) 
    model_config.ignore_index = getattr(data_args, "ignore_index", -100)
    if training_args.bf16:
        model_config.torch_dtype = torch.bfloat16

    # Instantiate model
    model = load_model(model_config, model_args.model_name_or_path)

    # Trainer setup (logs ce_loss, vq_loss, total_loss per optimizer step)
    trainer = LATTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    # Train
    trainer.train()

    # Save model
    trainer.save_model(training_args.output_dir)

    # # Train
    # if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
    #     trainer.train(resume_from_checkpoint=True)
    # else:
    #     trainer.train()
    #
    # # Save state and (future) model
    # trainer.save_state()
    # torch.cuda.synchronize()
    # trainer.save_model(training_args.output_dir)



if __name__ == "__main__":
    train()
