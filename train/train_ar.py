import warnings

warnings.filterwarnings("ignore")

import os
import os.path as osp
import torch
from dataclasses import dataclass, field
from typing import Optional, List
import pathlib
import transformers as tf
from datasets import Emu3SFTDataset
import sys

# 获取当前脚本的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录(即包含train和reference的目录)
parent_dir = os.path.dirname(current_dir)
# 添加reference/Emu3路径到sys.path
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))
from emu3.mllm import Emu3Config, Emu3Tokenizer, Emu3ForCausalLM, Emu3MoE, Emu3MoEConfig, Emu3Pi0, Emu3Pi0Config, \
    Emu3QFormer, Emu3AutoRegressive
from transformers import AutoModel, Trainer
from datasets import Emu3WorldModelDataset
from datasets import Emu3RealRobotDataset
from datasets import Emu3DrivingDataset
from datasets import Emu3DrivingVAVADataset, Emu3DrivingVAVA_AR_Dataset
from torch.utils.data import WeightedRandomSampler, DataLoader


class ARTrainer(tf.Trainer):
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
        m = getattr(model, "module", model)  # 兼容 DDP/AMP/FS
        logs = getattr(m, "_last_logs", None)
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

    # 关键：评估阶段也强制使用 compute_loss，即使没有 labels
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        model.eval()
        model_dtype = next(model.parameters()).dtype
        for k, v in inputs.items():
            # 将FP32的输入转为BF16
            if isinstance(v, torch.Tensor) and v.dtype == torch.float32:
                inputs[k] = v.to(model_dtype)
        with torch.no_grad():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)

        # 记录模型内部日志用于聚合
        logs = getattr(model, "_last_logs", None)
        if logs:
            for k, v in logs.items():
                try:
                    self._eval_acc_sum[k] += float(v)
                except Exception:
                    pass
            self._eval_n += 1

        if prediction_loss_only:
            return loss, None, None

        # 可选：如果模型有 logits 就拿出来；没有就返回 None
        logits = None
        if isinstance(outputs, dict) and "logits" in outputs:
            logits = outputs["logits"]

        labels = inputs.get("labels", None)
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
    action_dim: int = field(default=3)  # Action dimension for Pi0 model
    pre_action_frames: int = field(default=3)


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
    evaluation_strategy: str = field(default="steps")  # or "epoch"
    eval_steps: Optional[int] = field(default=1000)  # 每 1000 step 验证一次
    per_device_eval_batch_size: Optional[int] = field(default=1)
    eval_accumulation_steps: Optional[int] = field(default=1)
    # Pi0 specific training arguments
    train_action_only: bool = field(default=False)
    action_loss_weight: float = field(default=10.0)
    freeze_vlm: bool = field(default=False)  # 新增：是否冻结VLM参数


def load_model(model_args, model_config, training_args):
    # 初始化 AutoRegressive 模型
    model = Emu3AutoRegressive(config=model_config, pretrain_vlm_path=model_args.model_name_or_path)

    # 冻结VLM参数（如果指定）
    if training_args.freeze_vlm:
        print("Freezing VLM parameters...")
        model.freeze_vlm()

    return model


def get_dataset(data_args, tokenizer):
    """
    Initialize and return the training dataset.
    """
    if data_args.post_training:
        return Emu3WorldModelDataset(data_args, tokenizer=tokenizer)
    elif data_args.real_robot:
        return Emu3RealRobotDataset(data_args, tokenizer=tokenizer)
    elif data_args.driving:
        # 使用专为 AutoRegressive 设计的数据集：输出 vlm_input_ids + action_input_ids
        return Emu3DrivingVAVA_AR_Dataset(data_args, tokenizer=tokenizer)
    return Emu3SFTDataset(data_args, tokenizer=tokenizer)


def get_dataset_split(data_args, tokenizer):
    if data_args.post_training:
        full_dataset = Emu3WorldModelDataset(data_args, tokenizer=tokenizer)
    elif data_args.driving:
        full_dataset = Emu3DrivingVAVA_AR_Dataset(data_args, tokenizer=tokenizer)
    else:
        full_dataset = Emu3SFTDataset(data_args, tokenizer=tokenizer)
    split = full_dataset.train_test_split(test_size=0.05, seed=42)
    return split["train"], split["test"]


def update_configs(model_config, args, fields):
    cross_update = lambda a, b, field_name: (
        setattr(b, field_name, getattr(a, field_name))
        if getattr(b, field_name, None) is None else
        setattr(a, field_name, getattr(b, field_name))
    )

    for f in fields:
        cross_update(model_config, args, f)


def train():
    """
    Main function to train the model.
    """
    # Parse arguments
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Set environment variable for WANDB logging
    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Load Model configuration
    model_config = Emu3Pi0Config.from_pretrained(model_args.model_config_path)
    update_configs(model_config, training_args,
                   ["image_area", "max_position_embeddings", "action_loss_weight", "freeze_vlm"])
    if training_args.bf16:
        model_config.torch_dtype = torch.bfloat16
        model_config.vlm_config.torch_dtype = torch.bfloat16
        model_config.action_config.torch_dtype = torch.bfloat16

    # Initialize model
    model = load_model(model_args, model_config, training_args)

    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate

    tokenizer = Emu3Tokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # Initialize dataset
    train_dataset, eval_dataset = get_dataset_split(data_args, tokenizer)

    # Setup Trainer
    trainer = ARTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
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
