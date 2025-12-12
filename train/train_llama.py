import os
import os.path as osp
import torch
from dataclasses import dataclass, field
from typing import Optional, List
import sys
import pathlib
import transformers as tf
sys.path.append("/share/project/yuqi.wang/OmniSim/reference/Emu3")  # 可以去掉，如果不使用Emu3相关数据集
from driving_datasets import Emu3SFTDataset  # 如果Llama2兼容的数据集已准备好，可以使用它
# Import the necessary classes for Llama2
from transformers import LlamaConfig, LlamaTokenizer, LlamaForCausalLM

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="meta-llama/Llama-2-7b-hf")  # 默认使用 Llama2 7B 模型

@dataclass
class DataArguments:
    data_path: Optional[str] = field(default=None)
    null_prompt_prob: float = field(default=0.05)
    apply_loss_on_only_vision: bool = field(default=True)
    apply_loss_on_only_text: bool = field(default=False)
    ignore_index: int = field(default=-100)
    visual_token_pattern: str = field(default="<|visual token {token_id:0>6d}|>")
    codebook_size: Optional[int] = field(default=32768)
    frames: int = field(default=4)
    VL: bool = field(default=False)

@dataclass
class TrainingArguments(tf.TrainingArguments):
    report_to: List[str] = field(default_factory=list)
    remove_unused_columns: bool = field(default=False)
    min_learning_rate: Optional[float] = field(default=None)
    attn_type: Optional[str] = field(default="fa2")
    image_area: Optional[int] = field(default=None)
    max_position_embeddings: Optional[int] = field(default=None)
    from_scratch: bool = field(default=False)

def train():
    parser = tf.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    os.environ["WANDB_DIR"] = osp.join(training_args.output_dir, "wandb")

    # Initialize model config from pretrained model
    model_config = LlamaConfig.from_pretrained(model_args.model_name_or_path)

    if training_args.min_learning_rate is not None:
        training_args.lr_scheduler_kwargs["min_lr"] = training_args.min_learning_rate

    if training_args.from_scratch:
        model_config.torch_dtype = torch.bfloat16 if training_args.bf16 else None
        model_config.attn_implementation = "flash_attention_2" if training_args.attn_type == "fa2" else None
        # Initialize the model from scratch
        model = LlamaForCausalLM(
            config=model_config
        )
    else:
        model = LlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            config=model_config,
            attn_implementation="flash_attention_2" if training_args.attn_type == "fa2" else None,
            torch_dtype=torch.bfloat16 if training_args.bf16 else None,
        )

    tokenizer = LlamaTokenizer.from_pretrained(
        model_args.model_name_or_path,
        model_max_length=training_args.max_position_embeddings,
        padding_side="right",
        use_fast=False,
    )

    # If Llama2 dataset is compatible, use it. Else, you can still use Emu3SFTDataset or another dataset.
    train_dataset = Emu3SFTDataset(data_args, tokenizer=tokenizer)

    trainer = tf.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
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
