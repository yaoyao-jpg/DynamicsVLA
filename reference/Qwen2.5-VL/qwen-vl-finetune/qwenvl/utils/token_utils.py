import torch
from transformers import PreTrainedTokenizer, PreTrainedModel, AutoTokenizer
from typing import Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

VLA_SPECIAL_TOKENS = {
    "boa_token": "<action_start>",
    "eoa_token": "<action_end>",
    "bev_token": "<bev_query>",
    "lat_token": "<lat_query>",
}

# 固定顺序：决定新增 token 的 id 分配顺序
VLA_TOKEN_ORDER = [
    VLA_SPECIAL_TOKENS["boa_token"],
    VLA_SPECIAL_TOKENS["eoa_token"],
    VLA_SPECIAL_TOKENS["bev_token"],
    VLA_SPECIAL_TOKENS["lat_token"],
]

def check_and_add_vla_tokens(
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel = None,
) -> Tuple[PreTrainedTokenizer, PreTrainedModel, bool]:
    # 取当前 additional_special_tokens（保持原有顺序）
    current = list(tokenizer.additional_special_tokens or [])

    # 只追加缺失的，顺序固定
    to_add = [t for t in VLA_TOKEN_ORDER if t not in current]

    tokens_added = False
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": current + to_add})
        tokens_added = True

        if model is not None:
            model.resize_token_embeddings(len(tokenizer))

    # 挂属性（字符串）
    for name, tok in VLA_SPECIAL_TOKENS.items():
        setattr(tokenizer, name, tok)

    # 挂 token id（以后用这个，不用 encode）
    for name, tok in VLA_SPECIAL_TOKENS.items():
        setattr(tokenizer, f"{name}_id", tokenizer.convert_tokens_to_ids(tok))

    return tokenizer, model, tokens_added


def smart_load_model_and_tokenizer(
    model_name_or_path: str,
    model_class: type,
    add_vla_tokens: bool = True,
    cache_dir: str = None,
    torch_dtype = torch.bfloat16,
    attn_implementation: str = "flash_attention_2",
    device_map = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer, bool]:
    safe_model_kwargs = {
        k: v for k, v in {
            "cache_dir": cache_dir,
            "torch_dtype": torch_dtype,
            "attn_implementation": attn_implementation,
            "device_map": device_map,
        }.items() if v is not None
    }

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, cache_dir=cache_dir)
    model = model_class.from_pretrained(model_name_or_path, **safe_model_kwargs)

    logger.info(f"Loaded model and tokenizer from: {model_name_or_path}")
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
    if safe_model_kwargs:
        logger.info(f"Model kwargs: {safe_model_kwargs}")

    if add_vla_tokens:
        tokenizer, model, vla_tokens_added = check_and_add_vla_tokens(tokenizer, model)
    else:
        vla_tokens_added = False

    return model, tokenizer, vla_tokens_added


def prepare_action_tokenizer_mapping(tokenizer: PreTrainedTokenizer) -> Dict[str, int]:
    # 使用tokenizer的属性
    boa_token = "<action_start>"
    eoa_token = "<action_end>"
    tokenizer.boa_token = boa_token
    tokenizer.eoa_token = eoa_token

    # 通过encode获取token id，避免依赖tokenizer属性
    boa_ids = tokenizer.encode(boa_token, add_special_tokens=False)
    eoa_ids = tokenizer.encode(eoa_token, add_special_tokens=False)
    if len(boa_ids) == 0 or len(eoa_ids) == 0:
        raise ValueError(f"Failed to obtain IDs via encode for VLA tokens: {boa_token}, {eoa_token}")

    boa_token_id = boa_ids[0]
    eoa_token_id = eoa_ids[0]

    vocab_size = len(tokenizer)
    # 倒序插入action tokens从 pad_token_id - 1 开始；若未设置pad则退化为 vocab_size - 1
    if tokenizer.pad_token_id is not None:
        last_vocab_idx = tokenizer.pad_token_id - 1
    else:
        raise ValueError("Tokenizer pad_token_id is not set")

    mapping = {
        "boa_token_id": boa_token_id,
        "eoa_token_id": eoa_token_id,
        "last_vocab_idx": last_vocab_idx,
        "vocab_size": vocab_size,
        "action_token_range": (0, last_vocab_idx),
    }

    logger.info(f"Action tokenizer mapping prepared (encode-based): {mapping}")
    return mapping
