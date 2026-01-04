# coding=utf-8
# Copyright 2024 The Emu team, BAAI and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from https://github.com/huggingface/transformers/blob/52daf4ec768fb9ffe84a0c373834172a7c54aecc/src/transformers/models/llama/modeling_llama.py
#
""" PyTorch Emu3 model."""
import os

import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union
import json
import copy
import lzma
import pickle
import numpy as np

import torch
import torch.hub
import torch.nn.functional as F
import torch.utils.checkpoint
from deepspeed import get_accelerator
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    AttentionMaskConverter,
    _prepare_4d_attention_mask,
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, \
    SequenceClassifierOutputWithPast
from transformers.modeling_utils import PreTrainedModel
from transformers.generation.utils import GenerationMixin 
from transformers import AutoProcessor, AutoModel, AutoImageProcessor
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS, is_torch_greater_or_equal_than_1_13
from transformers.utils import (
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from transformers.utils.import_utils import is_torch_fx_available

from typing import Optional, Tuple, List, Union
import contextlib

from .configuration_emu3 import Emu3Config, Emu3MoEConfig, Emu3Pi0Config

if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa

import sys


sys.path.append("/share/project/yuqi.wang/OmniSim")
from models.policy_head.noise_schedulers import FlowMatchingScheduler

# This makes `_prepare_4d_causal_attention_mask` a leaf function in the FX graph.
# It means that the function will not be traced through and simply appear as a node in the graph.
if is_torch_fx_available():
    if not is_torch_greater_or_equal_than_1_13:
        import torch.fx

    _prepare_4d_causal_attention_mask = torch.fx.wrap(_prepare_4d_causal_attention_mask)

logger = logging.get_logger(__name__)

_CONFIG_FOR_DOC = "Emu3Config"


def _get_unpad_data(attention_mask):
    seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.torch.int32), (1, 0))
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )

def _check(name, t):
    ok = torch.isfinite(t).all()
    if not ok:
        print(f"[NON-FINITE] {name}: dtype={t.dtype}, "
              f"min={t.nan_to_num().min().item()}, max={t.nan_to_num().max().item()}")
        # 打印前几个非有限位置，帮助你确认是不是集中在某些通道/样本
        raise FloatingPointError(name)

def stat(name, t):
    fin = torch.isfinite(t)
    print(f"[{name}] dtype={t.dtype} shape={tuple(t.shape)} "
          f"finite={fin.all().item()} nonfinite={int((~fin).sum().item())} "
          f"absmax={t.float().abs().max().item() if t.numel() else 0}")

def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None):
    warnings.warn(
        "Calling `transformers.models.emu3.modeling_emu3._prepare_4d_attention_mask` is deprecated and will be removed in v4.37. Use `transformers.modeling_attn_mask_utils._prepare_4d_attention_mask"
    )
    return _prepare_4d_attention_mask(mask=mask, dtype=dtype, tgt_len=tgt_len)


def _make_causal_mask(
        input_ids_shape: torch.Size, dtype: torch.dtype, device: torch.device, past_key_values_length: int = 0
):
    warnings.warn(
        "Calling `transformers.models.emu3.modeling_emu3._make_causal_mask` is deprecated and will be removed in v4.37. Use `transformers.models.emu3.modeling_emu3.AttentionMaskConverter._make_causal_mask"
    )
    return AttentionMaskConverter._make_causal_mask(
        input_ids_shape=input_ids_shape, dtype=dtype, device=device, past_key_values_length=past_key_values_length
    )

 


class Emu3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Emu3RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


ALL_LAYERNORM_LAYERS.append(Emu3RMSNorm)


class Emu3RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()

        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # Build here to make `torch.jit.trace` work.
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        # 强制 float32，不依赖 arange(dtype=...)，规避环境污�?
        t = torch.arange(self.max_seq_len_cached, device="cpu").float().to(device=device, dtype=torch.float32)
        # inv_freq = self.inv_freq.to(torch.float32).to(device=device)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim)).to(torch.float32).to(device=device)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        # x: [bs, num_attention_heads, seq_len, head_size]
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)

        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


class Emu3LinearScalingRotaryEmbedding(Emu3RotaryEmbedding):
    """Emu3RotaryEmbedding extended with linear scaling. Credits to the Reddit user /u/kaiokendev"""

    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        t = t / self.scaling_factor

        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


class Emu3DynamicNTKScalingRotaryEmbedding(Emu3RotaryEmbedding):
    """Emu3RotaryEmbedding extended with Dynamic NTK scaling. Credits to the Reddit users /u/bloc97 and /u/emozilla"""

    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None, scaling_factor=1.0):
        self.scaling_factor = scaling_factor
        super().__init__(dim, max_position_embeddings, base, device)

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len

        if seq_len > self.max_position_embeddings:
            base = self.base * (
                    (self.scaling_factor * seq_len / self.max_position_embeddings) - (self.scaling_factor - 1)
            ) ** (self.dim / (self.dim - 2))
            inv_freq = 1.0 / (base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
            self.register_buffer("inv_freq", inv_freq, persistent=False)

        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)

        freqs = torch.outer(t, self.inv_freq)
        # Different from paper, but it uses a different permutation in order to obtain the same calculation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`):
            The position indices of the tokens corresponding to the query and key tensors. For example, this can be
            used to pass offsetted position ids when working with a KV-cache.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Emu3MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.config.pretraining_tp > 1:
            slice = self.intermediate_size // self.config.pretraining_tp
            gate_proj_slices = self.gate_proj.weight.split(slice, dim=0)
            up_proj_slices = self.up_proj.weight.split(slice, dim=0)
            down_proj_slices = self.down_proj.weight.split(slice, dim=1)

            gate_proj = torch.cat(
                [F.linear(x, gate_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1
            )
            up_proj = torch.cat([F.linear(x, up_proj_slices[i]) for i in range(self.config.pretraining_tp)], dim=-1)

            intermediate_states = (self.act_fn(gate_proj) * up_proj).split(slice, dim=2)
            down_proj = [
                F.linear(intermediate_states[i], down_proj_slices[i]) for i in range(self.config.pretraining_tp)
            ]
            down_proj = sum(down_proj)
        else:
            down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

        return down_proj


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Emu3Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Emu3Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing `layer_idx` is not recommended and will "
                "to errors during the forward call, if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        # if config.head_dim is not None:
        #     self.head_dim = config.head_dim
        # else:
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.qkv_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self._init_rope()

    def _init_rope(self):
        if self.config.rope_scaling is None:
            if self.max_position_embeddings <= 5120:
                max_position_embeddings = 5120
            else:
                max_position_embeddings = self.max_position_embeddings
            self.rotary_emb = Emu3RotaryEmbedding(
                self.head_dim,
                max_position_embeddings=max_position_embeddings,
                base=self.rope_theta,
            )
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = Emu3LinearScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = Emu3DynamicNTKScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        bsz, q_len, _ = hidden_states.size()

        if self.config.pretraining_tp > 1:
            key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            if self.layer_idx is None:
                raise ValueError(
                    f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                    "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                    "with a layer index."
                )
            kv_seq_len += past_key_value.get_seq_length()
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value


class Emu3FlashAttention2(Emu3Attention):
    """
    Emu3 flash attention module. This module inherits from `Emu3Attention` as the weights of the module stays
    untouched. The only required change would be on the forward pass where it needs to correctly call the public API of
    flash attention and deal with padding tokens in case the input contains any of them.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # TODO: Should be removed once Flash Attention for RoCm is bumped to 2.1.
        # flash_attn<2.1 generates top-left aligned causal mask, while what is needed here is bottom-right alignement, that was made default for flash_attn>=2.1. This attribute is used to handle this difference. Reference: https://github.com/Dao-AILab/flash-attention/releases/tag/v2.1.0.
        # Beware that with flash_attn<2.1, using q_seqlen != k_seqlen (except for the case q_seqlen == 1) produces a wrong mask (top-left).
        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.LongTensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        # Emu3FlashAttention2 attention does not support output_attentions
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

            # overwrite attention_mask with padding_mask
            attention_mask = kwargs.pop("padding_mask")

        output_attentions = False

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_seq_length()
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # TODO: These transpose are quite inefficient but Flash Attention requires the layout [batch_size, sequence_length, num_heads, head_dim]. We would need to refactor the KV cache
        # to be able to avoid many of these transpose/reshape/view.
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        dropout_rate = self.attention_dropout if self.training else 0.0

        # In PEFT, usually we cast the layer norms in float32 for training stability reasons
        # therefore the input hidden states gets silently casted in float32. Hence, we need
        # cast them back in the correct dtype just to be sure everything works as expected.
        # This might slowdown training & inference so it is recommended to not cast the LayerNorms
        # in fp32. (Emu3RMSNorm handles it correctly)

        input_dtype = query_states.dtype
        if input_dtype == torch.float32:
            # Handle the case where the model is quantized
            if hasattr(self.config, "_pre_quantization_dtype"):
                target_dtype = self.config._pre_quantization_dtype
            else:
                target_dtype = self.q_proj.weight.dtype

            logger.warning_once(
                f"The input hidden states seems to be silently casted in float32, this might be related to"
                f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
                f" {target_dtype}."
            )

            query_states = query_states.to(target_dtype)
            key_states = key_states.to(target_dtype)
            value_states = value_states.to(target_dtype)

        attn_output = self._flash_attention_forward(
            query_states, key_states, value_states, attention_mask, q_len, dropout=dropout_rate
        )

        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

    def _flash_attention_forward(
            self, query_states, key_states, value_states, attention_mask, query_length, dropout=0.0, softmax_scale=None
    ):
        """
        Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
        first unpad the input, then computes the attention scores and pad the final attention scores.

        Args:
            query_states (`torch.Tensor`):
                Input query states to be passed to Flash Attention API
            key_states (`torch.Tensor`):
                Input key states to be passed to Flash Attention API
            value_states (`torch.Tensor`):
                Input value states to be passed to Flash Attention API
            attention_mask (`torch.Tensor`):
                The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
                position of padding tokens and 1 for the position of non-padding tokens.
            dropout (`int`, *optional*):
                Attention dropout
            softmax_scale (`float`, *optional*):
                The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
        """
        if not self._flash_attn_uses_top_left_mask:
            causal = self.is_causal
        else:
            # TODO: Remove the `query_length != 1` check once Flash Attention for RoCm is bumped to 2.1. For details, please see the comment in Emu3FlashAttention2 __init__.
            causal = self.is_causal and query_length != 1

        # Contains at least one padding token in the sequence
        if attention_mask is not None:
            batch_size = query_states.shape[0]
            query_states, key_states, value_states, indices_q, cu_seq_lens, max_seq_lens = self._upad_input(
                query_states, key_states, value_states, attention_mask, query_length
            )

            cu_seqlens_q, cu_seqlens_k = cu_seq_lens
            max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens

            attn_output_unpad = flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_in_batch_q,
                max_seqlen_k=max_seqlen_in_batch_k,
                dropout_p=0.0,
                softmax_scale=softmax_scale,
                causal=causal,
            )

            attn_output = pad_input(attn_output_unpad, indices_q, batch_size, query_length)
        else:
            attn_output = flash_attn_func(
                query_states, key_states, value_states, dropout, softmax_scale=softmax_scale, causal=causal
            )

        return attn_output

    def _upad_input(self, query_layer, key_layer, value_layer, attention_mask, query_length):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(attention_mask)
        batch_size, kv_seq_len, num_key_value_heads, head_dim = key_layer.shape

        key_layer = index_first_axis(
            key_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        value_layer = index_first_axis(
            value_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        if query_length == kv_seq_len:
            query_layer = index_first_axis(
                query_layer.reshape(batch_size * kv_seq_len, self.num_heads, head_dim), indices_k
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k
        elif query_length == 1:
            max_seqlen_in_batch_q = 1
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=query_layer.device
            )  # There is a memcpy here, that is very bad.
            indices_q = cu_seqlens_q[:-1]
            query_layer = query_layer.squeeze(1)
        else:
            # The -q_len: slice assumes left padding.
            attention_mask = attention_mask[:, -query_length:]
            query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q = unpad_input(query_layer, attention_mask)

        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )


class Emu3SdpaAttention(Emu3Attention):
    """
    Emu3 attention module using torch.nn.functional.scaled_dot_product_attention. This module inherits from
    `Emu3Attention` as the weights of the module stays untouched. The only changes are on the forward pass to adapt to
    SDPA API.
    """

    # Adapted from Emu3Attention.forward
    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            # TODO: Improve this warning with e.g. `model.config.attn_implementation = "manual"` once this is implemented.
            logger.warning_once(
                "Emu3Model is using Emu3SdpaAttention, but `torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. Falling back to the manual attention implementation, "
                'but specifying the manual implementation will be required from Transformers version v5.0.0 onwards. This warning can be removed using the argument `attn_implementation="eager"` when loading the model.'
            )
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value.get_seq_length()
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )

        # SDPA with memory-efficient backend is currently (torch==2.1.2) bugged with non-contiguous inputs with custom attn_mask,
        # Reference: https://github.com/pytorch/pytorch/issues/112577.
        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            # The q_len > 1 is necessary to match with AttentionMaskConverter.to_causal_4d that does not create a causal mask in case q_len == 1.
            is_causal=self.is_causal and attention_mask is None and q_len > 1,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        return attn_output, None, past_key_value


EMU3_ATTENTION_CLASSES = {
    "eager": Emu3Attention,
    "flash_attention_2": Emu3FlashAttention2,
    "sdpa": Emu3SdpaAttention,
}


class Emu3EncoderLayer(nn.Module):
    def __init__(self, config: Emu3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(config.attention_dropout)
        self.self_attn = Emu3SdpaAttention(config=config, layer_idx=layer_idx)
        # Force bidirectional attention for encoder
        self.self_attn.is_causal = False

        self.mlp = Emu3MLP(config)
        self.input_layernorm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention (bidirectional)
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + self.dropout(hidden_states)

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.dropout(hidden_states)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


class Emu3DecoderLayer(nn.Module):
    def __init__(self, config: Emu3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(config.attention_dropout)
        self.self_attn = EMU3_ATTENTION_CLASSES[config._attn_implementation](config=config, layer_idx=layer_idx)

        self.mlp = Emu3MLP(config)
        self.input_layernorm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        """
        Args:
            hidden_states (`torch.FloatTensor`): input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask (`torch.FloatTensor`, *optional*):
                attention mask of size `(batch_size, sequence_length)` if flash attention is used or `(batch_size, 1,
                query_sequence_length, key_sequence_length)` if default attention is used.
            output_attentions (`bool`, *optional*):
                Whether or not to return the attentions tensors of all attention layers. See `attentions` under
                returned tensors for more detail.
            use_cache (`bool`, *optional*):
                If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding
                (see `past_key_values`).
            past_key_value (`Tuple(torch.FloatTensor)`, *optional*): cached past key and value projection states
        """
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )

        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + self.dropout(hidden_states)

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.dropout(hidden_states)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs


EMU3_START_DOCSTRING = r"""
    This model inherits from [`PreTrainedModel`]. Check the superclass documentation for the generic methods the
    library implements for all its model (such as downloading or saving, resizing the input embeddings, pruning heads
    etc.)

    This model is also a PyTorch [torch.nn.Module](https://pytorch.org/docs/stable/nn.html#torch.nn.Module) subclass.
    Use it as a regular PyTorch Module and refer to the PyTorch documentation for all matter related to general usage
    and behavior.

    Parameters:
        config ([`Emu3Config`]):
            Model configuration class with all the parameters of the model. Initializing with a config file does not
            load the weights associated with the model, only the configuration. Check out the
            [`~PreTrainedModel.from_pretrained`] method to load the model weights.
"""


@add_start_docstrings(
    "The bare Emu3 Model outputting raw hidden-states without any specific head on top.",
    EMU3_START_DOCSTRING,
)
class Emu3PreTrainedModel(PreTrainedModel):
    config_class = Emu3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Emu3DecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()

        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


def _prepare_4d_tailored_attention_mask_for_sdpa(
    attention_mask: Optional[torch.Tensor],
    input_shape: Tuple[int, int],
    inputs_embeds: torch.Tensor,
    past_key_values_length: int,
    dynamic_window: torch.Tensor,  # 现在假定一定非 None
) -> torch.Tensor:
    """
    Build a 4D attention mask like SDPA causal, but allow full bidirectional attention inside a
    specified dynamic window (exclusive of its boundaries). The window is given as [start, end)
    positions per batch via `dynamic_window` of shape (B, 2).

    - Outside the window, behavior remains strictly causal.
    - Inside (start+1 .. end-1), tokens may attend to any token within that interior region in both directions,
      and to any earlier positions as per causal. They still cannot attend to positions >= end.
    - <bod> at `start` and <eod> at `end-1` are not included in the bidirectional set.
    """
    bsz, seq_len = input_shape
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype

    # Base mask: causal
    # 0 for allowed, -inf/2 for masked
    neg_inf = torch.finfo(dtype).min / 2
    mask = torch.full((bsz, 1, seq_len, seq_len),fill_value=neg_inf,device=device,dtype=dtype,)

    # Allow causal positions j <= i
    arange = torch.arange(seq_len, device=device)
    causal = arange.view(1, 1, seq_len, 1) >= arange.view(1, 1, 1, seq_len)
    mask = torch.where(causal, torch.zeros_like(mask), mask)

    # Apply padding mask if provided (mask out keys where attention_mask==0)
    if attention_mask is not None:
        # attention_mask: [B, S] with 1 for valid
        key_valid = attention_mask.view(bsz, 1, 1, seq_len).to(torch.bool)
        mask = torch.where(key_valid, mask, neg_inf)

    # ---- Tailor inside dynamic window: per-batch [start, end) ----
    # dynamic_window: [B, 2] = [bod_index, eod_index) with interior = (bod_index, eod_index)
    dynamic_window = dynamic_window.to(device=device)
    assert dynamic_window.shape[0] == bsz and dynamic_window.shape[1] == 2, f"dynamic_window must be of shape (bsz, 2), got {dynamic_window.shape}"

    starts = dynamic_window[:, 0].to(torch.long)
    ends = dynamic_window[:, 1].to(torch.long)

    # 基本边界检查：每个 batch 的窗口都要合法
    valid_bounds = ((starts >= 0) &(starts < seq_len) &(ends > 0) &(ends <= seq_len) &(starts < ends))
    if not torch.all(valid_bounds):
        raise ValueError(f"Invalid dynamic window bounds for some batch items: starts={starts}, ends={ends}, seq_len={seq_len}")

    # interior = (start, end) -> indices [start+1, end-1] （slice 用 [start+1:end]）
    interior_starts = starts + 1  # [B]
    interior_ends = ends         # exclusive [B]

    # 构造一个 [B, S] 的位置网格
    positions = torch.arange(seq_len, device=device).view(1, seq_len)  # [1, S]

    # 对每个 batch，标出 query/key 在自己 interior 窗口内的位置
    row_interior = (positions >= interior_starts.view(bsz, 1)) & (positions < interior_ends.view(bsz, 1))  # [B, S]
    col_interior = (positions >= interior_starts.view(bsz, 1)) & (positions < interior_ends.view(bsz, 1))  # [B, S]

    # [B, S, S]：True 表示 (i, j) 同时在该 batch 的 interior 中
    bidirectional_block = row_interior.unsqueeze(2) & col_interior.unsqueeze(1)

    # 把这些位置的 mask 设为 0，允许双向（覆盖掉原来的因果约束）
    # mask: [B, 1, S, S], bidirectional_block: [B, S, S] -> [B, 1, S, S] 进行广播
    mask = torch.where(
        bidirectional_block.unsqueeze(1),
        torch.zeros_like(mask),
        mask,
    )

    # SDPA expects additive bias with the same dtype as queries
    return mask.to(dtype=dtype)



def _prepare_4d_action_to_dynamic_attention_mask_for_sdpa(
    attention_mask: Optional[torch.Tensor],
    input_shape: Tuple[int, int],
    inputs_embeds: torch.Tensor,
    past_key_values_length: int,
    dynamic_window: Optional[torch.Tensor],
    action_window: Optional[torch.Tensor],
    is_train: bool = True,
) -> torch.Tensor:
    """
    Build a causal SDPA mask and optionally drop attention from action tokens (<boa>..<eoa>)
    to dynamic tokens (<bod>..<eod>).

    Windows are specified per batch item as [start, end) indices (start inclusive, end exclusive),
    in token index space:
        - action_window[b] = [boa_index, eoa_index + 1]  (query positions, i.e. target positions)
        - dynamic_window[b] = [bod_index, eod_index + 1] (key/value positions, i.e. source positions)

    Semantics (per batch sample, during training, no cache):
        - 50% 概率：把该样本所有 action->dynamic attention 全部 mask 掉。
        - 否则：在 dynamic window 内，对每个 dynamic token 以 50% 概率 mask 掉
          来自所有 action tokens（并作用于所有 attention heads）。
        - dynamic tokens 之间仍然是普通的因果 attention，不做双向放宽。

    Args:
        attention_mask: [batch_size, seq_len] or None
        input_shape: (batch_size, seq_len)
        inputs_embeds: [batch_size, seq_len, hidden_dim]
        past_key_values_length: cached sequence length (>0 表示增量生成)
        dynamic_window: [batch_size, 2]，每行为 [dyn_start, dyn_end_exclusive]（source 维度）
        action_window:  [batch_size, 2]，每行为 [act_start, act_end_exclusive]（target 维度）
        is_train: 是否训练模式（只在训练且没有 cache 时做随机 mask）

    Returns:
        mask: [batch_size, num_heads, target_len, source_len] 的 attention mask（加上了 action->dynamic 的随机屏蔽）
    """
    # 先构造标准的 4D causal mask
    base_mask = _prepare_4d_causal_attention_mask_for_sdpa(
        attention_mask, input_shape, inputs_embeds, past_key_values_length
    ) # [batch_size, num_heads, target_len, source_len]

    # 推理模式 / 没有窗口信息时，直接返回普通因果 mask
    if (not is_train) or dynamic_window is None or action_window is None:
        return base_mask

    # 有 cache（增量生成）时不做随机屏蔽，因为窗口是基于完整序列的
    if past_key_values_length > 0:
        return base_mask

    batch_size, seq_len = input_shape
    device = inputs_embeds.device

    # mask: [batch_size, num_heads, target_len, source_len]
    mask = base_mask.clone()
    batch_size_mask, num_heads, target_len, source_len = mask.shape
    assert batch_size_mask == batch_size, (
        f"batch size mismatch: input_shape[0]={batch_size}, "
        f"mask.shape[0]={batch_size_mask}"
    )

    # 3. 明确要求 window 形状为 [batch_size, 2]
    assert dynamic_window.dim() == 2 and dynamic_window.size(0) == batch_size and dynamic_window.size(1) == 2, (
        f"dynamic_window must be [batch_size, 2], got {tuple(dynamic_window.shape)}"
    )
    assert action_window.dim() == 2 and action_window.size(0) == batch_size and action_window.size(1) == 2, (
        f"action_window must be [batch_size, 2], got {tuple(action_window.shape)}"
    )

    # 转到正确 dtype / device
    dynamic_window = dynamic_window.to(device=device, dtype=torch.long) # [batch_size, 2] (source indices)
    action_window = action_window.to(device=device, dtype=torch.long) # [batch_size, 2] (target indices)

    # 拆成各自的起止位置向量：[batch_size]
    dyn_starts = dynamic_window[:, 0]  # [batch_size]
    dyn_ends = dynamic_window[:, 1]    # [batch_size]
    act_starts = action_window[:, 0]   # [batch_size]
    act_ends = action_window[:, 1]     # [batch_size]

    # 断言 dynamic window 在 [0, source_len) 内且非空
    assert (dyn_starts >= 0).all() and (dyn_starts < dyn_ends).all() and (dyn_ends <= source_len).all(), (
        f"dynamic_window must satisfy 0 <= start < end <= source_len "
        f"for all batches; got starts={dyn_starts}, ends={dyn_ends}, source_len={source_len}"
    )

    # 断言 action window 在 [0, target_len) 内且非空
    assert (act_starts >= 0).all() and (act_starts < act_ends).all() and (act_ends <= target_len).all(), (
        f"action_window must satisfy 0 <= start < end <= target_len "
        f"for all batches; got starts={act_starts}, ends={act_ends}, target_len={target_len}"
    )

    # 2. 复用已有 mask 中的最小值作为“负无穷”
    neg_fill = mask.min()

    for batch_idx in range(batch_size):
        dyn_start_idx = dyn_starts[batch_idx].item()
        dyn_end_idx = dyn_ends[batch_idx].item()
        act_start_idx = act_starts[batch_idx].item()
        act_end_idx = act_ends[batch_idx].item()

        # attn_block: [num_heads, act_window_len, dyn_window_len]
        attn_block = mask[batch_idx, :, act_start_idx:act_end_idx, dyn_start_idx:dyn_end_idx]

        # 1. 所有 heads 都参与屏蔽（对同一 token 列使用相同的屏蔽模式）
        if torch.rand((), device=device) < 0.5:
            # 50% 概率：整个 action->dynamic 区块全部 mask 掉
            attn_block.fill_(neg_fill)
        else:
            # 否则：对 dynamic window 内的 token 列，以 50% 概率独立 mask 掉
            dyn_window_len = dyn_end_idx - dyn_start_idx  # dynamic token 数
            # dyn_drop_mask: [dyn_window_len]，True 表示“该 dynamic token 对所有 action queries 都被屏蔽”
            dyn_drop_mask = torch.rand(dyn_window_len, device=device) < 0.5

            # 至少有一个列要被屏蔽时才实际写入（全 False 就等于不做任何事）
            if dyn_drop_mask.any():
                # 广播到 attn_block 的最后一维（source 维度）
                # attn_block: [num_heads, act_window_len, dyn_window_len]
                # dyn_drop_mask: [dyn_window_len]
                attn_block.masked_fill_(dyn_drop_mask, neg_fill)

    return mask



EMU3_INPUTS_DOCSTRING = r"""
    Args:
        input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
            Indices of input sequence tokens in the vocabulary. Padding will be ignored by default should you provide
            it.

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            [What are input IDs?](../glossary#input-ids)
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Mask to avoid performing attention on padding token indices. Mask values selected in `[0, 1]`:

            - 1 for tokens that are **not masked**,
            - 0 for tokens that are **masked**.

            [What are attention masks?](../glossary#attention-mask)

            Indices can be obtained using [`AutoTokenizer`]. See [`PreTrainedTokenizer.encode`] and
            [`PreTrainedTokenizer.__call__`] for details.

            If `past_key_values` is used, optionally only the last `input_ids` have to be input (see
            `past_key_values`).

            If you want to change padding behavior, you should read [`modeling_opt._prepare_decoder_attention_mask`]
            and modify to your needs. See diagram 1 in [the paper](https://arxiv.org/abs/1910.13461) for more
            information on the default strategy.

            - 1 indicates the head is **not masked**,
            - 0 indicates the head is **masked**.
        position_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Indices of positions of each input sequence tokens in the position embeddings. Selected in the range `[0,
            config.n_positions - 1]`.

            [What are position IDs?](../glossary#position-ids)
        past_key_values (`Cache` or `tuple(tuple(torch.FloatTensor))`, *optional*):
            Pre-computed hidden-states (key and values in the self-attention blocks and in the cross-attention
            blocks) that can be used to speed up sequential decoding. This typically consists in the `past_key_values`
            returned by the model at a previous stage of decoding, when `use_cache=True` or `config.use_cache=True`.

            Two formats are allowed:
            - a [`~cache_utils.Cache`] instance;
            - Tuple of `tuple(torch.FloatTensor)` of length `config.n_layers`, with each tuple having 2 tensors of
            shape `(batch_size, num_heads, sequence_length, embed_size_per_head)`). This is also known as the legacy
            cache format.

            The model will output the same cache format that is fed as input. If no `past_key_values` are passed, the
            legacy cache format will be returned.

            If `past_key_values` are used, the user can optionally input only the last `input_ids` (those that don't
            have their past key value states given to this model) of shape `(batch_size, 1)` instead of all `input_ids`
            of shape `(batch_size, sequence_length)`.
        inputs_embeds (`torch.FloatTensor` of shape `(batch_size, sequence_length, hidden_size)`, *optional*):
            Optionally, instead of passing `input_ids` you can choose to directly pass an embedded representation. This
            is useful if you want more control over how to convert `input_ids` indices into associated vectors than the
            model's internal embedding lookup matrix.
        use_cache (`bool`, *optional*):
            If set to `True`, `past_key_values` key value states are returned and can be used to speed up decoding (see
            `past_key_values`).
        output_attentions (`bool`, *optional*):
            Whether or not to return the attentions tensors of all attention layers. See `attentions` under returned
            tensors for more detail.
        output_hidden_states (`bool`, *optional*):
            Whether or not to return the hidden states of all layers. See `hidden_states` under returned tensors for
            more detail.
        return_dict (`bool`, *optional*):
            Whether or not to return a [`~utils.ModelOutput`] instead of a plain tuple.
"""


@add_start_docstrings(
    "The bare Emu3 Model outputting raw hidden-states without any specific head on top.",
    EMU3_START_DOCSTRING,
)
class Emu3Model(Emu3PreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`Emu3DecoderLayer`]

    Args:
        config: Emu3Config
    """

    def __init__(self, config: Emu3Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.dropout = nn.Dropout(config.attention_dropout)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Emu3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._use_sdpa = config._attn_implementation == "sdpa"
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"
        self.norm = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            dynamic_window: Optional[torch.Tensor] = None,
            action_window: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
                use_cache = False

        past_key_values_length = 0
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            past_key_values_length = past_key_values.get_seq_length()

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
            )
            position_ids = position_ids.unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if self._use_flash_attention_2:
            # 2d mask is passed through the layers
            attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
        elif self._use_sdpa and not output_attentions:
            # output_attentions=True can not be supported when using SDPA, and we fall back on
            # the manual implementation that requires a 4D causal mask in all cases.
            if dynamic_window is not None and action_window is not None:
                # attention_mask = _prepare_4d_action_to_dynamic_attention_mask_for_sdpa(
                #     attention_mask,
                #     (batch_size, seq_length),
                #     inputs_embeds,
                #     past_key_values_length,
                #     dynamic_window,
                #     action_window,
                #     is_train=self.training,
                # )
                # attention_mask = _prepare_4d_tailored_attention_mask_for_sdpa(
                #     attention_mask,
                #     (batch_size, seq_length),
                #     inputs_embeds,
                #     past_key_values_length,
                #     dynamic_window,
                # )
                raise NotImplementedError
            else:
                attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                    attention_mask,
                    (batch_size, seq_length),
                    inputs_embeds,
                    past_key_values_length,
                )
        else:
            # 4d mask is passed through the layers
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
            )

        # embed positions
        hidden_states = self.dropout(inputs_embeds)

        # decoder layers
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = None
        if use_cache:
            next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class Emu3ForCausalLM(Emu3PreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = Emu3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:

        Example:

        ```python
        >>> from transformers import AutoTokenizer, AutoModel, AutoImageProcessor, AutoModelForCausalLM
        >>> from transformers.generation.configuration_utils import GenerationConfig
        >>> from transformers.generation import LogitsProcessorList, PrefixConstrainedLogitsProcessor, UnbatchedClassifierFreeGuidanceLogitsProcessor
        >>> from transformers import Emu3Processor
        >>> from PIL import Image

        >>> model = AutoModelForCausalLM.from_pretrained(PATH_TO_CONVERTED_EMU3_WEIGHTS)
        >>> tokenizer = AutoTokenizer.from_pretrained(PATH_TO_CONVERTED_TOKENIZER)
        >>> image_processor = AutoImageProcessor.from_pretrained(PATH_TO_CONVERTED_IMAGE_PROCESSER)
        >>> image_tokenizer = AutoModel.from_pretrained(PATH_TO_CONVERTED_TOKENIZER_WEIGHTS).eval()
        >>> processor = Emu3Processor(image_processor, image_tokenizer, tokenizer)

        >>> # Generation
        >>> prompt = "An Emu in cartoon style, it is wearing sunglasses."

        >>> pos_inputs = processor(text=prompt, mode='G', ratio="4:3", image_area=model.config.image_area, return_tensors="pt")
        >>> neg_inputs = processor(text="", mode='G', ratio="4:3", image_area=model.config.image_area, return_tensors="pt")

        >>> GENERATION_CONFIG = GenerationConfig(
        >>>     use_cache=True,
        >>>     eos_token_id=model.config.eos_token_id,
        >>>     pad_token_id=model.config.pad_token_id,
        >>>     max_new_tokens=40960,
        >>>     do_sample=True,
        >>>     top_k=2048,
        >>> )

        >>> h, w = pos_inputs.image_size[0]
        >>> constrained_fn = processor.build_prefix_constrained_fn(h, w)
        >>> logits_processor = LogitsProcessorList([
        >>>     UnbatchedClassifierFreeGuidanceLogitsProcessor(
        >>>         classifier_free_guidance, 
        >>>         model,
        >>>         unconditional_ids=neg_inputs.input_ids.to("cuda:0"),
        >>>     ),
        >>>     PrefixConstrainedLogitsProcessor(
        >>>         constrained_fn,
        >>>         num_beams=1,
        >>>     ),
        >>> ])

        >>> outputs = model.generate(pos_inputs.input_ids.to("cuda:0"), GENERATION_CONFIG, logits_processor=logits_processor)
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        >>> mm_list = processor.decode(outputs[0])

        >>> # Understanding
        >>> prompt = "Provide a one-sentence caption for the provided image."
        >>> image = Image.open(TEST_IMAGE_PATH)

        >>> inputs = processor(text=text, image=image, mode='U', padding_side="left", padding="longest", return_tensors="pt")
        >>> input_ids = inputs.input_ids.to("cuda:0")
        >>> GENERATION_CONFIG = GenerationConfig(
        >>>     pad_token_id=tokenizer.pad_token_id,
        >>>     bos_token_id=tokenizer.bos_token_id,
        >>>     eos_token_id=tokenizer.eos_token_id,
        >>> )

        >>> outputs = model.generate(input_ids, GENERATION_CONFIG, max_new_tokens=100)
        >>> outputs = outputs[:, input_ids.shape[-1]:]
        >>> answer = processor.batch_decode(outputs, skip_special_tokens=True)
        ```"""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
            self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                past_length = past_key_values.seen_tokens
                max_cache_length = past_key_values.get_max_length()
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusivelly passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length):]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                    max_cache_length is not None
                    and attention_mask is not None
                    and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),
            )
        return reordered_past


class ActionProjector(nn.Module):
    def __init__(self, in_channels, dim, action_frames: Optional[int] = None):
        super(ActionProjector, self).__init__()
        # Initialize the linear layers W1, W2, W3
        self.W1 = nn.Linear(in_channels, dim)
        self.W2 = nn.Linear(dim + dim, dim)  # Concatenating 2 encodings (dim + dim)
        self.W3 = nn.Linear(dim, dim)
        self.nonlinearity = nn.SiLU()  # swish

        self.pos_embed = None
        if action_frames is not None:
            self.pos_embed = nn.Embedding(action_frames, dim)

        # Initialize the weights
        # self._initialize_weights()

    # def _initialize_weights(self):
    #     # Use Xavier initialization for the linear layer weights
    #     nn.init.xavier_uniform_(self.W1.weight)
    #     nn.init.xavier_uniform_(self.W2.weight)
    #     nn.init.xavier_uniform_(self.W3.weight)
    #
    #     # Initialize the biases to zeros
    #     if self.W1.bias is not None:
    #         nn.init.zeros_(self.W1.bias)
    #     if self.W2.bias is not None:
    #         nn.init.zeros_(self.W2.bias)
    #     if self.W3.bias is not None:
    #         nn.init.zeros_(self.W3.bias)
    #
    #     if self.pos_embed is not None:
    #         nn.init.normal_(self.pos_embed.weight, std=0.02)

    def forward(self, x, tau):
        """
        Forward pass through the ActionProjector.

        Args:
            x (torch.Tensor): Input tensor, shape (batch_size, seq_len, dim)
            tau (torch.Tensor): Timestep tensor, shape (batch_size, seq_len, dim)

        Returns:
            torch.Tensor: Output tensor, shape (batch_size, seq_len, dim)
        """
        # Apply linear transformation W1 to each element in the sequence (along dim=2)
        out1 = self.W1(x)  # Shape: (batch_size, seq_len, dim)

        if self.pos_embed is not None:
            seq_len = x.shape[1]
            position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device)
            pos_embed = self.pos_embed(position_ids).unsqueeze(0)
            out1 = out1 + pos_embed

        # Concatenate out1 and tau along the last dimension
        out2 = self.W2(torch.cat([out1, tau], dim=-1))  # Shape: (batch_size, seq_len, dim)

        # Apply linear transformation W3
        out3 = self.W3(self.nonlinearity(out2))  # Shape: (batch_size, seq_len, dim)

        return out3


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
        # # init zero
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def modulate(self, x, shift, scale):
        return x * (1 + scale) + shift

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=2)
        x = self.modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class Emu3MoE(Emu3PreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)

        # Base model (the same as in Emu3ForCausalLM)
        self.model = Emu3Model(config)
        self.vocab_size = config.vocab_size

        if hasattr(config, "vision_loss_weight"):
            self.use_weight = True
            self.vision_loss_weight = config.vision_loss_weight
            self.eov_token_id = config.eov_token_id
            self.bov_token_id = config.bov_token_id
        else:
            self.use_weight = False

        # Output head (same as Emu3ForCausalLM)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            action: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:
            Example output will be the same as in Emu3ForCausalLM, with the inclusion of MoE-based processing.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]

        seq_len = hidden_states.shape[1]

        if self.config.pretraining_tp > 1:
            lm_head_slices = self.lm_head.weight.split(self.vocab_size // self.config.pretraining_tp, dim=0)
            logits = [F.linear(hidden_states, lm_head_slices[i]) for i in range(self.config.pretraining_tp)]
            logits = torch.cat(logits, dim=-1)
        else:
            logits = self.lm_head(hidden_states)
        logits = logits.float()

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            if self.use_weight:
                weights = torch.ones(self.config.vocab_size)
                vision_token_range = range(self.bov_token_id, self.eov_token_id + 1)
                weights[vision_token_range] = self.vision_loss_weight
                loss_fct = CrossEntropyLoss(weight=weights.to(logits.device))
            else:
                loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)

            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
            self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                past_length = past_key_values.seen_tokens
                max_cache_length = past_key_values.get_max_length()
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusivelly passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length):]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                    max_cache_length is not None
                    and attention_mask is not None
                    and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),)
        return reordered_past


class Emu3Base(Emu3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)

        # Base model (the same as in Emu3ForCausalLM)
        self.model = Emu3Model(config)
        self.vocab_size = config.vocab_size

        if hasattr(config, "vision_loss_weight"):
            self.use_weight = True
            self.vision_loss_weight = config.vision_loss_weight
            self.eov_token_id = config.eov_token_id
            self.bov_token_id = config.bov_token_id
        else:
            self.use_weight = False

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.action_loss_only = True
        self.boa_token_id = 151844
        self.eoa_token_id = 151845

        if self.action_loss_only:
            self.use_weight = True
            self.vision_loss_weight = 0.0
            self.eov_token_id = config.eov_token_id
            self.bov_token_id = config.bov_token_id
            self.action_token_start_id = 151642 - 2048 + 1
            self.action_token_end_id = 151642

        self.post_init()

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            fut_image: Optional[torch.LongTensor] = None,
            action: Optional[torch.Tensor] = None,
            pre_action: Optional[torch.Tensor] = None,
            cmd: Optional[torch.Tensor] = None,
            token=None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:
            Example output will be the same as in Emu3ForCausalLM, with the inclusion of MoE-based processing.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        bod_id = 151842; eod_id = 151843; boa_id = 151844; eoa_id = 151845
        dynamic_window, action_window = None, None

        # # 只在没有 cache 且有 input_ids 的情况下，从 input_ids 里抽 window
        # if past_key_values is None and input_ids is not None:
        #     batch_size, seq_len = input_ids.shape
        #     device = input_ids.device
        #
        #     # 先全初始化为 0 长度窗口，[0, 0) 表示“本 sample 不用特殊 mask”
        #     dynamic_window = torch.zeros(batch_size, 2, dtype=torch.long, device=device)
        #     action_window = torch.zeros(batch_size, 2, dtype=torch.long, device=device)
        #
        #     for b in range(batch_size):
        #         row = input_ids[b]  # [seq_len]
        #
        #         bod_pos = (row == bod_id).nonzero(as_tuple=False).view(-1)  # [num_bod]
        #         eod_pos = (row == eod_id).nonzero(as_tuple=False).view(-1)  # [num_eod]
        #         boa_pos = (row == boa_id).nonzero(as_tuple=False).view(-1)  # [num_boa]
        #         eoa_pos = (row == eoa_id).nonzero(as_tuple=False).view(-1)  # [num_eoa]
        #         assert bod_pos.numel() == 2 and eod_pos.numel() == 2 and boa_pos.numel() == 2 and eoa_pos.numel() == 2
        #
        #         # -------- dynamic_window: 取第二个 <bod>/<eod> 段 --------
        #         bod_pos = torch.sort(bod_pos[:2]).values   # 确保升序，取前两个
        #         eod_pos = torch.sort(eod_pos[:2]).values
        #         bod2 = int(bod_pos[1].item())  # 第二个 <bod> 位置
        #         eod2 = int(eod_pos[1].item())  # 第二个 <eod> 位置
        #         dynamic_window[b, 0] = bod2
        #         dynamic_window[b, 1] = eod2 + 1
        #
        #         # -------- action_window: 取第二个 <boa>/<eoa> 段 --------
        #         boa_pos = torch.sort(boa_pos[:2]).values
        #         eoa_pos = torch.sort(eoa_pos[:2]).values
        #         boa2 = int(boa_pos[1].item())  # 第二个 <boa>
        #         eoa2 = int(eoa_pos[1].item())  # 第二个 <eoa>
        #         action_window[b, 0] = boa2
        #         action_window[b, 1] = eoa2 + 1

        # Decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]

        seq_len = hidden_states.shape[1]

        loss = None
        logits = None

        if labels is not None:
            shift_labels = labels[..., 1:].contiguous()
            shift_hidden_states = hidden_states[..., :-1, :]

            if self.action_loss_only:
                # 只对有 label 的位置算 logits
                active_positions = shift_labels.ne(-100)          # (bs, seq_len-1) bool

                if active_positions.any():
                    # 选出需要参与 loss 的 hidden 和 label
                    active_hidden = shift_hidden_states[active_positions] # (N_active, hidden_size)
                    active_labels = shift_labels[active_positions] # (N_active,)
                    loss_fct = CrossEntropyLoss()

                    # 只对 active_hidden 过 lm_head
                    logits_for_loss = self.lm_head(active_hidden)
                    logits_for_loss = logits_for_loss.float()

                    loss = loss_fct(logits_for_loss.view(-1, self.config.vocab_size), active_labels.view(-1).to(logits_for_loss.device),)
                else:
                    loss = torch.tensor(0.0, device=hidden_states.device)

                if not self.training:
                    # 推理时照常输出完整 logits 以支持 generate
                    logits = self.lm_head(hidden_states).float()
                else:
                    # 训练时你如果完全不需要 logits，可以就让 logits = None
                    logits = None

            else:
                # 原来的全量 logits 路径（非 action_loss_only）
                logits = self.lm_head(hidden_states)
                logits = logits.float()

                if self.use_weight:
                    weights = torch.ones(self.config.vocab_size, device=logits.device)
                    vision_token_range = range(self.bov_token_id, self.eov_token_id + 1)
                    weights[vision_token_range] = self.vision_loss_weight
                    loss_fct = CrossEntropyLoss(weight=weights)
                else:
                    loss_fct = CrossEntropyLoss()

                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1).to(shift_logits.device)
                loss = loss_fct(shift_logits, shift_labels)

        else:
            logits = self.lm_head(hidden_states).float()

        # 后面返回的部分稍微兼容一下 logits = None 的情况
        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                past_length = cache_length
                max_cache_length = None
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusivelly passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length):]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                    max_cache_length is not None
                    and attention_mask is not None
                    and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),)
        return reordered_past


class Emu3BaseQuery(Emu3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config:Emu3Config):
        super().__init__(config)

        # Base model (the same as in Emu3ForCausalLM)
        self.model = Emu3Model(config)
        self.vocab_size = config.vocab_size

        if hasattr(config, "vision_loss_weight"):
            self.use_weight = True
            self.vision_loss_weight = config.vision_loss_weight
            self.eov_token_id = config.eov_token_id
            self.bov_token_id = config.bov_token_id
        else:
            self.use_weight = False

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.action_loss_only = True
        self.boa_token_id = 151844
        self.eoa_token_id = 151845
        self.fut_hidden_size = 1024
        self.fut_codebook_size = 32768
        self.fut_token_id = getattr(config, "fut_token_id", 151841)
        self.dyn_token_id = getattr(config, "dyn_token_id", 151840)
        self.fut_proj = nn.Linear(config.hidden_size, self.fut_hidden_size)

        # Aux loss switches
        self.use_bev_loss = True
        self.use_img_loss = False
        self.use_lat_loss = True

        # Future-image auxiliary head (VQ code prediction)
        if self.use_img_loss:
            self.aux_img_loss_weight = 0.1

            self.fut_query_embed = nn.Parameter(
                torch.randn(1, 1, self.fut_hidden_size) * float(getattr(config, "initializer_range", 0.02))
            )

            fut_config = copy.deepcopy(config)
            fut_config.hidden_size = 1024
            fut_config.intermediate_size = 4096
            fut_config.num_attention_heads = 16
            fut_config.num_key_value_heads = 4
            fut_config.attention_dropout = 0.0

            self.fut_encoder_layers = nn.ModuleList(Emu3EncoderLayer(fut_config, i) for i in range(3))
            self.fut_dec_head = nn.Linear(self.fut_hidden_size, self.fut_codebook_size, bias=False)

        # BEV segmentation head (from future tokens)
        if self.use_bev_loss:
            self.aux_bev_loss_weight = 0.5

            bev_mid_channels = 256
            self.bev_h = 8
            self.bev_w = 16
            self.bev_num_classes = 7
            self.bev_mid_channels = bev_mid_channels

            # 1x1 projection: 1024 -> mid_channels
            self.bev_proj = nn.Conv2d(self.fut_hidden_size, bev_mid_channels, kernel_size=1, bias=False)
            self.bev_proj_bn = nn.GroupNorm(32, bev_mid_channels)
            self.bev_proj_act = nn.SiLU(inplace=True)

            # Conv blocks at different BEV scales
            def _make_block():
                return nn.Sequential(
                    nn.Conv2d(bev_mid_channels, bev_mid_channels, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(32, bev_mid_channels),
                    nn.SiLU(inplace=True),
                )

            self.bev_block_16 = _make_block()         # 16x32
            self.bev_block_32_64 = _make_block()      # 32x64
            self.bev_block_64_128 = _make_block()     # 64x128
            self.bev_block_128_256 = _make_block()    # 128x256

            # Classification head: mid_channels -> num_classes
            self.bev_cls = nn.Conv2d(bev_mid_channels, self.bev_num_classes, kernel_size=1)

        if self.use_lat_loss:
            self.aux_lat_loss_weight = 0.5
            self.lat_head = nn.Linear(config.hidden_size, 128, bias=False)

        self.post_init()

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            fut_image: Optional[torch.LongTensor] = None,
            bev_image: Optional[torch.LongTensor] = None,
            fut_lat: Optional[torch.LongTensor] = None,
            action: Optional[torch.Tensor] = None,
            pre_action: Optional[torch.Tensor] = None,
            cmd: Optional[torch.Tensor] = None,
            token=None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Returns:
            Example output will be the same as in Emu3ForCausalLM, with the inclusion of MoE-based processing.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        bod_id = 151842; eod_id = 151843; boa_id = 151844; eoa_id = 151845

        # Decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )

        hidden_states = outputs[0]

        seq_len = hidden_states.shape[1]

        loss = None
        logits = None

        if labels is not None:
            shift_labels = labels[..., 1:].contiguous()
            shift_hidden_states = hidden_states[..., :-1, :]

            if self.action_loss_only:
                # 只对有 label 的位置算 logits
                active_positions = shift_labels.ne(-100)          # (bs, seq_len-1) bool

                if active_positions.any():
                    # 选出需要参与 loss 的 hidden 和 label
                    active_hidden = shift_hidden_states[active_positions] # (N_active, hidden_size)
                    active_labels = shift_labels[active_positions] # (N_active,)

                    loss_fct = CrossEntropyLoss()

                    # 只对 active_hidden 过 lm_head
                    logits_for_loss = self.lm_head(active_hidden)
                    logits_for_loss = logits_for_loss.float()

                    loss = loss_fct(
                        logits_for_loss.view(-1, self.config.vocab_size),
                        active_labels.view(-1).to(logits_for_loss.device),
                    )
                else:
                    loss = torch.tensor(0.0, device=hidden_states.device)

                if not self.training:
                    # 推理时照常输出完整 logits 以支持 generate
                    logits = self.lm_head(hidden_states).float()
                else:
                    # 训练时你如果完全不需要 logits，可以就让 logits = None
                    logits = None

            else:
                # 原来的全量 logits 路径（非 action_loss_only）
                logits = self.lm_head(hidden_states)
                logits = logits.float()

                if self.use_weight:
                    weights = torch.ones(self.config.vocab_size, device=logits.device)
                    vision_token_range = range(self.bov_token_id, self.eov_token_id + 1)
                    weights[vision_token_range] = self.vision_loss_weight
                    loss_fct = CrossEntropyLoss(weight=weights)
                else:
                    loss_fct = CrossEntropyLoss()

                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                shift_logits = shift_logits.view(-1, self.config.vocab_size)
                shift_labels = shift_labels.view(-1).to(shift_logits.device)
                loss = loss_fct(shift_logits, shift_labels)

        else:
            logits = self.lm_head(hidden_states).float()

        # Aux loss (uses <fut> backbone features)
        if (self.use_img_loss or self.use_bev_loss or self.use_lat_loss) and self.training:
            bsz, seq_len = input_ids.shape
            fut_mask = input_ids.eq(self.fut_token_id)  # [B, S]
            dyn_mask = input_ids.eq(self.dyn_token_id)
            assert fut_mask.any() and dyn_mask.any(), "No <fut> tokens found in input_ids"
            fut_counts = fut_mask.sum(dim=1)  # [B]
            n_fut = int(fut_counts[0].item())
            dyn_counts = dyn_mask.sum(dim=1)  # [B]
            n_dyn = int(dyn_counts[0].item())

            # 1) 取出 backbone 在 <fut> 位置的 hidden
            fut_hidden = hidden_states[fut_mask].view(bsz, n_fut, hidden_states.size(-1))  # [B, n, d_model]
            dyn_hidden = hidden_states[dyn_mask].view(bsz, n_dyn, hidden_states.size(-1))  # [B, m, d_model]

            if self.use_img_loss:
                # 2) 映射到 1024 维
                fut_hidden_1024 = self.fut_proj(fut_hidden)  # [B, n, 1024]

                # 3) 准备 576 个 query token
                fut_image_flat = fut_image.view(bsz, -1)  # [B, 576]
                num_queries = fut_image_flat.size(1)
                queries = self.fut_query_embed.expand(bsz, num_queries, -1)  # [B, 576, 1024]

                # 4) 拼接得到 [B, n + 576, 1024]
                enc_in = torch.cat([fut_hidden_1024, queries], dim=1)
                B_enc, S_enc, _ = enc_in.shape

                # 5) 位置编码（RoPE 需要 position_ids）
                pos_ids = torch.arange(S_enc, device=enc_in.device, dtype=torch.long).view(1, -1).expand(B_enc, -1)

                # 6) 3 层 Emu3EncoderLayer（双向注意力）
                h = enc_in
                for layer in self.fut_encoder_layers:
                    h = layer(
                        h,
                        attention_mask=None,
                        position_ids=pos_ids,
                        output_attentions=False,
                        use_cache=False,
                    )[0]

                # 7) 取出 576 个 query 的输出
                query_out = h[:, n_fut:, :]  # [B, 576, 1024]

                # 8) 过 `fut_dec_head` 得到 VQ code logits
                fut_logits = self.fut_dec_head(query_out)  # [B, 576, 32768]

                # 在 bf16 训练下，loss 用 fp32 计算更稳定
                fut_logits_flat = fut_logits.float().reshape(-1, self.fut_codebook_size)
                fut_targets_flat = fut_image_flat.reshape(-1).to(fut_logits_flat.device)

                aux_loss_fct = CrossEntropyLoss()
                aux_loss = aux_loss_fct(fut_logits_flat, fut_targets_flat)

                loss = loss + self.aux_img_loss_weight * aux_loss

            if self.use_bev_loss:
                assert bev_image is not None, "bev_image must be provided when use_bev_loss is True"

                # Project to 1024-dim（使用 fp32 计算辅助头以避免 bf16 溢出）
                fut_hidden_1024 = self.fut_proj(fut_hidden)  # [B, n, 1024]
                B, N, C = fut_hidden_1024.shape
                expected_tokens = self.bev_h * self.bev_w
                if N != expected_tokens:
                    raise ValueError(f"Expected {expected_tokens} <fut> tokens for BEV, got {N}")

                # Tokens -> BEV grid [B, 1024, bev_h, bev_w]
                x = fut_hidden_1024.permute(0, 2, 1).contiguous()  # [B, C, N]
                x = x.view(B, C, self.bev_h, self.bev_w)

                # 2) channel projection
                x = self.bev_proj(x)
                x = self.bev_proj_bn(x)
                x = self.bev_proj_act(x)  # [B, mid, 8, 16]

                # 3) 8x16 -> 16x32
                x = F.interpolate(x, size=(16, 32), mode="bilinear", align_corners=False) # [B, mid, 16, 32]
                x = self.bev_block_16(x) # [B, mid, 16, 32]

                # 4) 16x32 -> 32x64
                x = F.interpolate(x, size=(32, 64), mode="bilinear", align_corners=False) # [B, mid, 32, 64]
                x = self.bev_block_32_64(x) # [B, mid, 32, 64]

                # 5) 32x64 -> 64x128
                x = F.interpolate(x, size=(64, 128), mode="bilinear", align_corners=False) # [B, mid, 64, 128]
                x = self.bev_block_64_128(x) # [B, mid, 64, 128]

                # 6) 64x128 -> 128x256
                x = F.interpolate(x, size=(128, 256), mode="bilinear", align_corners=False) # [B, mid, 128, 256]
                x = self.bev_block_128_256(x) # [B, mid, 128, 256]

                # 7) classification logits [B, num_classes, 128, 256]
                bev_logits = self.bev_cls(x) # [B, num_classes, 128, 256]

                bev_targets = bev_image.long().to(bev_logits.device) # [B, 128, 256]
                bev_loss = F.cross_entropy(bev_logits, bev_targets)

                if loss is None:
                    loss = self.aux_bev_loss_weight * bev_loss
                else:
                    loss = loss + self.aux_bev_loss_weight * bev_loss

            if self.use_lat_loss:
                assert fut_lat is not None, "fut_lat must be provided when use_lat_loss is True"
                # 直接使用交叉熵loss
                logits_for_loss = self.lat_head(dyn_hidden).float()  # [B, n, 128]
                loss_fct_lat = CrossEntropyLoss()
                lat_loss = loss_fct_lat(
                    logits_for_loss.view(-1, 128),
                    fut_lat.view(-1).to(logits_for_loss.device),
                )

                if loss is None:
                    loss = self.aux_lat_loss_weight * lat_loss
                else:
                    loss = loss + self.aux_lat_loss_weight * lat_loss


        # 后面返回的部分稍微兼容一下 logits = None 的情况
        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if past_key_values is not None:
            if isinstance(past_key_values, Cache):
                cache_length = past_key_values.get_seq_length()
                past_length = cache_length
                max_cache_length = None
            else:
                cache_length = past_length = past_key_values[0][0].shape[2]
                max_cache_length = None

            # Keep only the unprocessed tokens:
            # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
            # some of the inputs are exclusivelly passed as part of the cache (e.g. when passing input_embeds as
            # input)
            if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
                input_ids = input_ids[:, -(attention_mask.shape[1] - past_length):]
            # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
            # input_ids based on the past_length.
            elif past_length < input_ids.shape[1]:
                input_ids = input_ids[:, past_length:]
            # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

            # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
            if (
                    max_cache_length is not None
                    and attention_mask is not None
                    and cache_length + input_ids.shape[1] > max_cache_length
            ):
                attention_mask = attention_mask[:, -max_cache_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        reordered_past = ()
        for layer_past in past_key_values:
            reordered_past += (
                tuple(past_state.index_select(0, beam_idx.to(past_state.device)) for past_state in layer_past),)
        return reordered_past


# ============================================================================
# Emu3Pi0 Model - Pi0.5 style Action Expert Integration
# ============================================================================

class Emu3Pi0SharedLayer:
    """
    A dedicated helper class for shared VLM-Action Expert layer processing.
    It is not an nn.Module to avoid duplicated parameter registration.
    This is compatible with gradient checkpointing.
    """

    def __init__(self, vlm_layer, action_layer):
        self.vlm_layer = vlm_layer
        self.action_layer = action_layer

    def __call__(
            self,
            current_vlm_h: torch.Tensor,
            current_action_h: torch.Tensor,
            vlm_position_ids_original: torch.Tensor,
            combined_attention_mask_4d: torch.Tensor,
            vlm_seq_len: int,
            action_seq_len: int,
            batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a single layer of both VLM and Action Expert with shared attention.
        """
        return self.forward(
            current_vlm_h,
            current_action_h,
            vlm_position_ids_original,
            combined_attention_mask_4d,
            vlm_seq_len,
            action_seq_len,
            batch_size,
        )

    def forward(
            self,
            current_vlm_h: torch.Tensor,
            current_action_h: torch.Tensor,
            vlm_position_ids_original: torch.Tensor,
            combined_attention_mask_4d: torch.Tensor,
            vlm_seq_len: int,
            action_seq_len: int,
            batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a single layer of both VLM and Action Expert with shared attention.
        """
        _num_heads = self.vlm_layer.self_attn.num_heads
        _head_dim = self.vlm_layer.self_attn.head_dim
        _num_key_value_heads = self.vlm_layer.self_attn.num_key_value_heads
        _num_key_value_groups = self.vlm_layer.self_attn.num_key_value_groups
        _hidden_size_attn_output = _num_heads * _head_dim

        residual_vlm = current_vlm_h
        residual_action = current_action_h

        normed_vlm_h = self.vlm_layer.input_layernorm(current_vlm_h)
        normed_action_h = self.action_layer.input_layernorm(current_action_h)

        q_vlm = self.vlm_layer.self_attn.q_proj(normed_vlm_h)
        k_vlm = self.vlm_layer.self_attn.k_proj(normed_vlm_h)
        v_vlm = self.vlm_layer.self_attn.v_proj(normed_vlm_h)

        q_action = self.action_layer.self_attn.q_proj(normed_action_h)
        k_action = self.action_layer.self_attn.k_proj(normed_action_h)
        v_action = self.action_layer.self_attn.v_proj(normed_action_h)

        q_vlm = q_vlm.view(batch_size, vlm_seq_len, _num_heads, _head_dim).transpose(1, 2)
        k_vlm = k_vlm.view(batch_size, vlm_seq_len, _num_key_value_heads, _head_dim).transpose(1, 2)
        v_vlm = v_vlm.view(batch_size, vlm_seq_len, _num_key_value_heads, _head_dim).transpose(1, 2)

        q_action = q_action.view(batch_size, action_seq_len, _num_heads, _head_dim).transpose(1, 2)
        k_action = k_action.view(batch_size, action_seq_len, _num_key_value_heads, _head_dim).transpose(1, 2)
        v_action = v_action.view(batch_size, action_seq_len, _num_key_value_heads, _head_dim).transpose(1, 2)

        # Apply RoPE only to VLM part, not to action expert
        cos, sin = self.vlm_layer.self_attn.rotary_emb(v_vlm, seq_len=vlm_seq_len)
        q_vlm_rope, k_vlm_rope = apply_rotary_pos_emb(q_vlm, k_vlm, cos, sin, vlm_position_ids_original, unsqueeze_dim=1)

        # Action expert does not use RoPE - keep original q_action, k_action  [2400, 2408] -> [1600, 1608]
        combined_q = torch.cat([q_vlm_rope, q_action], dim=2)
        combined_k = torch.cat([k_vlm_rope, k_action], dim=2)
        combined_v = torch.cat([v_vlm, v_action], dim=2)

        combined_k_repeated = repeat_kv(combined_k, _num_key_value_groups)
        combined_v_repeated = repeat_kv(combined_v, _num_key_value_groups)

        combined_q = combined_q.contiguous()
        combined_k_repeated = combined_k_repeated.contiguous()
        combined_v_repeated = combined_v_repeated.contiguous()

        attn_output_combined = torch.nn.functional.scaled_dot_product_attention(
            combined_q,
            combined_k_repeated,
            combined_v_repeated,
            attn_mask=combined_attention_mask_4d,
            dropout_p=0.0,
            is_causal=False,
        )

        attn_output_combined = attn_output_combined.transpose(1, 2).contiguous()
        total_seq_len = vlm_seq_len + action_seq_len
        attn_output_combined = attn_output_combined.reshape(batch_size, total_seq_len, _hidden_size_attn_output)

        attn_out_vlm = attn_output_combined[:, :vlm_seq_len, :]
        attn_out_action = attn_output_combined[:, vlm_seq_len:, :]

        attn_out_vlm_proj = self.vlm_layer.self_attn.o_proj(attn_out_vlm)
        current_vlm_h = residual_vlm + self.vlm_layer.dropout(attn_out_vlm_proj)

        residual_vlm_mlp = current_vlm_h
        normed_vlm_for_mlp = self.vlm_layer.post_attention_layernorm(current_vlm_h)
        mlp_out_vlm = self.vlm_layer.mlp(normed_vlm_for_mlp)
        current_vlm_h = residual_vlm_mlp + self.vlm_layer.dropout(mlp_out_vlm)

        attn_out_action_proj = self.action_layer.self_attn.o_proj(attn_out_action)
        current_action_h = residual_action + self.action_layer.dropout(attn_out_action_proj)

        residual_action_mlp = current_action_h
        normed_action_for_mlp = self.action_layer.post_attention_layernorm(current_action_h)
        mlp_out_action = self.action_layer.mlp(normed_action_for_mlp)
        current_action_h = residual_action_mlp + self.action_layer.dropout(mlp_out_action)

        return current_vlm_h, current_action_h

    def forward_with_cache(
            self,
            current_action_h: torch.Tensor,
            action_attention_mask: torch.Tensor,
            vlm_seq_len: int,
            action_seq_len: int,
            batch_size: int,
            vlm_k_rope_cached: torch.Tensor,
            vlm_v_cached: torch.Tensor,
            action_query_valid_1d: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Process a single layer for the Action Expert using cached VLM K/V.
        In this optimized path, only the Action Expert's Query is computed and used
        to attend to the combined VLM (cached) and Action (real-time) K/V pairs.
        """
        _num_heads = self.vlm_layer.self_attn.num_heads
        _head_dim = self.vlm_layer.self_attn.head_dim
        _num_key_value_heads = self.vlm_layer.self_attn.num_key_value_heads
        _num_key_value_groups = self.vlm_layer.self_attn.num_key_value_groups
        _hidden_size_attn_output = _num_heads * _head_dim

        residual_action = current_action_h
        normed_action_h = self.action_layer.input_layernorm(current_action_h)

        q_action = self.action_layer.self_attn.q_proj(normed_action_h)
        k_action = self.action_layer.self_attn.k_proj(normed_action_h)
        v_action = self.action_layer.self_attn.v_proj(normed_action_h)

        q_action = q_action.view(batch_size, action_seq_len, _num_heads, _head_dim).transpose(1, 2)
        k_action = k_action.view(batch_size, action_seq_len, _num_key_value_heads, _head_dim).transpose(1, 2)
        v_action = v_action.view(batch_size, action_seq_len, _num_key_value_heads, _head_dim).transpose(1, 2)

        # Use cached VLM K/V and combine with real-time Action K/V
        combined_k = torch.cat([vlm_k_rope_cached, k_action], dim=2)
        combined_v = torch.cat([vlm_v_cached, v_action], dim=2)

        combined_k_repeated = repeat_kv(combined_k, _num_key_value_groups)
        combined_v_repeated = repeat_kv(combined_v, _num_key_value_groups)

        q_action = q_action.contiguous()
        combined_k_repeated = combined_k_repeated.contiguous()
        combined_v_repeated = combined_v_repeated.contiguous()

        # Attention with Action Q and combined K/V
        attn_output_action = torch.nn.functional.scaled_dot_product_attention(
            q_action,
            combined_k_repeated,
            combined_v_repeated,
            attn_mask=action_attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )

        attn_output_action = attn_output_action.transpose(1, 2).contiguous()
        attn_output_action = attn_output_action.reshape(batch_size, action_seq_len, _hidden_size_attn_output)

        # Zero-out outputs for padded action query positions to avoid numerical artifacts
        if action_query_valid_1d is not None:
            qv = action_query_valid_1d.to(attn_output_action.dtype).unsqueeze(-1)  # [B, A, 1]
            attn_output_action = attn_output_action * qv

        # Process Action path
        attn_out_action_proj = self.action_layer.self_attn.o_proj(attn_output_action)
        current_action_h = residual_action + self.action_layer.dropout(attn_out_action_proj)

        residual_action_mlp = current_action_h
        normed_action_for_mlp = self.action_layer.post_attention_layernorm(current_action_h)
        mlp_out_action = self.action_layer.mlp(normed_action_for_mlp)
        current_action_h = residual_action_mlp + self.action_layer.dropout(mlp_out_action)

        return current_action_h


class Emu3Pi0(Emu3PreTrainedModel):
    """
    Emu3Pi0 Model combining Emu3MoE (VLM) and Action Expert using Pi0-style approach.
    
    This model follows the Pi0 paradigm where VLM and action expert are processed
    layer by layer with concatenated Q/K/V states for shared attention.
    """
    _tied_weights_keys = ["vlm.lm_head.weight"]

    def __init__(self, config, pretrain_vlm_path):
        super().__init__(config)

        # Store configs for different components
        self.vlm_config = getattr(config, 'vlm_config', config)
        self.action_config = getattr(config, 'action_config', config)

        # VLM and Action Expert
        self.vlm, loading_info = Emu3MoE.from_pretrained(
            pretrain_vlm_path,
            attn_implementation="sdpa",
            torch_dtype=self.config.torch_dtype,
            output_loading_info=True
        )
        print("Missing keys in loaded VLM:", loading_info["missing_keys"])
        print("Unexpected keys in loaded VLM:", loading_info["unexpected_keys"])
        print("Mismatched sizes in loaded VLM:", loading_info.get("mismatched_keys", "N/A"))

        # Create Action Expert - 独立的Emu3Model
        self.action_expert = Emu3Model(self.action_config)

        # Action specific components
        action_dim = getattr(config, 'action_dim', 3)
        action_hidden_size = self.action_config.hidden_size

        # Training configurations
        self.train_action_only = getattr(config, 'train_action_only', True)
        self.action_loss_weight = getattr(config, 'action_loss_weight', 1.0)
        self.action_frames = getattr(config, 'action_frames', 8)
        self.pre_action_frames = getattr(self.action_config, 'pre_action_frames', 3)
        self.action_sample_steps = getattr(config, 'action_sample_steps', 10)

        state_input_dim = self.pre_action_frames * action_dim + 4  # 4 for cmd one-hot
        self.state_projector = nn.Sequential(
            nn.Linear(state_input_dim, action_hidden_size),
            nn.SiLU(),
            nn.Linear(action_hidden_size, action_hidden_size),
        )

        self.action_projector = ActionProjector(action_dim, action_hidden_size, action_frames=self.action_frames)
        self.action_decoder = FinalLayer(action_hidden_size, action_dim)

        # Flow matching scheduler
        self.rf = FlowMatchingScheduler(sample_method="beta", s=1.0)
        self.tau_emb = SinusoidalPosEmb(action_hidden_size)

        # Create shared layer modules for gradient checkpointing
        # These are now plain Python objects, not nn.Modules, to avoid registration issues.
        self.shared_layers = [
            Emu3Pi0SharedLayer(vlm_layer, action_layer)
            for vlm_layer, action_layer in zip(self.vlm.model.layers, self.action_expert.layers)
        ]

        # Gradient checkpointing configuration
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
            self,
            action: torch.Tensor,
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Forward pass combining Emu3MoE (VLM) and Action Expert using pi0-style shared attention.
        This method is primarily designed for training.

        Args:
            action (`torch.Tensor` of shape `(batch_size, action_frames, action_dim)`):
                Action sequence for training. The model will compute action loss using flow matching,
                with shared attention between VLM and action expert.

        Returns:
        """

        # use_cache is not typically used in this shared attention training path, set to False by default or ignored.
        use_cache = False  # Explicitly setting use_cache to False for this training-focused forward pass
        return_dict = return_dict if return_dict is not None else self.vlm_config.use_return_dict

        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        # Initial VLM embeddings
        if inputs_embeds is None:
            vlm_initial_hidden_states = self.vlm.model.embed_tokens(input_ids)
        else:
            vlm_initial_hidden_states = inputs_embeds  # Assuming these are VLM embeddings

        vlm_seq_len = vlm_initial_hidden_states.shape[1]  # 2400

        noise = torch.randn_like(action, dtype=action.dtype, device=device)
        tau_values = self.rf.sample_t(noise.shape[0]).to(noise.dtype).to(device)
        noisy_action = self.rf.add_noise(action, noise, tau_values)

        action_frames_len = noisy_action.shape[1]  # 8
        tau_emb = self.tau_emb(tau_values).to(noisy_action.dtype)
        tau_emb_expanded = tau_emb.unsqueeze(1).expand(-1, action_frames_len, -1)

        action_hidden_states_no_state = self.action_projector(noisy_action, tau_emb_expanded)

        state_input = torch.cat([pre_action.view(batch_size, -1), cmd], dim=1)
        state_token_embedding = self.state_projector(state_input).unsqueeze(1)  # (bs, 1, h)

        action_initial_hidden_states = torch.cat([state_token_embedding, action_hidden_states_no_state], dim=1)
        action_seq_len = action_initial_hidden_states.shape[1]

        current_vlm_h = vlm_initial_hidden_states
        current_action_h = action_initial_hidden_states

        num_layers = len(self.vlm.model.layers)  # 32 layers

        vlm_position_ids_original = position_ids
        if vlm_position_ids_original is None:
            vlm_position_ids_original = torch.arange(vlm_seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(
                batch_size, -1)

        combined_attention_mask_4d = self.create_causal_style_attention_mask(
            vlm_seq_len, action_seq_len, attention_mask,
            input_ids,
            batch_size, device, current_vlm_h.dtype
        )

        # Check for gradient checkpointing
        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
                use_cache = False

        # Layer-wise processing with gradient checkpointing support
        for layer_idx in range(num_layers):
            shared_layer = self.shared_layers[layer_idx]

            if self.gradient_checkpointing and self.training:
                # Use gradient checkpointing with proper nn.Module
                current_vlm_h, current_action_h = self._gradient_checkpointing_func(
                    shared_layer.__call__,
                    current_vlm_h,
                    current_action_h,
                    vlm_position_ids_original,
                    combined_attention_mask_4d,
                    vlm_seq_len,
                    action_seq_len,
                    batch_size,
                )
            else:
                # Normal forward pass without checkpointing
                current_vlm_h, current_action_h = shared_layer(
                    current_vlm_h,
                    current_action_h,
                    vlm_position_ids_original,
                    combined_attention_mask_4d,
                    vlm_seq_len,
                    action_seq_len,
                    batch_size,
                )

        final_vlm_hidden_states_for_lm_head = self.vlm.model.norm(current_vlm_h)
        final_action_hidden_for_decode = self.action_expert.norm(current_action_h)

        velo_t_pred = self.action_decoder(final_action_hidden_for_decode[:, 1:, :], tau_emb_expanded)

        action_loss = F.mse_loss(noise - action, velo_t_pred)

        self.action_loss_weight = 1.0
        self.vlm_loss_weight = 0.0
        logits = None

        if self.vlm_loss_weight > 0.0:
            # --- LM Head and Loss Calculation ---
            if self.vlm_config.pretraining_tp > 1:
                lm_head_slices = self.vlm.lm_head.weight.split(
                    self.vlm_config.vocab_size // self.vlm_config.pretraining_tp, dim=0)
                logits = [F.linear(final_vlm_hidden_states_for_lm_head, lm_head_slices[i]) for i in
                          range(self.vlm_config.pretraining_tp)]
                logits = torch.cat(logits, dim=-1)
            else:
                logits = self.vlm.lm_head(final_vlm_hidden_states_for_lm_head)
            logits = logits.float()

            vlm_loss = None
            use_vision_loss = True
            if use_vision_loss:
                if labels is not None:
                    # Shift so that tokens < n predict n
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    weights = torch.ones(self.config.vocab_size)
                    vision_token_range = range(self.bov_token_id, self.eov_token_id + 1)
                    weights[vision_token_range] = self.vision_loss_weight
                    loss_fct = CrossEntropyLoss(weight=weights.to(logits.device))

                    shift_logits = shift_logits.view(-1, self.config.vocab_size)
                    shift_labels = shift_labels.view(-1)
                    # Enable model parallelism
                    shift_labels = shift_labels.to(shift_logits.device)
                    vlm_loss = loss_fct(shift_logits, shift_labels)
            else:
                if labels is not None:
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    # 只计算Future Action部分的loss [boa_pos, eoa_pos)
                    boa_token_id = 151844  # BOA token ID
                    eoa_token_id = 151845  # EOA token ID
                    vlm_ids = input_ids[:, :vlm_seq_len]

                    boa_positions = torch.argmax((vlm_ids == boa_token_id).float(), dim=1)  # [batch_size]
                    eoa_positions = torch.argmax((vlm_ids == eoa_token_id).float(), dim=1)  # [batch_size]

                    # 1) 在原始长�?vlm_seq_len 上构造全序列 mask
                    orig_indices = torch.arange(vlm_seq_len, device=labels.device).unsqueeze(0).expand(batch_size,
                                                                                                       -1)  # [B, vlm_seq_len]
                    full_mask = (orig_indices > boa_positions.unsqueeze(1)) & (
                                orig_indices <= eoa_positions.unsqueeze(1))  # [B, vlm_seq_len]
                    # 2) 丢掉�?0 位，对齐�?shift_labels (长度 vlm_seq_len-1)
                    future_action_mask = full_mask[:, 1:]  # [B, vlm_seq_len-1]
                    # 3) 应用�?shift_labels 上：非Future Action位置设为-100（CrossEntropyLoss会忽略）
                    masked_shift_labels = shift_labels.clone()
                    masked_shift_labels[~future_action_mask] = -100

                    loss_fct = CrossEntropyLoss()
                    shift_logits = shift_logits.view(-1, self.vlm_config.vocab_size)
                    masked_shift_labels = masked_shift_labels.view(-1)
                    masked_shift_labels = masked_shift_labels.to(shift_logits.device)
                    vlm_loss = loss_fct(shift_logits, masked_shift_labels)
            total_loss = self.action_loss_weight * action_loss + self.vlm_loss_weight * vlm_loss
        else:
            total_loss = self.action_loss_weight * action_loss

        # For this training-focused forward pass, past_kv, hidden_states (intermediate), and attentions are not returned.
        if not return_dict:
            output = (logits, None, None, None)  # logits, past_kv, hidden_states, attentions
            return (total_loss,) + output if total_loss is not None else output

        return CausalLMOutputWithPast(
            loss=total_loss,
            logits=logits,
            past_key_values=None,  # Not computed/returned in this training path
            hidden_states=None,  # Not computed/returned in this training path
            attentions=None,  # Not computed/returned in this training path
        )

    @torch.no_grad()
    def sample_actions(
            self,
            input_ids: torch.LongTensor,
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            num_inference_steps: Optional[int] = None,
            action_frames: Optional[int] = None,
            action_dim: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Sample actions using iterative denoising with shared VLM-Action Expert attention,
        mimicking the training forward pass and pi0-style Euler sampling.

        Args:
            input_ids: Input token ids for the VLM.
            pre_action: Past action sequence, used for state.
            cmd: Command one-hot vector, used for state.
            attention_mask: Attention mask for input_ids.
            position_ids: Position ids for input_ids.
            inputs_embeds: Optional pre-computed VLM embeddings.
            num_inference_steps: Number of denoising steps. Defaults to self.action_sample_steps.
            action_frames: Number of action frames to generate. Defaults to self.action_frames.
            action_dim: Dimension of the action. Defaults to self.action_config.action_dim or a fallback.

        Returns:
            torch.Tensor: Generated actions of shape [batch_size, action_frames, action_dim]
        """
        self.eval()  # Ensure model is in eval mode for inference

        _num_inference_steps = num_inference_steps if num_inference_steps is not None else self.action_sample_steps
        _action_frames = action_frames if action_frames is not None else self.action_frames
        _action_dim = action_dim if action_dim is not None else getattr(self.action_config, 'action_dim',
                                                                        getattr(self.config, 'action_dim', 3))

        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        # Initial VLM embeddings
        if inputs_embeds is None:
            vlm_initial_hidden_states = self.vlm.model.embed_tokens(input_ids)
        else:
            vlm_initial_hidden_states = inputs_embeds

        vlm_seq_len = vlm_initial_hidden_states.shape[1]

        # Initialize random noise for actions
        z = torch.randn(batch_size, _action_frames, _action_dim, device=device, dtype=vlm_initial_hidden_states.dtype)

        state_input = torch.cat([pre_action.view(batch_size, -1), cmd], dim=1)
        state_token_embedding = self.state_projector(state_input).unsqueeze(1)

        # Time stepping according to pi0 reference
        dt = -1.0 / _num_inference_steps
        dt_tensor = torch.tensor(dt, dtype=vlm_initial_hidden_states.dtype, device=device)

        current_time = torch.tensor(1.0, dtype=vlm_initial_hidden_states.dtype, device=device)

        # Loop while current_time is greater than or equal to a very small positive number (or -dt/2 as in ref)
        while current_time >= -dt / 2:  # Condition based on time decreasing towards 0
            # Ensure t_tensor for tau_emb has batch_size dimension
            # current_time is scalar here, expand for batch
            t_tensor = current_time.expand(batch_size).to(z.dtype)

            # --- Start of equivalent to denoise_step(z, current_time) ---
            current_vlm_h = vlm_initial_hidden_states  # VLM embeddings are constant per step

            tau_emb = self.tau_emb(t_tensor).to(z.dtype)  # t_tensor should be [batch_size]
            tau_emb_expanded = tau_emb.unsqueeze(1).expand(-1, _action_frames, -1)
            action_hidden_states_no_state = self.action_projector(z, tau_emb_expanded)
            current_action_h = torch.cat([state_token_embedding, action_hidden_states_no_state], dim=1)

            num_layers = len(self.vlm.model.layers)

            vlm_position_ids_original = position_ids
            if vlm_position_ids_original is None:
                vlm_position_ids_original = torch.arange(vlm_seq_len, device=device, dtype=torch.long).unsqueeze(
                    0).expand(batch_size, -1)

            vlm_attention_mask_for_combined = attention_mask
            action_seq_len_with_state = current_action_h.shape[1]
            combined_attention_mask_4d = self.create_causal_style_attention_mask(
                vlm_seq_len, action_seq_len_with_state, vlm_attention_mask_for_combined,
                input_ids,
                batch_size, device, current_vlm_h.dtype
            )

            # Layer processing
            for layer_idx in range(num_layers):
                shared_layer = self.shared_layers[layer_idx]
                current_vlm_h, current_action_h = shared_layer(
                    current_vlm_h,
                    current_action_h,
                    vlm_position_ids_original,
                    combined_attention_mask_4d,
                    vlm_seq_len,
                    action_seq_len_with_state,
                    batch_size,
                )

            final_action_hidden_for_decode = self.action_expert.norm(current_action_h)
            velo_t_pred = self.action_decoder(final_action_hidden_for_decode[:, 1:, :], tau_emb_expanded)
            # --- End of equivalent to denoise_step ---

            # Euler step: z_t = z_{t+dt} + dt * v(z_{t+dt}, t+dt)
            # Since dt is negative, this effectively means z_new = z_current - abs(dt) * velo_t_pred
            z = z + dt * velo_t_pred  # dt is a negative scalar, velo_t_pred is [B, AF, AD]
            current_time += dt_tensor  # Update time

        return z

    @torch.no_grad()
    def sample_actions_with_kv_cache(
            self,
            input_ids: torch.LongTensor,
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            num_inference_steps: Optional[int] = None,
            action_frames: Optional[int] = None,
            action_dim: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Sample actions using iterative denoising with a VLM KV-cache and action-only query.
        This highly optimized method pre-computes the VLM's Key and Value states and,
        during denoising, only computes the Action Expert's Query, which then attends
        to the combined VLM and Action K/V context.
        """
        self.eval()

        _num_inference_steps = num_inference_steps if num_inference_steps is not None else self.action_sample_steps
        _action_frames = action_frames if action_frames is not None else self.action_frames
        _action_dim = action_dim if action_dim is not None else getattr(self.action_config, 'action_dim',
                                                                        getattr(self.config, 'action_dim', 3))

        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        if inputs_embeds is None:
            vlm_initial_hidden_states = self.vlm.model.embed_tokens(input_ids)
        else:
            vlm_initial_hidden_states = inputs_embeds

        vlm_seq_len = vlm_initial_hidden_states.shape[1]

        vlm_position_ids_original = position_ids
        if vlm_position_ids_original is None:
            vlm_position_ids_original = torch.arange(vlm_seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(
                batch_size, -1)

        # --- Pre-compute and cache VLM K and V states ---
        vlm_k_rope_cache, vlm_v_cache = [], []

        current_vlm_h_for_cache = vlm_initial_hidden_states
        _num_heads = self.vlm.model.layers[0].self_attn.num_heads
        _head_dim = self.vlm.model.layers[0].self_attn.head_dim
        _num_key_value_heads = self.vlm.model.layers[0].self_attn.num_key_value_heads

        from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask
        vlm_attention_mask_4d = _prepare_4d_causal_attention_mask(
            attention_mask, (batch_size, vlm_seq_len), vlm_initial_hidden_states, 0
        )

        for vlm_layer in self.vlm.model.layers:
            normed_vlm_h = vlm_layer.input_layernorm(current_vlm_h_for_cache)

            q_vlm = vlm_layer.self_attn.q_proj(normed_vlm_h).view(batch_size, vlm_seq_len, _num_heads,
                                                                  _head_dim).transpose(1, 2)
            k_vlm = vlm_layer.self_attn.k_proj(normed_vlm_h).view(batch_size, vlm_seq_len, _num_key_value_heads,
                                                                  _head_dim).transpose(1, 2)
            v_vlm = vlm_layer.self_attn.v_proj(normed_vlm_h).view(batch_size, vlm_seq_len, _num_key_value_heads,
                                                                  _head_dim).transpose(1, 2)

            cos, sin = vlm_layer.self_attn.rotary_emb(v_vlm, seq_len=vlm_seq_len)
            _, k_vlm_rope = apply_rotary_pos_emb(q_vlm, k_vlm, cos, sin, vlm_position_ids_original, unsqueeze_dim=1)

            vlm_k_rope_cache.append(k_vlm_rope)
            vlm_v_cache.append(v_vlm)

            layer_outputs = vlm_layer(current_vlm_h_for_cache, attention_mask=vlm_attention_mask_4d,
                                      position_ids=vlm_position_ids_original)
            current_vlm_h_for_cache = layer_outputs[0]

        z = torch.randn(batch_size, _action_frames, _action_dim, device=device, dtype=vlm_initial_hidden_states.dtype)
        state_input = torch.cat([pre_action.view(batch_size, -1), cmd], dim=1)
        state_token_embedding = self.state_projector(state_input).unsqueeze(1)

        dt = -1.0 / _num_inference_steps
        current_time = torch.tensor(1.0, dtype=z.dtype, device=device)

        while current_time.item() >= -dt / 2:  # Ensure comparison is done with item() for scalar tensor
            t_tensor = current_time.expand(batch_size).to(z.dtype)
            tau_emb = self.tau_emb(t_tensor).to(z.dtype)
            tau_emb_expanded = tau_emb.unsqueeze(1).expand(-1, _action_frames, -1)

            action_hidden_states_no_state = self.action_projector(z, tau_emb_expanded)
            current_action_h = torch.cat([state_token_embedding.clone(), action_hidden_states_no_state], dim=1)
            action_seq_len_with_state = current_action_h.shape[1]

            combined_attention_mask_4d = self.create_causal_style_attention_mask(
                vlm_seq_len, action_seq_len_with_state, attention_mask,
                input_ids, batch_size, device, vlm_initial_hidden_states.dtype
            )
            action_attention_mask = combined_attention_mask_4d[:, :, vlm_seq_len:, :]

            for layer_idx in range(len(self.shared_layers)):
                shared_layer = self.shared_layers[layer_idx]

                current_action_h = shared_layer.forward_with_cache(
                    current_action_h,
                    action_attention_mask=action_attention_mask,
                    vlm_seq_len=vlm_seq_len,
                    action_seq_len=action_seq_len_with_state,
                    batch_size=batch_size,
                    vlm_k_rope_cached=vlm_k_rope_cache[layer_idx],
                    vlm_v_cached=vlm_v_cache[layer_idx],
                )

            final_action_hidden_for_decode = self.action_expert.norm(current_action_h)
            velo_t_pred = self.action_decoder(final_action_hidden_for_decode[:, 1:, :], tau_emb_expanded)

            z = z + dt * velo_t_pred
            current_time += dt

        return z

    @staticmethod
    def create_causal_style_attention_mask(vlm_seq_len, action_seq_len, vlm_attention_mask_original,
                                           input_ids, batch_size, device, dtype, boa_token_id=151844,
                                           eoa_token_id=151845, action_is_causal=False,
                                           action_attention_mask_1d: Optional[torch.Tensor] = None):
        """
        Create Causal-style attention mask for combined sequence: [VLM Causal] [Action Expert]
        
        Attention Rules (Causal变体):
        - VLM全部 (Text/Image + Pre Action + Future Action): 全部causal attention（只能看到当前和之前的token），不能看到Action Expert
        - Action Expert: 双向或Causal attention，能看到Text/Image + Pre Action，不能看到Future Action (Future Action is defined as the content from the second BOA token onwards)
        
        序列组织�?
        - VLM全部: [0, vlm_seq_len) - 全部causal
        - Action Expert: [vlm_seq_len, vlm_seq_len + action_seq_len) - 双向或causal，但只能看到VLM中第二个BOA之前的内�?
        
        Args:
            action_is_causal: If True, the action expert part of the mask will be causal.
            visualize: 是否生成可视化图�?
            save_path: 可视化图片保存路�?
        """
        total_seq_len = vlm_seq_len + action_seq_len

        # Initialize combined mask (additive, so 0 means attend, -inf means no attend)
        combined_mask = torch.full(
            (batch_size, 1, total_seq_len, total_seq_len),
            torch.finfo(dtype).min / 2,
            device=device,
            dtype=dtype
        )

        # 必须有vlm_attention_mask_original且为2D
        if vlm_attention_mask_original is None:
            raise ValueError("vlm_attention_mask_original is required for Causal-style attention")
        if vlm_attention_mask_original.dim() != 2:
            raise ValueError(f"vlm_attention_mask_original must be 2D, got {vlm_attention_mask_original.dim()}D")

        vlm_ids = input_ids[:, :vlm_seq_len]

        # 检查每个样本是否包含BOA和EOA token
        is_boa = (vlm_ids == boa_token_id)
        boa_counts = is_boa.sum(dim=1)
        assert torch.all(boa_counts == 2), f"Expected 2 BOA tokens per sample, but found counts: {boa_counts}"

        # 找到第二个boa的位�?
        cumsum_boa = torch.cumsum(is_boa.float(), dim=1)
        is_second_boa = (cumsum_boa == 2) & is_boa
        second_boa_positions = torch.argmax(is_second_boa.float(), dim=1)  # [batch_size]

        # 1. VLM全部内部: causal attention + padding
        vlm_valid = vlm_attention_mask_original.bool()  # [B, VLM_S] - 使用原始padding mask
        vlm_seq_idx = torch.arange(vlm_seq_len, device=device).unsqueeze(0).unsqueeze(0)  # [1, 1, VLM_S]
        vlm_causal = vlm_seq_idx.transpose(1, 2) >= vlm_seq_idx  # [1, VLM_S, VLM_S] - causal mask
        vlm_attend = vlm_valid.unsqueeze(2) & vlm_valid.unsqueeze(1) & vlm_causal  # [B, VLM_S, VLM_S]
        combined_mask[:, 0, :vlm_seq_len, :vlm_seq_len] = torch.where(
            vlm_attend,
            torch.tensor(0.0, device=device, dtype=dtype),
            combined_mask[:, 0, :vlm_seq_len, :vlm_seq_len]
        )

        # 2. Action Expert 内部: 双向或causal注意�?
        action_expert_start = vlm_seq_len
        action_expert_end = vlm_seq_len + action_seq_len
        if action_seq_len > 0:
            if action_is_causal:
                action_seq_idx = torch.arange(action_seq_len, device=device).unsqueeze(0).unsqueeze(0)  # [1, 1, A_S]
                action_causal_mask = action_seq_idx.transpose(1, 2) >= action_seq_idx  # [1, A_S, A_S]
                action_mask_quadrant = torch.full(
                    (batch_size, 1, action_seq_len, action_seq_len), torch.finfo(dtype).min / 2, device=device,
                    dtype=dtype
                )
                action_mask_quadrant = torch.where(
                    action_causal_mask,
                    torch.tensor(0.0, device=device, dtype=dtype),
                    action_mask_quadrant
                )
                combined_mask[:, :, action_expert_start:action_expert_end,action_expert_start:action_expert_end] = action_mask_quadrant
            else:
                combined_mask[:, :, action_expert_start:action_expert_end, action_expert_start:action_expert_end] = 0.0

        # 3. Action Expert -> VLM (只能看到第二个BOA之前的部�?
        if action_seq_len > 0:
            seq_indices = torch.arange(vlm_seq_len, device=device).unsqueeze(0)  # [1, VLM_S]

            # Action Expert can see VLM content before the second BOA token.
            vlm_visible_to_action_expert_mask = seq_indices < second_boa_positions.unsqueeze(1)  # [B, VLM_S]

            # Also respect original padding
            vlm_visible_to_action_expert_mask = vlm_visible_to_action_expert_mask & vlm_attention_mask_original.bool()

            # Expand to fit the mask quadrant shape [B, 1, A_S, VLM_S]
            vlm_visible_to_action_expert_mask = vlm_visible_to_action_expert_mask.unsqueeze(1).expand(-1, action_seq_len, -1)
            vlm_visible_to_action_expert_mask = vlm_visible_to_action_expert_mask.unsqueeze(1)

            combined_mask[:, :, action_expert_start:action_expert_end, :vlm_seq_len] = torch.where(
                vlm_visible_to_action_expert_mask,
                torch.tensor(0.0, device=device, dtype=dtype),
                torch.tensor(torch.finfo(dtype).min / 2, device=device, dtype=dtype)
            )

        # 4.（可选）屏蔽 Action 段中�?PAD（仅�?Query 屏蔽�?
        # 说明：在 causal 情况�?pad 统一在尾部时，非 pad �?Query 本就无法看到更后�?pad Key�?
        # 因此仅做行屏蔽即可，避免无效 Query 参与计算；列屏蔽可省略�?
        if action_seq_len > 0 and action_attention_mask_1d is not None:
            act_valid = action_attention_mask_1d.bool()
            row_valid = act_valid.unsqueeze(1).unsqueeze(-1)  # [B,1,A_S,1]
            combined_mask[:, :, action_expert_start:action_expert_end, :] = torch.where(
                row_valid,
                combined_mask[:, :, action_expert_start:action_expert_end, :],
                torch.tensor(torch.finfo(dtype).min / 2, device=device, dtype=dtype)
            )

        return combined_mask

    def get_input_embeddings(self):
        return self.vlm.model.embed_tokens

    def set_input_embeddings(self, value):
        self.vlm.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.vlm.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.vlm.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.vlm.model = decoder

    def get_decoder(self):
        return self.vlm.model


# ============================================================================
# Emu3QFormer Model - Q-Former style Action Expert Integration
# ============================================================================

class ActionDecoder(nn.Module):
    """
    Simple decoder to project action expert outputs to action space.
    """

    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.constant_(self.linear.weight, 0)
        nn.init.constant_(self.linear.bias, 0)

    def forward(self, x):
        return self.linear(self.norm_final(x))


class Emu3QFormer(Emu3PreTrainedModel):
    """
    Emu3QFormer Model combining Emu3MoE (VLM) and a Q-Former-style Action Expert.

    This model uses learnable queries as input to the action expert and interacts
    with the VLM using the same shared attention mechanism as Emu3Pi0.
    """
    _tied_weights_keys = ["vlm.lm_head.weight"]

    def __init__(self, config, pretrain_vlm_path):
        super().__init__(config)

        # Store configs for different components
        self.vlm_config = getattr(config, 'vlm_config', config)
        self.action_config = getattr(config, 'action_config', config)

        # VLM and Action Expert
        self.vlm, loading_info = Emu3MoE.from_pretrained(
            pretrain_vlm_path,
            attn_implementation="sdpa",
            torch_dtype=self.config.torch_dtype,
            output_loading_info=True
        )
        print("Missing keys:", loading_info["missing_keys"])
        print("Unexpected keys:", loading_info["unexpected_keys"])
        print("Mismatched sizes:", loading_info.get("mismatched_keys", "N/A"))

        self.action_expert = Emu3Model(self.action_config)

        # Action specific components
        action_dim = getattr(config, 'action_dim', 3)
        action_hidden_size = self.action_config.hidden_size
        self.action_frames = getattr(config, 'action_frames', 8)
        self.pre_action_frames = getattr(self.action_config, 'pre_action_frames', 3)

        # Learnable queries for the action expert, similar to Q-Former
        # self.action_queries = nn.Parameter(torch.zeros(1, self.action_frames, action_hidden_size))
        self.action_queries = nn.Parameter(torch.zeros(1, 256, action_hidden_size))
        nn.init.normal_(self.action_queries, std=action_hidden_size ** -0.5)

        # State projector for pre_action and cmd
        pre_action_dim = getattr(config, 'action_dim', 3)
        state_input_dim = self.pre_action_frames * pre_action_dim + 4  # 4 for cmd one-hot
        self.state_projector = nn.Sequential(
            nn.Linear(state_input_dim, action_hidden_size),
            nn.SiLU(),
            nn.Linear(action_hidden_size, action_hidden_size),
        )

        # Action decoder
        self.action_decoder = ActionDecoder(action_hidden_size, action_dim)

        # Create shared layer modules for gradient checkpointing
        self.shared_layers = [
            Emu3Pi0SharedLayer(vlm_layer, action_layer)
            for vlm_layer, action_layer in zip(self.vlm.model.layers, self.action_expert.layers)
        ]

        # Training configurations
        self.train_action_only = getattr(config, 'train_action_only', True)
        self.action_loss_weight = getattr(config, 'action_loss_weight', 1.0)

        # Denorm stats
        with open("/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/configs/normalizer_navsim_trainval/norm_stats.json", "r") as f:
            cfg = json.load(f)
        self._action_low = torch.tensor(cfg["norm_stats"]["libero"]["q01"], dtype=torch.float32)
        self._action_high = torch.tensor(cfg["norm_stats"]["libero"]["q99"], dtype=torch.float32)

        # Anchor classification support
        self._anchor_cluster_path = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/cluster_centers_8192.npy"
        self._anchor_metric_score_path = "/mnt/vdb1/shuyao.shang/data/navsim_workspace/dataset/formatted_pdm_score_8192.npy"
        self._anchor_metric_keys = [
            "no_at_fault_collisions",
            "drivable_area_compliance",
            "ego_progress",
            "time_to_collision_within_bound",
            "comfort",
        ]
        self._anchor_reward_weight = torch.tensor([0.1, 1.0, 1.0, 1.0], dtype=torch.float32)
        self._anchor_softmax_temperature = 1.0
        self._anchor_metric_score_dict = None
        self._default_metric_scores = None
        self._anchor_setup_done = False
        self._anchor_enabled = True
        self.anchor_num_trajs = None
        self.anchor_head = None
        self.register_buffer("anchor_cluster_centers", None, persistent=False)
        self.anchor = getattr(config, "anchor", True)
        if self.anchor:
            self._ensure_anchor_setup()

        # Gradient checkpointing configuration
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    def _ensure_anchor_setup(self):
        if self._anchor_setup_done:
            return
        reference_weight = self.action_expert.layers[0].mlp.up_proj.weight
        target_device = reference_weight.device
        target_dtype = reference_weight.dtype
        cluster_np = np.load(self._anchor_cluster_path)  # [8192, 8, 3]
        cluster_tensor = torch.tensor(cluster_np, dtype=torch.float32)  # [8192, 8, 3]
        self.anchor_cluster_centers = cluster_tensor  # [8192, 8, 3]
        self.anchor_num_trajs = cluster_tensor.shape[0]
        self.anchor_policy_head = nn.Sequential(
            nn.Linear(self.action_config.hidden_size, self.action_config.hidden_size),
            nn.ReLU(),
            nn.Linear(self.action_config.hidden_size, 1),
        )

        pos_encode_dim_per_coord = 2 * 10
        cluster_centers_feature_dim = 8 * 3 * pos_encode_dim_per_coord
        self.anchor_mlp_planning = nn.Sequential(
            nn.Linear(cluster_centers_feature_dim, self.action_config.hidden_size),
            nn.ReLU(),
            nn.Linear(self.action_config.hidden_size, self.action_config.hidden_size),
        )

        anchor_tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.action_config.hidden_size,
            nhead=8,
            dim_feedforward=self.action_config.hidden_size,
            dropout=0.0,
            batch_first=True,
        )
        self.anchor_tf_decoder = nn.TransformerDecoder(anchor_tf_decoder_layer, 3)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.action_config.hidden_size,
            nhead=8,
            dim_feedforward=self.action_config.hidden_size,
            dropout=0.0,
            batch_first=True,
        )
        self.anchor_cluster_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

        metric_raw = np.load(self._anchor_metric_score_path, allow_pickle=True).item()
        processed = {}
        for key, value in metric_raw.items():
            traj_scores = value["trajectory_scores"][0]
            stacked = np.vstack([traj_scores[k] for k in self._anchor_metric_keys]).astype(np.float32)
            processed[key] = torch.tensor(stacked, dtype=torch.float32)
        self._anchor_metric_score_dict = processed

        self._anchor_setup_done = True

    def _anchor_positional_encoding(self, x: torch.Tensor) -> torch.Tensor:
        """Positional encoding for anchors; x: [num_trajs, num_steps, 3] -> [num_trajs, encoded_dim]."""
        device = x.device
        dtype = x.dtype
        num_trajs, num_steps, channels = x.shape
        assert channels == 3, f"Expected 3 channels (x,y,yaw), got {channels}"
        L = int(getattr(self, 'anchor_pos_encode_multires', 10))
        x_flat = x.reshape(num_trajs, -1)
        freqs = (2.0 ** torch.arange(L, device=device, dtype=dtype)) * np.pi
        x_flat = x_flat.unsqueeze(-1)
        freqs = freqs.reshape(1, 1, L)
        scaled = x_flat * freqs
        sin_enc = torch.sin(scaled)
        cos_enc = torch.cos(scaled)
        enc = torch.cat([sin_enc, cos_enc], dim=-1)
        enc = enc.reshape(num_trajs, -1)
        return enc

    def _get_cluster_centers_feat(self, batch_size: int) -> tuple[torch.Tensor, int]:
        """Encode anchor trajectories to hidden features, returns ([B, N, H], N)."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        traj_data = self.anchor_cluster_centers.to(device).to(dtype)
        encoded = self._anchor_positional_encoding(traj_data)
        init_traj = encoded.unsqueeze(0).repeat(batch_size, 1, 1)
        cluster_feat = self.anchor_mlp_planning(init_traj)
        cluster_feat = self.anchor_cluster_encoder(cluster_feat)
        return cluster_feat, traj_data.shape[0]

    def _gather_metric_scores(self, token, device, dtype):
        if self._anchor_metric_score_dict is None:
            raise RuntimeError("Anchor metric score dictionary is not loaded.")
        tokens_hex = [bytes(row.tolist()).hex() for row in token]
        metric_tensors = []
        for tok in tokens_hex:
            tensor = self._anchor_metric_score_dict.get(tok)
            if tensor is None:
                raise ValueError(f"Missing metric scores for token {tok}.")
            metric_tensors.append(tensor)
        stacked = torch.stack([tensor.to(device=device, dtype=dtype) for tensor in metric_tensors], dim=0)
        return stacked

    def _compute_anchor_loss(self, action, token, logits):
        if action is None:
            raise ValueError("Anchor classification requires ground-truth actions for supervision.")
        eps = 1e-6
        device = logits.device
        dtype = logits.dtype
        working_dtype = torch.float32

        action_tensor = action.to(device=device, dtype=working_dtype)
        low = self._action_low.to(device, dtype=dtype)
        high = self._action_high.to(device, dtype=dtype)
        action_tensor = 0.5 * (action_tensor + 1.0) * (high - low) + low
        abs_action = Emu3AutoRegressive_GRPO._relative_to_absolute_se2(action_tensor)

        metric_scores = self._gather_metric_scores(token, device=device, dtype=working_dtype)
        S_NC, S_DAC, S_EP, S_TTC, S_COMFORT = metric_scores.unbind(dim=1)

        S_NC = S_NC.clamp(eps, 1.0)
        S_DAC = S_DAC.clamp(eps, 1.0)
        S_EP = S_EP.clamp(eps, 1.0)
        S_TTC = S_TTC.clamp(eps, 1.0)
        S_COMFORT = S_COMFORT.clamp(eps, 1.0)

        cluster = self.anchor_cluster_centers.to(device=device, dtype=working_dtype)
        B = abs_action.shape[0]
        cluster_flat = cluster.view(cluster.shape[0], -1).unsqueeze(0).expand(B, -1, -1)
        target_traj = abs_action.view(B, -1).unsqueeze(1)
        l2_distances = torch.cdist(cluster_flat, target_traj, p=2).squeeze(-1)
        score_targets = torch.softmax(-l2_distances, dim=-1)

        reward_weights = self._anchor_reward_weight.to(device=device, dtype=working_dtype)
        combined_term = 5 * S_TTC + 2 * S_COMFORT + 5 * S_EP
        gt_final_scores = (
                reward_weights[0] * torch.log(score_targets.clamp(min=eps))
                + reward_weights[1] * torch.log(S_NC)
                + reward_weights[2] * torch.log(S_DAC)
                + reward_weights[3] * torch.log(combined_term.clamp(min=eps))
        )
        gt_final_probs = torch.softmax(gt_final_scores / self._anchor_softmax_temperature, dim=-1)

        pred_probs = torch.softmax(logits, dim=-1).to(working_dtype)
        gt_final_probs = gt_final_probs.to(working_dtype)

        # reverse_kl = torch.sum(
        #     pred_probs * (torch.log(pred_probs + eps) - torch.log(gt_final_probs + eps)),
        #     dim=-1,
        # )
        #
        # return reverse_kl.mean().to(dtype)

        reverse_kl = torch.sum(
            pred_probs * (torch.log(pred_probs + eps) - torch.log(gt_final_probs + eps)),
            dim=-1,
        )
        forward_kl = torch.sum(
            gt_final_probs * (torch.log(gt_final_probs + eps) - torch.log(pred_probs + eps)),
            dim=-1,
        )
        sym_kl = 0.5 * (forward_kl + reverse_kl)
        return sym_kl.mean().to(dtype)

        # forward_kl = torch.sum(
        #     gt_final_probs * (torch.log(gt_final_probs + eps) - torch.log(pred_probs + eps)),
        #     dim=-1,
        # )
        #
        # return forward_kl.mean().to(dtype)

    @property
    def anchor(self):
        return self._anchor_enabled

    @anchor.setter
    def anchor(self, value):
        enabled = bool(value)
        if enabled and not self._anchor_setup_done:
            self._ensure_anchor_setup()
        self._anchor_enabled = enabled

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
    def forward(
            self,
            action: torch.Tensor,
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            token=None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Forward pass combining Emu3MoE (VLM) and Action Expert using pi0-style shared attention.
        This method is primarily designed for training.

        Args:
            action (`torch.Tensor` of shape `(batch_size, action_frames, action_dim)`):
                Ground truth action sequence for training. The model will compute L1 loss against the predicted action.

        Returns:
            CausalLMOutputWithPast or tuple: The model's output.
        """
        use_cache = False
        return_dict = return_dict if return_dict is not None else self.vlm_config.use_return_dict

        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        # Initial VLM embeddings
        if inputs_embeds is None:
            vlm_initial_hidden_states = self.vlm.model.embed_tokens(input_ids)
        else:
            vlm_initial_hidden_states = inputs_embeds

        vlm_seq_len = vlm_initial_hidden_states.shape[1]

        # Initial action expert embeddings from learnable queries
        # Process state (pre_action + cmd) into a state token
        state_input = torch.cat([pre_action.view(batch_size, -1), cmd], dim=1)
        state_token_embedding = self.state_projector(state_input).unsqueeze(1)  # (bs, 1, h)

        action_queries_expanded = self.action_queries.expand(batch_size, -1, -1)
        action_initial_hidden_states = torch.cat([state_token_embedding, action_queries_expanded], dim=1)
        action_seq_len = action_initial_hidden_states.shape[1]

        current_vlm_h = vlm_initial_hidden_states
        current_action_h = action_initial_hidden_states

        num_layers = len(self.vlm.model.layers)

        vlm_position_ids_original = position_ids
        if vlm_position_ids_original is None:
            vlm_position_ids_original = torch.arange(vlm_seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)

        combined_attention_mask_4d = Emu3Pi0.create_causal_style_attention_mask(
            vlm_seq_len, action_seq_len, attention_mask,
            input_ids,
            batch_size, device, current_vlm_h.dtype
        )

        if self.gradient_checkpointing and self.training:
            if use_cache:
                logger.warning_once(
                    "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
                use_cache = False

        for layer_idx in range(num_layers):
            shared_layer = self.shared_layers[layer_idx]
            if self.gradient_checkpointing and self.training:
                current_vlm_h, current_action_h = self._gradient_checkpointing_func(
                    shared_layer.__call__,
                    current_vlm_h, current_action_h, vlm_position_ids_original,
                    combined_attention_mask_4d, vlm_seq_len, action_seq_len, batch_size
                )
            else:
                current_vlm_h, current_action_h = shared_layer(
                    current_vlm_h, current_action_h, vlm_position_ids_original,
                    combined_attention_mask_4d, vlm_seq_len, action_seq_len, batch_size
                )

        final_action_hidden_for_decode = self.action_expert.norm(current_action_h)  # [bs, 256, h]
        action_hidden = final_action_hidden_for_decode[:, 1:, :]

        if self.anchor:
            cluster_centers_feat, num_traj = self._get_cluster_centers_feat(batch_size)
            keyval = final_action_hidden_for_decode
            query_out = self.anchor_tf_decoder(cluster_centers_feat, keyval)
            trajectory_query = query_out
            logits = self.anchor_policy_head(trajectory_query).squeeze(-1)  # [B, num_traj]
            total_loss = self._compute_anchor_loss(action, token, logits)
        else:
            predicted_action = self.action_decoder(action_hidden)
            trajectory_loss = F.l1_loss(predicted_action, action)
            total_loss = self.action_loss_weight * trajectory_loss
            logits = None

        if not return_dict:
            output = (logits, None, None, None)
            return (total_loss,) + output if total_loss is not None else output

        return CausalLMOutputWithPast(
            loss=total_loss,
            logits=logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )

    @torch.no_grad()
    def sample_actions(
            self,
            input_ids: torch.LongTensor,
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            action_frames: Optional[int] = None,
            action_dim: Optional[int] = None,
    ) -> torch.Tensor:
        r"""
        Sample actions in a single forward pass using the Q-Former-style action expert.

        Args:
            input_ids: Input token ids for the VLM.
            pre_action: Past action sequence, used for state.
            cmd: Command one-hot vector, used for state.
            attention_mask: Attention mask for input_ids.
            position_ids: Position ids for input_ids.
            inputs_embeds: Optional pre-computed VLM embeddings.
            action_frames: Number of action frames to generate.
            action_dim: Dimension of the action.

        Returns:
            torch.Tensor: Generated actions of shape [batch_size, action_frames, action_dim]
        """
        self.eval()

        _action_frames = action_frames if action_frames is not None else self.action_frames
        _action_dim = action_dim if action_dim is not None else getattr(self.action_config, 'action_dim',
                                                                        getattr(self.config, 'action_dim', 7))

        batch_size = input_ids.shape[0] if input_ids is not None else inputs_embeds.shape[0]
        device = input_ids.device if input_ids is not None else inputs_embeds.device

        # Initial VLM embeddings
        if inputs_embeds is None:
            vlm_initial_hidden_states = self.vlm.model.embed_tokens(input_ids)
        else:
            vlm_initial_hidden_states = inputs_embeds

        vlm_seq_len = vlm_initial_hidden_states.shape[1]

        # Initial action expert embeddings from learnable queries
        state_input = torch.cat([pre_action.view(batch_size, -1), cmd], dim=1)
        state_token_embedding = self.state_projector(state_input).unsqueeze(1)

        action_queries_expanded = self.action_queries.expand(batch_size, -1, -1)
        action_initial_hidden_states = torch.cat([state_token_embedding, action_queries_expanded], dim=1)
        action_seq_len = action_initial_hidden_states.shape[1]

        current_vlm_h = vlm_initial_hidden_states
        current_action_h = action_initial_hidden_states

        num_layers = len(self.vlm.model.layers)

        vlm_position_ids_original = position_ids
        if vlm_position_ids_original is None:
            vlm_position_ids_original = torch.arange(vlm_seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)

        combined_attention_mask_4d = Emu3Pi0.create_causal_style_attention_mask(
            vlm_seq_len, action_seq_len, attention_mask,
            input_ids,
            batch_size, device, current_vlm_h.dtype
        )

        for layer_idx in range(num_layers):
            shared_layer = self.shared_layers[layer_idx]
            current_vlm_h, current_action_h = shared_layer(
                current_vlm_h, current_action_h, vlm_position_ids_original,
                combined_attention_mask_4d, vlm_seq_len, action_seq_len, batch_size
            )

        final_action_hidden_for_decode = self.action_expert.norm(current_action_h)
        action_hidden = final_action_hidden_for_decode[:, 1:, :]

        if self.anchor:
            cluster_centers_feat, num_traj = self._get_cluster_centers_feat(batch_size)
            keyval = final_action_hidden_for_decode
            query_out = self.anchor_tf_decoder(cluster_centers_feat, keyval)
            trajectory_query = query_out
            logits = self.anchor_policy_head(trajectory_query).squeeze(-1)
            probs = torch.softmax(logits, dim=-1)  # [bs ,8192]
            top_indices = torch.argmax(probs, dim=-1)  # [bs]
            cluster = self.anchor_cluster_centers.to(device=device, dtype=action_hidden.dtype)  # [8192, 8, 3]
            predicted_action = cluster[top_indices]
        else:
            predicted_action = self.action_decoder(action_hidden)

        return predicted_action

    def get_input_embeddings(self):
        return self.vlm.model.embed_tokens

    def set_input_embeddings(self, value):
        self.vlm.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.vlm.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.vlm.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.vlm.model = decoder

    def get_decoder(self):
        return self.vlm.model


class Emu3AutoRegressive(Emu3PreTrainedModel):
    """
    Emu3AutoRegressive：结�?Emu3(VLM) 与自回归 Action Expert；兼�?HF `.generate()`�?
    训练时可全参联合优化；推理时使用 VLM-KV 快速缓存�?
    """
    _tied_weights_keys = [
        "vlm.model.embed_tokens.weight",
        "action_expert.embed_tokens.weight",
    ]

    def __init__(self, config, pretrain_vlm_path):
        super().__init__(config)

        # --- 组件 ---
        self.vlm_config = getattr(config, "vlm_config", config)
        self.action_config = getattr(config, "action_config", config)

        # VLM
        self.vlm, loading_info = Emu3MoE.from_pretrained(
            pretrain_vlm_path,
            attn_implementation="sdpa",
            torch_dtype=self.config.torch_dtype,
            output_loading_info=True,
        )
        print("Loading VLM for Emu3AutoRegressive...")
        print("Missing keys in VLM:", loading_info["missing_keys"])  # 可见即可
        print("Unexpected keys in VLM:", loading_info["unexpected_keys"])  # 可见即可
        print("Mismatched sizes in VLM:", loading_info.get("mismatched_keys", "N/A"))  # 可见即可

        # Action Expert（权重与 VLM 共享词嵌入）
        self.action_expert = Emu3Model(self.action_config)
        self.action_expert.embed_tokens = self.vlm.model.embed_tokens

        # LM 头（Action hidden -> vocab�?
        self.action_lm_head = nn.Linear(self.action_config.hidden_size, self.vlm_config.vocab_size, bias=False)

        # state projector：将 [pre_action, cmd] -> 1 �?state token
        pre_action_dim = getattr(config, "action_dim", 3)
        self.pre_action_frames = getattr(config, "pre_action_frames", 3)
        state_input_dim = self.pre_action_frames * pre_action_dim + 4  # 4 = cmd one-hot
        self.state_projector = nn.Sequential(
            nn.Linear(state_input_dim, self.action_config.hidden_size),
            nn.SiLU(),
            nn.Linear(self.action_config.hidden_size, self.action_config.hidden_size),
        )

        # 投影：将 action_expert �?token-emb �?vlm_hidden -> action_hidden（若两者维度不同）
        self.action_embed_projector = nn.Sequential(
            nn.Linear(self.vlm_config.hidden_size, self.action_config.hidden_size),
            nn.SiLU(),
            nn.Linear(self.action_config.hidden_size, self.action_config.hidden_size),
        )

        # 共享层封装，�?forward_with_cache 使用（保持你现有实现�?
        self.shared_layers = [
            Emu3Pi0SharedLayer(vlm_layer, action_layer)
            for vlm_layer, action_layer in zip(self.vlm.model.layers, self.action_expert.layers)
        ]

        # 训练配置 / 特殊 token
        self.action_loss_weight = getattr(config, "action_loss_weight", 1.0)
        self.boa_token_id = getattr(config, "boa_token_id", 151844)
        self.eoa_token_id = getattr(config, "eoa_token_id", 151845)

        # VLM loss weighting (mimic Emu3MoE): if config provides vision_loss_weight, enable weighting
        self.vlm_loss_weight = 0.0
        self.use_weight = True
        self.vision_loss_weight = 0.5

        # Gradient Checkpointing 开关（默认关闭）
        self.gradient_checkpointing = False

        self.post_init()

    # ---------------- HF generate 需要的接口 ----------------
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[dict] = None, **kwargs):
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self, **kwargs):
        super().gradient_checkpointing_disable()
        self.gradient_checkpointing = False

    @add_start_docstrings_to_model_forward("Emu3AutoRegressive forward")
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class="Emu3Config")
    def forward(
            self,
            input_ids: torch.LongTensor = None,  # 兼容旧参名：Action �?tokens（从 <boa> 开始）
            action_input_ids: torch.LongTensor = None,  # 新参名：Action �?tokens（从 <boa> 开始）
            attention_mask: Optional[torch.Tensor] = None,  # (unused)
            position_ids: Optional[torch.LongTensor] = None,  # (unused)
            inputs_embeds: Optional[torch.FloatTensor] = None,  # (unused)
            labels: Optional[torch.LongTensor] = None,  # 兼容旧参名：teacher-forcing 训练标签
            action_labels: Optional[torch.LongTensor] = None,  # 新参名：teacher-forcing 训练标签
            cache_position: Optional[torch.LongTensor] = None,  # 兼容 HF generate 传入
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            # 生成/训练都需要的 VLM 上下�?
            vlm_input_ids: Optional[torch.LongTensor] = None,
            vlm_attention_mask: Optional[torch.Tensor] = None,  # 2D padding mask
            vlm_position_ids: Optional[torch.LongTensor] = None,
            vlm_labels: Optional[torch.LongTensor] = None,
            pre_action: Optional[torch.Tensor] = None,
            cmd: Optional[torch.Tensor] = None,
            # 可选：外部已算好的缓存
            vlm_k_rope_cache: Optional[List[torch.Tensor]] = None,
            vlm_v_cache: Optional[List[torch.Tensor]] = None,
            vlm_seq_len: Optional[int] = None,
            token=None,
            grpo_sample=False,
            **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Forward pass combining Emu3MoE (VLM) and Action Expert using pi0-style shared attention.
        This method is primarily designed for training.

        Args:
            action (`torch.Tensor` of shape `(batch_size, action_frames, action_dim)`):
                Ground truth action sequence for training. The model will compute L1 loss against the predicted action.

        Returns:
            CausalLMOutputWithPast or tuple: The model's output.
        """
        # 兼容参数别名
        if action_input_ids is not None:
            input_ids = action_input_ids
        if action_labels is not None:
            labels = action_labels

        return_dict = True if return_dict is None else return_dict

        # Training path: do NOT use VLM KV precompute; run joint forward via shared layers
        if self.training and not grpo_sample:
            if input_ids is None:
                raise ValueError("action_input_ids is required (starts with <boa>) in training")
            if (pre_action is None) or (cmd is None):
                raise ValueError("pre_action and cmd must be provided to build the state token in training")
            if vlm_input_ids is None:
                raise ValueError("Training requires vlm_input_ids / vlm_attention_mask / pre_action / cmd")

            device = input_ids.device
            B = input_ids.shape[0]

            # Build state + action embeddings
            state_in = torch.cat([pre_action.view(B, -1), cmd], dim=1)
            state_tok = self.state_projector(state_in).unsqueeze(1)  # [B,1,H_a]

            action_emb = self.action_expert.embed_tokens(input_ids)  # [B,T,H_vlm]
            action_emb = self.action_embed_projector(action_emb)  # [B,T,H_a]
            current_action_h = torch.cat([state_tok, action_emb], dim=1)  # [B,1+T,H_a]
            action_len_with_state = current_action_h.size(1)

            # VLM initial hidden states
            current_vlm_h = self.vlm.model.embed_tokens(vlm_input_ids)  # [B,S,H_vlm]
            if vlm_position_ids is None:
                S = vlm_input_ids.shape[1]
                vlm_position_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            else:
                S = vlm_position_ids.shape[1]

            # Valid action mask with state token
            pad_id = getattr(self.vlm_config, "pad_token_id", getattr(self.config, "pad_token_id", 0))
            action_valid_wo_state = (input_ids != pad_id)
            action_valid_with_state = torch.cat(
                [torch.ones(B, 1, dtype=torch.bool, device=device), action_valid_wo_state], dim=1)

            combined_attention_mask_4d = Emu3Pi0.create_causal_style_attention_mask(
                S,
                action_len_with_state,
                vlm_attention_mask,
                vlm_input_ids,
                B,
                device,
                current_action_h.dtype,
                action_is_causal=True,
                action_attention_mask_1d=action_valid_with_state,
            )

            # Layer-wise joint forward (QFormer-style bound method for ckpt)
            for shared_layer in self.shared_layers:
                if self.gradient_checkpointing and self.training:
                    current_vlm_h, current_action_h = self._gradient_checkpointing_func(
                        shared_layer.__call__,
                        current_vlm_h,
                        current_action_h,
                        vlm_position_ids,
                        combined_attention_mask_4d,
                        S,
                        action_len_with_state,
                        B,
                    )
                else:
                    current_vlm_h, current_action_h = shared_layer(
                        current_vlm_h,
                        current_action_h,
                        vlm_position_ids,
                        combined_attention_mask_4d,
                        S,
                        action_len_with_state,
                        B,
                    )

            # logits & loss (ignore state token)
            h_final = self.action_expert.norm(current_action_h)
            logits = self.action_lm_head(h_final)
            loss = None
            if labels is not None:
                # Next-token objective via shifting logits; include state-><boa>
                logits_for_loss = logits[:, :-1, :].contiguous()  # [B, T, V]
                targets = labels.contiguous()  # [B, T]
                loss_fct = CrossEntropyLoss(ignore_index=-100)
                loss = loss_fct(
                    logits_for_loss.view(-1, logits_for_loss.size(-1)),
                    targets.view(-1)
                )
                loss = loss * getattr(self, "action_loss_weight", 1.0)

            if self.vlm_loss_weight > 0.0:
                # --- LM Head and Loss Calculation (mimic Emu3MoE) ---
                if self.vlm_config.pretraining_tp > 1:
                    lm_head_slices = self.vlm.lm_head.weight.split(
                        self.vlm_config.vocab_size // self.vlm_config.pretraining_tp, dim=0)
                    logits = [F.linear(current_vlm_h, lm_head_slices[i]) for i in range(self.vlm_config.pretraining_tp)]
                    logits = torch.cat(logits, dim=-1)
                else:
                    logits = self.vlm.lm_head(current_vlm_h)
                logits = logits.float()

                # Shift so that tokens < n predict n
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = vlm_labels[..., 1:].contiguous()
                if self.use_weight:
                    weights = torch.ones(self.vlm_config.vocab_size, device=logits.device)
                    vision_token_range = range(self.vlm.bov_token_id, self.vlm.eov_token_id + 1)
                    weights[vision_token_range] = self.vision_loss_weight
                    loss_fct = CrossEntropyLoss(weight=weights)
                else:
                    loss_fct = CrossEntropyLoss()

                shift_logits = shift_logits.view(-1, self.vlm_config.vocab_size)
                shift_labels = shift_labels.view(-1)
                # Enable model parallelism
                shift_labels = shift_labels.to(shift_logits.device)
                vlm_loss = loss_fct(shift_logits, shift_labels)
                loss = loss + self.vlm_loss_weight * vlm_loss

            if not return_dict:
                return logits, None, None, loss
            return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=None)

        # 如果不是training阶段的话走下�?
        else:
            if input_ids is None:
                raise ValueError("action_input_ids（Action tokens，从 <boa> 开始）不能为空")
            if pre_action is None or cmd is None:
                raise ValueError("需要提�?pre_action �?cmd 以构�?state token")
            if (vlm_k_rope_cache is None) or (vlm_v_cache is None) or (vlm_seq_len is None):
                if vlm_input_ids is None:
                    raise ValueError("缺少 VLM 上下文：请提�?vlm_input_ids 及其 mask")
                # 训练态：带梯度；评估/推理：无梯度
                no_grad = not self.training
                vlm_k_rope_cache, vlm_v_cache, vlm_seq_len = self._precompute_vlm_kv(
                    vlm_input_ids=vlm_input_ids,
                    vlm_attention_mask=vlm_attention_mask,
                    vlm_position_ids=vlm_position_ids,
                    no_grad=no_grad,
                )

            device = input_ids.device
            B = input_ids.shape[0]

            # --- 构�?state + action 嵌入 ---
            state_in = torch.cat([pre_action.view(B, -1), cmd], dim=1)
            state_tok = self.state_projector(state_in).unsqueeze(1)  # [B,1,H_a]

            action_emb = self.action_expert.embed_tokens(input_ids)  # [B,T,H_vlm]
            action_emb = self.action_embed_projector(action_emb)  # [B,T,H_a]
            h = torch.cat([state_tok, action_emb], dim=1)  # [B,1+T,H_a]
            action_len_with_state = h.size(1)

            # --- 构造联合注意力掩码 ---
            # �?Action 段构�?1D 有效位掩码（包含 state=1 �?�?PAD �?action token�?
            pad_id = getattr(self.vlm_config, "pad_token_id", getattr(self.config, "pad_token_id", None))
            if pad_id is None:
                pad_id = 0
            action_valid_wo_state = (input_ids != pad_id)
            action_valid_with_state = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), action_valid_wo_state], dim=1)

            combined_attention_mask_4d = Emu3Pi0.create_causal_style_attention_mask(
                vlm_seq_len,
                action_len_with_state,
                vlm_attention_mask,
                vlm_input_ids,
                B,
                device,
                h.dtype,
                action_is_causal=True,
                action_attention_mask_1d=action_valid_with_state,
            )
            action_attention_mask = combined_attention_mask_4d[:, :, vlm_seq_len:, :]

            # --- 过共享层：Action-Q attends [VLM-KV(cache), Action-KV] ---
            for li, layer in enumerate(self.shared_layers):
                h = layer.forward_with_cache(
                    h,
                    action_attention_mask=action_attention_mask,
                    vlm_seq_len=vlm_seq_len,
                    action_seq_len=action_len_with_state,
                    batch_size=B,
                    vlm_k_rope_cached=vlm_k_rope_cache[li],
                    vlm_v_cached=vlm_v_cache[li],
                    action_query_valid_1d=action_valid_with_state,
                )

            # --- logits & loss ---
            h = self.action_expert.norm(h)
            logits = self.action_lm_head(h)  # [B,1+T,V]

            loss = None
            if labels is not None:
                # 典型 CausalLM：丢�?state 位置�?logits，与 labels 对齐
                # 要求 labels 形状�?[B, T]（与 input_ids 对齐），可在需要忽略的位置�?-100
                logits_for_loss = logits[:, :-1, :].contiguous()  # [B,T,V]
                loss_fct = CrossEntropyLoss(ignore_index=-100)
                loss = loss_fct(logits_for_loss.view(-1, logits_for_loss.size(-1)), labels.view(-1)) * getattr(self,"action_loss_weight",1.0)

            if not return_dict:
                return logits, None, None, loss
            return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=None)

    # ---- HF .generate() 会先调这个方法打包额外参数（只在首步构建 VLM 缓存�?---
    def prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=None,
            attention_mask=None,
            inputs_embeds=None,
            **kwargs,
    ):
        # 兼容 action_input_ids 作为 generate() 的输入名
        if kwargs.get("action_input_ids", None) is not None and input_ids is None:
            input_ids = kwargs.pop("action_input_ids")
        # 首步：若没附带缓存，则用 no_grad �?fast-path 预计算（推理专用�?
        if kwargs.get("vlm_k_rope_cache", None) is None or kwargs.get("vlm_v_cache", None) is None:
            vlm_input_ids = kwargs.get("vlm_input_ids", None)
            if vlm_input_ids is None:
                raise ValueError("generate() 需要传�?vlm_input_ids / vlm_attention_mask / pre_action / cmd")
            k_cache, v_cache, vlm_seq_len = self._precompute_vlm_kv(
                vlm_input_ids=vlm_input_ids,
                vlm_attention_mask=kwargs.get("vlm_attention_mask", None),
                vlm_position_ids=kwargs.get("vlm_position_ids", None),
                no_grad=True,
            )
            kwargs["vlm_k_rope_cache"] = k_cache
            kwargs["vlm_v_cache"] = v_cache
            kwargs["vlm_seq_len"] = vlm_seq_len
        # 我们不使�?past_key_values（Action 侧每步重算，已足够快�?
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "inputs_embeds": inputs_embeds,
            **kwargs,
        }

    def freeze_vlm(self):
        """Freeze VLM parameters; only train Action Expert and related heads."""
        for param in self.vlm.parameters():
            param.requires_grad = False

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        # 未使�?past；为兼容 BeamSearch 接口，返回原�?
        return past_key_values

    # ---- 便捷封装：直接生成动作序列（逐样�?EOS 停止�?---
    @torch.no_grad()
    def generate_actions(
            self,
            vlm_input_ids: torch.LongTensor,
            vlm_attention_mask: Optional[torch.Tensor] = None,
            vlm_position_ids: Optional[torch.LongTensor] = None,
            pre_action: Optional[torch.Tensor] = None,
            cmd: Optional[torch.Tensor] = None,
            max_new_tokens: int = 10,
            do_sample: bool = True,
            top_p: float = 1.0,
            temperature: float = 1.0,
            pad_token_id: Optional[int] = None,
            eos_token_id: Optional[int] = None,
            logits_processor: Optional[list] = None,
            return_scores: bool = False,
            vlm_k_rope_cache: Optional[List[torch.Tensor]] = None,
            vlm_v_cache: Optional[List[torch.Tensor]] = None,
            vlm_seq_len: Optional[int] = None,
    ) -> Union[torch.LongTensor, "GenerateDecoderOnlyOutput"]:
        device = vlm_input_ids.device
        B = vlm_input_ids.size(0)
        bos = torch.full((B, 1), self.boa_token_id, dtype=torch.long, device=device)

        # Fast-path：无梯度缓存（可复用传入缓存）
        if vlm_k_rope_cache is None or vlm_v_cache is None or vlm_seq_len is None:
            k_cache, v_cache, vlm_seq_len = self._precompute_vlm_kv(
                vlm_input_ids=vlm_input_ids,
                vlm_attention_mask=vlm_attention_mask,
                vlm_position_ids=vlm_position_ids,
                no_grad=True,
            )
        else:
            k_cache, v_cache = vlm_k_rope_cache, vlm_v_cache

        bos_attention_mask = torch.ones_like(bos, dtype=torch.long, device=device)

        gen_res = self.generate(
            input_ids=bos,
            attention_mask=bos_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_p=top_p,
            temperature=max(temperature, 1e-5) if do_sample else 1.0,
            eos_token_id=self.eoa_token_id,
            pad_token_id=self.config.pad_token_id,
            logits_processor=logits_processor,
            return_dict_in_generate=return_scores,
            output_scores=return_scores,
            vlm_input_ids=vlm_input_ids,
            vlm_attention_mask=vlm_attention_mask,
            vlm_position_ids=vlm_position_ids,
            pre_action=pre_action,
            cmd=cmd,
            vlm_k_rope_cache=k_cache,
            vlm_v_cache=v_cache,
            vlm_seq_len=vlm_seq_len,
            grpo_sample=True
        )

        return gen_res

    # ---------------- 内部：VLM KV 预计算 ----------------
    def _precompute_vlm_kv(
            self,
            vlm_input_ids: torch.LongTensor,
            vlm_attention_mask: Optional[torch.Tensor] = None,
            vlm_position_ids: Optional[torch.LongTensor] = None,
            no_grad: bool = True,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], int]:
        """
        返回�?
            vlm_k_rope_cache, vlm_v_cache, vlm_seq_len
            形状：list[num_layers]，每个元�?[B, n_kv_heads, S_vlm, head_dim]
        """
        ctx = torch.no_grad() if no_grad else contextlib.nullcontext()
        with ctx:
            device = vlm_input_ids.device
            B, S = vlm_input_ids.shape
            # 词嵌�?
            h = self.vlm.model.embed_tokens(vlm_input_ids)  # [B,S,E]

            if vlm_position_ids is None:
                vlm_position_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

            attn_4d = _prepare_4d_causal_attention_mask(vlm_attention_mask, (B, S), h, 0)

            vlm_k_list: List[torch.Tensor] = []
            vlm_v_list: List[torch.Tensor] = []

            # 逐层构建缓存；如在训练并开启了 GC，对 layer(h) 前向进行 checkpoint
            for layer in self.vlm.model.layers:
                normed = layer.input_layernorm(h)
                n_heads = layer.self_attn.num_heads
                kv_heads = layer.self_attn.num_key_value_heads
                head_dim = layer.self_attn.head_dim

                q = layer.self_attn.q_proj(normed).view(B, S, n_heads, head_dim).transpose(1, 2)
                k = layer.self_attn.k_proj(normed).view(B, S, kv_heads, head_dim).transpose(1, 2)
                v = layer.self_attn.v_proj(normed).view(B, S, kv_heads, head_dim).transpose(1, 2)

                cos, sin = layer.self_attn.rotary_emb(v, seq_len=S)
                _, k_rope = apply_rotary_pos_emb(q, k, cos, sin, vlm_position_ids, unsqueeze_dim=1)

                vlm_k_list.append(k_rope)
                vlm_v_list.append(v)

                # 前推到下一层输入；可�?checkpoint 仅作用于 layer(h) 以节约激�?
                if self.training and self.gradient_checkpointing and (not no_grad):
                    layer_outputs = self._gradient_checkpointing_func(layer.__call__, h, attn_4d, vlm_position_ids)
                    h = layer_outputs[0]
                else:
                    h = layer(h, attention_mask=attn_4d, position_ids=vlm_position_ids)[0]

        return vlm_k_list, vlm_v_list, S

    # ---- Embedding/Decoder API（与 HF 工具链兼容）----
    def get_input_embeddings(self):
        return self.vlm.model.embed_tokens

    def set_input_embeddings(self, value):
        self.vlm.model.embed_tokens = value
        self.action_expert.embed_tokens = value

    def get_output_embeddings(self):
        return self.action_lm_head

    def set_output_embeddings(self, new_embeddings):
        self.action_lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.vlm.model = decoder

    def get_decoder(self):
        return self.vlm.model


# ==== GRPO variant for AutoRegressive action expert ====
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

try:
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
except:
    pass

class Emu3AutoRegressive_GRPO(Emu3PreTrainedModel):
    """
    GRPO training wrapper for Emu3AutoRegressive.

    Adds rollout sampling (G candidates), FAST action decoding and denorm to traj,
    reward evaluation hook , KL to reference policy hook, and computes
    the GRPO loss = -E_A[adv * logpi] + kl_coeff * KL(pi || pref).
    """

    def __init__(
            self,
            model: "Emu3AutoRegressive",
            ref_model,
            model_config,
            action_tokenizer_path: str,
            norm_stats_path: str,
            norm_stats_domain: str = "libero",
            grpo_sample_time: int = 8,
            kl_coeff: float = 0.01,
    ):

        super().__init__(model_config)

        # Wrapped AR base model
        self.model = model
        self.is_vlm_freeze = False

        # GRPO hyperparams
        self.grpo_sample_time = grpo_sample_time
        self.kl_coeff = kl_coeff

        # FAST action tokenizer and logits processor
        self._allowed_token_ids: Optional[List[int]] = None
        self._logits_processors: Optional[list] = None
        self._last_vocab_idx: Optional[int] = None
        self._action_proc = AutoProcessor.from_pretrained(action_tokenizer_path, trust_remote_code=True)
        self._init_allowed_token_ids()

        # Denorm stats
        self._norm_stats_domain = norm_stats_domain
        with open(norm_stats_path, "r") as f:
            cfg = json.load(f)
        self._action_low = torch.tensor(cfg["norm_stats"][self._norm_stats_domain]["q01"], dtype=torch.float32)
        self._action_high = torch.tensor(cfg["norm_stats"][self._norm_stats_domain]["q99"], dtype=torch.float32)

        # Reference policy snapshot for KL (optional, inline)
        self.ref_model = ref_model
        self.ref_model = ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        self.metric_cache_loader = MetricCacheLoader(Path("/sda1/shuyao_shang/navsim_workspace/exp/metric_cache_trainval"))
        proposal_sampling = TrajectorySampling(time_horizon=4, interval_length=0.1)
        self.simulator = PDMSimulator(proposal_sampling)
        scorer_config = PDMScorerConfig()
        self.train_scorer = PDMScorer(proposal_sampling, scorer_config)

    def freeze_vlm(self):
        self.is_vlm_freeze = True
        if hasattr(self.model, "freeze_vlm"):
            self.model.freeze_vlm()

    # ---- internal: rollout & decode ----
    def _init_allowed_token_ids(self):
        # The FAST ids are remapped to model vocab via: model_id = last_vocab_idx - fast_id
        # So the allowed band is [last_vocab_idx-(V-1), last_vocab_idx]
        pad_token_id = getattr(self.model.config, "pad_token_id", None)
        if pad_token_id is None:
            raise ValueError("pad_token_id must be set in config for AR-GRPO")
        self._last_vocab_idx = pad_token_id - 1
        V = int(self._action_proc.vocab_size)
        start_id = int(self._last_vocab_idx - V + 1)
        end_id = int(self._last_vocab_idx + 1)
        band = list(range(start_id, end_id))
        # plus <eoa>
        eoa_id = getattr(self.model, "eoa_token_id", 151845)
        self._allowed_token_ids = band + [eoa_id]
        self._logits_processors = [ActionIDConstraintLogitsProcessor(self._allowed_token_ids)]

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

    @torch.no_grad()
    def _rollout_action(
            self,
            vlm_input_ids: torch.LongTensor,  # [B, S]
            vlm_attention_mask: Optional[torch.Tensor],
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            G: int,
            max_new_tokens: int,
            vlm_k_rope_cache: Optional[list] = None,
            vlm_v_cache: Optional[list] = None,
            vlm_seq_len: Optional[int] = None,
    ) -> tuple[
        list[list[int]],  # tokens_fast (FAST ids, no <boa>/<eoa>)
        torch.Tensor,  # traj_world
        torch.LongTensor,  # tokens_model (B*G, L) with <boa>, pads
        torch.BoolTensor,  # policy_mask (B*G, L) True for valid generated token positions (exclude <boa>)
    ]:
        """Generate G variable-length FAST id sequences per sample and decode to world traj.

        Returns:
            tokens_fast: list of length B*G; each is list[int] (FAST ids), without <boa>/<eoa>.
            traj_world: torch.Tensor of shape [B*G, H, D] (denormalized).
            seq_logps: torch.Tensor of shape [B*G] (mean logp per sequence under current policy).
            tokens_model: torch.LongTensor (B*G, L) from HF generate (already padded), contains <boa> at start and
            generated tokens incl. <eoa> if present; padding elsewhere.
            vlm_k_rope_cache, vlm_v_cache: caches for VLM (can be reused by ref model if identical VLM).
            vlm_seq_len: int
        """
        if self._action_proc is None:
            raise RuntimeError("Action tokenizer is not initialized. Provide action_tokenizer_path.")
        if self._last_vocab_idx is None or self._allowed_token_ids is None:
            self._init_allowed_token_ids()

        rep = lambda x: x.repeat_interleave(G, dim=0) if x is not None else None
        vlm_ids_rep = rep(vlm_input_ids)
        attn_rep = rep(vlm_attention_mask) if vlm_attention_mask is not None else None
        pre_rep = rep(pre_action)
        cmd_rep = rep(cmd)
        # Precompute caches once for generate on base model
        if vlm_k_rope_cache is None or vlm_v_cache is None or vlm_seq_len is None:
            k_cache, v_cache, vlm_seq_len = self.model._precompute_vlm_kv(
                vlm_input_ids=vlm_ids_rep,
                vlm_attention_mask=attn_rep,
                vlm_position_ids=None,
                no_grad=True,
            )
        else:
            k_cache, v_cache = vlm_k_rope_cache, vlm_v_cache

        gen_out = self.model.generate_actions(
            vlm_input_ids=vlm_ids_rep,
            vlm_attention_mask=attn_rep,
            pre_action=pre_rep.to(dtype=self.model.config.torch_dtype) if pre_rep is not None else None,
            cmd=cmd_rep.to(dtype=self.model.config.torch_dtype) if cmd_rep is not None else None,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=1.0,
            temperature=1.0,
            logits_processor=self._logits_processors,
            return_scores=True,
            vlm_k_rope_cache=k_cache,
            vlm_v_cache=v_cache,
            vlm_seq_len=vlm_seq_len,
        )

        sequences = gen_out.sequences  # [N, L], N=B*G
        ids_wo_bos = sequences[:, 1:]  # 去除<BOA>
        eoa = getattr(self.model, "eoa_token_id", 151845)
        last = int(self._last_vocab_idx)
        pad_id = getattr(self.model.config, "pad_token_id", 151643)
        # build mask over full sequence (column 0 is <boa>, set False), pads False
        N, L = sequences.size(0), sequences.size(1)
        policy_mask = (sequences != pad_id)
        if L > 0:
            policy_mask[:, 0] = False  # exclude <boa>

        # 向量化计算每条样本内容长度（�?<eoa> 之前；若�?<eoa>，以有效token数与 max_new_tokens-1 为上限）
        is_eoa = (ids_wo_bos == eoa)
        eoa_any = is_eoa.any(dim=1)
        # 若存�?<eoa>，first_eoa_idx 给出位置；否则给出全长（L-1�?
        first_eoa_idx = torch.where(
            eoa_any,
            is_eoa.float().argmax(dim=1),
            torch.full((N,), ids_wo_bos.size(1), dtype=torch.long, device=vlm_input_ids.device),
        )
        valid_after_boa = (ids_wo_bos != pad_id)
        valid_counts = valid_after_boa.sum(dim=1)
        cap = torch.full_like(valid_counts, max_new_tokens - 1)
        content_len_no_eoa = torch.minimum(valid_counts, cap)
        L_content = torch.where(eoa_any, first_eoa_idx, content_len_no_eoa)  # [N]

        # 生成 FAST ids 并按各自长度裁剪（仍需一次列表推导以形成不规则长度的list[list[int]]�?
        fast_ids_all = (last - ids_wo_bos).to(torch.long)
        tokens_fast = [fast_ids_all[i, : int(L_content[i])].tolist() for i in range(N)]

        # 得到decode的Traj
        decoded = self._action_proc.decode(
            tokens_fast,
            time_horizon=getattr(self.model.config, "action_frames", 8),
            action_dim=getattr(self.model.config, "action_dim", 3),
        )  # [B*G, 8, 3] in [-1,1]
        traj_norm = torch.tensor(decoded, dtype=torch.float32, device=vlm_input_ids.device)
        low = self._action_low.to(traj_norm.device, dtype=traj_norm.dtype)
        high = self._action_high.to(traj_norm.device, dtype=traj_norm.dtype)
        traj_world = 0.5 * (traj_norm + 1.0) * (high - low) + low
        # Convert relative SE2 trajectory to absolute coordinates per sample
        traj_world = self._relative_to_absolute_se2(traj_world)

        # Directly reuse HF-generated padded sequences as tokens_model (contains <boa>, tokens, pad)
        tokens_model = sequences  # [N, L]

        return tokens_fast, traj_world, tokens_model, policy_mask

    # ---- reward & KL hooks ----
    def _compute_pdm_scores(self, pred_traj: torch.Tensor, tokens_list, cache_dict, ) -> torch.Tensor:
        """
        Expected input shape: [B*G, H, D]; returns rewards tensor [B*G].
        """
        pred_np = pred_traj.detach().cpu().numpy()
        rewards = []
        for i, token in enumerate(tokens_list):
            trajectory = Trajectory(pred_np[i])
            metric_cache = cache_dict[token]
            pdm_result = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=self.simulator.proposal_sampling,
                simulator=self.simulator,
                scorer=self.train_scorer,
            )
            rewards.append(asdict(pdm_result)["score"])
        return torch.tensor(rewards, device=pred_traj.device, dtype=pred_traj.dtype).detach()

    def _compute_kl_loss(
            self,
            tokens_model: torch.LongTensor,
            vlm_input_ids: torch.LongTensor,
            vlm_attention_mask: Optional[torch.Tensor],
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            policy_logp: Optional[torch.Tensor] = None,  # [B, T]
            policy_mask: Optional[torch.Tensor] = None,  # [B, T]
            vlm_k_rope_cache: Optional[list] = None,
            vlm_v_cache: Optional[list] = None,
            vlm_seq_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Compute per-token KL using Schulman's k3 estimator, averaged over batch.

        KL_k3(t) = exp(Δ) - 1 - Δ, with Δ = log π - log π_ref
        Only applies to generated tokens (excludes PAD), then aggregates per sequence and averages.
        Returns a scalar tensor (no coefficient applied here).
        """
        if self.ref_model is None:
            return torch.tensor(0.0, device=vlm_input_ids.device, dtype=torch.float32)
        # tokens are [B, L] with <boa> at position 0
        tokens = tokens_model

        # current policy per-token logprobs (reuse if provided)
        assert isinstance(policy_logp, torch.Tensor) and isinstance(policy_mask, torch.Tensor)
        logp_cur = policy_logp.to(vlm_input_ids.device)
        mask = policy_mask

        # reference policy per-token logprobs (frozen, no grad)
        with torch.no_grad():
            logp_ref, mask_ref, _ = self.__count_token_logprobs(
                model=self.ref_model,
                tokens=tokens,
                vlm_input_ids=vlm_input_ids,
                vlm_attention_mask=vlm_attention_mask,
                pre_action=pre_action,
                cmd=cmd,
                allow_grad=False,
                vlm_k_rope_cache=vlm_k_rope_cache,
                vlm_v_cache=vlm_v_cache,
                vlm_seq_len=vlm_seq_len,
            )

        # Ensure masks align (should be identical given same tokens/pads)
        assert torch.equal(mask, mask_ref), "Policy/Ref masks mismatch; tokens/pads must align"
        gen_mask = mask.to(logp_cur.dtype)

        delta = (logp_cur - logp_ref).to(torch.float32)
        delta = torch.nan_to_num(delta, neginf=0.0, posinf=0.0)

        tau = 8.0  # 6~10 之间�?
        k3 = torch.expm1(delta) - delta  # 数值稳�?exp(delta)-1-delta
        k2 = 0.5 * (delta ** 2)

        kl_tokens = torch.where(delta.abs() <= tau, k3, k2)  # 小Δ用k3，大Δ用二�?
        kl_tokens = kl_tokens * gen_mask.to(torch.float32)

        lengths = gen_mask.sum(dim=1).clamp_min(1.0)
        kl_per_seq = kl_tokens.sum(dim=1) / lengths
        return kl_per_seq.mean().to(logp_cur.dtype)

    def __count_token_logprobs(
            self,
            model,
            tokens: torch.LongTensor,
            vlm_input_ids: torch.LongTensor,
            vlm_attention_mask: Optional[torch.Tensor],
            pre_action: torch.Tensor,
            cmd: torch.Tensor,
            allow_grad: bool = False,
            vlm_k_rope_cache: Optional[list] = None,
            vlm_v_cache: Optional[list] = None,
            vlm_seq_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forcing per-token logprobs.
        Expect tokens formatted as: [<boa>, ...tokens..., (<eoa>), <pad>].
        Recomputes VLM KV for the given model; set allow_grad=True when counting for the
        current (trainable) policy to enable gradients through VLM. For reference policy,
        or when VLM is frozen, pass allow_grad=False.
        Returns (logprobs: [B,T], valid_mask: [B,T]) for tokens after <boa> (include <boa> itself).
        """
        device = tokens.device
        B, T_full = tokens.shape
        if T_full == 0:
            return torch.zeros(B, 0, dtype=torch.float32, device=device), torch.zeros(B, 0, dtype=torch.bool, device=device)

        pad_id = getattr(model.config, "pad_token_id", 151643)
        eoa_id = getattr(model.config, "eoa_token_id", 151845)

        # Query-valid mask (for attention): token exists if not PAD
        input_valid_mask = (tokens != pad_id)  # [B, T_full]

        state_in = torch.cat([pre_action.view(B, -1), cmd], dim=1)
        state_tok = model.state_projector(state_in).unsqueeze(1)  # [B,1,H]

        action_emb = model.action_expert.embed_tokens(tokens)
        action_emb = model.action_embed_projector(action_emb)
        h = torch.cat([state_tok, action_emb], dim=1)  # [B, 1+T_full, H]
        action_len_with_state = h.size(1)

        action_valid_with_state = torch.cat(
            [torch.ones(B, 1, dtype=torch.bool, device=device), input_valid_mask], dim=1
        )  # [B, 1 + T_full] (state + [boa,tokens])

        # If VLM is frozen, use cached VLM K/V for efficiency; otherwise run full shared forward without caches.
        if self.is_vlm_freeze:
            # Recompute caches per model; no grad when VLM is frozen
            if vlm_k_rope_cache is None or vlm_v_cache is None or vlm_seq_len is None:
                no_grad_flag = True
                vlm_k_rope_cache, vlm_v_cache, vlm_seq_len = model._precompute_vlm_kv(
                    vlm_input_ids=vlm_input_ids,
                    vlm_attention_mask=vlm_attention_mask,
                    vlm_position_ids=None,
                    no_grad=no_grad_flag,
                )

            combined_attention_mask_4d = Emu3Pi0.create_causal_style_attention_mask(
                vlm_seq_len,
                action_len_with_state,
                vlm_attention_mask,
                vlm_input_ids,
                B,
                device,
                h.dtype,
                action_is_causal=True,
                action_attention_mask_1d=action_valid_with_state,
            )
            action_attention_mask = combined_attention_mask_4d[:, :, vlm_seq_len:, :]

            use_gc = bool(getattr(model, "gradient_checkpointing", False) and self.training and allow_grad)
            for li, layer in enumerate(model.shared_layers):
                if use_gc:
                    h = model._gradient_checkpointing_func(
                        layer.forward_with_cache,
                        h,
                        action_attention_mask,
                        vlm_seq_len,
                        action_len_with_state,
                        B,
                        vlm_k_rope_cache[li],
                        vlm_v_cache[li],
                        action_valid_with_state,
                    )
                else:
                    h = layer.forward_with_cache(
                        h,
                        action_attention_mask=action_attention_mask,
                        vlm_seq_len=vlm_seq_len,
                        action_seq_len=action_len_with_state,
                        batch_size=B,
                        vlm_k_rope_cached=vlm_k_rope_cache[li],
                        vlm_v_cached=vlm_v_cache[li],
                        action_query_valid_1d=action_valid_with_state,
                    )
        else:
            # Non-frozen VLM: avoid precomputing caches; run joint shared layers with full mask
            S = vlm_input_ids.shape[1]
            current_vlm_h = model.vlm.model.embed_tokens(vlm_input_ids)
            vlm_position_ids = torch.arange(S, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

            combined_attention_mask_4d = Emu3Pi0.create_causal_style_attention_mask(
                S,
                action_len_with_state,
                vlm_attention_mask,
                vlm_input_ids,
                B,
                device,
                h.dtype,
                action_is_causal=True,
                action_attention_mask_1d=action_valid_with_state,
            )

            use_gc = bool(getattr(model, "gradient_checkpointing", False) and self.training and allow_grad)
            for layer in model.shared_layers:
                if use_gc:
                    current_vlm_h, h = model._gradient_checkpointing_func(
                        layer.__call__,
                        current_vlm_h,
                        h,
                        vlm_position_ids,
                        combined_attention_mask_4d,
                        S,
                        action_len_with_state,
                        B,
                    )
                else:
                    current_vlm_h, h = layer(
                        current_vlm_h,
                        h,
                        vlm_position_ids,
                        combined_attention_mask_4d,
                        S,
                        action_len_with_state,
                        B,
                    )
        h = model.action_expert.norm(h)
        logits = model.action_lm_head(h)  # [B, 1+T_full, V]

        # Restrict normalization to allowed action-token ids (plus EOA); mask others before softmax
        V = logits.size(-1)
        allow_vec = torch.full((V,), float("-inf"), device=logits.device, dtype=torch.float32)
        allow_ids = torch.as_tensor(self._allowed_token_ids, device=logits.device, dtype=torch.long)
        allow_vec[allow_ids] = 0.0
        masked_logits = logits[:, 1:, :].to(torch.float32) + allow_vec  # �?fp32 里做
        masked_logits = masked_logits.to(logits.dtype)  # 再回�?dtype

        logp_all = torch.log_softmax(masked_logits.to(torch.float32), dim=-1).to(masked_logits.dtype)

        # token左移一位，并在左侧补pad；目标为左移后的标签
        right_pad = torch.full((B, 1), pad_id, dtype=tokens.dtype, device=tokens.device)
        tokens = torch.cat([tokens[:, 1:], right_pad], dim=1)  # [B, T_full]
        # Target-valid mask: include EOA, exclude PAD (only non-PAD labels contribute)
        target_valid_mask = (tokens != pad_id)  # [B, T_full]
        logp_full = torch.gather(logp_all, dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)  # [B, T_full]
        # Avoid -inf on PAD targets impacting downstream math
        logp_full = torch.where(target_valid_mask, logp_full, torch.zeros_like(logp_full))
        logp_full = torch.nan_to_num(logp_full, neginf=0.0, posinf=0.0)

        # === Per-token entropy over allowed action tokens ===
        # 用 logp_all 直接算：H = -sum(p * logp)
        logp_for_entropy = logp_all.detach().to(torch.float32)  # 数值更稳
        p_all = logp_for_entropy.exp()  # [B, T_full, V]
        entropy_per_token = -(p_all * logp_for_entropy).sum(dim=-1)  # [B, T_full]
        # 只保留有效标签位置（与 loss 聚合一致），PAD 处置零
        entropy_per_token = torch.where(target_valid_mask, entropy_per_token, torch.zeros_like(entropy_per_token))
        entropy_per_token = torch.nan_to_num(entropy_per_token, nan=0.0, posinf=0.0, neginf=0.0)
        # 按序列做掩码平均，便于日志记录
        valid_counts = target_valid_mask.sum(dim=1).clamp_min(1)  # [B]
        mean_entropy = entropy_per_token.sum(dim=1) / valid_counts  # [B]

        return logp_full, target_valid_mask, mean_entropy

    # ---- forward: compute GRPO loss ----
    def forward(
            self,
            input_ids,
            vlm_input_ids: torch.LongTensor = None,
            vlm_attention_mask: Optional[torch.Tensor] = None,
            vlm_position_ids: Optional[torch.LongTensor] = None,
            pre_action: Optional[torch.Tensor] = None,
            cmd: Optional[torch.Tensor] = None,
            token=None,
            action_input_ids: Optional[torch.LongTensor] = None,  # unused in GRPO
            labels: Optional[torch.LongTensor] = None,  # unused in GRPO
            sample_time: Optional[int] = None,
            return_dict: Optional[bool] = None,
            **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        del vlm_position_ids  # not used; KV-cache uses auto positions
        return_dict = True if return_dict is None else return_dict

        tokens_list = [bytes(row.tolist()).hex() for row in token]

        if vlm_input_ids is None or pre_action is None or cmd is None:
            raise ValueError("vlm_input_ids, pre_action, cmd are required for GRPO forward")
        G = int(sample_time or self.grpo_sample_time)
        max_new_tokens = getattr(self.config, "max_action_tokens", 15)

        # 优化：如果VLM已冻结，预先计算KV缓存并复用
        vlm_k_rope_cache = None
        vlm_v_cache = None
        vlm_seq_len = None
        if self.is_vlm_freeze:
            rep = lambda x: x.repeat_interleave(G, dim=0) if x is not None else None
            vlm_ids_rep = rep(vlm_input_ids)
            attn_rep = rep(vlm_attention_mask) if vlm_attention_mask is not None else None
            pre_rep = rep(pre_action)
            cmd_rep = rep(cmd)
            vlm_k_rope_cache, vlm_v_cache, vlm_seq_len = self.model._precompute_vlm_kv(
                vlm_input_ids=vlm_ids_rep,
                vlm_attention_mask=attn_rep,
                vlm_position_ids=None,
                no_grad=True,
            )

        # 1) rollout variable-length FAST ids and decode to world traj
        tokens_fast, traj_world, tokens_model, policy_mask = self._rollout_action(
            vlm_input_ids, vlm_attention_mask, pre_action, cmd, G, max_new_tokens,
            vlm_k_rope_cache=vlm_k_rope_cache, vlm_v_cache=vlm_v_cache, vlm_seq_len=vlm_seq_len
        )

        # 3) rewards
        unique_tokens = set(tokens_list)
        metric_cache = {}
        for token in unique_tokens:
            path = self.metric_cache_loader.metric_cache_paths[token]
            with lzma.open(path, 'rb') as f:
                metric_cache[token] = pickle.load(f)
        tokens_rep = [tok for tok in tokens_list for _ in range(G)]
        rewards = self._compute_pdm_scores(traj_world, tokens_rep, metric_cache)  # [B*G]

        # 4) group advantages
        B = vlm_input_ids.size(0)
        rewards_matrix = rewards.view(B, G)
        mean_r = rewards_matrix.mean(dim=1, keepdim=True)
        std_r = rewards_matrix.std(dim=1, keepdim=True) + 1e-8
        advantages = ((rewards_matrix - mean_r) / std_r).reshape(-1).detach()

        # 5) current policy per-token logprobs via TF (recompute caches per model)
        rep = lambda x: x.repeat_interleave(G, dim=0) if x is not None else None
        vlm_ids_rep = rep(vlm_input_ids)
        attn_rep = rep(vlm_attention_mask) if vlm_attention_mask is not None else None
        pre_rep = rep(pre_action)
        cmd_rep = rep(cmd)
        logp_cur, mask_cur, mean_entropy = self.__count_token_logprobs(
            model=self.model,
            tokens=tokens_model,
            vlm_input_ids=vlm_ids_rep,
            vlm_attention_mask=attn_rep,
            pre_action=pre_rep,
            cmd=cmd_rep,
            allow_grad=True,
            vlm_k_rope_cache=vlm_k_rope_cache,
            vlm_v_cache=vlm_v_cache,
            vlm_seq_len=vlm_seq_len,
        )  # [N, T_full], [N, T_full]

        token_counts = mask_cur.sum(dim=1).clamp_min(1)  # [N]
        logp_per_seq = (logp_cur * mask_cur.to(logp_cur.dtype)).sum(dim=1) / token_counts
        policy_loss = -torch.mean(logp_per_seq * advantages)

        # 6) optional KL against reference policy
        kl_loss = torch.tensor(0.0, device=policy_loss.device, dtype=policy_loss.dtype)
        if self.kl_coeff and self.kl_coeff != 0.0 and self.ref_model is not None:
            # Use generated tokens (model vocab); recompute caches for each model
            rep = lambda x: x.repeat_interleave(G, dim=0) if x is not None else None
            vlm_ids_rep = rep(vlm_input_ids)
            attn_rep = rep(vlm_attention_mask) if vlm_attention_mask is not None else None
            pre_rep = rep(pre_action)
            cmd_rep = rep(cmd)
            kl_loss = self._compute_kl_loss(
                tokens_model, vlm_ids_rep, attn_rep, pre_rep, cmd_rep,
                policy_logp=logp_cur,
                policy_mask=mask_cur,
                vlm_k_rope_cache=vlm_k_rope_cache,
                vlm_v_cache=vlm_v_cache,
                vlm_seq_len=vlm_seq_len,
            )

        total = policy_loss + float(self.kl_coeff) * kl_loss

        # Prepare metrics for HF Trainer logging (Scheme A via Trainer.log)
        mean_r_scalar = float(mean_r.mean().detach().cpu()) if isinstance(mean_r, torch.Tensor) else float(mean_r)
        std_r_scalar = float(std_r.mean().detach().cpu()) if isinstance(std_r, torch.Tensor) else float(std_r)

        reward_max = float(rewards.max().detach().cpu()) if isinstance(rewards, torch.Tensor) else float(rewards)
        reward_min = float(rewards.min().detach().cpu()) if isinstance(rewards, torch.Tensor) else float(rewards)

        mean_entropy_scalar = float(mean_entropy.mean().detach().cpu()) if isinstance(mean_entropy, torch.Tensor) else float(mean_entropy)

        self._last_logs = {
            "policy_loss": float(policy_loss.detach().cpu()),
            "kl_loss": float(kl_loss.detach().cpu()) if self.kl_coeff else 0.0,
            "mean_r": mean_r_scalar,
            "std_r": std_r_scalar,
            "reward_max": reward_max,
            "reward_min": reward_min,
            "mean_entropy": mean_entropy_scalar,
        }

        if not return_dict:
            return (total,)

        return CausalLMOutputWithPast(loss=total, logits=None, past_key_values=None)

    @add_start_docstrings_to_model_forward(EMU3_INPUTS_DOCSTRING)
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None,
                                      **kwargs):
        """Prepare inputs for generation by delegating to VLM."""
        return self.vlm.prepare_inputs_for_generation(
            input_ids, past_key_values, attention_mask, inputs_embeds, **kwargs
        )

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        """Reorder cache for beam search."""
        return Emu3MoE._reorder_cache(past_key_values, beam_idx)


# ==============================
# Latent Action VQ-VAE Tokenizer
# ==============================
try:
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import lpips
except:
    pass

class LATVectorQuantizer(nn.Module):
    """
    Vector-quantizer with usage tracking and periodic code restart.
    - Tracks code usage counts and can randomly restart dead codes (usage < 1).
    - Maintains an internal step counter; every `restart_steps` steps, performs
      random restart on dead codes then resets usage counts.

    API compatible with the raw-image LAT caller:
      forward(z[B,N,D]) -> (z_q[B,N,D], indices[B,N], vq_loss)
    """

    def __init__(
        self,
        n_e: int,
        e_dim: int,
        beta: float = 0.25,
        code_restart: bool = True,
        restart_steps: int = 500,
    ):
        super().__init__()
        self.n_e = int(n_e)
        self.e_dim = int(e_dim)
        self.beta = float(beta)
        self.code_restart = bool(code_restart)
        self.restart_steps = int(restart_steps)

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        # Uniform init per provided reference style
        nn.init.uniform_(self.embedding.weight, -1.0 / self.n_e, 1.0 / self.n_e)

        # Usage buffer and step counter (non-persistent, not saved)
        self.register_buffer("usage", torch.zeros(self.n_e, dtype=torch.float32), persistent=False)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.long), persistent=False)

    @torch.no_grad()
    def update_usage(self, indices_flat: torch.Tensor) -> None:
        # indices_flat: [BN], long
        if indices_flat.numel() == 0:
            return
        # Efficient bincount update on the same device
        counts = torch.bincount(indices_flat, minlength=self.n_e).to(self.usage.dtype)
        if counts.device != self.usage.device:
            counts = counts.to(self.usage.device)
        self.usage.add_(counts)

    @torch.no_grad()
    def random_restart(self) -> None:
        if not self.code_restart:
            return
        dead = (self.usage < 1).nonzero(as_tuple=False).squeeze(1)
        if dead.numel() == 0:
            return
        # Sample random existing codes to copy from
        rand_idx = torch.randint(low=0, high=self.n_e, size=(dead.numel(),), device=self.embedding.weight.device)
        self.embedding.weight.data[dead] = self.embedding.weight.data[rand_idx]

    @torch.no_grad()
    def reset_usage(self) -> None:
        if self.usage is not None:
            self.usage.zero_()

    def forward(self, z: torch.Tensor):
        # z: [B, N, D]
        B, N, D = z.shape
        z_flat = z.reshape(-1, D)
        e_w = self.embedding.weight  # [K, D]

        # Squared Euclidean distance
        d = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2.0 * (z_flat @ e_w.t())
            + e_w.pow(2).sum(1).unsqueeze(0)
        )  # [BN, K]
        indices_flat = torch.argmin(d, dim=1)  # [BN]

        # Usage tracking & periodic restart ONLY during training
        # Avoid mutating state in eval/inference.
        if self.training and self.code_restart:
            with torch.no_grad():
                self.update_usage(indices_flat)
                # periodic restart
                self.step_count.add_(1)
                if self.restart_steps > 0 and (int(self.step_count.item()) % self.restart_steps == 0):
                    self.random_restart()
                    self.reset_usage()

        z_q = self.embedding(indices_flat).view(B, N, D)

        # VQ-VAE losses
        commit = F.mse_loss(z_q.detach(), z)
        codebk = F.mse_loss(z_q, z.detach())
        vq_loss = codebk + self.beta * commit

        # Straight-through estimator
        z_q = z + (z_q - z).detach()

        return z_q, indices_flat.view(B, N), vq_loss

    @torch.no_grad()
    def get_codebook_entry(self, indices: torch.Tensor, B: Optional[int] = None, N: Optional[int] = None) -> torch.Tensor:
        """
        Return quantized embeddings for given code indices without updating usage or losses.
        - indices: Long tensor of shape [B,N] or [N] or flat [BN].
        - If B and N are provided, output is reshaped to [B,N,D], else tries to infer from indices shape.
        """
        if indices.dtype != torch.long:
            indices = indices.long()
        flat = indices.view(-1)
        z = self.embedding(flat)  # [BN, D]
        if indices.ndim == 2:
            B_i, N_i = indices.shape
            return z.view(B_i, N_i, self.e_dim)
        if B is not None and N is not None:
            return z.view(B, N, self.e_dim)
        return z  # [BN, D]


class LATVectorQuantizerSplitHalf(nn.Module):
    """
    Same as LATVectorQuantizer, except:
    - First N/2 tokens can only use first half of codebook (0..K/2-1)
    - Last  N/2 tokens can only use second half of codebook (K/2..K-1)
    """

    def __init__(
        self,
        n_e: int,
        e_dim: int,
        beta: float = 0.25,
        code_restart: bool = True,
        restart_steps: int = 500,
    ):
        super().__init__()
        self.n_e = int(n_e)
        self.e_dim = int(e_dim)
        self.beta = float(beta)
        self.code_restart = bool(code_restart)
        self.restart_steps = int(restart_steps)

        assert self.n_e % 2 == 0, "n_e must be even for split codebooks."
        self.half_k = self.n_e // 2

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / self.n_e, 1.0 / self.n_e)

        self.register_buffer("usage", torch.zeros(self.n_e, dtype=torch.float32), persistent=False)
        self.register_buffer("step_count", torch.zeros((), dtype=torch.long), persistent=False)

    @torch.no_grad()
    def update_usage(self, indices_flat: torch.Tensor) -> None:
        if indices_flat.numel() == 0:
            return
        counts = torch.bincount(indices_flat, minlength=self.n_e).to(self.usage.dtype)
        if counts.device != self.usage.device:
            counts = counts.to(self.usage.device)
        self.usage.add_(counts)

    @torch.no_grad()
    def random_restart(self) -> None:
        if not self.code_restart:
            return
        dead = (self.usage < 1).nonzero(as_tuple=False).squeeze(1)
        if dead.numel() == 0:
            return

        # Split dead codes by half, restart within the same half only.
        dead0 = dead[dead < self.half_k]
        dead1 = dead[dead >= self.half_k]

        if dead0.numel() > 0:
            rand0 = torch.randint(
                low=0, high=self.half_k, size=(dead0.numel(),), device=self.embedding.weight.device
            )
            self.embedding.weight.data[dead0] = self.embedding.weight.data[rand0]

        if dead1.numel() > 0:
            rand1 = torch.randint(
                low=self.half_k, high=self.n_e, size=(dead1.numel(),), device=self.embedding.weight.device
            )
            self.embedding.weight.data[dead1] = self.embedding.weight.data[rand1]

    @torch.no_grad()
    def reset_usage(self) -> None:
        self.usage.zero_()

    def forward(self, z: torch.Tensor):
        # z: [B, N, D]
        B, N, D = z.shape
        assert N % 2 == 0, "N must be even for split token halves."
        N2 = N // 2

        e_w = self.embedding.weight  # [K, D]
        e0 = e_w[: self.half_k]      # [K/2, D]
        e1 = e_w[self.half_k :]      # [K/2, D]

        # -------- first half tokens -> first half codebook --------
        z0 = z[:, :N2, :].reshape(-1, D)  # [B*N/2, D]
        d0 = (
            z0.pow(2).sum(1, keepdim=True)
            - 2.0 * (z0 @ e0.t())
            + e0.pow(2).sum(1).unsqueeze(0)
        )  # [B*N/2, K/2]
        idx0 = torch.argmin(d0, dim=1)  # [B*N/2] in [0, K/2)

        # -------- second half tokens -> second half codebook --------
        z1 = z[:, N2:, :].reshape(-1, D)  # [B*N/2, D]
        d1 = (
            z1.pow(2).sum(1, keepdim=True)
            - 2.0 * (z1 @ e1.t())
            + e1.pow(2).sum(1).unsqueeze(0)
        )  # [B*N/2, K/2]
        idx1_local = torch.argmin(d1, dim=1)             # [B*N/2] in [0, K/2)
        idx1 = idx1_local + self.half_k                  # shift to [K/2, K)

        # Concatenate indices back to [B*N]
        indices_flat = torch.cat([idx0, idx1], dim=0)    # [B*N]

        # Usage tracking & periodic restart ONLY during training
        if self.training and self.code_restart:
            with torch.no_grad():
                self.update_usage(indices_flat)
                self.step_count.add_(1)
                if self.restart_steps > 0 and (int(self.step_count.item()) % self.restart_steps == 0):
                    self.random_restart()
                    self.reset_usage()

        # Quantize
        z_q0 = self.embedding(idx0).view(B, N2, D)
        z_q1 = self.embedding(idx1).view(B, N2, D)
        z_q = torch.cat([z_q0, z_q1], dim=1)  # [B, N, D]

        # VQ-VAE losses
        commit = F.mse_loss(z_q.detach(), z)
        codebk = F.mse_loss(z_q, z.detach())
        vq_loss = codebk + self.beta * commit

        # Straight-through estimator
        z_q = z + (z_q - z).detach()

        return z_q, indices_flat.view(B, N), vq_loss

    @torch.no_grad()
    def get_codebook_entry(
        self, indices: torch.Tensor, B: Optional[int] = None, N: Optional[int] = None
    ) -> torch.Tensor:
        if indices.dtype != torch.long:
            indices = indices.long()
        flat = indices.view(-1)
        z = self.embedding(flat)  # [BN, D]
        if indices.ndim == 2:
            B_i, N_i = indices.shape
            return z.view(B_i, N_i, self.e_dim)
        if B is not None and N is not None:
            return z.view(B, N, self.e_dim)
        return z


class BEVAuxHead(nn.Module):
    """
    Lightweight BEV decoder head that conditions on current BEV map and LAT z_q,
    and predicts the future BEV map with CE loss.
    """

    def __init__(self, bev_config: Emu3Config, z_input_dim: int, z_num_tokens: int):
        super().__init__()
        hidden = bev_config.hidden_size
        self.encoder_stride = int(getattr(bev_config, "encoder_stride", 16))
        self.num_bev_classes = int(getattr(bev_config, "bev_num_classes", 7))
        self.num_latent_tokens = int(z_num_tokens)
        self.z_input_dim = int(z_input_dim)

        self.decoder_patch_embed = nn.Conv2d(
            in_channels=self.num_bev_classes,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )

        self.z_proj = nn.Linear(self.z_input_dim, hidden)
        self.decoder_query_pool = nn.Linear(self.num_latent_tokens * hidden, hidden)

        lat_num_decoder_layers = int(getattr(bev_config, "lat_num_decoder_layers", 4))
        self.decoder_layers = nn.ModuleList([
            Emu3EncoderLayer(bev_config, i) for i in range(lat_num_decoder_layers)
        ])

        self.pixel_decoder = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden,
                out_channels=self.encoder_stride ** 2 * self.num_bev_classes,
                kernel_size=1,
            ),
            nn.PixelShuffle(self.encoder_stride),
        )
        with torch.no_grad():
            w = self.pixel_decoder[0].weight
            std = float(getattr(bev_config, "initializer_range", 0.02))
            w_fp32 = w.detach().to(torch.float32)
            try:
                nn.init.trunc_normal_(w_fp32, mean=0.0, std=std)
            except TypeError:
                nn.init.trunc_normal_(w_fp32, 0.0, std)
            w.copy_(w_fp32.to(w.dtype))
            if self.pixel_decoder[0].bias is not None:
                nn.init.zeros_(self.pixel_decoder[0].bias)

    def _one_hot(self, bev_map: torch.Tensor) -> torch.Tensor:
        if bev_map.dim() != 3:
            raise ValueError(f"Expected BEV map of shape [B, H, W], got {bev_map.shape}")
        oh = F.one_hot(bev_map.long(), num_classes=self.num_bev_classes)  # [B, H, W, C]
        return oh.permute(0, 3, 1, 2).float()  # [B, C, H, W]

    def _patchify(self, pixel_values: torch.Tensor, patch_module: nn.Module) -> Tuple[torch.Tensor, int, int]:
        feat = patch_module(pixel_values)  # [B, D, H_p, W_p]
        B, D, H_p, W_p = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # [B, L, D]
        return tokens, H_p, W_p

    def _run_transformer(self, x: torch.Tensor, layers: nn.ModuleList) -> torch.Tensor:
        B, S, _ = x.shape
        pos = torch.arange(S, device=x.device, dtype=torch.long).view(1, -1).expand(B, -1)
        h = x
        for layer in layers:
            h = layer(h, attention_mask=None, position_ids=pos, output_attentions=False, use_cache=False)[0]
        return h

    def forward(self, bev_cur_map: torch.Tensor, z_q: torch.Tensor, bev_fut_map: Optional[torch.Tensor] = None):
        # bev_cur_map: [B, H, W]; z_q: [B, Q, C_z]
        cur_one_hot = self._one_hot(bev_cur_map)
        cur_tokens, H_p, W_p = self._patchify(cur_one_hot, self.decoder_patch_embed)  # [B, L, D]

        B, L, D = cur_tokens.shape
        z_proj = self.z_proj(z_q)  # [B, Q, D]
        pooled = self.decoder_query_pool(z_proj.reshape(B, -1))  # [B, D]
        add_feat = pooled.unsqueeze(1).expand(B, L, D)  # [B, L, D]
        dec_in = cur_tokens + add_feat

        dec_out = self._run_transformer(dec_in, self.decoder_layers)  # [B, L, D]
        feat_2d = dec_out.transpose(1, 2).reshape(B, D, H_p, W_p)
        bev_logits = self.pixel_decoder(feat_2d)  # [B, num_classes, H, W]

        ce_loss = None
        if bev_fut_map is not None:
            ce_loss = F.cross_entropy(bev_logits, bev_fut_map.long())
        return bev_logits, ce_loss


class Emu3LatentActionTokenizer_raw_image_based(Emu3PreTrainedModel):
    _keys_to_ignore_on_save = [
        "loss_fn_lpips", "loss_fn_lpips.*",
    ]
    """
    Raw-image-based latent action VQ-VAE Tokenizer.

    - Inputs: `img_cur_raw` (o_t), `img_fut_raw` (o_{t+1}) as pixels [B, C, H, W].
    - Patchify both with stride=encoder_stride (default 16) to tokens [B, L, D].
    - Append `num_latent_tokens` learnable encoder queries => [B, 2L+Q, D].
    - Run several Emu3EncoderLayer (bidirectional attention) and extract the encoded queries.
    - Vector-quantize queries to latent action tokens.
    - Decoder: patchify o_t to [B, L, D], add pooled VQ feature via MLP, run Emu3EncoderLayer stack, then
      Conv1x1 + PixelShuffle to reconstruct pixels.

    Loss is intentionally left blank as requested.
    """

    def __init__(self, config: Emu3Config, is_eval = False, bev_aux_config: Optional[Emu3Config] = None):
        super().__init__(config)
        self.config = config
        self.is_eval = is_eval

        hidden = config.hidden_size
        self.encoder_stride = int(getattr(config, "encoder_stride", 16))
        self.num_channels = int(getattr(config, "num_channels", 3))

        self.num_latent_tokens = int(getattr(config, "lat_num_tokens", 8))
        self.use_ego_num = int(getattr(config, "use_ego_num", 6))
        self.vq_codebook_size = int(getattr(config, "lat_codebook_size", 128))

        self.lat_num_encoder_layers = int(getattr(config, "lat_num_encoder_layers", 8))
        self.lat_num_decoder_layers = int(getattr(config, "lat_num_decoder_layers", 12))

        self.vq_embed_dim = int(getattr(config, "lat_vq_embed_dim", 32))
        self.vq_beta = float(getattr(config, "lat_commitment_cost", 0.25))
        # Loss weights (Moto-like)
        self.commit_loss_w = float(getattr(config, "commit_loss_w", 1.0))
        self.recon_loss_w = float(getattr(config, "recon_loss_w", 1.0))
        self.perceptual_loss_w = float(getattr(config, "perceptual_loss_w", 1.0))

        # Aux head for future action prediction (no state)
        self.action_dim = int(getattr(config, "action_dim", 3))
        self.aux_fut_action_len = int(getattr(config, "aux_fut_action_len", 2))
        # weight for aux action loss (0.0 disables)
        self.aux_action_loss_w = float(getattr(config, "aux_action_loss_w", 1.0))
        self.use_abs_fut_action = bool(getattr(config, "use_abs_fut_action", False))
        if self.aux_action_loss_w > 0.0:
            if self.use_abs_fut_action:
                self.aux_action_head = nn.Sequential(
                    nn.Linear(self.vq_embed_dim * self.use_ego_num, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, self.action_dim),
                )
            else:
                self.aux_action_head = nn.Sequential(
                    nn.Linear(self.vq_embed_dim * self.use_ego_num, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, self.aux_fut_action_len * self.action_dim),
                )

        # LPIPS loss for reconstruction — keep it UNREGISTERED
        if not self.is_eval:
            lpips_model = lpips.LPIPS(net='vgg').eval()
            for p in lpips_model.parameters():
                p.requires_grad_(False)

            object.__setattr__(self, "_lpips", lpips_model)  # not registered as a submodule

        # Gradient checkpointing flag for HF Trainer
        self.gradient_checkpointing = False

        # Optional BEV aux head
        self.bev_aux_head = None
        self.aux_bev_loss_w = 0.0
        if bev_aux_config is not None:
            self.bev_aux_head = BEVAuxHead(
                bev_aux_config,
                z_input_dim=self.vq_embed_dim,
                z_num_tokens=self.num_latent_tokens,
            )
            self.aux_bev_loss_w = float(getattr(bev_aux_config, "aux_bev_loss_w", 0.1))

        # Patchify raw pixels -> tokens [B, L, D]
        # Use separate modules for encoder and decoder patch embeddings.
        self.encoder_patch_embed = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )
        self.decoder_patch_embed = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )

        # Learnable encoder queries
        self.encoder_queries = nn.Parameter(torch.randn(self.num_latent_tokens, hidden) * 0.02)

        # Encoder transformer (bidirectional)
        self.encoder_layers = nn.ModuleList([
            Emu3EncoderLayer(config, i) for i in range(self.lat_num_encoder_layers)
        ])

        # VQ bottleneck: down/up resamplers + codebook
        self.vq_down_resampler = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.vq_embed_dim),
        )
        self.vector_quantizer = LATVectorQuantizerSplitHalf(
            n_e=self.vq_codebook_size, e_dim=self.vq_embed_dim, beta=self.vq_beta
        )
        self.vq_up_resampler = nn.Sequential(
            nn.Linear(self.vq_embed_dim, self.vq_embed_dim),
            nn.SiLU(),
            nn.Linear(self.vq_embed_dim, hidden),
        )

        # Decoder: fuse VQ feature (pooled) into o_t tokens, then transformer
        self.decoder_query_pool = nn.Linear(self.num_latent_tokens * hidden, hidden)
        self.decoder_layers = nn.ModuleList([
            Emu3EncoderLayer(config, i) for i in range(self.lat_num_decoder_layers)
        ])

        # Pixel decoder: Conv1x1 -> PixelShuffle(stride)
        self.pixel_decoder = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden,
                out_channels=self.encoder_stride ** 2 * self.num_channels,
                kernel_size=1,
            ),
            nn.PixelShuffle(self.encoder_stride),
        )
        # Initialize conv with trunc_normal as requested (avoid chaining on return value)
        with torch.no_grad():
            w = self.pixel_decoder[0].weight
            std = float(getattr(self.config, "initializer_range", 0.02))
            # Initialize in fp32 then copy back to original dtype for stability
            w_fp32 = w.detach().to(torch.float32)
            try:
                nn.init.trunc_normal_(w_fp32, mean=0.0, std=std)
            except TypeError:
                nn.init.trunc_normal_(w_fp32, 0.0, std)
            w.copy_(w_fp32.to(w.dtype))
            if self.pixel_decoder[0].bias is not None:
                nn.init.zeros_(self.pixel_decoder[0].bias)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _patchify(self, pixel_values: torch.Tensor, patch_module: nn.Module) -> Tuple[torch.Tensor, int, int]:
        feat = patch_module(pixel_values)  # [B, D, H_p, W_p]
        B, D, H_p, W_p = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # [B, L, D]
        return tokens, H_p, W_p

    def _run_transformer(self, x: torch.Tensor, layers: nn.ModuleList) -> torch.Tensor:
        # x: [B, S, D]
        B, S, _ = x.shape
        pos = torch.arange(S, device=x.device, dtype=torch.long).view(1, -1).expand(B, -1)
        h = x
        for layer in layers:
            if getattr(self, "gradient_checkpointing", False) and self.training:
                out = self._gradient_checkpointing_func(
                    layer.__call__,
                    h,
                    None,  # attention_mask
                    pos,
                    None,  # past_key_value
                    False, # output_attentions
                    False, # use_cache
                )
                h = out[0]
            else:
                h = layer(h, attention_mask=None, position_ids=pos, output_attentions=False, use_cache=False)[0]
        return h

    @add_start_docstrings_to_model_forward("Emu3LatentActionTokenizer_raw_pixel forward")
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class="Emu3Config")
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        img_cur_raw: torch.Tensor = None,
        img_fut_raw: torch.Tensor = None,
        bev_cur_map: Optional[torch.Tensor] = None,
        bev_fut_map: Optional[torch.Tensor] = None,
        fut_action: Optional[torch.Tensor] = None,
        abs_fut_action: Optional[torch.Tensor] = None,
        pre_action: Optional[torch.Tensor] = None,
        cmd: Optional[torch.Tensor] = None,
        token: Optional[torch.Tensor] = None,
        # Generic
        attention_mask: Optional[torch.Tensor] = None,  # unused
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,  # unused; we build labels internally
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        r"""
        Returns:
            CausalLMOutputWithPast with fields:
              - loss: total loss
        """
        # 1) Patchify both frames for encoder
        H_orig, W_orig = img_fut_raw.shape[-2:]
        cur_tokens_enc, H_p, W_p = self._patchify(img_cur_raw, self.encoder_patch_embed)
        fut_tokens_enc, H2, W2 = self._patchify(img_fut_raw, self.encoder_patch_embed)
        if (H_p != H2) or (W_p != W2):
            raise ValueError("img_cur_raw and img_fut_raw produce different patch grids")
        B, L, D = cur_tokens_enc.shape

        # 2) Build encoder input: [cur, fut, queries]
        queries = self.encoder_queries.unsqueeze(0).expand(B, -1, -1)  # [B, Q, D]
        enc_in = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)   # [B, 2L+Q, D]

        # 3) Transformer encoder (bidirectional)
        enc_out = self._run_transformer(enc_in, self.encoder_layers)   # [B, 2L+Q, D]
        q_start = 2 * L
        q_end = q_start + self.num_latent_tokens
        enc_q = enc_out[:, q_start:q_end, :]                            # [B, Q, D]

        # 4) VQ bottleneck
        z = self.vq_down_resampler(enc_q)                                # [B, Q, C_vq]
        z_q, indices, vq_loss = self.vector_quantizer(z)                 # [B, Q, C_vq], [B, Q], scalar
        z_up = self.vq_up_resampler(z_q)                                 # [B, Q, D]

        # Aux action prediction from z_q (nostate)
        aux_action_loss = None
        if self.aux_action_loss_w > 0.0 and fut_action is not None:
            # z_q取前self.use_env_num个
            z_q_ego = z_q[:, :self.use_ego_num]  # [B, self.use_ego_num, C_vq]
            z_flat = z_q_ego.reshape(B, -1)  # [B, self.use_ego_num*C_vq]
            aux_pred = self.aux_action_head(z_flat)  # [B, L*f]
            if self.use_abs_fut_action:
                target = abs_fut_action.view(B, -1).to(aux_pred.dtype).to(aux_pred.device)
            else:
                target = fut_action.view(B, -1).to(aux_pred.dtype).to(aux_pred.device)
            aux_action_loss = F.mse_loss(aux_pred, target)

        # 5) Decoder fusion: use decoder patchify on img_cur_raw
        img_cur_for_dec = img_cur_raw
        cur_tokens_dec, Hd_p, Wd_p = self._patchify(img_cur_for_dec, self.decoder_patch_embed)  # [B, L, D]
        if (Hd_p != H_p) or (Wd_p != W_p):
            raise ValueError("Decoder patch grid mismatch with encoder grid")
        pooled = self.decoder_query_pool(z_up.reshape(B, -1))            # [B, D]
        add_feat = pooled.unsqueeze(1).expand(B, L, D)                   # [B, L, D]
        dec_in = cur_tokens_dec + add_feat                               # [B, L, D]

        # 6) Transformer decoder (bidirectional encoder-style)
        dec_out = self._run_transformer(dec_in, self.decoder_layers)    # [B, L, D]

        # 7) Unpatchify via Conv1x1 + PixelShuffle
        feat_2d = dec_out.transpose(1, 2).reshape(B, D, H_p, W_p)        # [B, D, H_p, W_p]
        recons = self.pixel_decoder(feat_2d)                          # [B, C, H_pad, W_pad]

        # Losses
        recon_loss = F.mse_loss(recons, img_fut_raw)

        if self.perceptual_loss_w > 0.0:
            lp = getattr(self, "_lpips", None)
            if lp is not None:
                # ensure device/dtype compatibility
                lp = lp.to(recons.device)
                perceptual_loss = lp(img_fut_raw.float(), recons.float()).mean().to(recon_loss.dtype)
            else:
                perceptual_loss = torch.zeros_like(recon_loss)
        else:
            perceptual_loss = torch.zeros_like(recon_loss)

        total_loss = (
            self.commit_loss_w * vq_loss
            + self.recon_loss_w * recon_loss
            + self.perceptual_loss_w * perceptual_loss
        )
        if aux_action_loss is not None:
            total_loss = total_loss + self.aux_action_loss_w * aux_action_loss

        # Add BEV aux head loss
        aux_bev_loss = None
        if self.bev_aux_head is not None and bev_cur_map is not None and bev_fut_map is not None:
            _, bev_ce = self.bev_aux_head(bev_cur_map, z_q, bev_fut_map)
            if bev_ce is not None:
                aux_bev_loss = bev_ce
                total_loss = total_loss + self.aux_bev_loss_w * aux_bev_loss

        # Active code usage in the batch
        vq_active_code_num = torch.tensor(torch.unique(indices).shape[0]).float().to(total_loss.device)

        # Logs for Trainer (float scalars)
        try:
            self._last_logs = {
                "total_loss": float(total_loss.detach().cpu()),
                "recon_loss": float(recon_loss.detach().cpu()),
                "perceptual_loss": float(perceptual_loss.detach().cpu()),
                "vq_loss": float(vq_loss.detach().cpu()),
                "vq_active_code_num": float(vq_active_code_num.detach().cpu()),
                **({"aux_action_loss": float(aux_action_loss.detach().cpu())} if aux_action_loss is not None else {}),
                **({"aux_bev_loss": float(aux_bev_loss.detach().cpu())} if aux_bev_loss is not None else {}),
            }
        except Exception:
            self._last_logs = {
                "total_loss": total_loss.detach().item() if isinstance(total_loss, torch.Tensor) else float(total_loss),
                "recon_loss": recon_loss.detach().item() if isinstance(recon_loss, torch.Tensor) else float(recon_loss),
                "perceptual_loss": perceptual_loss.detach().item() if isinstance(perceptual_loss, torch.Tensor) else float(perceptual_loss),
                "vq_loss": vq_loss.detach().item() if isinstance(vq_loss, torch.Tensor) else float(vq_loss),
                "vq_active_code_num": float(vq_active_code_num),
                **({"aux_action_loss": aux_action_loss.detach().item()} if isinstance(aux_action_loss, torch.Tensor) else {}),
                **({"aux_bev_loss": aux_bev_loss.detach().item()} if isinstance(aux_bev_loss, torch.Tensor) else {}),
            }

        return CausalLMOutputWithPast(loss=total_loss, logits=None, past_key_values=None)

    # ---------------- HF generate 需要的接口 ----------------
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[dict] = None, **kwargs):
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self, **kwargs):
        super().gradient_checkpointing_disable()
        self.gradient_checkpointing = False


class Emu3LatentActionTokenizer_bev_based(Emu3PreTrainedModel):
    """
    BEV segmentation variant of the latent action tokenizer.
    - Inputs: `bev_cur_map` (timestep t) and `bev_fut_map` (t + offset) with integer classes.
    - Encodes one-hot BEV maps, vector-quantizes query tokens, and decodes logits for the future map.
    - Reconstruction loss is cross-entropy over segmentation classes.
    """

    def __init__(self, config: Emu3Config, is_eval: bool = False):
        super().__init__(config)
        self.config = config
        self.is_eval = is_eval

        hidden = config.hidden_size
        self.encoder_stride = int(getattr(config, "encoder_stride", 16))
        self.num_bev_classes = int(getattr(config, "bev_num_classes", 7))
        # use class channels for input embedding
        self.input_channels = int(getattr(config, "bev_input_channels", self.num_bev_classes))

        self.num_latent_tokens = int(getattr(config, "lat_num_tokens", 4))
        self.vq_codebook_size = int(getattr(config, "lat_codebook_size", 128))

        self.lat_num_encoder_layers = int(getattr(config, "lat_num_encoder_layers", 4))
        self.lat_num_decoder_layers = int(getattr(config, "lat_num_decoder_layers", 8))

        self.vq_embed_dim = int(getattr(config, "lat_vq_embed_dim", 32))
        self.vq_beta = float(getattr(config, "lat_commitment_cost", 0.25))
        self.commit_loss_w = float(getattr(config, "commit_loss_w", 1.0))
        self.recon_loss_w = float(getattr(config, "recon_loss_w", 1.0))

        # Gradient checkpointing flag for HF Trainer
        self.gradient_checkpointing = False

        # Patchify BEV maps (one-hot channels) -> tokens [B, L, D]
        self.encoder_patch_embed = nn.Conv2d(
            in_channels=self.input_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )
        self.decoder_patch_embed = nn.Conv2d(
            in_channels=self.input_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )

        # Learnable encoder queries
        self.encoder_queries = nn.Parameter(torch.randn(self.num_latent_tokens, hidden) * 0.02)

        # Encoder transformer (bidirectional)
        self.encoder_layers = nn.ModuleList([
            Emu3EncoderLayer(config, i) for i in range(self.lat_num_encoder_layers)
        ])

        # VQ bottleneck: down/up resamplers + codebook
        self.vq_down_resampler = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.vq_embed_dim),
        )
        self.vector_quantizer = LATVectorQuantizer(
            n_e=self.vq_codebook_size, e_dim=self.vq_embed_dim, beta=self.vq_beta
        )
        self.vq_up_resampler = nn.Sequential(
            nn.Linear(self.vq_embed_dim, self.vq_embed_dim),
            nn.SiLU(),
            nn.Linear(self.vq_embed_dim, hidden),
        )

        # Decoder: fuse pooled VQ feature into current BEV tokens, then transformer
        self.decoder_query_pool = nn.Linear(self.num_latent_tokens * hidden, hidden)
        self.decoder_layers = nn.ModuleList([
            Emu3EncoderLayer(config, i) for i in range(self.lat_num_decoder_layers)
        ])

        # Pixel decoder: Conv1x1 -> PixelShuffle(stride) to output per-class logits
        self.pixel_decoder = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden,
                out_channels=self.encoder_stride ** 2 * self.num_bev_classes,
                kernel_size=1,
            ),
            nn.PixelShuffle(self.encoder_stride),
        )
        with torch.no_grad():
            w = self.pixel_decoder[0].weight
            std = float(getattr(self.config, "initializer_range", 0.02))
            w_fp32 = w.detach().to(torch.float32)
            try:
                nn.init.trunc_normal_(w_fp32, mean=0.0, std=std)
            except TypeError:
                nn.init.trunc_normal_(w_fp32, 0.0, std)
            w.copy_(w_fp32.to(w.dtype))
            if self.pixel_decoder[0].bias is not None:
                nn.init.zeros_(self.pixel_decoder[0].bias)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _patchify(self, pixel_values: torch.Tensor, patch_module: nn.Module) -> Tuple[torch.Tensor, int, int]:
        feat = patch_module(pixel_values)  # [B, D, H_p, W_p]
        B, D, H_p, W_p = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # [B, L, D]
        return tokens, H_p, W_p

    def _run_transformer(self, x: torch.Tensor, layers: nn.ModuleList) -> torch.Tensor:
        B, S, _ = x.shape
        pos = torch.arange(S, device=x.device, dtype=torch.long).view(1, -1).expand(B, -1)
        h = x
        for layer in layers:
            if getattr(self, "gradient_checkpointing", False) and self.training:
                out = self._gradient_checkpointing_func(
                    layer.__call__,
                    h,
                    None,
                    pos,
                    None,
                    False,
                    False,
                )
                h = out[0]
            else:
                h = layer(h, attention_mask=None, position_ids=pos, output_attentions=False, use_cache=False)[0]
        return h

    def _one_hot(self, bev_map: torch.Tensor) -> torch.Tensor:
        if bev_map.dim() != 3:
            raise ValueError(f"Expected BEV map of shape [B, H, W], got {bev_map.shape}")
        oh = F.one_hot(bev_map.long(), num_classes=self.num_bev_classes)  # [B, H, W, C]
        return oh.permute(0, 3, 1, 2).float()  # [B, C, H, W]

    @add_start_docstrings_to_model_forward("Emu3LatentActionTokenizer_bev forward")
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class="Emu3Config")
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        bev_cur_map: torch.Tensor = None,
        bev_fut_map: torch.Tensor = None,
        token: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,  # unused
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,  # unused
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        r"""
        Returns:
            CausalLMOutputWithPast with fields:
              - loss: total loss
        """
        if bev_cur_map is None or bev_fut_map is None:
            raise ValueError("bev_cur_map and bev_fut_map are required for BEV LAT training.")

        # Convert BEV maps to one-hot channels for encoder/decoder
        cur_one_hot = self._one_hot(bev_cur_map)  # [B, C, H, W]
        fut_one_hot = self._one_hot(bev_fut_map)  # [B, C, H, W]

        # Patchify both frames for encoder
        cur_tokens_enc, H_p, W_p = self._patchify(cur_one_hot, self.encoder_patch_embed)
        fut_tokens_enc, H2, W2 = self._patchify(fut_one_hot, self.encoder_patch_embed)
        if (H_p != H2) or (W_p != W2):
            raise ValueError("bev_cur_map and bev_fut_map produce different patch grids")
        B, L, D = cur_tokens_enc.shape

        # Build encoder input: [cur, fut, queries]
        queries = self.encoder_queries.unsqueeze(0).expand(B, -1, -1)  # [B, Q, D]
        enc_in = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)  # [B, 2L+Q, D]

        # Transformer encoder
        enc_out = self._run_transformer(enc_in, self.encoder_layers)  # [B, 2L+Q, D]
        q_start = 2 * L
        q_end = q_start + self.num_latent_tokens
        enc_q = enc_out[:, q_start:q_end, :]  # [B, Q, D]

        # VQ bottleneck
        z = self.vq_down_resampler(enc_q)  # [B, Q, C_vq]
        z_q, indices, vq_loss = self.vector_quantizer(z)  # [B, Q, C_vq], [B, Q], scalar
        z_up = self.vq_up_resampler(z_q)  # [B, Q, D]

        # Decoder fusion on current BEV
        cur_tokens_dec, Hd_p, Wd_p = self._patchify(cur_one_hot, self.decoder_patch_embed)  # [B, L, D]
        if (Hd_p != H_p) or (Wd_p != W_p):
            raise ValueError("Decoder patch grid mismatch with encoder grid")
        pooled = self.decoder_query_pool(z_up.reshape(B, -1))  # [B, D]
        add_feat = pooled.unsqueeze(1).expand(B, L, D)  # [B, L, D]
        dec_in = cur_tokens_dec + add_feat  # [B, L, D]

        dec_out = self._run_transformer(dec_in, self.decoder_layers)  # [B, L, D]

        # Upsample to BEV logits
        feat_2d = dec_out.transpose(1, 2).reshape(B, D, H_p, W_p)  # [B, D, H_p, W_p]
        bev_logits = self.pixel_decoder(feat_2d)  # [B, num_classes, H, W]

        # Cross-entropy reconstruction loss
        ce_loss = F.cross_entropy(bev_logits, bev_fut_map.long())
        total_loss = self.commit_loss_w * vq_loss + self.recon_loss_w * ce_loss

        vq_active_code_num = torch.tensor(torch.unique(indices).shape[0]).float().to(total_loss.device)

        try:
            self._last_logs = {
                "total_loss": float(total_loss.detach().cpu()),
                "ce_loss": float(ce_loss.detach().cpu()),
                "vq_loss": float(vq_loss.detach().cpu()),
                "vq_active_code_num": float(vq_active_code_num.detach().cpu()),
            }
        except Exception:
            self._last_logs = {
                "total_loss": total_loss.detach().item() if isinstance(total_loss, torch.Tensor) else float(total_loss),
                "ce_loss": ce_loss.detach().item() if isinstance(ce_loss, torch.Tensor) else float(ce_loss),
                "vq_loss": vq_loss.detach().item() if isinstance(vq_loss, torch.Tensor) else float(vq_loss),
                "vq_active_code_num": float(vq_active_code_num),
            }

        return CausalLMOutputWithPast(loss=total_loss, logits=bev_logits, past_key_values=None)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[dict] = None, **kwargs):
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self, **kwargs):
        super().gradient_checkpointing_disable()
        self.gradient_checkpointing = False


# ---------------- Video LAT (O_t -> O_{t+1..t+T}) ----------------

class Emu3SpatioTemporalEncoderLayer(nn.Module):
    def __init__(self, config: Emu3Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(config.attention_dropout)
        self.spatial_attn = Emu3SdpaAttention(config=config, layer_idx=layer_idx)
        self.spatial_attn.is_causal = False
        self.temporal_attn = Emu3SdpaAttention(config=config, layer_idx=layer_idx)
        self.temporal_attn.is_causal = False
        self.mlp = Emu3MLP(config)
        self.norm_spatial = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_temporal = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_ff = Emu3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t_len, s_len, _ = x.shape

        # Spatial attention inside each timestep
        x_spatial = x.reshape(bsz * t_len, s_len, -1)
        pos_spatial = torch.arange(s_len, device=x.device, dtype=torch.long).view(1, -1).expand(bsz * t_len, -1)
        x_ = self.norm_spatial(x_spatial)
        x_, _, _ = self.spatial_attn(
            hidden_states=x_,
            attention_mask=None,
            position_ids=pos_spatial,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
        )
        x_spatial = x_spatial + self.dropout(x_)
        x = x_spatial.reshape(bsz, t_len, s_len, -1)

        # Temporal attention across timesteps per spatial position
        x_temporal = x.permute(0, 2, 1, 3).reshape(bsz * s_len, t_len, -1)
        pos_temporal = torch.arange(t_len, device=x.device, dtype=torch.long).view(1, -1).expand(bsz * s_len, -1)
        x_ = self.norm_temporal(x_temporal)
        x_, _, _ = self.temporal_attn(
            hidden_states=x_,
            attention_mask=None,
            position_ids=pos_temporal,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
        )
        x_temporal = x_temporal + self.dropout(x_)
        x = x_temporal.reshape(bsz, s_len, t_len, -1).permute(0, 2, 1, 3)

        # Feedforward
        x_ = self.norm_ff(x)
        x_ = self.mlp(x_)
        x = x + self.dropout(x_)
        return x


class Emu3LatentActionTokenizer_raw_video_based(Emu3PreTrainedModel):
    _keys_to_ignore_on_save = [
        "loss_fn_lpips", "loss_fn_lpips.*",
    ]
    """
    Spatio-temporal LAT that encodes o_t plus a horizon of future frames o_{t+k}, k=1..T.
    - All frames (current + future) are patchified in one pass and reshaped to [B, T+1, L, D].
    - Each timestep gets its own learnable queries (current and future), future queries add temporal pos embed.
    - Spatio-temporal encoder mixes spatial+temporal contexts, queries are vector-quantized as z_{t+k}.
    - Decoder concatenates o_t tokens with per-k quantized queries to predict each future frame.
    """

    def __init__(self, config: Emu3Config, is_eval: bool = False):
        super().__init__(config)
        self.config = config
        self.is_eval = is_eval

        hidden = config.hidden_size
        self.encoder_stride = int(getattr(config, "encoder_stride", 16))
        self.num_channels = int(getattr(config, "num_channels", 3))

        self.num_latent_tokens = int(getattr(config, "lat_num_tokens", 4))
        self.lat_num_encoder_layers = int(getattr(config, "lat_num_encoder_layers", 8))
        self.lat_num_decoder_layers = int(getattr(config, "lat_num_decoder_layers", 12))

        self.vq_embed_dim = int(getattr(config, "lat_vq_embed_dim", 32))
        self.vq_codebook_size = int(getattr(config, "lat_codebook_size", 32))
        self.vq_beta = float(getattr(config, "lat_commitment_cost", 0.25))
        # Loss weights
        self.commit_loss_w = float(getattr(config, "commit_loss_w", 1.0))
        self.recon_loss_w = float(getattr(config, "recon_loss_w", 1.0))
        self.perceptual_loss_w = float(getattr(config, "perceptual_loss_w", 1.0))

        # Aux head for future action prediction (absolute deltas)
        self.action_dim = int(getattr(config, "action_dim", 3))
        self.future_T = int(getattr(config, "lat_future_T", 4))
        self.aux_action_loss_w = float(getattr(config, "aux_action_loss_w", 0.01))

        # LPIPS loss
        if not self.is_eval:
            lpips_model = lpips.LPIPS(net='vgg').eval()
            for p in lpips_model.parameters():
                p.requires_grad_(False)
            object.__setattr__(self, "_lpips", lpips_model)  # not registered as a submodule

        self.gradient_checkpointing = False

        # Patchify raw pixels -> tokens [B, L, D]
        self.encoder_patch_embed = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )
        self.decoder_patch_embed = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )

        # Learnable encoder queries
        self.current_encoder_query = nn.Parameter(torch.randn(self.num_latent_tokens, hidden) * 0.02)
        # Per-timestep learnable queries for future steps
        self.future_encoder_query = nn.Parameter(torch.randn(self.future_T, self.num_latent_tokens, hidden) * 0.02)
        self.future_pos_embedding = nn.Parameter(torch.zeros(self.future_T, hidden))

        # Spatio-temporal encoder (bidirectional)
        self.video_encoder_layers = nn.ModuleList([
            Emu3SpatioTemporalEncoderLayer(config, i) for i in range(self.lat_num_encoder_layers)
        ])

        # VQ bottleneck: down/up resamplers + codebook
        self.vq_down_resampler = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.vq_embed_dim),
        )
        self.vector_quantizer = LATVectorQuantizer(
            n_e=self.vq_codebook_size, e_dim=self.vq_embed_dim, beta=self.vq_beta
        )
        self.vq_up_resampler = nn.Sequential(
            nn.Linear(self.vq_embed_dim, self.vq_embed_dim),
            nn.SiLU(),
            nn.Linear(self.vq_embed_dim, hidden),
        )

        # Decoder transformer
        self.video_decoder_layers = nn.ModuleList([
            Emu3EncoderLayer(config, i) for i in range(self.lat_num_decoder_layers)
        ])

        # Pixel decoder: Conv1x1 -> PixelShuffle(stride)
        self.pixel_decoder = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden,
                out_channels=self.encoder_stride ** 2 * self.num_channels,
                kernel_size=1,
            ),
            nn.PixelShuffle(self.encoder_stride),
        )

        with torch.no_grad():
            w = self.pixel_decoder[0].weight
            std = float(getattr(self.config, "initializer_range", 0.02))
            w_fp32 = w.detach().to(torch.float32)
            try:
                nn.init.trunc_normal_(w_fp32, mean=0.0, std=std)
            except TypeError:
                nn.init.trunc_normal_(w_fp32, 0.0, std)
            w.copy_(w_fp32.to(w.dtype))
            if self.pixel_decoder[0].bias is not None:
                nn.init.zeros_(self.pixel_decoder[0].bias)

        # Aux head for T-step abs action
        if self.aux_action_loss_w > 0.0:
            self.aux_action_head_video = nn.Sequential(
                nn.Linear(self.vq_embed_dim * self.num_latent_tokens, hidden),
                nn.SiLU(),
                nn.Linear(hidden, self.action_dim),
            )

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _patchify(self, pixel_values: torch.Tensor, patch_module: nn.Module) -> Tuple[torch.Tensor, int, int]:
        feat = patch_module(pixel_values)  # [B, D, H_p, W_p]
        B, D, H_p, W_p = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # [B, L, D]
        return tokens, H_p, W_p

    def _run_transformer(self, x: torch.Tensor, layers: nn.ModuleList) -> torch.Tensor:
        B, S, _ = x.shape
        pos = torch.arange(S, device=x.device, dtype=torch.long).view(1, -1).expand(B, -1)
        h = x
        for layer in layers:
            if getattr(self, "gradient_checkpointing", False) and self.training:
                out = self._gradient_checkpointing_func(
                    layer.__call__,
                    h,
                    None,
                    pos,
                    None,
                    False,
                    False,
                )
                h = out[0]
            else:
                h = layer(h, attention_mask=None, position_ids=pos, output_attentions=False, use_cache=False)[0]
        return h

    @add_start_docstrings_to_model_forward("Emu3LatentActionTokenizer_raw_video forward")
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class="Emu3Config")
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        img_cur_raw: torch.Tensor = None,
        img_fut_raw_video: torch.Tensor = None,
        abs_fut_action: Optional[torch.Tensor] = None,
        cmd: Optional[torch.Tensor] = None,
        # Generic
        attention_mask: Optional[torch.Tensor] = None,  # unused
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,  # unused; we build labels internally
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ):
        r"""
        Returns:
            CausalLMOutputWithPast with fields:
              - loss: total loss
        """
        if img_cur_raw is None or img_fut_raw_video is None:
            raise ValueError("img_cur_raw and img_fut_raw_video are required.")

        B, T, C, H, W = img_fut_raw_video.shape
        if T != self.future_T:
            raise ValueError(f"Input future length {T} not equal to configured future_T={self.future_T}")

        # Patchify all frames in one pass
        frames = torch.cat([img_cur_raw.unsqueeze(1), img_fut_raw_video], dim=1)  # [B, T+1, C, H, W]
        tokens, H_p, W_p = self._patchify(frames.reshape(B * (T + 1), C, H, W), self.encoder_patch_embed)
        tokens = tokens.view(B, T + 1, -1, tokens.shape[-1])  # [B, T+1, L, D]
        L = tokens.shape[2]

        cur_tokens_enc = tokens[:, 0]          # [B, L, D]
        fut_tokens = tokens[:, 1:]             # [B, T, L, D]

        # Per-timestep sequences [L+Q]
        cur_q = self.current_encoder_query.unsqueeze(0).expand(B, -1, -1)
        cur_seq = torch.cat([cur_tokens_enc, cur_q], dim=1)  # [B, L+Q, D]

        future_q_base = self.future_encoder_query.unsqueeze(0).expand(B, T, self.num_latent_tokens, -1) # [B, T, Q, D]
        pos = self.future_pos_embedding.view(1, self.future_T, 1, -1)  # [1, T, 1, D]
        future_q = future_q_base + pos  # [B, T, Q, D]
        fut_seq = torch.cat([fut_tokens, future_q], dim=2)  # [B, T, L+Q, D]

        enc_in = torch.cat([cur_seq.unsqueeze(1), fut_seq], dim=1)  # [B, 1+T, L+Q, D]

        # Spatio-temporal encoder
        h = enc_in
        for layer in self.video_encoder_layers:
            h = layer(h)

        # Queries for each future step
        fut_enc = h[:, 1:, :, :]  # [B, T, L+Q, D]
        fut_queries = fut_enc[:, :, -self.num_latent_tokens:, :]  # [B, T, Q, D]

        # VQ bottleneck (flatten batch and time)
        z = self.vq_down_resampler(fut_queries.reshape(B * T, self.num_latent_tokens, -1))
        z_q, indices, vq_loss = self.vector_quantizer(z)
        z_up = self.vq_up_resampler(z_q).view(B, T, self.num_latent_tokens, -1)

        # Aux action loss with absolute future deltas
        aux_action_loss = None
        if self.aux_action_loss_w > 0.0 and abs_fut_action is not None:
            z_step = z_q.view(B, T, self.num_latent_tokens, self.vq_embed_dim)
            z_step_flat = z_step.reshape(B, T, -1)  # [B, T, Q*C_vq]
            aux_pred = self.aux_action_head_video(z_step_flat)  # [B, T, action_dim]

            target = abs_fut_action.view(B, T, self.action_dim).to(aux_pred.dtype).to(aux_pred.device)
            aux_action_loss = F.mse_loss(aux_pred, target)

        # Decoder: concatenate o_t tokens with per-step z_up
        cur_tokens_dec, Hd_p, Wd_p = self._patchify(img_cur_raw, self.decoder_patch_embed)
        if (Hd_p != H_p) or (Wd_p != W_p):
            raise ValueError("Decoder patch grid mismatch with encoder grid.")

        dec_tokens = torch.cat([cur_tokens_dec.unsqueeze(1).expand(B, T, L, -1), z_up], dim=2)  # [B, T, L+Q, D]

        dec_in = dec_tokens.reshape(B * T, L + self.num_latent_tokens, -1)
        dec_out = self._run_transformer(dec_in, self.video_decoder_layers)  # [B*T, L+Q, D]
        dec_out = dec_out.view(B, T, L + self.num_latent_tokens, -1)
        dec_spatial = dec_out[:, :, :L, :].reshape(B * T, L, -1)

        feat_2d = dec_spatial.transpose(1, 2).reshape(B * T, -1, H_p, W_p)
        recons = self.pixel_decoder(feat_2d).view(B, T, self.num_channels, H, W)

        # Losses
        recon_loss = F.mse_loss(recons, img_fut_raw_video)

        if self.perceptual_loss_w > 0.0:
            lp = getattr(self, "_lpips", None)
            if lp is not None:
                lp = lp.to(recons.device)
                perceptual_loss = lp(img_fut_raw_video.reshape(B * T, C, H, W).float(),recons.reshape(B * T, C, H, W).float(),).mean().to(recon_loss.dtype)
            else:
                perceptual_loss = torch.zeros_like(recon_loss)
        else:
            perceptual_loss = torch.zeros_like(recon_loss)

        total_loss = (
            self.commit_loss_w * vq_loss
            + self.recon_loss_w * recon_loss
            + self.perceptual_loss_w * perceptual_loss
        )
        if aux_action_loss is not None:
            total_loss = total_loss + self.aux_action_loss_w * aux_action_loss

        vq_active_code_num = torch.tensor(torch.unique(indices).shape[0]).float().to(total_loss.device)

        try:
            self._last_logs = {
                "total_loss": float(total_loss.detach().cpu()),
                "recon_loss": float(recon_loss.detach().cpu()),
                "perceptual_loss": float(perceptual_loss.detach().cpu()),
                "vq_loss": float(vq_loss.detach().cpu()),
                "vq_active_code_num": float(vq_active_code_num.detach().cpu()),
                **({"aux_action_loss": float(aux_action_loss.detach().cpu())} if aux_action_loss is not None else {}),
            }
        except Exception:
            self._last_logs = {
                "total_loss": total_loss.detach().item() if isinstance(total_loss, torch.Tensor) else float(total_loss),
                "recon_loss": recon_loss.detach().item() if isinstance(recon_loss, torch.Tensor) else float(recon_loss),
                "perceptual_loss": perceptual_loss.detach().item() if isinstance(perceptual_loss, torch.Tensor) else float(perceptual_loss),
                "vq_loss": vq_loss.detach().item() if isinstance(vq_loss, torch.Tensor) else float(vq_loss),
                "vq_active_code_num": float(vq_active_code_num),
                **({"aux_action_loss": aux_action_loss.detach().item()} if isinstance(aux_action_loss, torch.Tensor) else {}),
            }

        return CausalLMOutputWithPast(loss=total_loss, logits=None, past_key_values=None)


class Emu3LatentActionTokenizer_raw_image_bench2drive_based(Emu3PreTrainedModel):
    _keys_to_ignore_on_save = [
        "loss_fn_lpips", "loss_fn_lpips.*",
    ]
    """
    Raw-image-based latent action VQ-VAE Tokenizer.

    - Inputs: `img_cur_raw` (o_t), `img_fut_raw` (o_{t+1}) as pixels [B, C, H, W].
    - Patchify both with stride=encoder_stride (default 16) to tokens [B, L, D].
    - Append `num_latent_tokens` learnable encoder queries => [B, 2L+Q, D].
    - Run several Emu3EncoderLayer (bidirectional attention) and extract the encoded queries.
    - Vector-quantize queries to latent action tokens.
    - Decoder: patchify o_t to [B, L, D], add pooled VQ feature via MLP, run Emu3EncoderLayer stack, then
      Conv1x1 + PixelShuffle to reconstruct pixels.

    Loss is intentionally left blank as requested.
    """

    def __init__(self, config: Emu3Config, is_eval = False, bev_aux_config: Optional[Emu3Config] = None):
        super().__init__(config)
        self.config = config
        self.is_eval = is_eval

        hidden = config.hidden_size
        self.encoder_stride = int(getattr(config, "encoder_stride", 16))
        self.num_channels = int(getattr(config, "num_channels", 3))

        self.num_latent_tokens = int(getattr(config, "lat_num_tokens", 8))
        self.vq_codebook_size = int(getattr(config, "lat_codebook_size", 128))

        self.lat_num_encoder_layers = int(getattr(config, "lat_num_encoder_layers", 8))
        self.lat_num_decoder_layers = int(getattr(config, "lat_num_decoder_layers", 12))

        self.vq_embed_dim = int(getattr(config, "lat_vq_embed_dim", 32))
        self.vq_beta = float(getattr(config, "lat_commitment_cost", 0.25))
        # Loss weights (Moto-like)
        self.commit_loss_w = float(getattr(config, "commit_loss_w", 1.0))
        self.recon_loss_w = float(getattr(config, "recon_loss_w", 1.0))
        self.perceptual_loss_w = float(getattr(config, "perceptual_loss_w", 1.0))

        # Aux head for future action prediction (no state)
        self.action_dim = int(getattr(config, "action_dim", 3))
        self.aux_fut_action_len = int(getattr(config, "aux_fut_action_len", 2))
        # weight for aux action loss (0.0 disables)
        self.aux_action_loss_w = float(getattr(config, "aux_action_loss_w", 0.01))
        self.use_abs_fut_action = True
        if self.aux_action_loss_w > 0.0:
            self.aux_action_head = nn.Sequential(
                nn.Linear(self.vq_embed_dim * (self.num_latent_tokens - 2), hidden),
                nn.SiLU(),
                nn.Linear(hidden, self.action_dim),
            )

        # LPIPS loss for reconstruction — keep it UNREGISTERED
        if not self.is_eval:
            lpips_model = lpips.LPIPS(net='vgg').eval()
            for p in lpips_model.parameters():
                p.requires_grad_(False)

            object.__setattr__(self, "_lpips", lpips_model)  # not registered as a submodule

        # Gradient checkpointing flag for HF Trainer
        self.gradient_checkpointing = False

        # Patchify raw pixels -> tokens [B, L, D]
        # Use separate modules for encoder and decoder patch embeddings.
        self.encoder_patch_embed = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )
        self.decoder_patch_embed = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=hidden,
            kernel_size=self.encoder_stride,
            stride=self.encoder_stride,
        )

        # Learnable encoder queries
        self.encoder_queries = nn.Parameter(torch.randn(self.num_latent_tokens, hidden) * 0.02)

        # Encoder transformer (bidirectional)
        self.encoder_layers = nn.ModuleList([
            Emu3EncoderLayer(config, i) for i in range(self.lat_num_encoder_layers)
        ])

        # VQ bottleneck: down/up resamplers + codebook
        self.vq_down_resampler = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.vq_embed_dim),
        )
        self.vector_quantizer = LATVectorQuantizer(
            n_e=self.vq_codebook_size, e_dim=self.vq_embed_dim, beta=self.vq_beta
        )
        self.vq_up_resampler = nn.Sequential(
            nn.Linear(self.vq_embed_dim, self.vq_embed_dim),
            nn.SiLU(),
            nn.Linear(self.vq_embed_dim, hidden),
        )

        # Decoder: fuse VQ feature (pooled) into o_t tokens, then transformer
        self.decoder_query_pool = nn.Linear(self.num_latent_tokens * hidden, hidden)
        self.decoder_layers = nn.ModuleList([
            Emu3EncoderLayer(config, i) for i in range(self.lat_num_decoder_layers)
        ])

        # Pixel decoder: Conv1x1 -> PixelShuffle(stride)
        self.pixel_decoder = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden,
                out_channels=self.encoder_stride ** 2 * self.num_channels,
                kernel_size=1,
            ),
            nn.PixelShuffle(self.encoder_stride),
        )
        # Initialize conv with trunc_normal as requested (avoid chaining on return value)
        with torch.no_grad():
            w = self.pixel_decoder[0].weight
            std = float(getattr(self.config, "initializer_range", 0.02))
            # Initialize in fp32 then copy back to original dtype for stability
            w_fp32 = w.detach().to(torch.float32)
            try:
                nn.init.trunc_normal_(w_fp32, mean=0.0, std=std)
            except TypeError:
                nn.init.trunc_normal_(w_fp32, 0.0, std)
            w.copy_(w_fp32.to(w.dtype))
            if self.pixel_decoder[0].bias is not None:
                nn.init.zeros_(self.pixel_decoder[0].bias)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _patchify(self, pixel_values: torch.Tensor, patch_module: nn.Module) -> Tuple[torch.Tensor, int, int]:
        feat = patch_module(pixel_values)  # [B, D, H_p, W_p]
        B, D, H_p, W_p = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # [B, L, D]
        return tokens, H_p, W_p

    def _run_transformer(self, x: torch.Tensor, layers: nn.ModuleList) -> torch.Tensor:
        # x: [B, S, D]
        B, S, _ = x.shape
        pos = torch.arange(S, device=x.device, dtype=torch.long).view(1, -1).expand(B, -1)
        h = x
        for layer in layers:
            if getattr(self, "gradient_checkpointing", False) and self.training:
                out = self._gradient_checkpointing_func(
                    layer.__call__,
                    h,
                    None,  # attention_mask
                    pos,
                    None,  # past_key_value
                    False, # output_attentions
                    False, # use_cache
                )
                h = out[0]
            else:
                h = layer(h, attention_mask=None, position_ids=pos, output_attentions=False, use_cache=False)[0]
        return h

    @add_start_docstrings_to_model_forward("Emu3LatentActionTokenizer_raw_pixel forward")
    @replace_return_docstrings(output_type=CausalLMOutputWithPast, config_class="Emu3Config")
    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        img_cur_raw: torch.Tensor = None,
        img_fut_raw: torch.Tensor = None,
        bev_cur_map: Optional[torch.Tensor] = None,
        bev_fut_map: Optional[torch.Tensor] = None,
        fut_action: Optional[torch.Tensor] = None,
        abs_fut_action: Optional[torch.Tensor] = None,
        pre_action: Optional[torch.Tensor] = None,
        cmd: Optional[torch.Tensor] = None,
        token: Optional[torch.Tensor] = None,
        # Generic
        attention_mask: Optional[torch.Tensor] = None,  # unused
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,  # unused; we build labels internally
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ):
        r"""
        Returns:
            CausalLMOutputWithPast with fields:
              - loss: total loss
        """
        # 1) Patchify both frames for encoder
        H_orig, W_orig = img_fut_raw.shape[-2:]
        cur_tokens_enc, H_p, W_p = self._patchify(img_cur_raw, self.encoder_patch_embed)
        fut_tokens_enc, H2, W2 = self._patchify(img_fut_raw, self.encoder_patch_embed)
        if (H_p != H2) or (W_p != W2):
            raise ValueError("img_cur_raw and img_fut_raw produce different patch grids")
        B, L, D = cur_tokens_enc.shape

        # 2) Build encoder input: [cur, fut, queries]
        queries = self.encoder_queries.unsqueeze(0).expand(B, -1, -1)  # [B, Q, D]
        enc_in = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)   # [B, 2L+Q, D]

        # 3) Transformer encoder (bidirectional)
        enc_out = self._run_transformer(enc_in, self.encoder_layers)   # [B, 2L+Q, D]
        q_start = 2 * L
        q_end = q_start + self.num_latent_tokens
        enc_q = enc_out[:, q_start:q_end, :]                            # [B, Q, D]

        # 4) VQ bottleneck
        z = self.vq_down_resampler(enc_q)                                # [B, Q, C_vq]
        z_q, indices, vq_loss = self.vector_quantizer(z)                 # [B, Q, C_vq], [B, Q], scalar
        z_up = self.vq_up_resampler(z_q)                                 # [B, Q, D]

        # Aux action prediction from z_q (nostate)
        aux_action_loss = None
        if self.aux_action_loss_w > 0.0 and fut_action is not None:
            # z_q去掉前两个，取后Q-2个
            z_q_ego = z_q[:, 2:]  # [B, Q-2, C_vq]
            z_flat = z_q_ego.reshape(B, -1)  # [B, (Q-2)*C_vq]
            aux_pred = self.aux_action_head(z_flat)  # [B, L*f]
            target = abs_fut_action.view(B, -1).to(aux_pred.dtype).to(aux_pred.device)
            aux_action_loss = F.mse_loss(aux_pred, target)

        # 5) Decoder fusion: use decoder patchify on img_cur_raw
        img_cur_for_dec = img_cur_raw
        cur_tokens_dec, Hd_p, Wd_p = self._patchify(img_cur_for_dec, self.decoder_patch_embed)  # [B, L, D]
        if (Hd_p != H_p) or (Wd_p != W_p):
            raise ValueError("Decoder patch grid mismatch with encoder grid")
        pooled = self.decoder_query_pool(z_up.reshape(B, -1))            # [B, D]
        add_feat = pooled.unsqueeze(1).expand(B, L, D)                   # [B, L, D]
        dec_in = cur_tokens_dec + add_feat                               # [B, L, D]

        # 6) Transformer decoder (bidirectional encoder-style)
        dec_out = self._run_transformer(dec_in, self.decoder_layers)    # [B, L, D]

        # 7) Unpatchify via Conv1x1 + PixelShuffle
        feat_2d = dec_out.transpose(1, 2).reshape(B, D, H_p, W_p)        # [B, D, H_p, W_p]
        recons = self.pixel_decoder(feat_2d)                          # [B, C, H_pad, W_pad]

        # Losses
        recon_loss = F.mse_loss(recons, img_fut_raw)

        if self.perceptual_loss_w > 0.0:
            lp = getattr(self, "_lpips", None)
            if lp is not None:
                # ensure device/dtype compatibility
                lp = lp.to(recons.device)
                perceptual_loss = lp(img_fut_raw.float(), recons.float()).mean().to(recon_loss.dtype)
            else:
                perceptual_loss = torch.zeros_like(recon_loss)
        else:
            perceptual_loss = torch.zeros_like(recon_loss)

        total_loss = (
            self.commit_loss_w * vq_loss
            + self.recon_loss_w * recon_loss
            + self.perceptual_loss_w * perceptual_loss
        )
        if aux_action_loss is not None:
            total_loss = total_loss + self.aux_action_loss_w * aux_action_loss

        # Active code usage in the batch
        vq_active_code_num = torch.tensor(torch.unique(indices).shape[0]).float().to(total_loss.device)

        # Logs for Trainer (float scalars)
        try:
            self._last_logs = {
                "total_loss": float(total_loss.detach().cpu()),
                "recon_loss": float(recon_loss.detach().cpu()),
                "perceptual_loss": float(perceptual_loss.detach().cpu()),
                "vq_loss": float(vq_loss.detach().cpu()),
                "vq_active_code_num": float(vq_active_code_num.detach().cpu()),
                **({"aux_action_loss": float(aux_action_loss.detach().cpu())} if aux_action_loss is not None else {}),
            }
        except Exception:
            self._last_logs = {
                "total_loss": total_loss.detach().item() if isinstance(total_loss, torch.Tensor) else float(total_loss),
                "recon_loss": recon_loss.detach().item() if isinstance(recon_loss, torch.Tensor) else float(recon_loss),
                "perceptual_loss": perceptual_loss.detach().item() if isinstance(perceptual_loss, torch.Tensor) else float(perceptual_loss),
                "vq_loss": vq_loss.detach().item() if isinstance(vq_loss, torch.Tensor) else float(vq_loss),
                "vq_active_code_num": float(vq_active_code_num),
                **({"aux_action_loss": aux_action_loss.detach().item()} if isinstance(aux_action_loss, torch.Tensor) else {}),
            }

        return CausalLMOutputWithPast(loss=total_loss, logits=None, past_key_values=None)

    # ---------------- HF generate 需要的接口 ----------------
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[dict] = None, **kwargs):
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self, **kwargs):
        super().gradient_checkpointing_disable()
        self.gradient_checkpointing = False