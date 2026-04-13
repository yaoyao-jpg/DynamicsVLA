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
        # Print the first few non-finite locations to help check whether they
        # are concentrated in specific channels or samples.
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
        # Force float32 here instead of relying on arange(dtype=...), to avoid
        # environment-specific dtype issues.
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
    dynamic_window: torch.Tensor,  # Assumed to be non-None for now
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

    # Basic bounds check: the window for every batch item must be valid.
    valid_bounds = ((starts >= 0) &(starts < seq_len) &(ends > 0) &(ends <= seq_len) &(starts < ends))
    if not torch.all(valid_bounds):
        raise ValueError(f"Invalid dynamic window bounds for some batch items: starts={starts}, ends={ends}, seq_len={seq_len}")

    # interior = (start, end) -> indices [start+1, end-1]
    # (slice notation uses [start+1:end])
    interior_starts = starts + 1  # [B]
    interior_ends = ends         # exclusive [B]

    # Build a [B, S] position grid.
    positions = torch.arange(seq_len, device=device).view(1, seq_len)  # [1, S]

    # For each batch item, mark which query/key positions fall inside its own
    # interior window.
    row_interior = (positions >= interior_starts.view(bsz, 1)) & (positions < interior_ends.view(bsz, 1))  # [B, S]
    col_interior = (positions >= interior_starts.view(bsz, 1)) & (positions < interior_ends.view(bsz, 1))  # [B, S]

    # [B, S, S]: True means (i, j) are both inside the interior window for
    # that batch item.
    bidirectional_block = row_interior.unsqueeze(2) & col_interior.unsqueeze(1)

    # Set these positions in the mask to 0 to allow bidirectional attention,
    # overriding the original causal constraint.
    # mask: [B, 1, S, S], bidirectional_block: [B, S, S] ->
    # [B, 1, S, S] via broadcasting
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
        - With 50% probability, mask out all action->dynamic attention for the
          sample.
        - Otherwise, within the dynamic window, each dynamic token is masked
          from all action tokens with 50% probability (across all attention
          heads).
        - Attention among dynamic tokens remains standard causal attention; no
          bidirectional relaxation is applied.

    Args:
        attention_mask: [batch_size, seq_len] or None
        input_shape: (batch_size, seq_len)
        inputs_embeds: [batch_size, seq_len, hidden_dim]
        past_key_values_length: cached sequence length (>0 means incremental generation)
        dynamic_window: [batch_size, 2], each row is
            [dyn_start, dyn_end_exclusive] (source dimension)
        action_window:  [batch_size, 2], each row is
            [act_start, act_end_exclusive] (target dimension)
        is_train: whether training mode is enabled
            (random masking is applied only during training and without cache)

    Returns:
        mask: [batch_size, num_heads, target_len, source_len] attention mask
            with the random action->dynamic masking applied
    """
    # First build the standard 4D causal mask.
    base_mask = _prepare_4d_causal_attention_mask_for_sdpa(
        attention_mask, input_shape, inputs_embeds, past_key_values_length
    ) # [batch_size, num_heads, target_len, source_len]

    # In inference mode, or when window information is missing, directly return
    # the standard causal mask.
    if (not is_train) or dynamic_window is None or action_window is None:
        return base_mask

    # Do not apply random masking when cache is present (incremental generation),
    # because the windows are defined on the full sequence.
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

    # Explicitly require window tensors to have shape [batch_size, 2].
    assert dynamic_window.dim() == 2 and dynamic_window.size(0) == batch_size and dynamic_window.size(1) == 2, (
        f"dynamic_window must be [batch_size, 2], got {tuple(dynamic_window.shape)}"
    )
    assert action_window.dim() == 2 and action_window.size(0) == batch_size and action_window.size(1) == 2, (
        f"action_window must be [batch_size, 2], got {tuple(action_window.shape)}"
    )

    # Move to the correct dtype and device.
    dynamic_window = dynamic_window.to(device=device, dtype=torch.long) # [batch_size, 2] (source indices)
    action_window = action_window.to(device=device, dtype=torch.long) # [batch_size, 2] (target indices)

    # Split into start/end vectors of shape [batch_size].
    dyn_starts = dynamic_window[:, 0]  # [batch_size]
    dyn_ends = dynamic_window[:, 1]    # [batch_size]
    act_starts = action_window[:, 0]   # [batch_size]
    act_ends = action_window[:, 1]     # [batch_size]

    # Assert that the dynamic window lies within [0, source_len) and is non-empty.
    assert (dyn_starts >= 0).all() and (dyn_starts < dyn_ends).all() and (dyn_ends <= source_len).all(), (
        f"dynamic_window must satisfy 0 <= start < end <= source_len "
        f"for all batches; got starts={dyn_starts}, ends={dyn_ends}, source_len={source_len}"
    )

    # Assert that the action window lies within [0, target_len) and is non-empty.
    assert (act_starts >= 0).all() and (act_starts < act_ends).all() and (act_ends <= target_len).all(), (
        f"action_window must satisfy 0 <= start < end <= target_len "
        f"for all batches; got starts={act_starts}, ends={act_ends}, target_len={target_len}"
    )

    # Reuse the minimum value in the existing mask as "negative infinity".
    neg_fill = mask.min()

    for batch_idx in range(batch_size):
        dyn_start_idx = dyn_starts[batch_idx].item()
        dyn_end_idx = dyn_ends[batch_idx].item()
        act_start_idx = act_starts[batch_idx].item()
        act_end_idx = act_ends[batch_idx].item()

        # attn_block: [num_heads, act_window_len, dyn_window_len]
        attn_block = mask[batch_idx, :, act_start_idx:act_end_idx, dyn_start_idx:dyn_end_idx]

        # All heads participate in masking, using the same masking pattern for
        # the same token columns.
        if torch.rand((), device=device) < 0.5:
            # With 50% probability, mask the entire action->dynamic block.
            attn_block.fill_(neg_fill)
        else:
            # Otherwise, independently mask token columns inside the dynamic
            # window with 50% probability.
            dyn_window_len = dyn_end_idx - dyn_start_idx  # Number of dynamic tokens
            # dyn_drop_mask: [dyn_window_len], where True means that this
            # dynamic token is masked for all action queries.
            dyn_drop_mask = torch.rand(dyn_window_len, device=device) < 0.5

            # Only write into the mask when at least one column is selected;
            # all-False means no change.
            if dyn_drop_mask.any():
                # Broadcast onto the last dimension of attn_block (the source dimension).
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
                # Compute logits only at positions that have labels.
                active_positions = shift_labels.ne(-100)          # (bs, seq_len-1) bool

                if active_positions.any():
                    # Select the hidden states and labels that participate in the loss.
                    active_hidden = shift_hidden_states[active_positions] # (N_active, hidden_size)
                    active_labels = shift_labels[active_positions] # (N_active,)
                    loss_fct = CrossEntropyLoss()

                    # Apply lm_head only to active_hidden.
                    logits_for_loss = self.lm_head(active_hidden)
                    logits_for_loss = logits_for_loss.float()

                    loss = loss_fct(logits_for_loss.view(-1, self.config.vocab_size), active_labels.view(-1).to(logits_for_loss.device),)
                else:
                    loss = torch.tensor(0.0, device=hidden_states.device)

                if not self.training:
                    # During inference, still output full logits to support generate.
                    logits = self.lm_head(hidden_states).float()
                else:
                    # During training, logits can be left as None if they are
                    # not needed at all.
                    logits = None

            else:
                # Original full-logits path (non action_loss_only).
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

        # Keep the return path compatible with the logits = None case.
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
        self.use_lat_loss = True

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
                # Compute logits only at positions that have labels.
                active_positions = shift_labels.ne(-100)          # (bs, seq_len-1) bool

                if active_positions.any():
                    # Select the hidden states and labels that participate in the loss.
                    active_hidden = shift_hidden_states[active_positions] # (N_active, hidden_size)
                    active_labels = shift_labels[active_positions] # (N_active,)

                    loss_fct = CrossEntropyLoss()

                    # Apply lm_head only to active_hidden.
                    logits_for_loss = self.lm_head(active_hidden)
                    logits_for_loss = logits_for_loss.float()

                    loss = loss_fct(
                        logits_for_loss.view(-1, self.config.vocab_size),
                        active_labels.view(-1).to(logits_for_loss.device),
                    )
                else:
                    loss = torch.tensor(0.0, device=hidden_states.device)

                if not self.training:
                    # During inference, still output full logits to support generate.
                    logits = self.lm_head(hidden_states).float()
                else:
                    # During training, logits can be left as None if they are
                    # not needed at all.
                    logits = None

            else:
                # Original full-logits path (non action_loss_only).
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
        if (self.use_bev_loss or self.use_lat_loss) and self.training:
            bsz, seq_len = input_ids.shape
            fut_mask = input_ids.eq(self.fut_token_id)  # [B, S]
            dyn_mask = input_ids.eq(self.dyn_token_id)
            assert fut_mask.any() and dyn_mask.any(), "No <fut> tokens found in input_ids"
            fut_counts = fut_mask.sum(dim=1)  # [B]
            n_fut = int(fut_counts[0].item())
            dyn_counts = dyn_mask.sum(dim=1)  # [B]
            n_dyn = int(dyn_counts[0].item())

            # Extract backbone hidden states at <fut> positions.
            fut_hidden = hidden_states[fut_mask].view(bsz, n_fut, hidden_states.size(-1))  # [B, n, d_model]
            dyn_hidden = hidden_states[dyn_mask].view(bsz, n_dyn, hidden_states.size(-1))  # [B, m, d_model]

            if self.use_bev_loss:
                assert bev_image is not None, "bev_image must be provided when use_bev_loss is True"

                # Project to 1024 dimensions (use fp32 for the auxiliary head
                # to avoid bf16 overflow).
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
                # Use cross-entropy loss directly.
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


        # Keep the return path compatible with the logits = None case.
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

# ==============================
# Latent VQ-VAE Tokenizer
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
        # Loss weights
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
        self.vector_quantizer = LATVectorQuantizer(
            n_e=self.vq_codebook_size, e_dim=self.vq_embed_dim, beta=self.vq_beta
        ) # we found shared VQ makes better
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

    # ---------------- Interfaces required by HF generate ----------------
    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[dict] = None, **kwargs):
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self, **kwargs):
        super().gradient_checkpointing_disable()
        self.gradient_checkpointing = False
