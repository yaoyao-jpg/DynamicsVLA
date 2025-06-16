#%%

#%%

#%%

#%%
# !/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
import torch
import numpy as np
import os
import sys

# 添加路径
sys.path.append("/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/reference/Emu3")
from emu3.mllm import Emu3Tokenizer
from transformers import AutoProcessor

# 硬编码的配置 (来自train_navsim_790.sh)
DATAPATH = '/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_trainval.pkl'
ACTION_TOKENIZER_PATH = "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/fast"
MODEL_NAME_OR_PATH = "/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/pretrained_models/Emu3-Stage1"
ACTIONS_FORMAT = "fast"
FRAMES = 1
ACTION_FRAMES = 8
MAX_POSITION_EMBEDDINGS = 2500
USE_PREVIOUS_ACTIONS = True
USE_GRIPPER = False
CUR_FRAME_IDX = 3
VISUAL_TOKEN_PATTERN = "<|visual token {token_id:0>6d}|>"
CODEBOOK_SIZE = 32768
IGNORE_INDEX = -100


def analyze_driving_dataset_sample():
    print("=" * 80)
    print("Emu3DrivingDataset 数据分析")
    print("=" * 80)

    # 1. 加载数据
    print("\n1. 加载数据...")
    with open(DATAPATH, 'rb') as f:
        data = pickle.load(f)

    print(f"数据集大小: {len(data)}")

    # 选择第一个样本
    sample_idx = 0
    scene = data[sample_idx]
    print(f"选择样本索引: {sample_idx}")

    # 2. 加载tokenizer和action tokenizer
    print("\n2. 加载Tokenizer...")
    tokenizer = Emu3Tokenizer.from_pretrained(
        MODEL_NAME_OR_PATH,
        model_max_length=MAX_POSITION_EMBEDDINGS,
        padding_side="right",
        use_fast=False,
    )

    action_tokenizer = AutoProcessor.from_pretrained(ACTION_TOKENIZER_PATH, trust_remote_code=True)

    # 3. 提取原始数据
    print("\n3. 原始数据提取...")
    text_command = scene["text"][CUR_FRAME_IDX]
    image_tokens_path = scene["image"]
    actions = scene["action"]

    print(f"Text Command: {text_command}")
    print(f"Front Image路径: {image_tokens_path[CUR_FRAME_IDX]}")
    print(f"动作序列长度: {len(actions)}")
    print(f"当前帧索引: {CUR_FRAME_IDX}")

    # 4. 处理图像token
    print("\n4. 处理图像Token...")
    pickle_raw_prefix = '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/'
    local_prefix = '/mnt/vdb1/shuyao.shang/VLA_Emu_Huawei/'

    image_path = image_tokens_path[CUR_FRAME_IDX]
    if not image_path.startswith("/mnt"):
        real_image_path = os.path.join(local_prefix, image_path)
    else:
        real_image_path = image_path.replace(pickle_raw_prefix, local_prefix)

    print(f"实际图像路径: {real_image_path}")

    # 加载图像token
    if os.path.exists(real_image_path):
        frame_data = np.load(real_image_path)
        if len(frame_data.shape) == 2:
            frame_data = np.expand_dims(frame_data, axis=0)
        image_tokens = torch.from_numpy(frame_data)
        print(f"图像Token形状: {image_tokens.shape}")
    else:
        print(f"图像文件不存在，使用模拟数据")
        image_tokens = torch.randint(0, CODEBOOK_SIZE, (1, 16, 16))  # 模拟数据

    # 5. 处理动作
    print("\n5. 处理动作...")
    # Past Actions (0到cur_idx)
    past_actions = actions[0:CUR_FRAME_IDX]
    # Future Actions (当前帧)
    future_actions = actions[CUR_FRAME_IDX:CUR_FRAME_IDX + ACTION_FRAMES]

    print(f"Past Actions形状: {past_actions.shape}")
    print(f"Past Actions内容:\n{past_actions}")
    print(f"Future Actions形状: {future_actions.shape}")
    print(f"Future Actions内容:\n{future_actions}")

    # 6. Action Tokenization
    print("\n6. Action Token化...")
    # Past action tokenization
    if len(past_actions) > 0:
        past_action_ids = action_tokenizer(past_actions)[0]
        last_vocab_idx = tokenizer.pad_token_id - 1
        past_action_ids = [last_vocab_idx - id for id in past_action_ids]
        print(f"Past Action Token IDs: {past_action_ids[:10]}...")  # 只显示前10个
    else:
        past_action_ids = []
        print("Past Action Token IDs: []")

    # Future action tokenization
    future_action_ids = action_tokenizer(future_actions)[0]
    future_action_ids = [last_vocab_idx - id for id in future_action_ids]
    print(f"Future Action Token IDs: {future_action_ids}")

    # 7. 构建图像prompt
    print("\n7. 构建图像Prompt...")

    def format_video_prompt(video_tokens):
        frames, h, w = video_tokens.shape
        frame_str_list = []
        for frame in video_tokens:
            frame_token_str = [
                VISUAL_TOKEN_PATTERN.format(token_id=token_id)
                for token_id in frame.flatten()
            ]
            frame_str = "".join(frame_token_str)
            frame_str_list.append(frame_str)
        videostr = tokenizer.eof_token.join(frame_str_list)

        video_prompt = (
                tokenizer.boi_token +
                f"{frames}*{h}*{w}" +
                tokenizer.img_token +
                videostr +
                tokenizer.eof_token +
                tokenizer.eoi_token
        )
        return video_prompt

    image_prompt = format_video_prompt(image_tokens)
    print(f"图像Prompt长度: {len(image_prompt)}")
    print(f"图像Prompt前100字符: {image_prompt[:100]}...")

    # 8. 构建完整输入序列
    print("\n8. 构建完整输入序列...")
    input_text = tokenizer.bos_token + text_command + image_prompt
    print(f"完整输入序列长度: {len(input_text)}")
    print(f"输入序列结构:")
    print(f"  - BOS Token: {tokenizer.bos_token}")
    print(f"  - Text Command: {text_command}")
    print(f"  - Image Prompt: {len(image_prompt)} 字符")

    # 9. Tokenization
    print("\n9. Tokenization...")
    sample = tokenizer(
        input_text,
        padding=False,
        return_token_type_ids=False,
        return_tensors="pt",
    )

    input_ids = sample["input_ids"][0]
    attention_mask = sample["attention_mask"][0]
    labels = input_ids.clone()

    print(f"Input IDs长度: {len(input_ids)}")
    print(f"Input IDs前20个: {input_ids[:20].tolist()}")

    # 10. 特殊Token分析
    print("\n10. 特殊Token分析...")
    print(f"BOS Token: '{tokenizer.bos_token}' -> ID: {tokenizer.bos_token_id}")
    print(f"EOS Token: '{tokenizer.eos_token}' -> ID: {tokenizer.eos_token_id}")
    print(f"BOI Token: '{tokenizer.boi_token}' -> ID: {tokenizer.encode(tokenizer.boi_token)[0]}")
    print(f"EOI Token: '{tokenizer.eoi_token}' -> ID: {tokenizer.encode(tokenizer.eoi_token)[0]}")
    print(f"IMG Token: '{tokenizer.img_token}' -> ID: {tokenizer.encode(tokenizer.img_token)[0]}")
    print(f"EOF Token: '{tokenizer.eof_token}' -> ID: {tokenizer.encode(tokenizer.eof_token)[0]}")
    print(f"BOA Token: '{tokenizer.boa_token}' -> ID: {tokenizer.encode(tokenizer.boa_token)[0]}")
    print(f"EOA Token: '{tokenizer.eoa_token}' -> ID: {tokenizer.encode(tokenizer.eoa_token)[0]}")
    print(f"PAD Token ID: {tokenizer.pad_token_id}")
    print(
        f"Visual Token范围: {tokenizer.encode(VISUAL_TOKEN_PATTERN.format(token_id=0))[0]} ~ {tokenizer.encode(VISUAL_TOKEN_PATTERN.format(token_id=CODEBOOK_SIZE - 1))[0]}")

    # 11. 添加Past Actions (如果启用)
    if USE_PREVIOUS_ACTIONS and len(past_action_ids) > 0:
        print("\n11. 添加Past Actions...")
        past_action_sample = torch.tensor(past_action_ids, dtype=torch.long)
        past_action_mask = torch.ones_like(past_action_sample, dtype=torch.long)
        past_action_label = torch.full_like(past_action_sample, fill_value=IGNORE_INDEX, dtype=torch.long)

        input_ids = torch.cat([input_ids, past_action_sample], dim=-1)
        attention_mask = torch.cat([attention_mask, past_action_mask], dim=-1)
        labels = torch.cat([labels, past_action_label], dim=-1)

        print(f"添加Past Actions后Input IDs长度: {len(input_ids)}")
        print(f"Past Actions Token IDs: {past_action_sample.tolist()}")

    # 12. 添加Future Actions
    print("\n12. 添加Future Actions...")
    # Wrap action sequence with BOA and EOA tokens
    action_begin = tokenizer.encode(tokenizer.boa_token)[0]
    action_end = tokenizer.encode(tokenizer.eoa_token)[0]
    wrapped_action = [action_begin] + future_action_ids + [action_end]

    future_action_sample = torch.tensor(wrapped_action, dtype=torch.long)
    future_action_mask = torch.ones_like(future_action_sample, dtype=torch.long)
    future_action_label = future_action_sample.clone()

    input_ids = torch.cat([input_ids, future_action_sample], dim=-1)
    attention_mask = torch.cat([attention_mask, future_action_mask], dim=-1)
    labels = torch.cat([labels, future_action_label], dim=-1)

    print(f"Future Actions Token IDs (wrapped): {wrapped_action}")
    print(f"最终Input IDs长度: {len(input_ids)}")

    # 13. 最终序列分析
    print("\n13. 最终序列分析...")
    print("=" * 50)
    print("完整输入序列组成:")
    print("=" * 50)

    # 找到各部分的边界
    bos_end = 1
    text_tokens = tokenizer(text_command, add_special_tokens=False)["input_ids"]
    text_end = bos_end + len(text_tokens)

    img_tokens = tokenizer(image_prompt, add_special_tokens=False)["input_ids"]
    img_end = text_end + len(img_tokens)

    past_start = img_end
    past_end = past_start + (len(past_action_ids) if USE_PREVIOUS_ACTIONS and len(past_action_ids) > 0 else 0)

    future_start = past_end
    future_end = future_start + len(wrapped_action)

    print(f"1. BOS Token [0:1]: {input_ids[0:bos_end].tolist()}")
    print(f"2. Text Command [1:{text_end}]: {input_ids[bos_end:text_end].tolist()}")
    print(f"3. Image Tokens [{text_end}:{img_end}]: {input_ids[text_end:text_end + 10].tolist()}... (显示前10个)")
    if USE_PREVIOUS_ACTIONS and len(past_action_ids) > 0:
        print(f"4. Past Actions [{past_start}:{past_end}]: {input_ids[past_start:past_end].tolist()}")
    else:
        print(f"4. Past Actions: []")
    print(f"5. Future Actions [{future_start}:{future_end}]: {input_ids[future_start:future_end].tolist()}")

    # 14. 解码验证
    print("\n14. 解码验证...")
    print("=" * 50)
    decoded_text = tokenizer.decode(input_ids[:text_end], skip_special_tokens=False)
    print(f"解码的文本部分: {decoded_text}")

    print("\n" + "=" * 80)
    print("分析完成!")
    print("=" * 80)


if __name__ == "__main__":
    analyze_driving_dataset_sample()