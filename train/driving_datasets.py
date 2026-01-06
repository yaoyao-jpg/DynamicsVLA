# -*- coding: utf-8 -*-

import json
import os
import os.path as osp
import random
import pickle
import glob
import gzip
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Union
from torch.utils.data import Dataset
from PIL import Image
import matplotlib.pyplot as plt
import sys
import copy

sys.path.append("/share/project/yuqi.wang/OmniSim")
from models.tokenizer.action_tokenizer import ActionTokenizer
from transformers import AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor
from torch.utils.data import Subset

# 获取当前脚本的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取父目录(即包含train和reference的目录)
parent_dir = os.path.dirname(current_dir)
# 添加reference/Emu3路径到sys.path
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))
from emu3.mllm import Emu3LatentActionTokenizer_raw_image_based


class Emu3SFTDataset(Dataset):

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__()

        self.args = args
        # data args
        self.random_frame_sampling = args.random_frame_sampling
        self.raw_image = args.raw_image

        with open(args.data_path, 'rb') as f:
            self.data = pickle.load(f)

        if not self.random_frame_sampling:
            self.data = list(self.sliding_window_sampling(self.data, interval=args.action_frames * args.frames))

        self.tokenizer = tokenizer
        self.bov = tokenizer.encode(args.visual_token_pattern.format(token_id=0))[0]
        self.eov = tokenizer.encode(args.visual_token_pattern.format(token_id=args.codebook_size - 1))[0]
        self.chat_template = "You are a helpful assistant. USER: {image_prompt}{text_prompt}. ASSISTANT:"
        self.gen_template = "You are a powerful painter. USER: {text} ASSISTANT:{image}"
        self.act_template = "Action: {action_prompt}"
        self.VL = args.VL
        self.cfg = False
        self.post_training = args.post_training

        # pretrain use
        if self.post_training:
            # self.dataset_fps = {'rt1':3, 'bridgev2':5, 'droid':15, '1x':1, 'calvin':5, 'libero':5}
            self.dataset_fps = {'rt1': 3, 'bridgev2': 5, 'droid': 15, '1x': 1, 'kuka': 3, 'calvin': 5, 'libero': 10}
        else:
            self.dataset_fps = {}
        self.T = args.frames
        self.action_frames = args.action_frames

        self.actions = args.actions
        self.actions_format = args.actions_format

        self.use_gripper = args.use_gripper

        self.video_format = args.video_format

        self.driving = args.driving if hasattr(args, "driving") else False

        if self.raw_image:
            self.vision_hub = "/share/project/yuqi.wang/OmniSim/pretrain/Emu3-VisionVQ"
            self.image_processor = AutoImageProcessor.from_pretrained(self.vision_hub, trust_remote_code=True)
            self.image_tokenizer = AutoModel.from_pretrained(self.vision_hub, trust_remote_code=True)
            self.image_processor.min_pixels = 80 * 80
        if self.actions_format == "openvla":
            self.action_tokenizer = ActionTokenizer(tokenizer, bins=256, min_action=-1.0, max_action=1.0)
        elif self.actions_format == "fast":
            self.fast_path = args.action_tokenizer_path
            self.action_tokenizer = AutoProcessor.from_pretrained(self.fast_path, trust_remote_code=True)

    def __len__(self):
        return len(self.data)

    def sliding_window_sampling(self, data, interval=5):
        """
        Implement sliding window sampling using a generator.
        """
        for item in data:
            T = len(item['image'])
            if T <= interval:
                raise ValueError("Length of 'image', 'action', and 'gripper' must be greater than 'interval'.")
            for start_idx in range(0, T - interval + 1, 1):
                yield {
                    'text': item['text'],
                    'image': item['image'][start_idx:start_idx + interval],
                    'action': item['action'][start_idx:start_idx + interval],
                    'gripper_image': item['gripper_image'][start_idx:start_idx + interval],
                }

    def random_frames_to_tensor(self, img_list, T, action_prompt=None, gripper=None):
        start_idx = random.randint(0, len(img_list) - T)

        if hasattr(self, 'raw_image') and self.raw_image:
            self.image_tokenizer.eval()
            # Process raw images with VQ encoding
            selected_frames = [Image.open(img_path) for img_path in img_list[start_idx:start_idx + T]]
            selected_frames = [self.image_processor(img, return_tensors="pt")["pixel_values"].squeeze(0) for img in
                               selected_frames]

            tensor_frames = torch.stack(selected_frames, dim=0)
            with torch.no_grad():
                image_code = self.image_tokenizer.encode(tensor_frames)

            if gripper is not None and action_prompt is not None:
                selected_actions = action_prompt[start_idx:start_idx + T]
                selected_gripper = [Image.open(img_path) for img_path in gripper[start_idx:start_idx + T]]
                selected_gripper = [self.image_processor(img, return_tensors="pt")["pixel_values"].squeeze(0) for img in
                                    selected_gripper]
                tensor_gripper = torch.stack(selected_gripper, dim=0)
                with torch.no_grad():
                    gripper_code = self.image_tokenizer.encode(tensor_gripper)
                return image_code, selected_actions, gripper_code
            elif action_prompt is not None:
                selected_actions = action_prompt[start_idx:start_idx + T]
                return image_code, selected_actions
        else:
            selected_frames = [np.load(img_path) for img_path in img_list[start_idx:start_idx + T]]
            tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]
            tensor = torch.stack(tensor_frames, dim=1)

            if gripper is not None and action_prompt is not None:
                selected_actions = action_prompt[start_idx:start_idx + T]
                selected_gripper = [np.load(img_path) for img_path in gripper[start_idx:start_idx + T]]
                tensor_gripper = [torch.from_numpy(frame) for frame in selected_gripper]
                return tensor.squeeze(0), selected_actions, torch.stack(tensor_gripper, dim=1).squeeze(0)
            elif action_prompt is not None:
                selected_actions = action_prompt[start_idx:start_idx + T]
                return tensor.squeeze(0), selected_actions
            elif gripper is not None:
                selected_gripper = [np.load(img_path) for img_path in gripper[start_idx:start_idx + T]]
                tensor_gripper = [torch.from_numpy(frame) for frame in selected_gripper]
                return tensor.squeeze(0), torch.stack(tensor_gripper, dim=1).squeeze(0)
        return tensor.squeeze(0)

    def get_fps_for_path(self, image_tokens_path):
        for key in self.dataset_fps.keys():
            if key in image_tokens_path[0]:
                return self.dataset_fps[key]
        # Default return value if no key matches
        return None  # or some default FPS value

    def pad_tensor(self, tensor, max_length, pad_value):
        """Pads a tensor to a specified maximum length."""
        current_length = tensor.shape[-1]
        if current_length < max_length:
            pad_length = max_length - current_length
            padding = torch.full((pad_length,), fill_value=pad_value, dtype=tensor.dtype)
            tensor = torch.cat([tensor, padding], dim=-1)
        return tensor

    def __getitem__(self, index: int):

        scene = self.data[index]

        if self.cfg:
            p_prob = random.random()
            if p_prob < self.args.null_prompt_prob:
                prompt = ""
            else:
                prompt = scene["text"]
        else:
            prompt = scene["text"]

        image_tokens_path = scene["image"]

        # handle different dataset fps for post training
        fps = self.get_fps_for_path(image_tokens_path)
        if fps is not None:
            self.action_frames = fps

        if self.T > 1 and self.video_format == "interleave":
            if len(image_tokens_path) > self.T * self.action_frames:
                frames_num = self.T * self.action_frames
            else:
                frames_num = (len(image_tokens_path) // self.action_frames) * self.action_frames
        else:
            frames_num = self.action_frames if len(image_tokens_path) >= self.action_frames else len(image_tokens_path)

        # use action information
        if self.actions:
            action = scene["action"]
            if self.use_gripper:
                gripper = scene["gripper_image"]
                image_tokens, action_tokens, gripper_tokens = self.random_frames_to_tensor(image_tokens_path,
                                                                                           frames_num,
                                                                                           action_prompt=action,
                                                                                           gripper=gripper)
            else:
                image_tokens, action_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num,
                                                                           action_prompt=action)

            if self.video_format == "interleave":
                if self.actions_format == "fast":
                    if isinstance(action_tokens, list):
                        tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
                        # Concatenate tensors along the first dimension
                        action_tokens = torch.cat(tensor_list, dim=0)
                    action_tokens = action_tokens.reshape(-1, self.action_frames, action_tokens.shape[-1])
                    action_ids = self.action_tokenizer(action_tokens)
                    self.last_vocab_idx = self.tokenizer.pad_token_id - 1
                    action_ids = [self.last_vocab_idx - torch.tensor(id) for id in action_ids]

                else:
                    raise ValueError(f"Invalid actions_format: {self.actions_format}")
            else:
                if self.actions_format == "openvla":
                    action_tokens = action_tokens.flatten()
                    action_ids = self.action_tokenizer(action_tokens)

                    # Debugging
                    # action_debug = self.action_tokenizer.decode_token_ids_to_actions(action_ids)
                    # error = action_tokens - action_debug
                elif self.actions_format == "text":
                    action_str = "\n".join(",".join(f"{num:.2f}" for num in row) for row in action_tokens)
                    action_prompt = self.act_template.format(action_prompt=action_str)
                elif self.actions_format == "continuous":
                    action_continuous = action_tokens
                elif self.actions_format == "fast":
                    if isinstance(action_tokens, list):
                        tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
                        # Concatenate tensors along the first dimension
                        action_tokens = torch.cat(tensor_list, dim=0)
                    action_ids = self.action_tokenizer(action_tokens)[0]
                    # action_decode = self.action_tokenizer.decode([action_ids])
                    self.last_vocab_idx = self.tokenizer.pad_token_id - 1
                    action_ids = [self.last_vocab_idx - id for id in action_ids]
                else:
                    raise ValueError(f"Invalid actions_format: {self.actions_format}")
        else:
            if self.use_gripper:
                gripper = scene["gripper_image"]
                image_tokens, gripper_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num,
                                                                            gripper=gripper)
            else:
                image_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num)
                # video VLA
        if self.video_format == "interleave":
            text_prompt = self.tokenizer.bos_token + prompt
            image_tokens = image_tokens[0::self.action_frames, ...]
            if self.use_gripper:
                gripper_tokens = gripper_tokens[0::self.action_frames, ...]

            sample_text = self.tokenizer(text_prompt, padding=False, return_token_type_ids=False, return_tensors="pt")
            sample_input_ids = sample_text["input_ids"][0]
            sample_attention_mask = sample_text["attention_mask"][0]

            labels = torch.full((self.tokenizer.model_max_length,), fill_value=-100, dtype=torch.long)
            for i in range(len(image_tokens)):
                image_prompt = self.format_video_prompt(image_tokens[i:i + 1])
                if self.use_gripper:
                    gripper_prompt = self.format_video_prompt(gripper_tokens[i:i + 1])
                    image_prompt += gripper_prompt
                sample_img = self.tokenizer(image_prompt, padding=False, return_token_type_ids=False,
                                            return_tensors="pt")
                image_input_ids = sample_img["input_ids"][0]
                image_attention_mask = sample_img["attention_mask"][0]
                if self.actions:
                    if self.actions_format == "fast":
                        action_sample = self.wrap_action_sequence(action_ids[i].tolist())
                        sample_input_ids = torch.cat([sample_input_ids, image_input_ids, action_sample], dim=-1)
                        sample_attention_mask = torch.cat([sample_attention_mask, image_attention_mask,
                                                           torch.ones_like(action_sample, dtype=torch.long)], dim=-1)
                        action_start = len(sample_input_ids) - len(action_sample)
                        action_end = len(sample_input_ids)
                        if self.args.apply_loss_on_only_action:
                            labels[action_start:action_end] = action_sample
                        else:  # Otherwise, fill both vision and action parts in the labels
                            labels[action_start - len(image_input_ids):action_start] = image_input_ids
                            labels[action_start:action_end] = action_sample
                else:
                    sample_input_ids = torch.cat([sample_input_ids, image_input_ids], dim=-1)
                    sample_attention_mask = torch.cat([sample_attention_mask, image_attention_mask], dim=-1)
                    labels[len(sample_input_ids) - len(image_input_ids):len(sample_input_ids)] = image_input_ids

            sample = self.tokenizer.pad(
                {
                    "input_ids": sample_input_ids,
                    "attention_mask": sample_attention_mask,
                    "labels": labels
                },
                padding="max_length",
                return_tensors="pt"
            )
            for k, v in sample.items():
                sample[k] = v.squeeze(0)
        # VLA Baseline (Img)
        else:
            image_tokens = image_tokens[0:self.T, ...]
            image_prompt = self.format_video_prompt(image_tokens)

            if self.use_gripper:
                gripper_tokens = gripper_tokens[0:self.T, ...]
                gripper_prompt = self.format_video_prompt(gripper_tokens)
                image_prompt = image_prompt + gripper_prompt

            if self.VL:
                p_prob_order = random.random()
                if p_prob_order < 0.5:
                    input = self.tokenizer.bos_token + prompt + image_prompt + self.tokenizer.eos_token
                else:
                    # input = self.tokenizer.bos_token + image_prompt + prompt
                    input = self.tokenizer.bos_token + self.chat_template.format(image_prompt=image_prompt,
                                                                                 text_prompt=prompt) + self.tokenizer.eos_token
            else:
                input = self.tokenizer.bos_token + prompt + image_prompt
                # 先不进行padding，后面统一padding
            sample = self.tokenizer(
                input,
                padding=False,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            labels = sample["input_ids"]

            # only use vision loss
            if self.args.apply_loss_on_only_vision:
                labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels,
                                     self.args.ignore_index)

            sample["labels"] = labels
            for k, v in sample.items():
                sample[k] = v.squeeze(0)

            # based on the actions_format, append the action information to the sample
            if self.actions:
                if self.actions_format == "openvla":
                    action_sample = self.wrap_action_sequence(action_ids)
                    sample["input_ids"] = torch.cat([sample["input_ids"], action_sample], dim=-1)

                    # Update attention_mask
                    action_mask = torch.ones_like(action_sample, dtype=torch.long)
                    sample["attention_mask"] = torch.cat([sample["attention_mask"], action_mask], dim=-1)

                    action_labels = action_sample.clone()  # Clone action_sample for labels
                    sample["labels"] = torch.cat([sample["labels"], action_labels], dim=-1)

                # FAST
                elif self.actions_format == "fast":
                    if self.args.apply_loss_on_only_action:
                        sample['labels'] = torch.full_like(sample['labels'], self.args.ignore_index)
                    sample = self.append_action_to_sample(sample, action_ids)

                # Flow Matching
                elif self.actions_format == "continuous":
                    boa_token_id = self.tokenizer.encode(self.tokenizer.boa_token)[0]
                    sample = self.append_boa_to_sample(sample, [boa_token_id])
                    sample["action"] = action_continuous

            # finally, do padding
            sample = self.tokenizer.pad(
                sample,
                padding="max_length",
                return_tensors="pt"
            )

            for k, v in sample.items():
                sample[k] = v.squeeze(0)

            if "labels" in sample:
                sample["labels"] = self.pad_tensor(sample["labels"], self.tokenizer.model_max_length,
                                                   self.args.ignore_index)
        return sample

    def append_action_to_sample(self, sample, action_ids):
        """
        将 action_ids 处理后，追加到 sample 中，包括 input_ids, attention_mask 和 labels。
        """
        action_sample = self.wrap_action_sequence(action_ids)
        action_mask = torch.ones_like(action_sample, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [action_sample, action_mask, action_sample.clone()]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        return sample

    def append_boa_to_sample(self, sample, action_ids):

        action_sample = torch.tensor(action_ids, dtype=torch.long)
        action_mask = torch.ones_like(action_sample, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"],
                              [action_sample, action_mask, action_sample.clone()]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        return sample

    def wrap_action_sequence(self, action_ids: List[int]) -> torch.Tensor:
        """
        Wraps a sequence of action token IDs with special tokens (beginning and end).

        Args:
            action_ids (List[int]): The sequence of action token IDs.

        Returns:
            torch.Tensor: A tensor containing the wrapped sequence.
        """
        # Encode the beginning and end action tokens
        action_begin = self.tokenizer.encode(self.tokenizer.boa_token)[0]
        action_end = self.tokenizer.encode(self.tokenizer.eoa_token)[0]
        # wrapped_action = [action_begin] + action_ids + [action_end]
        wrapped_action = [action_begin] + action_ids + [action_end]
        return torch.tensor(wrapped_action, dtype=torch.long)

    def format_video_prompt(self, video_tokens):
        # 假设video_tokens是一个形状为[frames, height, width]的张量
        frames, h, w = video_tokens.shape
        videostr = self.to_videostr(video_tokens)

        video_prompt = (
                self.tokenizer.boi_token +
                f"{frames}*{h}*{w}" +  # 视频的帧数、高度和宽度
                self.tokenizer.img_token +  # 视频开始标记
                videostr +
                self.tokenizer.eof_token +
                self.tokenizer.eoi_token
        )

        return video_prompt

    def to_videostr(self, video_tokens):
        frame_str_list = []
        for frame in video_tokens:
            frame_token_str = [
                self.args.visual_token_pattern.format(token_id=token_id)
                for token_id in frame.flatten()
            ]
            frame_str = "".join(frame_token_str)
            frame_str_list.append(frame_str)
        videostr = self.tokenizer.eof_token.join(frame_str_list)
        return videostr

    def format_image_prompt(self, image_tokens):
        h, w = image_tokens.shape
        imgstr = self.to_imgstr(image_tokens)

        image_prompt = (
                self.tokenizer.boi_token +
                f"{h}*{w}" +
                self.tokenizer.img_token +
                imgstr +
                self.tokenizer.eol_token +
                self.tokenizer.eof_token +
                self.tokenizer.eoi_token
        )

        return image_prompt

    def to_imgstr(self, image_tokens):
        image_token_str = [
            [
                self.args.visual_token_pattern.format(token_id=token_id)
                for token_id in token_row
            ]
            for token_row in image_tokens
        ]
        image_row_str = ["".join(token_row) for token_row in image_token_str]
        imgstr = self.tokenizer.eol_token.join(image_row_str)
        return imgstr


class Emu3DrivingDataset(Emu3SFTDataset):

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.use_previous_actions = args.use_previous_actions
        self.use_only_lidar = args.use_only_lidar
        self.use_lidar_and_image = args.use_lidar_and_image
        self.cur_idx = args.cur_frame_idx
        self.use_flip = args.use_flip
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)

        self.pickle_raw_prefix = '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/'
        self.local_prefix = '/sda1/shuyao_shang/VLA_Emu_Huawei'

    def random_frames_to_tensor(self, img_list, T, action_prompt=None, gripper=None, do_flip=False):
        start_idx = self.cur_idx
        selected_frames = []

        for image_path in img_list[start_idx:start_idx + 1]:
            if not image_path.startswith("/mnt"):  # lidar
                real_image_path = os.path.join(self.local_prefix, image_path)
            else:
                real_image_path = image_path.replace(self.pickle_raw_prefix, self.local_prefix)

            frame_data = np.load(real_image_path)
            if len(frame_data.shape) == 2:
                frame_data = np.expand_dims(frame_data, axis=0)

            selected_frames.append(frame_data)

        tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]
        img_tensor = torch.stack(tensor_frames, dim=1)

        selected_actions = action_prompt[start_idx:start_idx + T]
        return img_tensor.squeeze(0), selected_actions

    def train_test_split(self, test_size=0.05, seed=42):
        total_size = len(self.data)
        indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        split = int(total_size * (1 - test_size))
        train_indices = indices[:split]
        val_indices = indices[split:]

        train_set = Subset(self, train_indices)
        val_set = Subset(self, val_indices)
        return {"train": train_set, "test": val_set}

    def __getitem__(self, index: int):
        scene = self.data[index]
        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        if self.T > 1 and self.video_format == "interleave":
            if len(image_tokens_path) > self.T * self.action_frames:
                frames_num = self.T * self.action_frames
            else:
                frames_num = (len(image_tokens_path) // self.action_frames) * self.action_frames
        else:
            frames_num = self.action_frames if len(image_tokens_path) >= self.action_frames else len(image_tokens_path)

        do_flip = self.use_flip and self.rng.random() < 0.5

        action = scene["action"]
        if do_flip:
            action = action.copy()
            action[:, 1:] *= -1

        if self.use_only_lidar:
            image_tokens_path = scene["lidar"]
            image_tokens, action_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num,
                                                                       action_prompt=action, do_flip=do_flip)
        elif self.use_lidar_and_image:
            image_tokens, action_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num,
                                                                       action_prompt=action, do_flip=do_flip)

            lidar_tokens_path = scene["lidar"]
            lidar_tokens, action_tokens = self.random_frames_to_tensor(lidar_tokens_path, frames_num,
                                                                       action_prompt=action, do_flip=do_flip)
        else:
            image_tokens, action_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num,
                                                                       action_prompt=action, do_flip=do_flip)

        if self.actions_format == "fast":
            if isinstance(action_tokens, list):
                tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
                action_tokens = torch.cat(tensor_list, dim=0)
            action_tokens = torch.tensor(action_tokens, dtype=torch.float)
            # action ID变换
            action_ids = self.action_tokenizer(action_tokens)[0]
            self.last_vocab_idx = self.tokenizer.pad_token_id - 1
            action_ids = [self.last_vocab_idx - id for id in action_ids]
        else:
            raise ValueError(f"Invalid actions_format: {self.actions_format}")

        if self.use_lidar_and_image:
            image_prompt = self.format_video_prompt(image_tokens)
            lidar_prompt = self.format_video_prompt(lidar_tokens)
            input = self.tokenizer.bos_token + prompt + image_prompt + lidar_prompt
        else:
            image_prompt = self.format_video_prompt(image_tokens)
            input = self.tokenizer.bos_token + prompt + image_prompt

        sample = self.tokenizer(
            input,
            padding=False,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        sample["action"] = action_tokens
        labels = sample["input_ids"]

        if self.args.apply_loss_on_only_vision:
            labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels,
                                 self.args.ignore_index)

        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        if self.use_previous_actions:
            previous_actions = action[0:self.cur_idx]
            previous_action_ids = self.action_tokenizer(previous_actions)[0]
            previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]
            previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)

            # previous_action_sample = self.wrap_action_sequence(previous_action_ids)
            previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
            previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index,
                                                    dtype=torch.long)

            for key, value in zip(["input_ids", "attention_mask", "labels"],
                                  [previous_action_sample, previous_action_mask, previous_action_label]):
                sample[key] = torch.cat([sample[key], value], dim=-1)

        if self.actions_format == "fast":
            if self.args.apply_loss_on_only_action:
                sample['labels'] = torch.full_like(sample['labels'], self.args.ignore_index)
            sample = self.append_action_to_sample(sample, action_ids)

        sample = self.tokenizer.pad(
            sample,
            padding="max_length",
            return_tensors="pt"
        )

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        if "labels" in sample:
            sample["labels"] = self.pad_tensor(sample["labels"], self.tokenizer.model_max_length,
                                               self.args.ignore_index)

        return sample


class Emu3DrivingVAVADataset(Emu3SFTDataset):
    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.pre_action_frames = args.pre_action_frames  # 3
        self.use_previous_actions = args.use_previous_actions  # 8
        self.cur_idx = args.cur_frame_idx  # 3
        self.use_flip = args.use_flip
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)
        # 原始类别列表
        self.text_name_list = [
            "go left",
            "go straight",
            "go right",
            "unknown",
        ]

        # 生成 {str: one-hot tensor} 映射
        self.prompt2vec = {
            name: F.one_hot(torch.tensor(i), num_classes=len(self.text_name_list)).float()
            for i, name in enumerate(self.text_name_list)
        }

        self.indices = np.arange(len(self.data))  # 视图索引
        self.is_train = True

    def random_frames_to_tensor(self, img_list, T, num_frames, action_prompt=None, gripper=None, do_flip=False):
        start_idx = self.cur_idx  # 3
        selected_frames = []

        for image_path in img_list[start_idx - 2 * (num_frames - 1):start_idx + 1:2]:
            real_image_path = image_path
            real_image_path = image_path.replace("/home/yingyan.li/repo/VLA_Emu_Huawei", "/sda1/shuyao_shang/VLA_Emu_Huawei")
            real_image_path = real_image_path.replace("/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei","/sda1/shuyao_shang/VLA_Emu_Huawei")
            selected_frames.append(np.load(real_image_path).reshape(1, 18, 32))

        tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]
        img_tensor = torch.stack(tensor_frames, dim=1)

        selected_actions = np.array(action_prompt[start_idx:start_idx + T])
        return img_tensor.squeeze(0), selected_actions

    def train_test_split(self, test_size=0.05, seed=42):
        total_size = len(self.data)
        indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        split = int(total_size * (1 - test_size))
        train_indices = indices[:split]
        val_indices = indices[split:]

        train_set = Subset(self, train_indices)
        val_set = Subset(self, val_indices)
        return {"train": train_set, "test": val_set}

    def __getitem__(self, index: int):
        scene = self.data[index]

        # 如果scene有token这个key，Token转为16进制tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)  # 8 bytes
            token = torch.tensor(list(b), dtype=torch.uint8)  # shape [8]
        else:
            # token置为全0 tensor
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        if self.T > 1 and self.video_format == "interleave":
            if len(image_tokens_path) > self.T * self.action_frames:
                frames_num = self.T * self.action_frames
            else:
                frames_num = (len(image_tokens_path) // self.action_frames) * self.action_frames
        else:
            frames_num = self.action_frames if len(image_tokens_path) >= self.action_frames else len(image_tokens_path)

        do_flip = self.use_flip and self.rng.random() < 0.5

        if self.actions:
            action = scene["action"]
            pre_action = scene["pre_1s_action"]
            if do_flip:
                action = action.copy()
                action[:, 1:] *= -1
            # frames_num: 8, self.T: 1
            image_tokens, action_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num, self.T,
                                                                       action_prompt=action, do_flip=do_flip)
            # the first action just need two waypoints
            pre_image_tokens, pre_action_tokens = self.random_frames_to_tensor(pre_image_tokens_path, 2, self.T,
                                                                               action_prompt=pre_action,
                                                                               do_flip=do_flip)
            pre_action_tokens = np.array(pre_action_tokens)

        if self.actions_format == "fast":
            if isinstance(action_tokens, list):
                tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
                action_tokens = torch.cat(tensor_list, dim=0)

                pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
                pre_action_tokens = torch.cat(pre_tensor_list, dim=0)
            self.last_vocab_idx = self.tokenizer.pad_token_id - 1
            action_ids = self.action_tokenizer(action_tokens)[0]
            action_ids = [self.last_vocab_idx - id for id in action_ids]

            pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
            pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        image_prompt = self.format_video_prompt(image_tokens)
        # current image prompt don`t need bos_token`
        input = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        sample = self.tokenizer(
            input,
            padding=False,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        labels = sample["input_ids"]

        if self.args.apply_loss_on_only_vision:
            labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels,
                                 self.args.ignore_index)

        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(
            pre_input,
            padding=False,
            return_token_type_ids=False,
            return_tensors="pt",
        )
        pre_labels = pre_sample["input_ids"]

        if self.args.apply_loss_on_only_vision:
            pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels,
                                     self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        if self.actions:
            if self.use_previous_actions:
                previous_actions = action[0:self.cur_idx]
                previous_action_ids = self.action_tokenizer(previous_actions)[0]
                previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]
                previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
                previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
                previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index,
                                                        dtype=torch.long)

                pre_previous_actions = np.array(pre_action[0:self.cur_idx])
                pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
                pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]
                pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
                pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
                pre_previous_action_label = torch.full_like(pre_previous_action_sample,
                                                            fill_value=self.args.ignore_index, dtype=torch.long)

                for key, value in zip(["input_ids", "attention_mask", "labels"],
                                      [previous_action_sample, previous_action_mask, previous_action_label]):
                    sample[key] = torch.cat([sample[key], value], dim=-1)

                for key, value in zip(["input_ids", "attention_mask", "labels"],
                                      [pre_previous_action_sample, pre_previous_action_mask,
                                       pre_previous_action_label]):
                    pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

            if self.actions_format == "fast":
                if self.args.apply_loss_on_only_action:
                    sample['labels'] = torch.full_like(sample['labels'], self.args.ignore_index)
                    pre_sample['labels'] = torch.full_like(pre_sample['labels'], self.args.ignore_index)

                sample = self.append_action_to_sample(sample, action_ids)
                pre_sample = self.append_action_to_sample(pre_sample, pre_action_ids)

            for k, _ in sample.items():
                sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

            # action expert 需要的continous action
            sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
            sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
            sample["cmd"] = self.prompt2vec[prompt]

            sample = self.tokenizer.pad(
                sample,
                padding="max_length",
                return_tensors="pt"
            )

            for k, v in sample.items():
                sample[k] = v.squeeze(0)

            if "labels" in sample:
                sample["labels"] = self.pad_tensor(sample["labels"], self.tokenizer.model_max_length,
                                                   self.args.ignore_index)

        sample['token'] = token

        return sample


class Emu3DrivingVAVA_AR_Dataset(Emu3DrivingVAVADataset):
    """
    专用于 Emu3AutoRegressive 训练/推理的数据集：
    - 产出完整的 VLM 输入序列：vlm_input_ids / vlm_attention_mask（包含两段 <boa>...<eoa>）。
    - 从完整序列尾部截取第二段 <boa>...<eoa> 作为 AR 的 action_input_ids 与 labels。
    - 同时提供 pre_action（连续）、cmd（one-hot）以供模型构造 <state> token。
    注意：不再把完整序列作为 labels 回传；labels 专用于 AR 的 token 监督。
    """

    def __len__(self):
        return len(self.indices)

    def train_test_split(self, test_size=0.01, seed=42):
        total_size = len(self.data)
        all_indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(all_indices)

        split = int(total_size * (1 - test_size))
        train_indices = all_indices[:split]
        val_indices = all_indices[split:]

        # 做两个浅拷贝，分别设置视图与标记
        train_set = copy.copy(self)
        val_set = copy.copy(self)

        train_set.indices = train_indices
        val_set.indices = val_indices

        train_set.is_train = True
        val_set.is_train = False

        return {"train": train_set, "test": val_set}

    def __getitem__(self, index: int):
        real_index = self.indices[index]  # 用视图索引映射到原始 data
        scene = self.data[real_index]

        # 如果scene有token这个key，Token转为16进制tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)  # 8 bytes
            token = torch.tensor(list(b), dtype=torch.uint8)  # shape [8]
        else:
            # token置为全0 tensor
            token = torch.zeros(8, dtype=torch.uint8)

        # 当前与前一秒提示与图像序列
        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        # 采样帧数
        if self.T > 1 and self.video_format == "interleave":
            if len(image_tokens_path) > self.T * self.action_frames:
                frames_num = self.T * self.action_frames
            else:
                frames_num = (len(image_tokens_path) // self.action_frames) * self.action_frames
        else:
            frames_num = self.action_frames if len(image_tokens_path) >= self.action_frames else len(image_tokens_path)

        do_flip = self.use_flip and self.rng.random() < 0.5

        # 动作（连续）
        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 图像与动作采样（当前与前一秒）
        image_tokens, action_tokens = self.random_frames_to_tensor(
            image_tokens_path, frames_num, self.T, action_prompt=action, do_flip=do_flip
        )
        pre_image_tokens, pre_action_tokens = self.random_frames_to_tensor(
            pre_image_tokens_path, 2, self.T, action_prompt=pre_action, do_flip=do_flip
        )
        pre_action_tokens = np.array(pre_action_tokens)

        # 离散动作 ids（fast）
        if self.actions_format != "fast":
            raise ValueError(f"Invalid actions_format for AR dataset: {self.actions_format}")

        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]

        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # 文本+图像 prompt
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt  # 当前不加 bos

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码
        sample = self.tokenizer(
            input_text, padding=False, return_token_type_ids=False, return_tensors="pt",
        )
        for k, v in sample.items():
            sample[k] = v.squeeze(0)
        # 初始化 labels 为 ignore_index，便于后续追加 action 时对齐长度
        sample["labels"] = torch.full_like(sample["input_ids"], fill_value=self.args.ignore_index)

        pre_sample = self.tokenizer(
            pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt",
        )
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)
        pre_sample["labels"] = torch.full_like(pre_sample["input_ids"], fill_value=self.args.ignore_index)

        # 拼接 previous actions（若需要）
        if self.use_previous_actions:
            previous_actions = np.array(action[0:self.cur_idx])
            previous_action_ids = self.action_tokenizer(previous_actions)[0]
            previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]
            prev_action_tensor = torch.tensor(previous_action_ids, dtype=torch.long)
            prev_mask = torch.ones_like(prev_action_tensor, dtype=torch.long)
            prev_label = torch.full_like(prev_action_tensor, fill_value=self.args.ignore_index, dtype=torch.long)

            for key, value in zip(["input_ids", "attention_mask", "labels"],
                                  [prev_action_tensor, prev_mask, prev_label]):
                sample[key] = torch.cat([sample[key], value], dim=-1)

            pre_previous_actions = np.array(pre_action[0:self.cur_idx])
            pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
            pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]
            pre_prev_action_tensor = torch.tensor(pre_previous_action_ids, dtype=torch.long)
            pre_prev_mask = torch.ones_like(pre_prev_action_tensor, dtype=torch.long)
            pre_prev_label = torch.full_like(pre_prev_action_tensor, fill_value=self.args.ignore_index,
                                             dtype=torch.long)
            for key, value in zip(["input_ids", "attention_mask", "labels"],
                                  [pre_prev_action_tensor, pre_prev_mask, pre_prev_label]):
                pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 追加 <boa>action<eoa>
        sample = self.append_action_to_sample(sample, action_ids)
        pre_sample = self.append_action_to_sample(pre_sample, pre_action_ids)

        # 完整序列：先前一秒，再当前
        full = {}
        for k in sample.keys():
            full[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 对完整序列做 max_length padding（只用于 VLM 通道）
        full = self.tokenizer.pad(full, padding="max_length", return_tensors="pt")
        full = {k: v.squeeze(0) for k, v in full.items()}

        # 从尾部截取第二段 <boa>...<eoa> 作为 AR 输入/label
        boa_token_id = self.tokenizer.encode(self.tokenizer.boa_token)[0]
        eoa_token_id = self.tokenizer.encode(self.tokenizer.eoa_token)[0]
        vlm_ids_no_pad = full["input_ids"][full["attention_mask"].bool()]

        boa_positions = (vlm_ids_no_pad == boa_token_id).nonzero(as_tuple=False).flatten()
        if boa_positions.numel() < 2:
            # 保险：若仅找到1个 <boa>，则使用最后一个
            boa_idx = boa_positions[-1].item()
        else:
            boa_idx = boa_positions[-1].item()
        # 从 boa_idx 往后找 eoa
        try:
            eoa_rel_idx = (vlm_ids_no_pad[boa_idx:] == eoa_token_id).nonzero(as_tuple=False).flatten()[0].item()
        except IndexError:
            raise RuntimeError("无法在完整序列中定位 <eoa>，请检查数据构造是否包含动作片段")
        eoa_idx = boa_idx + eoa_rel_idx

        action_ids_tensor = vlm_ids_no_pad[boa_idx:eoa_idx + 1]

        # 构造 VLM 监督标签：
        # - vision token：参与监督（非视觉文本被 -100 掩蔽）
        # - 追加的当前 action token（最后一段 <boa>...<eoa>）：参与监督
        # - 之前动作与 PAD：被 -100 掩蔽
        vlm_input_ids_full = full["input_ids"].clone()
        vlm_attn_mask_full = full["attention_mask"]

        # 基于 attention_mask 屏蔽 PAD
        vlm_labels_full = vlm_input_ids_full.clone()
        vlm_labels_full[vlm_attn_mask_full == 0] = self.args.ignore_index

        # 视觉 token 区间 [bov, eov]
        vision_mask_full = (vlm_input_ids_full >= self.bov) & (vlm_input_ids_full <= self.eov)

        # 计算最后一段 <boa>...<eoa> 的位置（映射回 padding 后的 index）
        nonpad_positions = torch.nonzero(vlm_attn_mask_full, as_tuple=False).flatten()
        action_pos_full = nonpad_positions[boa_idx:eoa_idx + 1]
        action_mask_full = torch.zeros_like(vlm_attn_mask_full, dtype=torch.bool)
        action_mask_full[action_pos_full] = True

        # 仅保留 vision 或 最后一段 action 的标签，其余置为 -100
        keep_mask_full = vision_mask_full | action_mask_full
        vlm_labels_full = torch.where(
            keep_mask_full,
            vlm_labels_full,
            torch.full_like(vlm_labels_full, self.args.ignore_index)
        )

        # 固定长度 padding 到 15; 超长截断并确保以 <eoa> 结尾
        MAX_AR_LEN = 15
        pad_id = self.tokenizer.pad_token_id
        if action_ids_tensor.shape[0] >= MAX_AR_LEN:
            action_fixed = action_ids_tensor[:MAX_AR_LEN].clone()
            action_fixed[-1] = eoa_token_id  # 保证结尾为 <eoa>
            labels_fixed = action_fixed.clone()
        else:
            pad_len = MAX_AR_LEN - action_ids_tensor.shape[0]
            action_fixed = torch.cat([
                action_ids_tensor,
                torch.full((pad_len,), pad_id, dtype=action_ids_tensor.dtype)
            ], dim=0)
            labels_fixed = torch.cat([
                action_ids_tensor,
                torch.full((pad_len,), self.args.ignore_index, dtype=torch.long)
            ], dim=0)

        # 输出字典（仅保留必要字段）
        out = {
            "input_ids": action_fixed,
            "vlm_input_ids": full["input_ids"],
            "vlm_attention_mask": full["attention_mask"],
            "vlm_labels": vlm_labels_full,
            "action_input_ids": action_fixed,  # 固定 15 长度
            "labels": labels_fixed,  # pad 区域使用 ignore_index
            # 连续动作与状态
            "action": torch.tensor(action_tokens, dtype=torch.float),
            "pre_action": torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float),
            "cmd": self.prompt2vec[prompt],
            "token": token
        }

        return out


class Emu3Driving_LatentActionTokenizer_raw_image_Dataset(Emu3SFTDataset):
    """
    Dataset for training a Latent Action VQ-VAE tokenizer on driving data.
    - Uses scene["image"] as img_t and scene["pre_1s_image"] as img_{t+1} (per user spec)
    - Wraps both with the standard format_video_prompt
    - Concatenates pre_1s (with BOS) then current (no BOS) to match Emu3DrivingVAVADataset formatting
    - No text and no action are used/returned
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer", is_train: bool = True):
        super().__init__(args, tokenizer=tokenizer)
        # Follow driving datasets' convention for deterministic frame selection
        self.cur_idx = args.cur_frame_idx if hasattr(args, "cur_frame_idx") else 3
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)
        # 生成 {str: one-hot tensor} 映射
        self.text_name_list = [
            "go left",
            "go straight",
            "go right",
            "unknown",
        ]
        self.prompt2vec = {
            name: F.one_hot(torch.tensor(i), num_classes=len(self.text_name_list)).float()
            for i, name in enumerate(self.text_name_list)
        }

        self.is_train = is_train
        if self.is_train:
            self.random_pair_sampling = True
        else:
            self.random_pair_sampling = False

        self.indices = np.arange(len(self.data))  # 视图索引

        if "nuplan" in self.args.data_path:
            self.use_nuplan_data = True
        else:
            self.use_nuplan_data = False

        if self.use_nuplan_data:
            self._Q01 = np.array([-0.015737286419245877, -0.13853771457343456, -0.1341007161638244], dtype=np.float64)
            self._Q99 = np.array([6.729303607290677, 0.16240628856753858, 0.1347760371865045], dtype=np.float64)
        else:
            self._Q01 = np.array([-0.01789146974507183, -0.19088272509455573, -0.1892357842470911], dtype=np.float64)
            self._Q99 = np.array([6.199554522088146, 0.24262804072441968, 0.1804889553518122], dtype=np.float64)

        # Optional BEV support (for aux BEV loss in LAT)
        self.use_bev = hasattr(args, "bev_root") and args.bev_root is not None
        self.bev_root = getattr(args, "bev_root", "")
        self.bev_future_offset = int(getattr(args, "bev_future_offset", 2))
        self.bev_num_classes = int(getattr(args, "bev_num_classes", 7))

    def train_test_split(self, test_size=0.01, seed=42):
        total_size = len(self.data)
        all_indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(all_indices)

        split = int(total_size * (1 - test_size))
        train_indices = all_indices[:split]
        val_indices = all_indices[split:]

        # 做两个浅拷贝，分别设置视图与标记
        train_set = copy.copy(self)
        val_set = copy.copy(self)

        train_set.indices = train_indices
        val_set.indices = val_indices

        train_set.is_train = True
        val_set.is_train = False

        # 你如果想让训练集随机采样、验证集固定帧，可在这里切换开关
        train_set.random_pair_sampling = True
        val_set.random_pair_sampling = False

        return {"train": train_set, "test": val_set}

    def _npy_to_raw_image_path(self, npy_path: str) -> str:
        scene = os.path.basename(os.path.dirname(npy_path))
        stem = os.path.splitext(os.path.basename(npy_path))[0]
        base = "/mnt/vdb1/weisong.liu/data/nuplan/images"
        return os.path.join(base, scene, "CAM_F0", f"{stem}.jpg")

    def load_raw_image_tensor(self, npy_path: str) -> torch.Tensor:
        img_file = self._npy_to_raw_image_path(npy_path)
        img = Image.open(img_file).convert("RGB")
        # Resize: width=256, height=144
        img = img.resize((256, 144))
        arr = np.asarray(img, dtype=np.uint8)
        ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0  # 值域[0,1], shape: (3, 144, 256)
        ten = (ten - 0.5) / 0.5  # 值域[-1,1]
        return ten

    def convert_relative_action_to_global_action(self, fut_action: np.ndarray) -> np.ndarray:
        # Denormalize : (N,3) -> (dx, dy, dyaw)
        rel = 0.5 * (fut_action + 1.0) * (self._Q99 - self._Q01) + self._Q01
        x = y = yaw = 0.0
        for dx, dy, dyaw in rel:
            c, s = np.cos(yaw), np.sin(yaw)
            x += c * dx - s * dy
            y += s * dx + c * dy
            yaw += dyaw
        return np.array([x, y, yaw])

    def _load_bev_sequence(self, token: str) -> np.ndarray:
        bev_path = osp.join(self.bev_root, f"{token}.npy")
        if not osp.exists(bev_path):
            raise FileNotFoundError(f"BEV map not found at {bev_path}")
        bev = np.load(bev_path)
        if bev.ndim != 3:
            raise ValueError(f"Expected BEV map with 3 dims [T,H,W], got shape {bev.shape} at {bev_path}")
        return bev

    def __len__(self):
        if self.use_nuplan_data:
            return len(self.indices) * 200
        if self.is_train:
            return len(self.indices) * 10
        else:
            return len(self.indices)

    def __getitem__(self, index: int):
        len_data = len(self.indices)
        index = index % len_data
        real_index = self.indices[index]  # 用视图索引映射到原始 data
        scene = self.data[real_index]

        # token（如存在）转为 uint8 tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        if self.random_pair_sampling:
            if self.use_nuplan_data:
                cur_idx = self.rng.randint(0, len(scene["image"]) - 11)
            else:
                cur_idx = self.rng.randint(0, len(scene["image"]) - 3)
        else:
            cur_idx = 3

        # Current and next
        image_tokens_path = scene["image"]

        # 动作（连续）
        prompt = scene["text"][cur_idx]  # O_{t} prompt
        if self.use_nuplan_data:
            fut_action = scene["action"][cur_idx][:2]
        else:
            fut_action = scene["action"][cur_idx:cur_idx + 2]

        # abs_action
        abs_fut_action = self.convert_relative_action_to_global_action(np.array(fut_action))

        img_cur_raw = self.load_raw_image_tensor(image_tokens_path[cur_idx])

        if self.use_nuplan_data:
            img_fut_raw = self.load_raw_image_tensor(image_tokens_path[cur_idx + 10])
        else:
            img_fut_raw = self.load_raw_image_tensor(image_tokens_path[cur_idx + 2])

        sample = {
            "input_ids": torch.tensor([0]),
            "img_cur_raw": img_cur_raw,
            "img_fut_raw": img_fut_raw,
            "fut_action": torch.tensor(np.array(fut_action)),
            "abs_fut_action": torch.tensor(abs_fut_action),
            "cmd": self.prompt2vec[prompt],
            "token": token,
        }

        # Optional BEV maps for auxiliary loss
        if self.use_bev:
            token_hex = scene.get("token", None)
            if token_hex is None:
                raise ValueError("use_bev is True but scene has no 'token' field.")
            bev_seq = self._load_bev_sequence(token_hex)
            target_idx = cur_idx + self.bev_future_offset
            if target_idx >= bev_seq.shape[0]:
                raise ValueError(f"BEV sequence too short: len={bev_seq.shape[0]}, required index {target_idx}")
            bev_cur = torch.from_numpy(bev_seq[cur_idx]).long()
            bev_fut = torch.from_numpy(bev_seq[target_idx]).long()
            sample["bev_cur_map"] = bev_cur
            sample["bev_fut_map"] = bev_fut

        return sample


class Emu3Driving_LatentActionTokenizer_raw_image_bench2drive_Dataset(Emu3SFTDataset):
    """
    Dataset for bench2drive raw-image LAT.

    - Scenes are collected from <base_root>/data/simlingo/*/*/*/Town*
    - Routes are filtered by results.json.gz (failed routes removed)
    - Images are from <route>/rgb/*.jpg
    - Measurements are from <route>/measurements/*.json.gz
    - Images: 1024x512 -> 512x256
    - abs_fut_action = delta of (x, y, yaw) from pos_global/theta
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer", is_train: bool = True):
        Dataset.__init__(self)
        self.args = args
        self.tokenizer = tokenizer

        self.cur_idx = getattr(args, "cur_frame_idx", 0)
        self.future_offset = int(getattr(args, "future_offset", 5))
        self.scene_repeat = int(getattr(args, "scene_repeat", 100))
        self.min_frame_idx = int(getattr(args, "min_frame_idx", 10))
        self.rng = random.Random(getattr(args, "seed", 42))

        self.is_train = is_train
        self.random_pair_sampling = bool(is_train)

        self.repo_path = getattr(args, "repo_path", "")
        self.data_path = getattr(args, "data_path", "/mnt/vdb1/bing.zhan/public_datasets/simlingo")
        base_root = self.data_path
        self.base_root = osp.normpath(base_root)

        self.total_routes = 0
        self.crashed_routes = 0
        self.fail_reasons = {}

        self.scene_img_paths = {}
        self.scene_meas_paths = {}
        self.scene_valid_frames = {}

        route_dirs = glob.glob(osp.join(self.base_root, "data", "simlingo", "*", "*", "*", "Town*"))
        route_dirs.sort()
        route_dirs = self._filter_routes(route_dirs)

        for route_dir in route_dirs:
            img_map = self._index_files(osp.join(route_dir, "rgb"), ".jpg")
            meas_map = self._index_files(osp.join(route_dir, "measurements"), ".json.gz")
            if not img_map or not meas_map:
                continue

            valid = []
            for idx in img_map.keys():
                if idx < self.min_frame_idx:
                    continue
                fut_idx = idx + self.future_offset
                if idx in meas_map and fut_idx in img_map and fut_idx in meas_map:
                    valid.append(idx)

            if valid:
                self.scene_img_paths[route_dir] = img_map
                self.scene_meas_paths[route_dir] = meas_map
                self.scene_valid_frames[route_dir] = sorted(valid)

        self.scene_names = sorted(self.scene_valid_frames.keys())
        if not self.scene_names:
            raise ValueError("No valid bench2drive scenes found after filtering.")

    def _count_fail(self, key: str) -> None:
        self.fail_reasons[key] = self.fail_reasons.get(key, 0) + 1

    def _load_gzip_json(self, path: str) -> dict:
        with gzip.open(path, "rt") as f:
            return json.load(f)

    def _filter_routes(self, route_dirs):
        kept = []
        for route_dir in route_dirs:
            result_path = osp.join(route_dir, "results.json.gz")
            if not osp.isfile(result_path):
                self.total_routes += 1
                self.crashed_routes += 1
                self._count_fail("no_results.json")
                continue

            self.total_routes += 1
            try:
                results_route = self._load_gzip_json(result_path)
            except Exception:
                self.crashed_routes += 1
                self._count_fail("results.json_load_error")
                continue

            scores = results_route.get("scores", {})
            score_composed = scores.get("score_composed", 0.0)
            if score_composed < 100.0:
                score_route = scores.get("score_route", 0.0)
                infractions = results_route.get("infractions", {})
                min_speed = infractions.get("min_speed_infractions", [])
                outside = infractions.get("outside_route_lanes", [])
                num_infractions = results_route.get("num_infractions", 0)
                cond1 = score_route > 94.0
                cond2 = num_infractions == (len(min_speed) + len(outside))
                if not (cond1 and cond2):
                    self.crashed_routes += 1
                    self._count_fail("route_crashed")
                    continue

            kept.append(route_dir)
        return kept

    def _index_files(self, folder: str, suffix: str) -> dict:
        if not osp.isdir(folder):
            raise ValueError(f"Folder not found: {folder}")
        mapping = {}
        for path in glob.glob(osp.join(folder, f"*{suffix}")):
            name = osp.basename(path)
            if not name.endswith(suffix):
                continue
            stem = name[:-len(suffix)]
            if not stem.isdigit():
                continue
            mapping[int(stem)] = path
        return mapping

    def train_test_split(self, test_size=0.01, seed=42):
        rng = np.random.default_rng(seed)

        train_set = copy.copy(self)
        val_set = copy.copy(self)

        train_set.scene_valid_frames = {}
        val_set.scene_valid_frames = {}

        for folder in self.scene_names:
            frames = list(self.scene_valid_frames.get(folder, []))
            if not frames:
                continue
            rng.shuffle(frames)
            if test_size <= 0:
                val_count = 0
            else:
                val_count = max(1, int(len(frames) * test_size))
                if val_count >= len(frames):
                    val_count = len(frames) - 1
            val_frames = frames[:val_count]
            train_frames = frames[val_count:]

            if train_frames:
                train_set.scene_valid_frames[folder] = sorted(train_frames)
            if val_frames:
                val_set.scene_valid_frames[folder] = sorted(val_frames)

        train_set.scene_names = sorted(train_set.scene_valid_frames.keys())
        val_set.scene_names = sorted(val_set.scene_valid_frames.keys())

        train_set.is_train = True
        val_set.is_train = False

        train_set.random_pair_sampling = True
        val_set.random_pair_sampling = False

        return {"train": train_set, "test": val_set}

    def load_raw_image_tensor(self, img_path: str) -> torch.Tensor:
        img = Image.open(img_path).convert("RGB")
        img = img.resize((512, 256), resample=Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
        ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        ten = (ten - 0.5) / 0.5
        return ten

    def _load_pose(self, meas_path: str) -> np.ndarray:
        data = self._load_gzip_json(meas_path)
        pos = data.get("pos_global", None)
        theta = data.get("theta", None)
        if pos is None or theta is None:
            raise KeyError(f"Missing pos_global/theta in measurement: {meas_path}")
        return np.array([pos[0], pos[1], theta], dtype=np.float32)

    def _compute_abs_action(self, cur_pose: np.ndarray, fut_pose: np.ndarray) -> np.ndarray:
        dx = float(fut_pose[0] - cur_pose[0])
        dy = float(fut_pose[1] - cur_pose[1])
        dyaw = float(fut_pose[2] - cur_pose[2])
        return np.array([dx, dy, dyaw], dtype=np.float32)

    def __len__(self):
        return len(self.scene_names) * self.scene_repeat

    def __getitem__(self, index: int):
        if not self.scene_names:
            raise IndexError("No valid scenes available for bench2drive sampling.")

        scene_name = self.scene_names[index % len(self.scene_names)]
        valid_frames = self.scene_valid_frames[scene_name]
        if self.random_pair_sampling:
            cur_frame_idx = valid_frames[self.rng.randrange(len(valid_frames))]
        else:
            cur_pos = min(self.cur_idx, len(valid_frames) - 1)
            cur_frame_idx = valid_frames[cur_pos]

        fut_frame_idx = cur_frame_idx + self.future_offset

        img_cur_raw = self.load_raw_image_tensor(self.scene_img_paths[scene_name][cur_frame_idx])
        img_fut_raw = self.load_raw_image_tensor(self.scene_img_paths[scene_name][fut_frame_idx])

        cur_pose = self._load_pose(self.scene_meas_paths[scene_name][cur_frame_idx])
        fut_pose = self._load_pose(self.scene_meas_paths[scene_name][fut_frame_idx])
        abs_fut_action = self._compute_abs_action(cur_pose, fut_pose)

        sample = {
            "input_ids": torch.tensor([0]),
            "img_cur_raw": img_cur_raw,
            "img_fut_raw": img_fut_raw,
            "fut_action": torch.tensor(abs_fut_action, dtype=torch.float32),
            "abs_fut_action": torch.tensor(abs_fut_action, dtype=torch.float32),
        }

        return sample


class Emu3Driving_LatentActionTokenizer_raw_video_Dataset(Emu3Driving_LatentActionTokenizer_raw_image_Dataset):
    """
    Video variant for latent action tokenizer pretraining.
    Returns current raw image plus a stack of future raw frames (shape: [T, 3, 144, 256])
    and cumulative absolute action deltas for each horizon step.
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer", is_train: bool = True):
        super().__init__(args, tokenizer=tokenizer, is_train=is_train)
        self.future_T = getattr(args, "future_frames", 4)

    def _sample_cur_idx(self, scene):
        if self.use_nuplan_data:
            max_start = len(scene["image"]) - 5 * self.future_T - 1
        else:
            max_start = len(scene["image"]) - self.future_T - 1

        if max_start < 0:
            raise ValueError(f"Not enough frames for horizon {self.future_T}")

        if self.random_pair_sampling:
            return self.rng.randint(0, max_start)

        return min(3, max_start)

    def __getitem__(self, index: int):
        len_data = len(self.indices)
        index = index % len_data
        real_index = self.indices[index]
        scene = self.data[real_index]

        cur_idx = self._sample_cur_idx(scene)

        image_tokens_path = scene["image"]
        prompt = scene["text"][cur_idx]

        img_cur_raw = self.load_raw_image_tensor(image_tokens_path[cur_idx])

        # Collect future raw frames at 0.5s spacing (nuplan uses 0.1s data, so step=5)
        frame_step = 5 if self.use_nuplan_data else 1
        fut_frames = []
        for k in range(1, self.future_T + 1):
            fut_idx = cur_idx + frame_step * k
            fut_frames.append(self.load_raw_image_tensor(image_tokens_path[fut_idx]))
        img_fut_raw_video = torch.stack(fut_frames, dim=0) # [T, 3, 144, 256]

        # Build cumulative absolute action deltas for each horizon k
        abs_fut_actions = []
        for k in range(1, self.future_T + 1):
            if self.use_nuplan_data:
                rel_actions = scene["action"][cur_idx][:k]
            else:
                rel_actions = scene["action"][cur_idx:cur_idx + k]
            abs_fut_actions.append(self.convert_relative_action_to_global_action(np.array(rel_actions)))
        abs_fut_actions = torch.tensor(np.stack(abs_fut_actions), dtype=torch.float)

        return {
            "input_ids": torch.tensor([0]),
            "img_cur_raw": img_cur_raw, # [3, 144, 256]
            "img_fut_raw_video": img_fut_raw_video, # [T, 3, 144, 256]
            "abs_fut_action": abs_fut_actions, #   [T, 3]
            "cmd": self.prompt2vec[prompt],
        }


class Emu3Driving_LatentActionTokenizer_bev_Dataset(Emu3SFTDataset):
    """
    Latent action tokenizer dataset for BEV segmentation maps.
    Mirrors the raw-image LAT dataset but loads BEV maps from disk using the scene token.
    Each BEV .npy has shape [T, 128, 256] with integer classes in [0, bev_num_classes).
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer", is_train: bool = True):
        original_random = getattr(args, "random_frame_sampling", True)
        if not original_random:
            args.random_frame_sampling = True
        super().__init__(args, tokenizer=tokenizer)
        self.args = args
        self.tokenizer = tokenizer
        with open(args.data_path, "rb") as f:
            self.data = pickle.load(f)

        self.indices = np.arange(len(self.data))
        self.is_train = is_train
        self.random_pair_sampling = is_train
        self.rng = random.Random(args.seed if hasattr(args, "seed") else 42)
        self.cur_idx = getattr(args, "cur_frame_idx", 3)

        self.bev_root = getattr(args, "bev_root", "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/BEV_maps")
        self.future_offset = int(getattr(args, "bev_future_offset", 2))
        self.num_classes = int(getattr(args, "bev_num_classes", 7))

    def train_test_split(self, test_size=0.01, seed=42):
        total_size = len(self.data)
        all_indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(all_indices)

        split = int(total_size * (1 - test_size))
        train_indices = all_indices[:split]
        val_indices = all_indices[split:]

        train_set = copy.copy(self)
        val_set = copy.copy(self)

        train_set.indices = train_indices
        val_set.indices = val_indices

        train_set.is_train = True
        val_set.is_train = False

        train_set.random_pair_sampling = True
        val_set.random_pair_sampling = False

        return {"train": train_set, "test": val_set}

    def __len__(self):
        # Keep the same upsampling strategy as the raw-image LAT dataset for better randomness
        return len(self.indices) * 10

    def _load_bev_sequence(self, token: str) -> np.ndarray:
        bev_path = osp.join(self.bev_root, f"{token}.npy")
        if not osp.exists(bev_path):
            raise FileNotFoundError(f"BEV map not found at {bev_path}")
        bev = np.load(bev_path)
        if bev.ndim != 3:
            raise ValueError(f"Expected BEV map with 3 dims [T,H,W], got shape {bev.shape} at {bev_path}")
        return bev

    def _sample_cur_idx(self, seq_len: int) -> int:
        max_start = seq_len - self.future_offset - 1
        if max_start < 0:
            raise ValueError(f"Sequence too short ({seq_len}) for future_offset={self.future_offset}")
        if self.random_pair_sampling:
            return self.rng.randint(0, max_start)
        return min(self.cur_idx, max_start)

    def _token_to_tensor(self, token_hex):
        if token_hex is None:
            return torch.zeros(8, dtype=torch.uint8)
        if isinstance(token_hex, str):
            try:
                b = bytes.fromhex(token_hex)
                return torch.tensor(list(b), dtype=torch.uint8)
            except Exception:
                return torch.zeros(8, dtype=torch.uint8)
        return torch.tensor(token_hex, dtype=torch.uint8)

    def __getitem__(self, index: int):
        len_data = len(self.indices)
        index = index % len_data
        real_index = self.indices[index]
        scene = self.data[real_index]

        token_hex = scene.get("token", None)
        bev_seq = self._load_bev_sequence(token_hex)

        cur_idx = self._sample_cur_idx(bev_seq.shape[0])
        fut_idx = cur_idx + self.future_offset

        bev_cur = torch.from_numpy(bev_seq[cur_idx]).long()
        bev_fut = torch.from_numpy(bev_seq[fut_idx]).long()

        if bev_cur.max() >= self.num_classes or bev_fut.max() >= self.num_classes:
            raise ValueError(
                f"BEV classes exceed configured num_classes={self.num_classes} (max_cur={int(bev_cur.max())}, "
                f"max_fut={int(bev_fut.max())})"
            )

        token_tensor = self._token_to_tensor(token_hex)

        return {
            "input_ids": torch.tensor([0]),
            "bev_cur_map": bev_cur,
            "bev_fut_map": bev_fut,
            "token": token_tensor,
        }


class Emu3DrivingNuplan6VADataset(Emu3SFTDataset):
    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.use_previous_actions = args.use_previous_actions
        self.cur_idx = args.cur_frame_idx
        self.use_flip = args.use_flip
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)
        self.vq_root = args.vq_root if hasattr(args, 'vq_root') else ''
        self.pre_action_frames = args.pre_action_frames if hasattr(args, 'pre_action_frames') else 3
        self.resolution = args.resolution if hasattr(args, 'resolution') else (18, 32)
        self.action_hz = args.action_hz if hasattr(args, 'action_hz') else 2  # action采样频率，默认2hz
        self.va_pair_num = args.va_pair_num if hasattr(args, 'va_pair_num') else 6  # 每个样本的视觉-动作对数量

    def frames_to_tensor(self, img_list, action_prompt, cur_idx):
        selected_frames = [
            np.load(osp.join(self.vq_root, img_list[cur_idx])).reshape(1, *self.resolution)]  # [1, 18,32]
        tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]  # [1, 18,32]
        img_tensor = torch.stack(tensor_frames, dim=1)  # [1, 1, 18,32]
        selected_actions = np.array(action_prompt[cur_idx, :2])  # 只选择前两个动作, shape: (2, 3)
        return img_tensor.squeeze(0), selected_actions

    def train_test_split(self, test_size=0.05, seed=42):
        total_size = len(self.data)
        indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        split = int(total_size * (1 - test_size))
        train_indices = indices[:split]
        val_indices = indices[split:]

        train_set = Subset(self, train_indices)
        val_set = Subset(self, val_indices)
        return {"train": train_set, "test": val_set}

    def __getitem__(self, index: int):
        scene = self.data[index]

        start_idx = 15  # TODO: hard code
        end_idx = len(scene["text"]) - 10 * self.va_pair_num

        cur_idx = self.rng.randint(start_idx, end_idx - 1)

        idx_list = [cur_idx + 10 * i for i in range(self.va_pair_num)]

        image_tokens_path = scene["image"]

        # Prepare tensors for all pairs
        all_input_ids = []
        all_labels = []
        all_attention_masks = []

        for i, idx in enumerate(idx_list):
            action = scene["action"]
            prompt = scene["text"][idx]
            image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action,
                                                                cur_idx=idx)  # image_tokens: [1, 18, 32], action_tokens: [2, 3]

            action_ids = self.action_tokenizer(action_tokens)[0]
            self.last_vocab_idx = self.tokenizer.pad_token_id - 1
            action_ids = [self.last_vocab_idx - id for id in action_ids]

            image_prompt = self.format_video_prompt(image_tokens)
            if i == 0:
                input = self.tokenizer.bos_token + prompt + image_prompt
            else:
                input = prompt + image_prompt

            # sample变成 [Text, Image]
            sample = self.tokenizer(
                input,
                padding=False,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            labels = sample["input_ids"]

            if self.args.apply_loss_on_only_vision:
                labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels,
                                     self.args.ignore_index)

            sample["labels"] = labels
            for k, v in sample.items():
                sample[k] = v.squeeze(0)

            # 加入pre_action
            frame_interval = 5
            previous_actions = []
            for i in range(self.pre_action_frames):
                past_frame_idx = idx - (i + 1) * frame_interval
                if past_frame_idx >= 0:
                    previous_actions.append(action[past_frame_idx][0])
                else:
                    previous_actions.append(action[idx][0])
            previous_actions = previous_actions[::-1]
            previous_actions = np.array(previous_actions)

            previous_action_ids = self.action_tokenizer(previous_actions)[0]
            previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]
            previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)

            previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
            previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index,
                                                    dtype=torch.long)

            # sample变成 [Text, Image, Previous_Action]
            for key, value in zip(["input_ids", "attention_mask", "labels"],
                                  [previous_action_sample, previous_action_mask, previous_action_label]):
                sample[key] = torch.cat([sample[key], value], dim=-1)

            if self.args.apply_loss_on_only_action:
                sample['labels'] = torch.full_like(sample['labels'], self.args.ignore_index)

            # sample变成 [Text, Image, Previous_Action, <boa>, Action, <eoa>]
            sample = self.append_action_to_sample(sample, action_ids)

            all_input_ids.append(sample["input_ids"])
            all_labels.append(sample["labels"])
            all_attention_masks.append(sample["attention_mask"])

        sample['input_ids'] = torch.cat(all_input_ids, dim=-1)
        sample['labels'] = torch.cat(all_labels, dim=-1)
        sample['attention_mask'] = torch.cat(all_attention_masks, dim=-1)

        sample = self.tokenizer.pad(
            sample,
            padding="max_length",
            return_tensors="pt"
        )

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        if "labels" in sample:
            sample["labels"] = self.pad_tensor(sample["labels"], self.tokenizer.model_max_length,
                                               self.args.ignore_index)

        return sample


class Emu3DrivingNuplan6VDynADataset(Emu3SFTDataset):
    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.use_previous_actions = args.use_previous_actions
        self.cur_idx = args.cur_frame_idx
        self.use_flip = args.use_flip
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)
        self.vq_root = args.vq_root if hasattr(args, 'vq_root') else ''
        self.pre_action_frames = args.pre_action_frames if hasattr(args, 'pre_action_frames') else 3
        self.resolution = args.resolution if hasattr(args, 'resolution') else (18, 32)
        self.action_hz = args.action_hz if hasattr(args, 'action_hz') else 2  # action采样频率，默认2hz
        self.va_pair_num = args.va_pair_num if hasattr(args, 'va_pair_num') else 6  # 每个样本的视觉-动作对数量
        self.num_latent_tokens = args.num_latent_tokens if hasattr(args, 'num_latent_tokens') else 8
        self.interval = args.interval if hasattr(args, 'interval') else 20

    def wrap_dynamic_sequence(self, dynamic_ids: List[int]) -> torch.Tensor:
        dyn_begin = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        dyn_end = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        wrapped = [dyn_begin] + list(dynamic_ids) + [dyn_end]
        return torch.tensor(wrapped, dtype=torch.long)

    def append_dynamic_to_sample(self, sample, dynamic_ids: List[int]):
        """
        将动态码序列追加到 sample（只扩展 input_ids/attention_mask，labels 置为 ignore_index）。
        序列格式：[<bod>, Dynamic..., <eod>]
        """
        dyn_sample = self.wrap_dynamic_sequence(dynamic_ids)
        dyn_mask = torch.ones_like(dyn_sample, dtype=torch.long)
        dyn_label = dyn_sample.clone()

        for key, value in zip(["input_ids", "attention_mask", "labels"], [dyn_sample, dyn_mask, dyn_label]):
            sample[key] = torch.cat([sample[key], value], dim=-1)
        return sample

    def frames_to_tensor(self, img_list, action_prompt, cur_idx):
        selected_frames = [np.load(osp.join(self.vq_root, img_list[cur_idx])).reshape(1, 18, 32)]  # [1, 18,32]
        tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]  # [1, 18,32]
        img_tensor = torch.stack(tensor_frames, dim=1)  # [1, 1, 18, 32]
        selected_actions = np.array(action_prompt[cur_idx, :2])  # 只选择前两个动作, shape: (2, 3)
        return img_tensor.squeeze(0), selected_actions

    def train_test_split(self, test_size=0.05, seed=42):
        total_size = len(self.data)
        indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        split = int(total_size * (1 - test_size))
        train_indices = indices[:split]
        val_indices = indices[split:]

        train_set = Subset(self, train_indices)
        val_set = Subset(self, val_indices)
        return {"train": train_set, "test": val_set}

    def __getitem__(self, index: int):
        scene = self.data[index]

        start_idx = 15  # hard code
        end_idx = len(scene["text"]) - self.interval * self.va_pair_num

        cur_idx = self.rng.randint(start_idx, end_idx - 1)

        idx_list = [cur_idx + self.interval * i for i in range(self.va_pair_num)]

        image_tokens_path = scene["image"]

        # Prepare tensors for all pairs
        all_input_ids = []
        all_labels = []
        all_attention_masks = []

        for i, idx in enumerate(idx_list):
            action = scene["action"]
            prompt = scene["text"][idx]

            # image_tokens: [1, 18, 32], action_tokens: [2, 3]
            image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, cur_idx=idx)

            action_ids = self.action_tokenizer(action_tokens)[0]
            self.last_vocab_idx = self.tokenizer.pad_token_id - 1
            action_ids = [self.last_vocab_idx - id for id in action_ids]

            image_prompt = self.format_video_prompt(image_tokens)
            if i == 0:
                input = self.tokenizer.bos_token + prompt + image_prompt
            else:
                input = prompt + image_prompt

            # sample变成 [Text, Image]
            sample = self.tokenizer(input, padding=False, return_token_type_ids=False, return_tensors="pt")
            labels = sample["input_ids"]

            sample["labels"] = labels
            for k, v in sample.items():
                sample[k] = v.squeeze(0)

            # 加入pre_action
            frame_interval = 5
            previous_actions = []
            for i in range(self.pre_action_frames):
                past_frame_idx = idx - (i + 1) * frame_interval
                previous_actions.append(action[past_frame_idx][0])
            previous_actions = previous_actions[::-1]
            previous_actions = np.array(previous_actions)

            previous_action_ids = self.action_tokenizer(previous_actions)[0]
            previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]
            previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)

            previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
            previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

            # sample变成 [Text, Image, Previous_Action]
            for key, value in zip(["input_ids", "attention_mask", "labels"], [previous_action_sample, previous_action_mask, previous_action_label]):
                sample[key] = torch.cat([sample[key], value], dim=-1)

            # 计算 Dynamic 段：[<bod>, Dynamic, <eod>]
            dyn_indices = scene["dynamic"][idx]  # shape: (Q,)
            # 过滤无效项（若存在 -1）
            if isinstance(dyn_indices, list):
                dyn_indices = np.array(dyn_indices)
            dyn_indices = dyn_indices.astype(np.int64)
            # 要求必须都是0-127的值
            assert np.all(dyn_indices >= 0) and np.all(dyn_indices <= 127), f"Dynamic indices must be in the range of 0-127, but got {dyn_indices}"
            # 要求shape必须为self.num_latent_tokens
            assert dyn_indices.shape[0] == self.num_latent_tokens, "Latent code shape mismatch!"

            # 将 VQ indices 映射到词表（放在 action token 段之前）
            pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
            last_action_token_id = pad_id - 1
            action_vocab_size = 2048
            last_dynamic_token_id = last_action_token_id - action_vocab_size
            dyn_token_ids = (last_dynamic_token_id - torch.tensor(dyn_indices, dtype=torch.long)).tolist()

            # sample变成 [Text, Image, Previous_Action, <bod>, Dynamic, <eod>]
            sample = self.append_dynamic_to_sample(sample, dyn_token_ids)

            # sample变成 [Text, Image, Previous_Action, <bod>, Dynamic, <eod>, <boa>, Action, <eoa>]
            sample = self.append_action_to_sample(sample, action_ids)

            all_input_ids.append(sample["input_ids"])
            all_labels.append(sample["labels"])
            all_attention_masks.append(sample["attention_mask"])

        sample['input_ids'] = torch.cat(all_input_ids, dim=-1)
        sample['labels'] = torch.cat(all_labels, dim=-1)
        sample['attention_mask'] = torch.cat(all_attention_masks, dim=-1)

        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        if "labels" in sample:
            sample["labels"] = self.pad_tensor(sample["labels"], self.tokenizer.model_max_length, self.args.ignore_index)

        return sample


class Emu3DrivingVAVA_AR_Dataset_raw_image(Emu3DrivingVAVADataset):
    """
    专用于 Emu3AutoRegressive 训练/推理的数据集：
    - 产出完整的 VLM 输入序列：vlm_input_ids / vlm_attention_mask（包含两段 <boa>...<eoa>）。
    - 从完整序列尾部截取第二段 <boa>...<eoa> 作为 AR 的 action_input_ids 与 labels。
    - 同时提供 pre_action（连续）、cmd（one-hot）以供模型构造 <state> token。
    注意：不再把完整序列作为 labels 回传；labels 专用于 AR 的 token 监督。
    """

    def _npy_to_raw_image_path(self, npy_path: str) -> str:
        scene = os.path.basename(os.path.dirname(npy_path))
        stem = os.path.splitext(os.path.basename(npy_path))[0]
        base = "/mnt/vdb1/weisong.liu/data/nuplan/images"
        return os.path.join(base, scene, "CAM_F0", f"{stem}.jpg")

    def load_raw_image_tensor(self, npy_path: str) -> torch.Tensor:
        img_file = self._npy_to_raw_image_path(npy_path)
        img = Image.open(img_file).convert("RGB")
        # Resize: width=256, height=144
        img = img.resize((256, 144))
        arr = np.asarray(img, dtype=np.uint8)
        ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0  # 值域[0,1], shape: (3, 144, 256)
        ten = (ten - 0.5) / 0.5  # 值域[-1,1]
        return ten

    def frames_to_tensor(self, img_list, T, action_prompt):
        selected_frames = []
        image_path = img_list[self.cur_idx]
        selected_frames.append(np.load(image_path).reshape(1, 18, 32))

        tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]
        img_tensor = torch.stack(tensor_frames, dim=1)

        selected_actions = np.array(action_prompt[self.cur_idx:self.cur_idx + T])
        return img_tensor.squeeze(0), selected_actions

    def __getitem__(self, index: int):
        scene = self.data[index]
        assert self.cur_idx == 3, f"self.cur_idx!=3, but is {self.cur_idx}!"

        # 如果scene有token这个key，Token转为16进制tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)  # 8 bytes
            token = torch.tensor(list(b), dtype=torch.uint8)  # shape: [8]
        else:
            # token置为全0 tensor
            token = torch.zeros(8, dtype=torch.uint8)

        # 当前与前一秒提示与图像序列
        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        img_cur_raw = self.load_raw_image_tensor(image_tokens_path[self.cur_idx])
        img_fut_raw = self.load_raw_image_tensor(image_tokens_path[self.cur_idx + 2])

        # 动作（连续）
        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 图像与动作采样（当前与前一秒）
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, T=8, action_prompt=action)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, T=2,
                                                                    action_prompt=pre_action)
        pre_action_tokens = np.array(pre_action_tokens)

        # 离散动作 ids（fast）
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        # FAST token转为EMU3中的词表
        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - a_id for a_id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - pre_a_id for pre_a_id in pre_action_ids]

        # 文本+图像 prompt
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt  # 当前不加 bos

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        # 初始化 labels 为 ignore_index，便于后续追加 action 时对齐长度
        sample["labels"] = torch.full_like(sample["input_ids"], fill_value=self.args.ignore_index)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)
        # 初始化 labels 为 ignore_index，便于后续追加 action 时对齐长度
        pre_sample["labels"] = torch.full_like(pre_sample["input_ids"], fill_value=self.args.ignore_index)

        # 拼接 previous actions
        if self.use_previous_actions:
            previous_actions = np.array(action[0:self.cur_idx])  # [0,1,2]
            previous_action_ids = self.action_tokenizer(previous_actions)[0]
            previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]
            prev_action_tensor = torch.tensor(previous_action_ids, dtype=torch.long)
            prev_mask = torch.ones_like(prev_action_tensor, dtype=torch.long)
            prev_label = torch.full_like(prev_action_tensor, fill_value=self.args.ignore_index, dtype=torch.long)

            for key, value in zip(["input_ids", "attention_mask", "labels"],
                                  [prev_action_tensor, prev_mask, prev_label]):
                sample[key] = torch.cat([sample[key], value], dim=-1)

            pre_previous_actions = np.array(pre_action[0:self.cur_idx])  # [-2,-1,0]
            pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
            pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]
            pre_prev_action_tensor = torch.tensor(pre_previous_action_ids, dtype=torch.long)
            pre_prev_mask = torch.ones_like(pre_prev_action_tensor, dtype=torch.long)
            pre_prev_label = torch.full_like(pre_prev_action_tensor, fill_value=self.args.ignore_index,
                                             dtype=torch.long)
            for key, value in zip(["input_ids", "attention_mask", "labels"],
                                  [pre_prev_action_tensor, pre_prev_mask, pre_prev_label]):
                pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 追加 <boa>action<eoa>
        sample = self.append_action_to_sample(sample, action_ids)
        pre_sample = self.append_action_to_sample(pre_sample, pre_action_ids)

        # 完整序列：先前一秒，再当前
        full = {}
        for k in sample.keys():
            full[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 对完整序列做 max_length padding（只用于 VLM 通道）
        full = self.tokenizer.pad(full, padding="max_length", return_tensors="pt")
        full = {k: v.squeeze(0) for k, v in full.items()}

        # 从尾部截取第二段 <boa>...<eoa> 作为 AR 输入/label
        boa_token_id = self.tokenizer.encode(self.tokenizer.boa_token)[0]
        eoa_token_id = self.tokenizer.encode(self.tokenizer.eoa_token)[0]
        vlm_ids_no_pad = full["input_ids"][full["attention_mask"].bool()]

        boa_positions = (vlm_ids_no_pad == boa_token_id).nonzero(as_tuple=False).flatten()
        if boa_positions.numel() < 2:
            # 保险：若仅找到1个 <boa>，则使用最后一个
            assert ValueError
        else:
            boa_idx = boa_positions[-1].item()
        # 从 boa_idx 往后找 eoa
        try:
            eoa_rel_idx = (vlm_ids_no_pad[boa_idx:] == eoa_token_id).nonzero(as_tuple=False).flatten()[0].item()
        except IndexError:
            raise RuntimeError("无法在完整序列中定位 <eoa>，请检查数据构造是否包含动作片段")
        eoa_idx = boa_idx + eoa_rel_idx

        action_ids_tensor = vlm_ids_no_pad[boa_idx:eoa_idx + 1]

        # 构造 VLM 监督标签：
        # - vision token：参与监督（非视觉文本被 -100 掩蔽）
        # - 追加的当前 action token（最后一段 <boa>...<eoa>）：参与监督
        # - 之前动作与 PAD：被 -100 掩蔽
        vlm_input_ids_full = full["input_ids"].clone()
        vlm_attn_mask_full = full["attention_mask"]

        # 基于 attention_mask 屏蔽 PAD
        vlm_labels_full = vlm_input_ids_full.clone()
        vlm_labels_full[vlm_attn_mask_full == 0] = self.args.ignore_index

        # 视觉 token 区间 [bov, eov]
        vision_mask_full = (vlm_input_ids_full >= self.bov) & (vlm_input_ids_full <= self.eov)

        # 计算最后一段 <boa>...<eoa> 的位置（映射回 padding 后的 index）
        nonpad_positions = torch.nonzero(vlm_attn_mask_full, as_tuple=False).flatten()
        action_pos_full = nonpad_positions[boa_idx:eoa_idx + 1]
        action_mask_full = torch.zeros_like(vlm_attn_mask_full, dtype=torch.bool)
        action_mask_full[action_pos_full] = True

        # 仅保留 vision 或 最后一段 action 的标签，其余置为 -100
        keep_mask_full = vision_mask_full | action_mask_full
        vlm_labels_full = torch.where(
            keep_mask_full,
            vlm_labels_full,
            torch.full_like(vlm_labels_full, self.args.ignore_index)
        )

        # 固定长度 padding 到 15; 超长截断并确保以 <eoa> 结尾
        MAX_AR_LEN = 30
        pad_id = self.tokenizer.pad_token_id
        if action_ids_tensor.shape[0] >= MAX_AR_LEN:
            raise ValueError(f"AR input length {action_ids_tensor.shape[0]} exceeds {MAX_AR_LEN}")
        else:
            pad_len = MAX_AR_LEN - action_ids_tensor.shape[0]
            action_fixed = torch.cat([
                action_ids_tensor,
                torch.full((pad_len,), pad_id, dtype=action_ids_tensor.dtype)
            ], dim=0)
            labels_fixed = torch.cat([
                action_ids_tensor,
                torch.full((pad_len,), self.args.ignore_index, dtype=torch.long)
            ], dim=0)

        # 输出字典（仅保留必要字段）
        out = {
            "input_ids": action_fixed,
            "vlm_input_ids": full["input_ids"],
            "vlm_attention_mask": full["attention_mask"],
            "vlm_labels": vlm_labels_full,
            "action_input_ids": action_fixed,  # 固定 15 长度
            "labels": labels_fixed,  # pad 区域使用 ignore_index
            # 连续动作与状态
            "action": torch.tensor(action_tokens, dtype=torch.float),
            "pre_action": torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float),
            "cmd": self.prompt2vec[prompt],
            "token": token,
            # raw images
            "img_cur_raw": img_cur_raw,
            "img_fut_raw": img_fut_raw,
        }

        return out


class Emu3Driving_Navsim_2VA_Dataset(Emu3SFTDataset):
    """
    Navsim 专用 2VA 数据集。
    设计假设超参数固定为：
      - frames = 1
      - action_frames = 8
      - actions = True
      - actions_format = "fast"
      - use_previous_actions = True
    与 Emu3DrivingVAVADataset 在这些设定下的行为保持一致，只是去掉了条件分支。
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.action_frames = 8
        self.cur_idx = 3
        self.apply_loss_on_only_action = True
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)

        # 与 Emu3DrivingVAVADataset 保持一致的 prompt 编码
        self.text_name_list = [
            "go left",
            "go straight",
            "go right",
            "unknown",
        ]
        self.prompt2vec = {
            name: F.one_hot(torch.tensor(i), num_classes=len(self.text_name_list)).float()
            for i, name in enumerate(self.text_name_list)
        }

        self.indices = np.arange(len(self.data))
        self.is_train = True

    def norm_key(self,path: str) -> str:
        """
        把路径规一化成: scene/file.npy
        比如:
          '/mnt/vdb1/.../2021.10.05.07.49.39_veh-52_00934_01406/2e4733c788705e30.npy'
        -> '2021.10.05.07.49.39_veh-52_00934_01406/2e4733c788705e30.npy'
        """
        p = os.path.normpath(path)
        parts = p.split(os.sep)
        if len(parts) >= 2:
            return parts[-2] + '/' + parts[-1]
        else:
            return parts[-1]

    def frames_to_tensor(self, img_list, action_prompt, action_len, start_idx=3):
        """
        Navsim 简化版采样：
        - 始终使用固定帧索引 self.cur_idx
        - 图像只取这一帧
        - 动作从 cur_idx 开始取 action_len 个
        """
        start_idx = start_idx
        image_path = img_list[start_idx]
        image_path = self.norm_key(image_path)

        npy_base_path = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/vq_codes_low_res_corrected_merge"
        npy_path = os.path.join(npy_base_path, image_path)

        frame = np.load(npy_path).reshape(1, 18, 32)
        img_tensor = torch.from_numpy(frame)  # [1, 18, 32]

        selected_actions = np.array(action_prompt[start_idx:start_idx + action_len])
        return img_tensor, selected_actions

    def append_action_to_sample_with_labels(self, sample, action_ids, add_action_label: bool = True):
        """
        与 append_action_to_sample 类似，但可以通过 add_action_label 控制是否为追加的 action 段写入 label。
        当 add_action_label=False 时，该段在 labels 中全部置为 ignore_index。
        """
        action_sample = self.wrap_action_sequence(action_ids)
        action_mask = torch.ones_like(action_sample, dtype=torch.long)

        if add_action_label:
            action_labels = action_sample.clone()
        else:
            action_labels = torch.full_like(action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [action_sample, action_mask, action_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        return sample

    def train_test_split(self, test_size=0.05, seed=42):
        total_size = len(self.data)
        indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        split = int(total_size * (1 - test_size))
        train_indices = indices[:split]
        val_indices = indices[split:]

        train_set = Subset(self, train_indices)
        val_set = Subset(self, val_indices)
        return {"train": train_set, "test": val_set}

    def __getitem__(self, index: int):
        scene = self.data[index]

        # token（如存在）转为 uint8 tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 图像与动作采样（当前与前一秒）, Navsim 默认：当前段使用 8 个动作，pre_1s 段使用 2 个动作
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # fast 动作离散化（Navsim 默认 actions_format="fast"）
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        # FAST ID 映射到 VOCAB ID
        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # 文本+图像 prompt（当前不加 bos，pre_1s 段加 bos）
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码 + 视觉 token 监督, 变为[Text, Vision]
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        # 将非视觉 token 区间 [bov, eov] 的 label 置为 -100
        labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)
        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        pre_labels = pre_sample["input_ids"]
        pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        # 追加 previous actions, 变为[Text, Vision, Pre_act]
        previous_actions = action[0:self.cur_idx]
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]

        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
        previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]

        pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [previous_action_sample, previous_action_mask, previous_action_label],
        ):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [pre_previous_action_sample, pre_previous_action_mask, pre_previous_action_label],
        ):
            pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 将[Text, Vision, Pre_act]的label置为ignore_index
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # 追加 <boa> action <eoa>, 变为[Text, Vision, Pre_act, <boa>, action_ids, <eoa>]
        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # 拼接 pre_1s 段和当前段
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 额外返回连续动作与 cmd
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # padding 到 tokenizer.model_max_length
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        return sample


class Emu3Driving_Navsim_2VA_GRPO_Dataset(Emu3Driving_Navsim_2VA_Dataset):
    """
    GRPO dataset for Navsim 2VA:
      prompt_ids :=  <bos> pre_prompt pre_image  pre_prev_act  <boa> pre_act <eoa>
                     cur_prompt cur_image       cur_prev_act  <boa>
    Return:
      - "prompt": string prompt (decoded from prompt_ids)
      - "token": navsim token hex (for metric cache lookup)
      - "prompt_ids": (optional) torch.LongTensor,方便你对齐检查
    """

    def __len__(self):
        return len(self.data)

    def train_test_split(self, test_size=0.05, seed=42):
        total_size = len(self.data)
        indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        split = int(total_size * (1 - test_size))
        train_indices = indices[:split]
        val_indices = indices[split:]

        train_set = Subset(self, train_indices)
        val_set = Subset(self, val_indices)
        return {"train": train_set, "test": val_set}

    @staticmethod
    def _to_1d(x):
        # tokenizer(..., return_tensors="pt") -> [1, L]
        return x.squeeze(0) if hasattr(x, "dim") and x.dim() == 2 else x

    def __getitem__(self, index: int):
        scene = self.data[index]

        token_hex = scene.get("token", None)
        if token_hex is None:
            raise ValueError(f"[GRPO Dataset] missing `token` at index={index}")
        b = bytes.fromhex(token_hex)
        bin_token = torch.tensor(list(b), dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # === (1) 取视觉 tokens + 连续动作（与旧 GRPO 保持一致）===
        image_tokens, action_tokens = self.frames_to_tensor(
            image_tokens_path, action_prompt=action, action_len=8
        )
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(
            pre_image_tokens_path, action_prompt=pre_action, action_len=2
        )
        pre_action_tokens = np.array(pre_action_tokens)

        if isinstance(action_tokens, list):
            action_tokens = torch.cat([torch.tensor(item).unsqueeze(0) for item in action_tokens], dim=0)
        if isinstance(pre_action_tokens, list):
            pre_action_tokens = torch.cat([torch.tensor(item).unsqueeze(0) for item in pre_action_tokens], dim=0)

        # === (2) 连续动作 -> FAST action ids（保持你现有的 last_vocab_idx 映射）===
        self.last_vocab_idx = self.tokenizer.pad_token_id - 1

        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - int(i) for i in action_ids]

        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - int(i) for i in pre_action_ids]

        # history actions（两段都要）
        previous_actions = np.array(action[0:self.cur_idx])
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - int(i) for i in previous_action_ids]

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - int(i) for i in pre_previous_action_ids]

        # === (3) 文本 + 视觉 tokens prompt（与 SFT 同源的 format_video_prompt）===
        image_prompt = self.format_video_prompt(image_tokens)
        pre_image_prompt = self.format_video_prompt(pre_image_tokens)

        pre_input = self.tokenizer.bos_token + pre_prompt + pre_image_prompt
        cur_input = prompt + image_prompt

        pre_tok = self.tokenizer(pre_input, padding=False, return_token_type_ids=False, return_tensors="pt")
        cur_tok = self.tokenizer(cur_input, padding=False, return_token_type_ids=False, return_tensors="pt")

        pre_ids = self._to_1d(pre_tok["input_ids"])
        cur_ids = self._to_1d(cur_tok["input_ids"])

        # === (4) 关键：在 id 级别拼接 “第二个 <boa> 之前”的 prompt_ids ===
        pre_prev_ids = torch.tensor(pre_previous_action_ids, dtype=torch.long) if len(pre_previous_action_ids) else None
        cur_prev_ids = torch.tensor(previous_action_ids, dtype=torch.long) if len(previous_action_ids) else None

        pre_action_seq = self.wrap_action_sequence(pre_action_ids)  # <boa> pre_action <eoa>
        boa_id = getattr(self.tokenizer, "boa_token_id", self.tokenizer.encode(self.tokenizer.boa_token)[0])
        boa_tensor = torch.tensor([boa_id], dtype=torch.long)

        parts = [pre_ids]
        if pre_prev_ids is not None:
            parts.append(pre_prev_ids)
        parts.append(pre_action_seq)
        parts.append(cur_ids)
        if cur_prev_ids is not None:
            parts.append(cur_prev_ids)
        parts.append(boa_tensor)  # 只加当前段的 <boa>，不加 action_ids / <eoa>

        prompt_ids = torch.cat(parts, dim=0)

        # 一次性 decode（不要分段 decode 再 join）
        prompt_text = self.tokenizer.decode(
            prompt_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        return {
            "prompt": prompt_text,
            "token": token_hex,
            "bin_token": bin_token,
            "prompt_ids": prompt_ids,  # 可选：便于你对齐检查
        }


class Emu3Driving_Navsim_2VDynA_Dataset_pre(Emu3Driving_Navsim_2VA_Dataset):
    """
    Navsim 2V-Dyn-A 数据集。

    基于 Emu3Driving_Navsim_2VA_Dataset，将两段 VA 扩展为 2 段 V-Dyn-A：

        1) Image, Pre_Action, <bod>, pre_dyn_id, <eod>, <boa>, pre_action_ids, <eoa>
        2) Image, Pre_Action, <bod>, dyn_id,     <eod>, <boa>, action_ids,    <eoa>

    其中 label 只对第 2 段的 [<boa>, action_ids..., <eoa>] 生效。
    动态码来自 Navsim pickle 中的 `pre_dyn_lat` 与 `dyn_lat` 字段，形状均为 (Q,)。
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)

    def wrap_dynamic_sequence(self, dynamic_ids: List[int]) -> torch.Tensor:
        dyn_begin = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        dyn_end = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        wrapped = [dyn_begin] + list(dynamic_ids) + [dyn_end]
        return torch.tensor(wrapped, dtype=torch.long)

    def append_dynamic_to_sample_with_labels(self, sample, dynamic_ids: List[int], add_dynamic_label: bool = False):
        """
        Append dynamic sequence [<bod>, ids..., <eod>] to sample.

        When add_dynamic_label is False, labels for this segment are all ignore_index.
        """
        pad_token = self.tokenizer.encode(self.tokenizer.pad_token)[0]
        dyn_sample = self.wrap_dynamic_sequence(dynamic_ids)
        dyn_mask = torch.ones_like(dyn_sample, dtype=torch.long)

        if add_dynamic_label:
            dyn_labels = dyn_sample.clone()
        else:
            dyn_labels = torch.full_like(dyn_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [dyn_sample, dyn_mask, dyn_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        return sample

    def __getitem__(self, index: int):
        scene = self.data[index]

        # token（如存在）转为 uint8 tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 从 pickle 读取动态 latent
        pre_dyn_lat = scene["pre_dyn_lat"]
        dyn_lat = scene["dyn_lat"]

        # 取前N个动态码
        pre_dyn_lat = pre_dyn_lat
        dyn_lat = dyn_lat[:8]

        # 图像与动作采样
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # fast 动作离散化
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # 文本+图像 prompt
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码 + 视觉 token
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)
        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        pre_labels = pre_sample["input_ids"]
        pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        # 追加 previous actions（不计 loss）
        previous_actions = action[0:self.cur_idx]
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]

        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
        previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]

        pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [previous_action_sample, previous_action_mask, previous_action_label]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [pre_previous_action_sample, pre_previous_action_mask, pre_previous_action_label]):
            pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 只在最后一段 action 上监督：先把已有 labels 清成 ignore
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # 动态码 -> vocab 映射（放在 action token 段之前）
        pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        last_action_token_id = pad_id - 1
        action_vocab_size = 2048
        last_dynamic_token_id = last_action_token_id - action_vocab_size

        def map_dyn(lat):
            arr = np.asarray(lat, dtype=np.int64)
            # assert必须在0-127之间
            assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
            ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
            return ids.tolist()

        pre_dyn_ids = map_dyn(pre_dyn_lat)
        dyn_ids = map_dyn(dyn_lat)

        # 段 1：pre_1s Image + Pre_Action + <bod> pre_dyn <eod> + <boa> pre_action <eoa>
        pre_sample = self.append_dynamic_to_sample_with_labels(pre_sample, pre_dyn_ids, add_dynamic_label=True)
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # 段 2：当前 Image + Pre_Action + <bod> dyn <eod> + <boa> action <eoa>
        sample = self.append_dynamic_to_sample_with_labels(sample, dyn_ids, add_dynamic_label=True)
        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)

        # 拼接 pre_1s 段和当前段
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 额外返回连续动作与 cmd
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # padding
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        return sample


class Emu3Driving_Navsim_2VDynA_Dataset(Emu3Driving_Navsim_2VA_Dataset):
    """
    Navsim 2V-Dyn-A 数据集。

    基于 Emu3Driving_Navsim_2VA_Dataset，将两段 VA 扩展为 2 段 V-Dyn-A：

        1) Image, Pre_Action, <boa>, pre_action_ids, <eoa>
        2) Image, Pre_Action, <bod>, dyn_id, <eod>, <boa>, action_ids, <eoa>

    其中 label 只对第 2 段的 [<bod>, dyn_id, <eod>, <boa>, action_ids, <eoa>] 生效。
    动态码来自 Navsim pickle 中的 `dyn_lat` 字段，形状均为 (Q,)。
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.num_latent_tokens = args.num_latent_tokens
        self.use_fut_num = args.use_fut_num
        assert self.num_latent_tokens and self.use_fut_num, "num_latent_tokens and use_fut_num must be set"

    def wrap_dynamic_sequence(self, dynamic_ids: List[int]) -> torch.Tensor:
        dyn_begin = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        dyn_end = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        wrapped = [dyn_begin] + list(dynamic_ids) + [dyn_end]
        return torch.tensor(wrapped, dtype=torch.long)

    def append_dynamic_to_sample_with_labels(self, sample, dynamic_ids: List[int], add_dynamic_label: bool = False):
        """
        Append dynamic sequence [<bod>, ids..., <eod>] to sample.

        When add_dynamic_label is False, labels for this segment are all ignore_index.
        """
        pad_token = self.tokenizer.encode(self.tokenizer.pad_token)[0]
        dyn_sample = self.wrap_dynamic_sequence(dynamic_ids)
        dyn_mask = torch.ones_like(dyn_sample, dtype=torch.long)

        if add_dynamic_label:
            dyn_labels = dyn_sample.clone()
        else:
            dyn_labels = torch.full_like(dyn_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [dyn_sample, dyn_mask, dyn_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        return sample

    def __getitem__(self, index: int):
        scene = self.data[index]

        # token（如存在）转为 uint8 tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 从 pickle 读取动态 latent
        dyn_lat = scene["dyn_lat"]
        pre_dyn_lat = scene["pre_dyn_lat"]

        # 取前N个动态码
        dyn_lat = dyn_lat[:self.num_latent_tokens*self.use_fut_num]

        # 图像与动作采样
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # fast 动作离散化
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # 文本+图像 prompt
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码 + 视觉 token
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)
        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        pre_labels = pre_sample["input_ids"]
        pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        # 追加 previous actions（不计 loss）
        previous_actions = action[0:self.cur_idx]
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]

        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
        previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]

        pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [previous_action_sample, previous_action_mask, previous_action_label]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [pre_previous_action_sample, pre_previous_action_mask, pre_previous_action_label]):
            pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 只在最后一段 action 上监督：先把已有 labels 清成 ignore
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # 动态码 -> vocab 映射（放在 action token 段之前）
        pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        last_action_token_id = pad_id - 1
        action_vocab_size = 2048
        last_dynamic_token_id = last_action_token_id - action_vocab_size

        def map_dyn(lat):
            arr = np.asarray(lat, dtype=np.int64)
            # assert必须在0-127之间
            assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
            ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
            return ids.tolist()

        dyn_ids = map_dyn(dyn_lat)
        pre_dyn_ids = map_dyn(pre_dyn_lat)

        # 段 1：pre_1s Image + Pre_Action + <boa> pre_action <eoa>
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # 段 2：当前 Image + Pre_Action + <bod> dyn <eod> + <boa> action <eoa>
        sample = self.append_dynamic_to_sample_with_labels(sample, dyn_ids, add_dynamic_label=True)
        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)

        # 拼接 pre_1s 段和当前段
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 额外返回连续动作与 cmd
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # padding
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        return sample


class Emu3Driving_Navsim_2VDynA_interleave_Dataset(Emu3Driving_Navsim_2VA_Dataset):
    """
    Navsim 2V-Dyn-A interleave 数据集：
    段1与原版相同，段2拆为4个子段（3->5, 5->7, 7->9, 9->11）：
    <bod> dyn_3_5 <eod> <boa> act_3_5 <eoa> <bod> dyn_5_7 <eod> <boa> act_5_7 <eoa> ...
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)

    def wrap_dynamic_sequence(self, dynamic_ids: List[int]) -> torch.Tensor:
        dyn_begin = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        dyn_end = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        wrapped = [dyn_begin] + list(dynamic_ids) + [dyn_end]
        return torch.tensor(wrapped, dtype=torch.long)

    def append_dynamic_to_sample_with_labels(self, sample, dynamic_ids: List[int], add_dynamic_label: bool = False):
        dyn_sample = self.wrap_dynamic_sequence(dynamic_ids)
        dyn_mask = torch.ones_like(dyn_sample, dtype=torch.long)
        if add_dynamic_label:
            dyn_labels = dyn_sample.clone()
        else:
            dyn_labels = torch.full_like(dyn_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [dyn_sample, dyn_mask, dyn_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)
        return sample

    def __getitem__(self, index: int):
        scene = self.data[index]

        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]
        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]
        pre_dyn_lat = scene["pre_dyn_lat"]
        dyn_lat = scene["dyn_lat"]  # 32 -> 4x8

        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt
        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)
        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        pre_labels = pre_sample["input_ids"]
        pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        previous_actions = action[0:self.cur_idx]
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]

        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
        previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]

        pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [previous_action_sample, previous_action_mask, previous_action_label]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [pre_previous_action_sample, pre_previous_action_mask, pre_previous_action_label]):
            pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        last_action_token_id = pad_id - 1
        action_vocab_size = 2048
        last_dynamic_token_id = last_action_token_id - action_vocab_size

        def map_dyn(lat):
            arr = np.asarray(lat, dtype=np.int64)
            assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
            ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
            return ids.tolist()

        pre_dyn_ids = map_dyn(pre_dyn_lat)
        dyn_lat = np.asarray(dyn_lat, dtype=np.int64)
        dyn_segments = [dyn_lat[i * 8:(i + 1) * 8] for i in range(4)]
        dyn_ids_list = [map_dyn(seg) for seg in dyn_segments]

        pre_sample = self.append_dynamic_to_sample_with_labels(pre_sample, pre_dyn_ids, add_dynamic_label=True)
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        if isinstance(action_tokens, torch.Tensor):
            act_np = action_tokens.detach().cpu().numpy()
        else:
            act_np = np.array(action_tokens)
        act_segments = [act_np[i * 2:(i + 1) * 2] for i in range(4)]

        for dyn_ids, act_seg in zip(dyn_ids_list, act_segments):
            act_seg_tensor = torch.tensor(act_seg, dtype=torch.float)
            act_ids = self.action_tokenizer(act_seg_tensor)[0]
            act_ids = [self.last_vocab_idx - id for id in act_ids]

            sample = self.append_dynamic_to_sample_with_labels(sample, dyn_ids, add_dynamic_label=True)
            sample = self.append_action_to_sample_with_labels(sample, act_ids, add_action_label=True)

        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")
        for k, v in sample.items():
            sample[k] = v.squeeze(0)
        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)
        sample["token"] = token

        return sample


class Emu3Driving_Navsim_2VA_Query_Dataset(Emu3Driving_Navsim_2VA_Dataset):
    """
    Navsim 2VA Query 数据集：
    在 Emu3Driving_Navsim_2VA_Dataset 的基础上，
    在最终 sample 的 <boa> action <eoa> 序列前部追加一段
      [<bod>, <fut> x n, <eod>]
    其中 <fut> 使用 self.tokenizer.fut_token，
    这段序列的 attention_mask 为 1，labels 全部为 ignore_index。
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        self.query_num = 32
        super().__init__(args, tokenizer=tokenizer)

    def _build_query_sequence(self) -> torch.Tensor:
        bod_id = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        eod_id = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        fut_id = self.tokenizer.encode(self.tokenizer.fut_token)[0]
        fut_ids = [fut_id] * self.query_num
        seq = [bod_id] + fut_ids + [eod_id]
        return torch.tensor(seq, dtype=torch.long)

    def get_fut_image(self, npy_path):
        scene = os.path.basename(os.path.dirname(npy_path))
        stem = os.path.splitext(os.path.basename(npy_path))[0]
        base = " /sda1/shuyao_shang/VLA_Emu_Huawei/data/nuplan/processed_data/vq_codes_low_res_corrected_merge"
        fut_npy_path =  os.path.join(base, scene, f"{stem}.npy")
        fut_frame = np.load(fut_npy_path).reshape(1, 18, 32)
        fut_img_tensor = torch.from_numpy(fut_frame)  # [1, 18, 32]
        return fut_img_tensor

    def __getitem__(self, index: int):
        scene = self.data[index]

        # token（如存在）转为 uint8 tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 图像与动作采样（当前与前一秒）, Navsim 默认：当前段使用 8 个动作，pre_1s 段使用 2 个动作
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # fast 动作离散化（Navsim 默认 actions_format="fast"）
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # 文本+图像 prompt（当前不加 bos，pre_1s 段加 bos）
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码 + 视觉 token 监督
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)
        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        pre_labels = pre_sample["input_ids"]
        pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        # 追加 previous actions
        previous_actions = action[0:self.cur_idx]
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]

        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
        previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]

        pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [previous_action_sample, previous_action_mask, previous_action_label],
        ):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [pre_previous_action_sample, pre_previous_action_mask, pre_previous_action_label],
        ):
            pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 将非action的label都设为ignore_index
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # sample 加入<bod> <fut> <eod>
        query_seq = self._build_query_sequence()  # [<bod>, <fut>*N, <eod>]
        query_mask = torch.ones_like(query_seq, dtype=torch.long)
        query_labels = torch.full_like(query_seq, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [query_seq, query_mask, query_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        # 追加 <boa> action <eoa>
        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # 拼接 pre_1s 段和当前段
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 额外返回连续动作与 cmd
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # padding 到 tokenizer.model_max_length
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        # 添加未来的image_tokens
        # fut_image = self.get_fut_image(image_tokens_path[5]) # tensor [1, 18, 32]
        # fut_image = fut_image.flatten()
        # sample["fut_image"] = torch.tensor(fut_image, dtype=torch.long) # [576,]

        # 添加BEV图片
        # bev_token = scene.get("token", None)
        # if bev_token is not None:
        #     bev_label = np.load(f"/sda1/shuyao_shang/navsim_workspace/dataset/BEV_maps/{bev_token}.npy")
        # else:
        #     bev_label = np.zeros(0)
        # sample["bev_image"] = torch.tensor(bev_label, dtype=torch.long) # [128, 256]

        # 从 pickle 读取动态 latent
        dyn_lat = scene["dyn_lat"]
        dyn_lat = dyn_lat[:32]

        # # 动态码 -> vocab 映射（放在 action token 段之前）
        # pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        # last_action_token_id = pad_id - 1
        # action_vocab_size = 2048
        # last_dynamic_token_id = last_action_token_id - action_vocab_size
        #
        # def map_dyn(lat):
        #     arr = np.asarray(lat, dtype=np.int64)
        #     # assert必须在0-127之间
        #     assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
        #     ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
        #     return ids.tolist()
        #
        # dyn_lat = map_dyn(dyn_lat)

        sample["fut_lat"] = torch.tensor(dyn_lat, dtype=torch.long) # [32,]

        return sample


class Emu3Driving_Navsim_2VDynA_Query_Dataset_Pre(Emu3Driving_Navsim_2VA_Dataset):
    """
    Navsim 2VA Query 数据集：
    在 Emu3Driving_Navsim_2VA_Dataset 的基础上，
    在最终 sample 的 <boa> action <eoa> 序列前部追加一段
      [<bod>, <fut> x n, <eod>]
    其中 <fut> 使用 self.tokenizer.fut_token，
    这段序列的 attention_mask 为 1，labels 全部为 ignore_index。
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        self.num_latent_tokens = args.num_latent_tokens
        self.use_fut_num = args.use_fut_num
        assert self.num_latent_tokens and self.use_fut_num, "num_latent_tokens and use_fut_num must be set"
        super().__init__(args, tokenizer=tokenizer)

    def wrap_dynamic_sequence(self, dynamic_ids: List[int]) -> torch.Tensor:
        dyn_begin = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        dyn_end = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        wrapped = [dyn_begin] + list(dynamic_ids) + [dyn_end]
        return torch.tensor(wrapped, dtype=torch.long)

    def append_dynamic_to_sample_with_labels(self, sample, dynamic_ids: List[int], add_dynamic_label: bool = False):
        """
        Append dynamic sequence [<bod>, ids..., <eod>] to sample.

        When add_dynamic_label is False, labels for this segment are all ignore_index.
        """
        pad_token = self.tokenizer.encode(self.tokenizer.pad_token)[0]
        dyn_sample = self.wrap_dynamic_sequence(dynamic_ids)
        dyn_mask = torch.ones_like(dyn_sample, dtype=torch.long)

        if add_dynamic_label:
            dyn_labels = dyn_sample.clone()
        else:
            dyn_labels = torch.full_like(dyn_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [dyn_sample, dyn_mask, dyn_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        return sample

    def _build_query_sequence(self) -> torch.Tensor:
        bod_id = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        eod_id = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        fut_id = self.tokenizer.encode(self.tokenizer.fut_token)[0]
        fut_ids = [fut_id] * self.query_num
        seq = [bod_id] + fut_ids + [eod_id]
        return torch.tensor(seq, dtype=torch.long)

    def get_fut_image(self, npy_path):
        scene = os.path.basename(os.path.dirname(npy_path))
        stem = os.path.splitext(os.path.basename(npy_path))[0]
        base = " /sda1/shuyao_shang/VLA_Emu_Huawei/data/nuplan/processed_data/vq_codes_low_res_corrected_merge"
        fut_npy_path =  os.path.join(base, scene, f"{stem}.npy")
        fut_frame = np.load(fut_npy_path).reshape(1, 18, 32)
        fut_img_tensor = torch.from_numpy(fut_frame)  # [1, 18, 32]
        return fut_img_tensor

    def __getitem__(self, index: int):
        scene = self.data[index]

        # token（如存在）转为 uint8 tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 从 pickle 读取动态 latent
        pre_dyn_lat = scene["pre_dyn_lat"]
        dyn_lat = scene["dyn_lat"]

        # 取前N个动态码
        pre_dyn_lat = pre_dyn_lat
        dyn_lat = dyn_lat[:8]

        # 图像与动作采样（当前与前一秒）, Navsim 默认：当前段使用 8 个动作，pre_1s 段使用 2 个动作
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # fast 动作离散化（Navsim 默认 actions_format="fast"）
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # 文本+图像 prompt（当前不加 bos，pre_1s 段加 bos）
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码 + 视觉 token 监督
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)
        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        pre_labels = pre_sample["input_ids"]
        pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        # 追加 previous actions
        previous_actions = action[0:self.cur_idx]
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]

        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
        previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]

        pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [previous_action_sample, previous_action_mask, previous_action_label],
        ):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [pre_previous_action_sample, pre_previous_action_mask, pre_previous_action_label],
        ):
            pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 将非action的label都设为ignore_index
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # 动态码 -> vocab 映射（放在 action token 段之前）
        pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        last_action_token_id = pad_id - 1
        action_vocab_size = 2048
        last_dynamic_token_id = last_action_token_id - action_vocab_size

        def map_dyn(lat):
            arr = np.asarray(lat, dtype=np.int64)
            # assert必须在0-127之间
            assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
            ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
            return ids.tolist()

        pre_dyn_ids = map_dyn(pre_dyn_lat)
        dyn_ids = map_dyn(dyn_lat)

        # 追加 <boa> action <eoa>
        pre_sample = self.append_dynamic_to_sample_with_labels(pre_sample, pre_dyn_ids, add_dynamic_label=False)
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # 在sample前面加入<bod> <fut> <eod>
        query_seq = self._build_query_sequence()  # [<bod>, <fut>*64, <eod>]
        query_mask = torch.ones_like(query_seq, dtype=torch.long)
        query_labels = torch.full_like(query_seq, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [query_seq, query_mask, query_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)

        # 拼接 pre_1s 段和当前段
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 额外返回连续动作与 cmd
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # padding 到 tokenizer.model_max_length
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        # 添加未来的image_tokens
        # fut_image = self.get_fut_image(image_tokens_path[5]) # tensor [1, 18, 32]
        # fut_image = fut_image.flatten()
        # sample["fut_image"] = torch.tensor(fut_image, dtype=torch.long) # [576,]

        # 添加BEV图片
        # bev_token = scene.get("token", None)
        # if bev_token is not None:
        #     bev_label = np.load(f"/sda1/shuyao_shang/navsim_workspace/dataset/BEV_maps/{bev_token}.npy")
        # else:
        #     bev_label = np.zeros(0)
        # sample["bev_image"] = torch.tensor(bev_label, dtype=torch.long) # [128, 256]

        # 从 pickle 读取动态 latent
        dyn_lat = scene["dyn_lat"]
        dyn_lat = dyn_lat[:32]

        # # 动态码 -> vocab 映射（放在 action token 段之前）
        # pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        # last_action_token_id = pad_id - 1
        # action_vocab_size = 2048
        # last_dynamic_token_id = last_action_token_id - action_vocab_size
        #
        # def map_dyn(lat):
        #     arr = np.asarray(lat, dtype=np.int64)
        #     # assert必须在0-127之间
        #     assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
        #     ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
        #     return ids.tolist()
        #
        # dyn_lat = map_dyn(dyn_lat)

        sample["fut_lat"] = torch.tensor(dyn_lat, dtype=torch.long) # [32,]

        return sample


class Emu3Driving_Navsim_2VDynA_Query_Dataset(Emu3Driving_Navsim_2VA_Dataset):
    """
    Navsim 2VA Query 数据集：
    在 Emu3Driving_Navsim_2VA_Dataset 的基础上，
    在最终 sample 的 <boa> action <eoa> 序列前部追加一段
      [<bod>, <fut> x n, <eod>]
    其中 <fut> 使用 self.tokenizer.fut_token，
    这段序列的 attention_mask 为 1，labels 全部为 ignore_index。
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        self.query_num = 16*8 + args.num_latent_tokens * args.use_fut_num
        self.num_latent_tokens = args.num_latent_tokens
        self.use_fut_num = args.use_fut_num
        assert self.num_latent_tokens and self.use_fut_num, "num_latent_tokens and use_fut_num must be set"
        super().__init__(args, tokenizer=tokenizer)

    def wrap_dynamic_sequence(self, dynamic_ids: List[int]) -> torch.Tensor:
        dyn_begin = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        dyn_end = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        wrapped = [dyn_begin] + list(dynamic_ids) + [dyn_end]
        return torch.tensor(wrapped, dtype=torch.long)

    def append_dynamic_to_sample_with_labels(self, sample, dynamic_ids: List[int], add_dynamic_label: bool = False):
        """
        Append dynamic sequence [<bod>, ids..., <eod>] to sample.

        When add_dynamic_label is False, labels for this segment are all ignore_index.
        """
        pad_token = self.tokenizer.encode(self.tokenizer.pad_token)[0]
        dyn_sample = self.wrap_dynamic_sequence(dynamic_ids)
        dyn_mask = torch.ones_like(dyn_sample, dtype=torch.long)

        if add_dynamic_label:
            dyn_labels = dyn_sample.clone()
        else:
            dyn_labels = torch.full_like(dyn_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [dyn_sample, dyn_mask, dyn_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        return sample

    def _build_query_sequence(self) -> torch.Tensor:
        bod_id = self.tokenizer.encode(self.tokenizer.bod_token)[0]
        eod_id = self.tokenizer.encode(self.tokenizer.eod_token)[0]
        fut_id = self.tokenizer.encode(self.tokenizer.fut_token)[0]
        dyn_id = self.tokenizer.encode(self.tokenizer.dyn_token)[0]
        fut_ids = [fut_id] * 16 * 8 + [dyn_id] * (self.num_latent_tokens * 4)
        seq = fut_ids
        return torch.tensor(seq, dtype=torch.long)

    def __getitem__(self, index: int):
        scene = self.data[index]

        # token（如存在）转为 uint8 tensor
        token = scene.get("token", None)
        if token is not None:
            b = bytes.fromhex(token)
            token = torch.tensor(list(b), dtype=torch.uint8)
        else:
            token = torch.zeros(8, dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 从 pickle 读取动态 latent
        pre_dyn_lat = scene["pre_dyn_lat"]
        dyn_lat = scene["dyn_lat"]

        # 取前N个动态码
        full_dyn_lat = dyn_lat
        dyn_lat = dyn_lat[:self.num_latent_tokens*self.use_fut_num]

        # 图像与动作采样（当前与前一秒）, Navsim 默认：当前段使用 8 个动作，pre_1s 段使用 2 个动作
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # fast 动作离散化（Navsim 默认 actions_format="fast"）
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # 文本+图像 prompt（当前不加 bos，pre_1s 段加 bos）
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # tokenizer 编码 + 视觉 token 监督
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)
        sample["labels"] = labels
        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        pre_sample = self.tokenizer(pre_input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        pre_labels = pre_sample["input_ids"]
        pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
        pre_sample["labels"] = pre_labels
        for k, v in pre_sample.items():
            pre_sample[k] = v.squeeze(0)

        # 追加 previous actions
        previous_actions = action[0:self.cur_idx]
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]

        previous_action_sample = torch.tensor(previous_action_ids, dtype=torch.long)
        previous_action_mask = torch.ones_like(previous_action_sample, dtype=torch.long)
        previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]

        pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
        pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
        pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [previous_action_sample, previous_action_mask, previous_action_label],
        ):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        for key, value in zip(
                ["input_ids", "attention_mask", "labels"],
                [pre_previous_action_sample, pre_previous_action_mask, pre_previous_action_label],
        ):
            pre_sample[key] = torch.cat([pre_sample[key], value], dim=-1)

        # 将非action的label都设为ignore_index
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # 动态码 -> vocab 映射（放在 action token 段之前）
        pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        last_action_token_id = pad_id - 1
        action_vocab_size = 2048
        last_dynamic_token_id = last_action_token_id - action_vocab_size

        def map_dyn(lat):
            arr = np.asarray(lat, dtype=np.int64)
            # assert必须在0-127之间
            assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
            ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
            return ids.tolist()

        pre_dyn_ids = map_dyn(pre_dyn_lat)
        dyn_ids = map_dyn(dyn_lat)

        # 追加 <boa> action <eoa>
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # 在sample前面加入 <fut>*N
        query_seq = self._build_query_sequence()  # [<fut>*N]
        query_mask = torch.ones_like(query_seq, dtype=torch.long)
        query_labels = torch.full_like(query_seq, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [query_seq, query_mask, query_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        # 在sample后面加入<bod> dyn <eod> <boa> action <eoa>
        sample = self.append_dynamic_to_sample_with_labels(sample, dyn_ids, add_dynamic_label=True)
        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)

        # 拼接 pre_1s 段和当前段
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # 额外返回连续动作与 cmd
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # padding 到 tokenizer.model_max_length
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        # 添加BEV图片
        bev_token = scene["token"]
        bev_label = np.load(f"/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/BEV_maps/{bev_token}.npy") # [14, 128, 256]
        bev_label = bev_label[3] # 使用当前BEV
        sample["bev_image"] = torch.tensor(bev_label, dtype=torch.long) # [128, 256]

        sample["fut_lat"] = torch.tensor(full_dyn_lat, dtype=torch.long)  # [4*num_latent_tokens,]

        return sample


class Emu3Driving_Navsim_2VDynA_Query_GRPO_Dataset(Emu3Driving_Navsim_2VA_Dataset):
    """
    GRPO dataset for Navsim 2V-Dyn-A Query:
      prompt_ids := <bos> pre_prompt pre_image pre_prev_act <boa> pre_act <eoa>
                    cur_prompt cur_image cur_prev_act [<fut>*N + <dyn>*M] <bod>
    Completion should generate: dyn_ids <eod> <boa> action_ids <eoa>.
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        self.num_latent_tokens = args.num_latent_tokens
        self.use_fut_num = args.use_fut_num
        assert self.num_latent_tokens and self.use_fut_num, "num_latent_tokens and use_fut_num must be set"
        super().__init__(args, tokenizer=tokenizer)

    def __len__(self):
        return len(self.data)

    def train_test_split(self, test_size=0.05, seed=42):
        total_size = len(self.data)
        indices = np.arange(total_size)
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

        split = int(total_size * (1 - test_size))
        train_indices = indices[:split]
        val_indices = indices[split:]

        train_set = Subset(self, train_indices)
        val_set = Subset(self, val_indices)
        return {"train": train_set, "test": val_set}

    @staticmethod
    def _to_1d(x):
        # tokenizer(..., return_tensors="pt") -> [1, L]
        return x.squeeze(0) if hasattr(x, "dim") and x.dim() == 2 else x

    def _build_query_sequence(self) -> torch.Tensor:
        fut_id = self.tokenizer.encode(self.tokenizer.fut_token)[0]
        dyn_id = self.tokenizer.encode(self.tokenizer.dyn_token)[0]
        fut_ids = [fut_id] * 16 * 8 + [dyn_id] * (self.num_latent_tokens * 4)
        return torch.tensor(fut_ids, dtype=torch.long)

    def __getitem__(self, index: int):
        scene = self.data[index]

        token_hex = scene.get("token", None)
        if token_hex is None:
            raise ValueError(f"[GRPO Dataset] missing `token` at index={index}")
        b = bytes.fromhex(token_hex)
        bin_token = torch.tensor(list(b), dtype=torch.uint8)

        prompt = scene["text"][self.cur_idx]
        image_tokens_path = scene["image"]

        pre_prompt = scene["pre_1s_text"][self.cur_idx]
        pre_image_tokens_path = scene["pre_1s_image"]

        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # === (1) 取视觉 tokens + 连续动作 ===
        image_tokens, action_tokens = self.frames_to_tensor(
            image_tokens_path, action_prompt=action, action_len=8
        )
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(
            pre_image_tokens_path, action_prompt=pre_action, action_len=2
        )
        pre_action_tokens = np.array(pre_action_tokens)

        if isinstance(action_tokens, list):
            action_tokens = torch.cat([torch.tensor(item).unsqueeze(0) for item in action_tokens], dim=0)
        if isinstance(pre_action_tokens, list):
            pre_action_tokens = torch.cat([torch.tensor(item).unsqueeze(0) for item in pre_action_tokens], dim=0)

        # === (2) 连续动作 -> FAST action ids ===
        self.last_vocab_idx = self.tokenizer.pad_token_id - 1

        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - int(i) for i in action_ids]

        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - int(i) for i in pre_action_ids]

        # history actions
        previous_actions = np.array(action[0:self.cur_idx])
        previous_action_ids = self.action_tokenizer(previous_actions)[0]
        previous_action_ids = [self.last_vocab_idx - int(i) for i in previous_action_ids]

        pre_previous_actions = np.array(pre_action[0:self.cur_idx])
        pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
        pre_previous_action_ids = [self.last_vocab_idx - int(i) for i in pre_previous_action_ids]

        # === (3) 文本 + 视觉 tokens prompt ===
        image_prompt = self.format_video_prompt(image_tokens)
        pre_image_prompt = self.format_video_prompt(pre_image_tokens)

        pre_input = self.tokenizer.bos_token + pre_prompt + pre_image_prompt
        cur_input = prompt + image_prompt

        pre_tok = self.tokenizer(pre_input, padding=False, return_token_type_ids=False, return_tensors="pt")
        cur_tok = self.tokenizer(cur_input, padding=False, return_token_type_ids=False, return_tensors="pt")

        pre_ids = self._to_1d(pre_tok["input_ids"])
        cur_ids = self._to_1d(cur_tok["input_ids"])

        # === (4) 拼接 prompt_ids，到 <bod> 位置为止 ===
        pre_prev_ids = torch.tensor(pre_previous_action_ids, dtype=torch.long) if len(pre_previous_action_ids) else None
        cur_prev_ids = torch.tensor(previous_action_ids, dtype=torch.long) if len(previous_action_ids) else None

        pre_action_seq = self.wrap_action_sequence(pre_action_ids)  # <boa> pre_action <eoa>
        query_seq = self._build_query_sequence()
        bod_id = getattr(self.tokenizer, "bod_token_id", self.tokenizer.encode(self.tokenizer.bod_token)[0])
        bod_tensor = torch.tensor([bod_id], dtype=torch.long)

        parts = [pre_ids]
        if pre_prev_ids is not None:
            parts.append(pre_prev_ids)
        parts.append(pre_action_seq)
        parts.append(cur_ids)
        if cur_prev_ids is not None:
            parts.append(cur_prev_ids)
        parts.append(query_seq)
        parts.append(bod_tensor)

        prompt_ids = torch.cat(parts, dim=0)
        prompt_text = self.tokenizer.decode(
            prompt_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

        return {
            "prompt": prompt_text,
            "token": token_hex,
            "bin_token": bin_token,
            "prompt_ids": prompt_ids,
        }
