# -*- coding: utf-8 -*-

import json
import os
import os.path as osp
import random
import pickle
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Union
from torch.utils.data import Dataset
from PIL import Image
import sys
import copy

sys.path.append("/share/project/yuqi.wang/OmniSim")
from models.tokenizer.action_tokenizer import ActionTokenizer
from transformers import AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor
from torch.utils.data import Subset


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
        eos = self.tokenizer.encode(self.tokenizer.eos_token)[0]

        # Wrap the action sequence
        # wrapped_action = [action_begin] + action_ids + [action_end] + [eos]
        wrapped_action = [action_begin] + action_ids + [action_end]

        # Convert to a PyTorch tensor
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


class Emu3WorldModelDataset(Emu3SFTDataset):

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        dataset_weights = {
            'rt1': 0.3,
            'droid_fast': 0.2,
            'oxembodiment/bridge': 1.0,
            'oxembodiment/toto': 1.0,
            'oxembodiment/taco_play': 1.0,
            'oxembodiment/fmb': 1.0,
            'oxembodiment/maniskill': 0.5,
            'oxembodiment/kuka': 0.1,
            'oxembodiment/berkeley_autolab_ur5': 1.0,
            'calvin': 0.8,
            'libero': 1.0,
        }
        self.datasets_weight = args.datasets_weight
        if self.datasets_weight:
            self.sample_weights = [dataset_weights.get(d["dataset"], 1.0) for d in self.data]
        self.without_text = args.without_text

    def __getitem__(self, index: int):

        scene = self.data[index]

        if self.without_text:
            prompt = ""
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

        if self.use_gripper and "gripper_image" in scene:
            gripper = scene["gripper_image"]
            image_tokens, gripper_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num, gripper=gripper)
        else:
            image_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num)

            # video VLA
        if self.video_format == "interleave":
            text_prompt = self.tokenizer.bos_token + prompt
            image_tokens = image_tokens[0::self.action_frames, ...]
            if self.use_gripper and "gripper_image" in scene:
                gripper_tokens = gripper_tokens[0::self.action_frames, ...]

            sample_text = self.tokenizer(text_prompt, padding=False, return_token_type_ids=False, return_tensors="pt")
            sample_input_ids = sample_text["input_ids"][0]
            sample_attention_mask = sample_text["attention_mask"][0]

            labels = torch.full((self.tokenizer.model_max_length,), fill_value=-100, dtype=torch.long)
            for i in range(len(image_tokens)):
                image_prompt = self.format_video_prompt(image_tokens[i:i + 1])
                if self.use_gripper and "gripper_image" in scene:
                    gripper_prompt = self.format_video_prompt(gripper_tokens[i:i + 1])
                    image_prompt += gripper_prompt
                sample_img = self.tokenizer(image_prompt, padding=False, return_token_type_ids=False,
                                            return_tensors="pt")
                image_input_ids = sample_img["input_ids"][0]
                image_attention_mask = sample_img["attention_mask"][0]

                sample_input_ids = torch.cat([sample_input_ids, image_input_ids], dim=-1)
                sample_attention_mask = torch.cat([sample_attention_mask, image_attention_mask], dim=-1)
                labels[len(sample_input_ids) - len(image_input_ids):len(sample_input_ids)] = image_input_ids

            if self.args.apply_loss_on_only_vision:
                labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels,
                                     self.args.ignore_index)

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

        else:
            raise NotImplementedError("Only interleave video format is supported for world model dataset.")

        return sample


class Emu3RealRobotDataset(Emu3SFTDataset):

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.use_views = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']

    def random_frames_to_tensor(self, img_list, T, action_prompt=None, wrist=None):

        start_idx = random.randint(0, len(img_list) - T)

        selected_frames = [np.load(img_path) for img_path in img_list[start_idx:start_idx + T]]
        tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]
        tensor = torch.stack(tensor_frames, dim=1)

        wrist_left = wrist["cam_left_wrist"]
        wrist_right = wrist["cam_right_wrist"]

        selected_actions = action_prompt[start_idx:start_idx + T]

        select_wrist_left = [torch.from_numpy(np.load(img_path)) for img_path in wrist_left[start_idx:start_idx + T]]
        select_wrist_right = [torch.from_numpy(np.load(img_path)) for img_path in wrist_right[start_idx:start_idx + T]]

        tensor_wrist_left = torch.stack(select_wrist_left, dim=1)
        tensor_wrist_right = torch.stack(select_wrist_right, dim=1)

        return tensor.squeeze(0), tensor_wrist_left.squeeze(0), tensor_wrist_right.squeeze(0), selected_actions

    def __getitem__(self, index: int):

        scene = self.data[index]

        prompt = scene["text"]

        image_tokens_path = scene["cam_high"]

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
            image_tokens, wrist_left_token, wrist_right_token, action_tokens = self.random_frames_to_tensor(
                image_tokens_path, frames_num, action_prompt=action, wrist=scene)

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
                    self.last_vocab_idx = self.tokenizer.pad_token_id - 1
                    action_ids = [self.last_vocab_idx - id for id in action_ids]
                else:
                    raise ValueError(f"Invalid actions_format: {self.actions_format}")
        else:
            raise ValueError("Action information is required for this dataset.")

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

            wrist_left_tokens = wrist_left_token[0:self.T, ...]
            wrist_right_tokens = wrist_right_token[0:self.T, ...]
            wrist_left_prompt = self.format_video_prompt(wrist_left_tokens)
            wrist_right_prompt = self.format_video_prompt(wrist_right_tokens)
            image_prompt = image_prompt + wrist_left_prompt + wrist_right_prompt

            input = self.tokenizer.bos_token + prompt + image_prompt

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
            labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)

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
        self.cur_idx = args.cur_frame_idx # 3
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

    def random_frames_to_tensor(self, img_list, T, num_frames, action_prompt=None, gripper=None, do_flip=False):
        start_idx = self.cur_idx # 3
        selected_frames = []

        for image_path in img_list[start_idx - 2 * (num_frames - 1):start_idx + 1:2]:  #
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
            image_tokens, action_tokens = self.random_frames_to_tensor(image_tokens_path, frames_num, self.T, action_prompt=action, do_flip=do_flip)
            # the first action just need two waypoints
            pre_image_tokens, pre_action_tokens = self.random_frames_to_tensor(pre_image_tokens_path, 2, self.T, action_prompt=pre_action, do_flip=do_flip)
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
            labels = torch.where(torch.logical_and(labels >= self.bov, labels <= self.eov), labels, self.args.ignore_index)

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
            pre_labels = torch.where(torch.logical_and(pre_labels >= self.bov, pre_labels <= self.eov), pre_labels, self.args.ignore_index)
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
                previous_action_label = torch.full_like(previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

                pre_previous_actions = np.array(pre_action[0:self.cur_idx])
                pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
                pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]
                pre_previous_action_sample = torch.tensor(pre_previous_action_ids, dtype=torch.long)
                pre_previous_action_mask = torch.ones_like(pre_previous_action_sample, dtype=torch.long)
                pre_previous_action_label = torch.full_like(pre_previous_action_sample, fill_value=self.args.ignore_index, dtype=torch.long)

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
                sample["labels"] = self.pad_tensor(sample["labels"], self.tokenizer.model_max_length, self.args.ignore_index)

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

            for key, value in zip(["input_ids", "attention_mask", "labels"], [prev_action_tensor, prev_mask, prev_label]):
                sample[key] = torch.cat([sample[key], value], dim=-1)

            pre_previous_actions = np.array(pre_action[0:self.cur_idx])
            pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
            pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]
            pre_prev_action_tensor = torch.tensor(pre_previous_action_ids, dtype=torch.long)
            pre_prev_mask = torch.ones_like(pre_prev_action_tensor, dtype=torch.long)
            pre_prev_label = torch.full_like(pre_prev_action_tensor, fill_value=self.args.ignore_index, dtype=torch.long)
            for key, value in zip(["input_ids", "attention_mask", "labels"], [pre_prev_action_tensor, pre_prev_mask, pre_prev_label]):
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
            "action_input_ids": action_fixed,   # 固定 15 长度
            "labels": labels_fixed,             # pad 区域使用 ignore_index
            # 连续动作与状态
            "action": torch.tensor(action_tokens, dtype=torch.float),
            "pre_action": torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float),
            "cmd": self.prompt2vec[prompt],
            "token": token
        }

        return out


class Emu3Driving_LatentActionTokenizer_EMU3_tokenized_Dataset(Emu3SFTDataset):
    """
    Dataset for training a Latent Action VQ-VAE tokenizer on driving data.
    - Uses scene["image"] as img_t and scene["pre_1s_image"] as img_{t+1} (per user spec)
    - Wraps both with the standard format_video_prompt
    - Concatenates pre_1s (with BOS) then current (no BOS) to match Emu3DrivingVAVADataset formatting
    - No text and no action are used/returned
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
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
        self.random_frame_sampling = False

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

    def random_frames_to_tensor(self, img_list, num_frames, frame_idx):
        """
        Select frames around current index with step 2, like Emu3DrivingVAVADataset,
        and return a tensor of shape [frames, H, W].
        """
        selected_frames = []
        # Align with Emu3DrivingVAVADataset path handling
        image_path = img_list[frame_idx]
        # real_image_path = image_path.replace("/home/yingyan.li/repo/VLA_Emu_Huawei", "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei")
        # real_image_path = real_image_path.replace("/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei", "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei")
        real_image_path = image_path
        arr = np.load(real_image_path) # [1, 18, 32]
        if arr.ndim == 2:
            arr = arr.reshape(1, arr.shape[0], arr.shape[1])
        selected_frames.append(arr)

        tensor_frames = [torch.from_numpy(frame) for frame in selected_frames]
        img_tensor = torch.stack(tensor_frames, dim=1)  # [1, T, H, W]
        return img_tensor.squeeze(0)  # [1, 18, 32], 即 [T, H, W]

    def __getitem__(self, index: int):
        scene = self.data[index]

        if self.random_frame_sampling:
            # 在len(L) -3 >= i >= 3中随机选择一个, 必须是奇数
            cur_idx = 1
        else:
            cur_idx = 1 # self.cur_idx

        # Current and next (per user spec, order: image -> pre_1s_image)
        image_tokens_path = scene["image"]
        pre_image_tokens_path = scene["pre_1s_image"]

        # Determine number of frames to take per sequence
        num_frames = self.T # 暂时硬编码为1

        # Build video tokens
        cur_image_tokens = self.random_frames_to_tensor(image_tokens_path, num_frames, cur_idx) # [1, 18, 32]
        fut_image_tokens = self.random_frames_to_tensor(image_tokens_path, num_frames, cur_idx + 2) # [1, 18, 32]

        # Wrap with standard video prompt
        cur_image_prompt = self.format_video_prompt(cur_image_tokens)
        fut_image_prompt = self.format_video_prompt(fut_image_tokens)

        # Assemble inputs (match Emu3DrivingVAVADataset: pre has BOS, current no BOS)
        cur_input = self.tokenizer.bos_token + cur_image_prompt
        fut_input = fut_image_prompt

        # Tokenize without padding first
        fut_sample = self.tokenizer(fut_input, padding=False, return_token_type_ids=False, return_tensors="pt",)
        cur_sample = self.tokenizer(cur_input, padding=False, return_token_type_ids=False, return_tensors="pt",)

        # Squeeze batch dim
        fut_sample = {k: v.squeeze(0) for k, v in fut_sample.items()}
        cur_sample = {k: v.squeeze(0) for k, v in cur_sample.items()}

        # Return two separate sequences for VQ-VAE tokenizer (no labels, no padding)
        # Build concatenated encoder input: <img_t><img_{t+1}>
        encoder_input_ids = torch.cat([cur_sample["input_ids"], fut_sample["input_ids"]], dim=-1)
        encoder_attention_mask = torch.cat([cur_sample["attention_mask"], fut_sample["attention_mask"]], dim=-1)

        # 动作（连续）
        prompt = scene["text"][cur_idx] # O_{t} prompt
        fut_action = scene["action"][cur_idx:cur_idx+2]
        pre_action = scene["pre_1s_action"][0:3]

        return {
            "input_ids": encoder_input_ids,
            "img_cur_input_ids": cur_sample["input_ids"],        # [10:-2]是img token
            "img_cur_attention_mask": cur_sample["attention_mask"],
            "img_fut_input_ids": fut_sample["input_ids"],      # [9:-2]是img token
            "img_fut_attention_mask": fut_sample["attention_mask"],
            "encoder_input_ids": encoder_input_ids,
            "encoder_attention_mask": encoder_attention_mask,
            # 连续动作与状态
            "fut_action": torch.tensor(np.array(fut_action), dtype=torch.float),
            "pre_action": torch.tensor(np.array(pre_action), dtype=torch.float),
            "cmd": self.prompt2vec[prompt],
        }


class Emu3Driving_LatentActionTokenizer_raw_image_Dataset(Emu3SFTDataset):
    """
    Dataset for training a Latent Action VQ-VAE tokenizer on driving data.
    - Uses scene["image"] as img_t and scene["pre_1s_image"] as img_{t+1} (per user spec)
    - Wraps both with the standard format_video_prompt
    - Concatenates pre_1s (with BOS) then current (no BOS) to match Emu3DrivingVAVADataset formatting
    - No text and no action are used/returned
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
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
        self.is_train = True  # 默认训练态
        self.random_pair_sampling = True
        self.indices = np.arange(len(self.data))  # 视图索引

        self._Q01 = np.array([-0.01789146974507183, -0.19088272509455573, -0.1892357842470911], dtype=np.float64)
        self._Q99 = np.array([6.199554522088146, 0.24262804072441968, 0.1804889553518122], dtype=np.float64)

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
        ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0 # 值域[0,1], shape: (3, 144, 256)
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

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index: int):
        real_index = self.indices[index]   # 用视图索引映射到原始 data
        scene = self.data[real_index]

        if self.random_pair_sampling:
            # 随机选择0 - 9 之间的数
            cur_idx = self.rng.randint(0, 9)
        else:
            cur_idx = 3

        # Current and next
        image_tokens_path = scene["image"]

        # 动作（连续）
        prompt = scene["text"][cur_idx] # O_{t} prompt
        fut_action = scene["action"][cur_idx:cur_idx+2]
        pre_action = scene["pre_1s_action"][0:3]

        # abs_action
        abs_fut_action = self.convert_relative_action_to_global_action(np.array(fut_action))

        img_cur_raw = self.load_raw_image_tensor(image_tokens_path[cur_idx])
        img_fut_raw = self.load_raw_image_tensor(image_tokens_path[cur_idx + 2])

        return {
            "input_ids": torch.tensor([0]),
            "img_cur_raw": img_cur_raw,
            "img_fut_raw": img_fut_raw,
            # 连续动作与状态
            "fut_action": torch.tensor(np.array(fut_action)),
            "abs_fut_action": torch.tensor(np.array(abs_fut_action)),
            "pre_action": torch.tensor(np.array(pre_action)),
            "cmd": self.prompt2vec[prompt],
        }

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
        ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0 # 值域[0,1], shape: (3, 144, 256)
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

        # 采样帧数
        frames_num = self.action_frames if len(image_tokens_path) >= self.action_frames else len(image_tokens_path)

        # 动作（连续）
        action = scene["action"]
        pre_action = scene["pre_1s_action"]

        # 图像与动作采样（当前与前一秒）
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, T = 8, action_prompt=action)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, T = 2, action_prompt=pre_action)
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
            previous_actions = np.array(action[0:self.cur_idx]) # [0,1,2]
            previous_action_ids = self.action_tokenizer(previous_actions)[0]
            previous_action_ids = [self.last_vocab_idx - id for id in previous_action_ids]
            prev_action_tensor = torch.tensor(previous_action_ids, dtype=torch.long)
            prev_mask = torch.ones_like(prev_action_tensor, dtype=torch.long)
            prev_label = torch.full_like(prev_action_tensor, fill_value=self.args.ignore_index, dtype=torch.long)

            for key, value in zip(["input_ids", "attention_mask", "labels"], [prev_action_tensor, prev_mask, prev_label]):
                sample[key] = torch.cat([sample[key], value], dim=-1)

            pre_previous_actions = np.array(pre_action[0:self.cur_idx]) # [-2,-1,0]
            pre_previous_action_ids = self.action_tokenizer(pre_previous_actions)[0]
            pre_previous_action_ids = [self.last_vocab_idx - id for id in pre_previous_action_ids]
            pre_prev_action_tensor = torch.tensor(pre_previous_action_ids, dtype=torch.long)
            pre_prev_mask = torch.ones_like(pre_prev_action_tensor, dtype=torch.long)
            pre_prev_label = torch.full_like(pre_prev_action_tensor, fill_value=self.args.ignore_index, dtype=torch.long)
            for key, value in zip(["input_ids", "attention_mask", "labels"], [pre_prev_action_tensor, pre_prev_mask, pre_prev_label]):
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
        eoa_positions = (vlm_ids_no_pad == eoa_token_id).nonzero(as_tuple=False).flatten()
        assert boa_positions.numel() == 2 and eoa_positions.numel() == 2, f"Found {boa_positions.numel()} <boa> and {eoa_positions.numel()} <eoa>."
        boa_idx = boa_positions[-1].item()
        eoa_idx = eoa_positions[-1].item()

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
            "action_input_ids": action_fixed,   # 固定 15 长度
            "labels": labels_fixed,             # pad 区域使用 ignore_index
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