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

from models.tokenizer.action_tokenizer import ActionTokenizer
from transformers import AutoModel, AutoImageProcessor, GenerationConfig, AutoProcessor
from torch.utils.data import Subset

# Get the current script directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory (the one containing train and reference)
parent_dir = os.path.dirname(current_dir)
# Add reference/Emu3 to sys.path
sys.path.append(os.path.join(parent_dir, "reference", "Emu3"))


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
                # Do not pad here; padding is applied uniformly later.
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
        Process action_ids and append them to the sample, including input_ids,
        attention_mask, and labels.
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
        # Assume video_tokens has shape [frames, height, width].
        frames, h, w = video_tokens.shape
        videostr = self.to_videostr(video_tokens)

        video_prompt = (
                self.tokenizer.boi_token +
                f"{frames}*{h}*{w}" +  # Video frame count, height, and width
                self.tokenizer.img_token +  # Video start marker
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


class Emu3Driving_LatentActionTokenizer_raw_image_Dataset(Emu3SFTDataset):
    """
    Dataset for training a Latent Action VQ-VAE tokenizer on driving data.
    - Uses scene["image"] as img_t and scene["pre_1s_image"] as img_{t+1} (per user spec)
    - Wraps both with the standard format_video_prompt
    - Concatenates pre_1s (with BOS) then current (no BOS) to match Emu3DrivingVAVADataset formatting
    - No text and no action are used/returned
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer", is_train: bool = True):
        self.args = args
        self.tokenizer = tokenizer

        with open(args.data_path, "rb") as f:
            self.data = pickle.load(f)

        # Keep LAT dataset init narrow so its CLI only exposes parameters that actually affect training.
        self.cur_idx = args.cur_frame_idx if hasattr(args, "cur_frame_idx") else 3
        self.raw_image_root = getattr(args, "raw_image_root", "data/nuplan/images")
        self.rng = random.Random(getattr(args, "seed", 42))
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

        self.indices = np.arange(len(self.data))  # View indices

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
        self.use_bev = getattr(args, "bev_root", None) is not None
        self.bev_root = getattr(args, "bev_root", "")
        self.bev_future_offset = int(getattr(args, "bev_future_offset", 2))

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

    def _npy_to_raw_image_path(self, npy_path: str) -> str:
        scene = os.path.basename(os.path.dirname(npy_path))
        stem = os.path.splitext(os.path.basename(npy_path))[0]
        return os.path.join(self.raw_image_root, scene, "CAM_F0", f"{stem}.jpg")

    def load_raw_image_tensor(self, npy_path: str) -> torch.Tensor:
        img_file = self._npy_to_raw_image_path(npy_path)
        img = Image.open(img_file).convert("RGB")
        # Resize: width=256, height=144
        img = img.resize((256, 144))
        arr = np.asarray(img, dtype=np.uint8)
        ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0  # Range [0, 1], shape: (3, 144, 256)
        ten = (ten - 0.5) / 0.5  # Range [-1, 1]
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
        real_index = self.indices[index]  # Map the view index back to the original data
        scene = self.data[real_index]

        # Convert token (if present) to a uint8 tensor.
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

        # Continuous actions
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


class Emu3Driving_Navsim_2VA_Dataset(Emu3SFTDataset):
    """
    Navsim-specific 2VA dataset.
    The implementation assumes the following hyperparameters are fixed:
      - frames = 1
      - action_frames = 8
      - actions = True
      - actions_format = "fast"
      - use_previous_actions = True
    Its behavior matches Emu3DrivingVAVADataset under these settings, while
    removing the unnecessary conditional branches.
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)
        self.action_frames = 8
        self.cur_idx = 3
        self.apply_loss_on_only_action = True
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)
        self.vq_root = getattr(args, "vq_root", "data/nuplan/processed_data/vq_codes_low_res_corrected_merge")
        self.bev_root = getattr(args, "bev_root", "data/navsim/BEV_maps")

        # Prompt encoding kept consistent with Emu3DrivingVAVADataset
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
        Normalize a path into the form: scene/file.npy
        For example:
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
        Simplified Navsim sampling:
        - Always use the fixed frame index self.cur_idx
        - Use only that single image frame
        - Slice action_len actions starting from cur_idx
        """
        start_idx = start_idx
        image_path = img_list[start_idx]
        image_path = self.norm_key(image_path)

        npy_path = os.path.join(self.vq_root, image_path)

        frame = np.load(npy_path).reshape(1, 18, 32)
        img_tensor = torch.from_numpy(frame)  # [1, 18, 32]

        selected_actions = np.array(action_prompt[start_idx:start_idx + action_len])
        return img_tensor, selected_actions

    def append_action_to_sample_with_labels(self, sample, action_ids, add_action_label: bool = True):
        """
        Similar to append_action_to_sample, but add_action_label controls whether
        labels are written for the appended action segment.
        When add_action_label=False, all labels in that segment are set to
        ignore_index.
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

        # Convert token (if present) to a uint8 tensor.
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

        # Sample images and actions for the current frame and the previous second.
        # By default in Navsim, the current segment uses 8 actions and the
        # pre_1s segment uses 2 actions.
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # FAST action discretization (Navsim defaults to actions_format="fast")
        if isinstance(action_tokens, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in action_tokens]
            action_tokens = torch.cat(tensor_list, dim=0)
        if isinstance(pre_action_tokens, list):
            pre_tensor_list = [torch.tensor(item).unsqueeze(0) for item in pre_action_tokens]
            pre_action_tokens = torch.cat(pre_tensor_list, dim=0)

        # Map FAST ids into vocab ids
        self.last_vocab_idx = self.tokenizer.pad_token_id - 1
        action_ids = self.action_tokenizer(action_tokens)[0]
        action_ids = [self.last_vocab_idx - id for id in action_ids]
        pre_action_ids = self.action_tokenizer(pre_action_tokens)[0]
        pre_action_ids = [self.last_vocab_idx - id for id in pre_action_ids]

        # Text + image prompt (no BOS for the current segment, with BOS for pre_1s)
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # Tokenize and supervise only the visual tokens, yielding [Text, Vision]
        sample = self.tokenizer(input_text, padding=False, return_token_type_ids=False, return_tensors="pt")
        labels = sample["input_ids"]
        # Set labels outside the visual token range [bov, eov] to -100.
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

        # Append previous actions, yielding [Text, Vision, Pre_act]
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

        # Set labels for [Text, Vision, Pre_act] to ignore_index.
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # Append <boa> action <eoa>, yielding
        # [Text, Vision, Pre_act, <boa>, action_ids, <eoa>]
        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # Concatenate the pre_1s segment with the current segment.
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # Also return the continuous actions and cmd.
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # Pad to tokenizer.model_max_length.
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        return sample


class Emu3Driving_Navsim_2VDynA_Query_Dataset(Emu3Driving_Navsim_2VA_Dataset):
    """
    Navsim 2VA Query dataset:
    Based on Emu3Driving_Navsim_2VA_Dataset, it prepends an additional segment
    before the final <boa> action <eoa> sequence:
      [<bod>, <fut> x n, <eod>]
    Here <fut> uses self.tokenizer.fut_token. The attention_mask for this
    segment is 1, and all labels are set to ignore_index.
    """

    def __init__(self, args: "DataArguments", tokenizer: "Emu3Tokenizer"):
        super().__init__(args, tokenizer=tokenizer)

        self.query_num = 16*8 + args.num_latent_tokens * args.use_fut_num
        self.num_latent_tokens = args.num_latent_tokens
        self.use_fut_num = args.use_fut_num
        assert self.num_latent_tokens and self.use_fut_num, "num_latent_tokens and use_fut_num must be set"

        self.action_frames = 8
        self.cur_idx = 3
        self.apply_loss_on_only_action = True
        self.rng = random.Random(args.seed if hasattr(args, 'seed') else 42)

        # Prompt encoding kept consistent with Emu3DrivingVAVADataset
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
        Normalize a path into the form: scene/file.npy
        For example:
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
        Simplified Navsim sampling:
        - Always use the fixed frame index self.cur_idx
        - Use only that single image frame
        - Slice action_len actions starting from cur_idx
        """
        start_idx = start_idx
        image_path = img_list[start_idx]
        image_path = self.norm_key(image_path)

        npy_path = os.path.join(self.vq_root, image_path)

        frame = np.load(npy_path).reshape(1, 18, 32)
        img_tensor = torch.from_numpy(frame)  # [1, 18, 32]

        selected_actions = np.array(action_prompt[start_idx:start_idx + action_len])
        return img_tensor, selected_actions

    def append_action_to_sample_with_labels(self, sample, action_ids, add_action_label: bool = True):
        """
        Similar to append_action_to_sample, but add_action_label controls whether
        labels are written for the appended action segment.
        When add_action_label=False, all labels in that segment are set to
        ignore_index.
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

        # Convert token (if present) to a uint8 tensor.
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

        # Read dynamic latents from the pickle.
        pre_dyn_lat = scene["pre_dyn_lat"]
        dyn_lat = scene["dyn_lat"]

        # Take the first N dynamic codes.
        full_dyn_lat = dyn_lat
        dyn_lat = dyn_lat[:self.num_latent_tokens*self.use_fut_num]

        # Sample images and actions for the current frame and the previous second.
        # By default in Navsim, the current segment uses 8 actions and the
        # pre_1s segment uses 2 actions.
        image_tokens, action_tokens = self.frames_to_tensor(image_tokens_path, action_prompt=action, action_len=8)
        pre_image_tokens, pre_action_tokens = self.frames_to_tensor(pre_image_tokens_path, action_prompt=pre_action, action_len=2)
        pre_action_tokens = np.array(pre_action_tokens)

        # FAST action discretization (Navsim defaults to actions_format="fast")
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

        # Text + image prompt (no BOS for the current segment, with BOS for pre_1s)
        image_prompt = self.format_video_prompt(image_tokens)
        input_text = prompt + image_prompt

        pre_image_prompt = self.format_video_prompt(pre_image_tokens)
        pre_input_text = self.tokenizer.bos_token + pre_prompt + pre_image_prompt

        # Tokenize and supervise the visual tokens.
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

        # Append previous actions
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

        # Set all non-action labels to ignore_index.
        if self.apply_loss_on_only_action:
            sample["labels"] = torch.full_like(sample["labels"], self.args.ignore_index)
            pre_sample["labels"] = torch.full_like(pre_sample["labels"], self.args.ignore_index)

        # Map dynamic codes to vocab ids (placed before the action token segment).
        pad_id = getattr(self.tokenizer, "pad_token_id", 151643)
        last_action_token_id = pad_id - 1
        action_vocab_size = 2048
        last_dynamic_token_id = last_action_token_id - action_vocab_size

        def map_dyn(lat):
            arr = np.asarray(lat, dtype=np.int64)
            # The ids must stay within the range [0, 127].
            assert (arr >= 0).all() and (arr <= 127).all(), f"Invalid dynamic latent: {arr}"
            ids = last_dynamic_token_id - torch.tensor(arr, dtype=torch.long)
            return ids.tolist()

        pre_dyn_ids = map_dyn(pre_dyn_lat)
        dyn_ids = map_dyn(dyn_lat)

        # Append <boa> action <eoa>
        pre_sample = self.append_action_to_sample_with_labels(pre_sample, pre_action_ids, add_action_label=True)

        # Prepend <fut>*N to the sample.
        query_seq = self._build_query_sequence()  # [<fut>*N]
        query_mask = torch.ones_like(query_seq, dtype=torch.long)
        query_labels = torch.full_like(query_seq, fill_value=self.args.ignore_index, dtype=torch.long)

        for key, value in zip(["input_ids", "attention_mask", "labels"], [query_seq, query_mask, query_labels]):
            sample[key] = torch.cat([sample[key], value], dim=-1)

        # Append <bod> dyn <eod> <boa> action <eoa> to the sample tail.
        sample = self.append_dynamic_to_sample_with_labels(sample, dyn_ids, add_dynamic_label=True)
        sample = self.append_action_to_sample_with_labels(sample, action_ids, add_action_label=True)

        # Concatenate the pre_1s segment with the current segment.
        for k, _ in sample.items():
            sample[k] = torch.cat([pre_sample[k], sample[k]], dim=-1)

        # Also return the continuous actions and cmd.
        sample["action"] = torch.tensor(action_tokens, dtype=torch.float)
        sample["pre_action"] = torch.tensor(np.array(action[0:self.cur_idx]), dtype=torch.float)
        sample["cmd"] = self.prompt2vec[prompt]

        # Pad to tokenizer.model_max_length.
        sample = self.tokenizer.pad(sample, padding="max_length", return_tensors="pt")

        for k, v in sample.items():
            sample[k] = v.squeeze(0)

        sample["labels"] = self.pad_tensor(sample["labels"],self.tokenizer.model_max_length,self.args.ignore_index)

        sample["token"] = token

        # Add the BEV image.
        bev_token = scene["token"]
        bev_path = os.path.join(self.bev_root, f"{bev_token}.npy")
        bev_label = np.load(bev_path) # [14, 128, 256]
        bev_label = bev_label[3] # Use the current BEV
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

        # === (1) Fetch visual tokens and continuous actions ===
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

        # === (2) Convert continuous actions to FAST action ids ===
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

        # === (3) Build the text + visual token prompt ===
        image_prompt = self.format_video_prompt(image_tokens)
        pre_image_prompt = self.format_video_prompt(pre_image_tokens)

        pre_input = self.tokenizer.bos_token + pre_prompt + pre_image_prompt
        cur_input = prompt + image_prompt

        pre_tok = self.tokenizer(pre_input, padding=False, return_token_type_ids=False, return_tensors="pt")
        cur_tok = self.tokenizer(cur_input, padding=False, return_token_type_ids=False, return_tensors="pt")

        pre_ids = self._to_1d(pre_tok["input_ids"])
        cur_ids = self._to_1d(cur_tok["input_ids"])

        # === (4) Assemble prompt_ids up to the <bod> position ===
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
