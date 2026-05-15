# Minimal dataset utilities for the current NavSim SFT/GRPO pipeline.

import copy
import os
import pickle
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
from collections.abc import Sequence as SequenceType

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
import transformers
from transformers import AutoProcessor

from .rope2d import get_rope_index_25, get_rope_index_2
from qwenvl.utils.token_utils import prepare_action_tokenizer_mapping

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

local_rank = None


def rank0_print(*args):
    if local_rank in (0, None):
        print(*args)

def preprocess_qwen_2_visual_vla_sources(
    sources,
    tokenizer: transformers.PreTrainedTokenizer,
    grid_thw_image: List[int] = [],
    action_segments: Optional[List[torch.Tensor]] = None,
    action_roles: Optional[List[str]] = None,
    return_masks: bool = True,
) -> Dict:
    """Preprocess multiple sources (each a dialogue) with a single action segment list.

    - grid_thw_image: flattened list[int], one entry per <image> occurrence across all sources/turns
    - action_segments: list of LongTensor; consumed sequentially when a turn requires action insertion
      (user turns: historical actions → no loss; assistant turns: future actions → loss on action tokens)
    """
    roles = {"human": "user", "gpt": "assistant"}

    tokenizer = copy.deepcopy(tokenizer)
    chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    tokenizer.chat_template = chat_template

    visual_image_idx = 0
    action_idx = 0
    action_list: List[torch.Tensor] = [] if action_segments is None else (
        action_segments if isinstance(action_segments, list) else [action_segments]
    )
    action_role_list: List[str] = [] if action_roles is None else (
        action_roles if isinstance(action_roles, list) else [action_roles]
    )

    input_ids, targets = [], []
    
    img_token_id = vs_id = ve_id = None
    if return_masks:
        try:
            img_token_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
            vs_id = tokenizer.convert_tokens_to_ids("<|vision_start|>")
            ve_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        except Exception:
            img_token_id = vs_id = ve_id = None

    def expand_images(content: str) -> str:
        nonlocal visual_image_idx
        if "<image>" not in content:
            return content
        parts = content.split("<image>")
        new_parts = []
        for j in range(len(parts) - 1):
            new_parts.append(parts[j])
            replicate = grid_thw_image[visual_image_idx] if visual_image_idx < len(grid_thw_image) else 0
            replacement = (
                "<|vision_start|>" + ("<|image_pad|>" * replicate) + "<|vision_end|>"
            )
            new_parts.append(replacement)
            visual_image_idx += 1
        new_parts.append(parts[-1])
        return "".join(new_parts)
    
    for source in sources:
        cur_input, cur_target = [], []
        
        sys_tokens = tokenizer.apply_chat_template([
            {"role": "system", "content": "You are a helpful assistant."}
        ])
        cur_input += sys_tokens
        cur_target += [IGNORE_INDEX] * len(sys_tokens)

        norm_source = []
        for turn in source:
            if "role" in turn and "content" in turn:
                role = turn["role"]
                content = turn["content"]
            else:
                role = turn.get("from", turn.get("role"))
                content = turn.get("value", turn.get("content", ""))
            role = roles.get(role, role)
            norm_source.append({"role": role, "content": content})

        for turn in norm_source:
            role = turn["role"]
            content = expand_images(turn["content"])

            templ = tokenizer.apply_chat_template([{"role": role, "content": content}])

            inserted_action: List[int] = []
            should_insert = (
                action_idx < len(action_list)
                and (len(action_role_list) == 0 or (action_idx < len(action_role_list) and action_role_list[action_idx] == role))
            )
            if should_insert and role == "assistant":
                inserted_action = action_list[action_idx].tolist()
                action_idx += 1

                insert_pos = len(templ) - 2
                enc = templ[:insert_pos] + inserted_action + templ[insert_pos:]
                lbl = [IGNORE_INDEX] * len(enc)
                if role == "assistant":
                    # for k in range(3, insert_pos):
                    #     lbl[k] = enc[k]
                    for k in range(insert_pos, insert_pos + len(inserted_action)):
                        lbl[k] = enc[k]
                cur_input += enc
                cur_target += lbl
            else:
                action_idx += 1
                enc = templ
                if role in ["user", "system"]:
                    lbl = [IGNORE_INDEX] * len(enc)
                else:
                    lbl = enc.copy()
                    lbl[:3] = [IGNORE_INDEX] * 3
                cur_input += enc
                cur_target += lbl

        input_ids.append(cur_input)
        targets.append(cur_target)

    out = dict(
        input_ids=torch.tensor(input_ids, dtype=torch.long),
        labels=torch.tensor(targets, dtype=torch.long),
    )
    
    return out


class LazySupervisedNavsim2VA_Lat_Dataset(Dataset):

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, data_args):
        super(LazySupervisedNavsim2VA_Lat_Dataset, self).__init__()

        # Check VLA tokens
        if not (hasattr(tokenizer, 'boa_token') and hasattr(tokenizer, 'eoa_token')):
            raise ValueError("Tokenizer missing BOA/EOA tokens. Call check_and_add_vla_tokens first.")

        # Initialize Action Tokenizer
        if getattr(data_args, "actions_format", "fast") == "fast":
            self.fast_path = getattr(data_args, "action_tokenizer_path", None)
            if self.fast_path:
                self.action_tokenizer = AutoProcessor.from_pretrained(self.fast_path, trust_remote_code=True)
            else:
                raise ValueError("action_tokenizer_path is required for fast actions format")
        else:
            raise ValueError(f"Unsupported actions_format: {getattr(data_args, 'actions_format', 'fast')}")
        
        # Action processing config
        self.use_actions = getattr(data_args, "use_actions", True)
        self.actions_format = getattr(data_args, "actions_format", "fast")
        
        # Get special token IDs
        mapping = prepare_action_tokenizer_mapping(tokenizer)
        self.boa_token_id = mapping["boa_token_id"]
        self.eoa_token_id = mapping["eoa_token_id"]
        self.last_vocab_idx = mapping["last_vocab_idx"]
        self.last_text_token_idx = mapping["last_vocab_idx"] - self.action_tokenizer.vocab_size
        
        rank0_print(f"VLA tokens: BOA={self.boa_token_id}, EOA={self.eoa_token_id}, last_vocab_idx={self.last_vocab_idx}")

        # Load data from pickle file
        data_path = getattr(data_args, "data_path", None)
        if data_path and data_path.endswith('.pkl'):
            with open(data_path, 'rb') as f:
                self.data = pickle.load(f)
            rank0_print(f"Loaded {len(self.data)} samples from pickle file: {data_path}")
        else:
            raise ValueError("NavSim2 dataset requires pickle file")
        
        # Store additional config
        self.video_max_total_pixels = getattr(data_args, "video_max_total_pixels", 1664 * 28 * 28)
        self.video_min_total_pixels = getattr(data_args, "video_min_total_pixels", 256 * 28 * 28)
        self.model_type = data_args.model_type
        
        if data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        else:
            self.get_rope_index = get_rope_index_2
        
        # Driving specific config
        self.use_previous_actions = getattr(data_args, "use_previous_actions", False)
        self.cur_idx = getattr(data_args, "cur_frame_idx", 0)
        self.future_nums = getattr(data_args, "future_nums", 8)
        self.pre_future_nums = getattr(data_args, "pre_future_nums", 2)
        
        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.data_args.image_processor.max_pixels = data_args.max_pixels
        self.data_args.image_processor.min_pixels = data_args.min_pixels
        # 不覆盖 size.longest_edge/shortest_edge，交由 min/max_pixels 控制自适应缩放

        # 新增可选功能开关
        self.return_raw_vae = getattr(data_args, "return_raw_vae", True)
        self.return_masks = getattr(data_args, "return_masks", True)  # 始终返回 masks

        if not self.data_args.data_root:
            raise ValueError("data_root is required for NavSim2 VLA dataset")
        
        
    def __len__(self):
        return len(self.data)

    # @property
    # def column_names(self):
    #     return ["input_ids", "position_ids", "labels","attention_mask", "pixel_values", "image_grid_thw", "masks", "bev_maps", "lat_token"]

    @property
    def lengths(self):
        length_list = []
        for sample in self.data:
            img_tokens = 256 if "image" in sample and "pre_1s_image" in sample else 128  # Double for pre 1s
            action_tokens = 100 if self.use_actions else 0  # Estimate for pre + current
            try:
                text_tokens = 100  # Default estimate
                if "text" in sample:
                    if isinstance(sample["text"], list):
                        text_tokens = sum(len(str(t).split()) for t in sample["text"])
                    else:
                        text_tokens = len(str(sample["text"]).split())
                if "pre_1s_text" in sample:
                    if isinstance(sample["pre_1s_text"], list):
                        text_tokens += sum(len(str(t).split()) for t in sample["pre_1s_text"])
                    else:
                        text_tokens += len(str(sample["pre_1s_text"]).split())
                length_list.append(text_tokens + img_tokens + action_tokens)
            except:
                length_list.append(400)  # fallback
        return length_list

    def wrap_action_sequence(self, action_ids: List[int]) -> torch.Tensor:
        """Wrap action tokens with BOA/EOA"""
        wrapped = [self.boa_token_id] + action_ids + [self.eoa_token_id]
        return torch.tensor(wrapped, dtype=torch.long)

    def process_actions(self, actions: np.ndarray) -> List[int]:
        """Process continuous actions to token IDs"""
        if self.actions_format == "fast":
            if isinstance(actions, list):
                tensor_list = [torch.tensor(item).unsqueeze(0) for item in actions]
                action_tokens = torch.cat(tensor_list, dim=0)
            else:
                action_tokens = torch.tensor(actions) if isinstance(actions, np.ndarray) else actions
            
            action_ids = self.action_tokenizer(action_tokens)[0]
            mapped_action_ids = [self.last_vocab_idx - id for id in action_ids]
            
            return mapped_action_ids
        else:
            raise ValueError(f"Unsupported actions_format: {self.actions_format}")

    def load_image(self, scene, image_key, fallback_key=None):
        """
        统一的图像加载函数，处理路径提取、验证和图像处理
        
        Args:
            scene: 数据场景字典
            image_key: 主图像键名 (如 "image" 或 "pre_1s_image")
            fallback_key: 备用键名 (可选)
            
        Returns:
            tuple: (image_tensor, grid_thw) 或 (None, None) 如果没有图像
        """
        if image_key not in scene:
            return None, None
            
        image_paths = scene[image_key]
        image_file = None
        
        # 提取图像文件路径
        if isinstance(image_paths, str):
            image_file = image_paths
        elif isinstance(image_paths, list) and len(image_paths) > 0:
            image_file = image_paths[self.cur_idx] if self.cur_idx < len(image_paths) else image_paths[0]
        else:
            return None, None
            
        if not image_file:
            return None, None
            
        # 路径处理和图像加载
        image_file = self._resolve_image_path(image_file)
        
        # 调用原有的图像处理逻辑
        return self.process_image_unified(image_file)
    
    def _resolve_image_path(self, image_path):
        """
        智能图像路径解析
        
        Args:
            image_path: 原始图像路径
            
        Returns:
            str: 解析后的实际图像路径
        """
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
        
        # 检查是否为标准格式且文件存在
        if (image_path.lower().endswith(image_extensions) and 
            os.path.exists(image_path)):
            return image_path
        
        # 使用硬编码逻辑构造路径
        return self._construct_image_path(image_path)
    
    def _construct_image_path(self, original_path):
        """
        硬编码路径构造逻辑：data_root + 后两位 + .jpg
        
        Args:
            original_path: 原始路径
            
        Returns:
            str: 构造的图像路径
        """
        # 分割路径获取后两位
        path_parts = original_path.split('/')
        
        if len(path_parts) >= 2:
            # 获取最后一个文件名并去掉.npy扩展名（如果存在）
            filename = path_parts[-1]
            if filename.endswith('.npy'):
                filename = filename[:-4]  # 去掉.npy
            
            # 获取最后两个路径组件
            last_two = os.path.join(path_parts[-2], "CAM_F0", filename)
        else:
            filename = path_parts[-1]
            if filename.endswith('.npy'):
                filename = filename[:-4]  # 去掉.npy
            last_two = filename
        
        # 构造实际路径
        data_root = self.data_args.data_root
        actual_path = os.path.join(data_root, last_two + '.jpg')
        
        if os.path.exists(actual_path):
            return actual_path
        
        # 尝试其他扩展名
        for ext in ['.jpeg', '.png']:
            alt_path = os.path.join(data_root, last_two + ext)
            if os.path.exists(alt_path):
                return alt_path
        
        # 如果都找不到，返回原始路径（让后续处理报错）
        print(f"Warning: Cannot resolve image path: {original_path}, trying original path")
        return original_path

    def process_image_unified(self, image_file):
        processor = copy.deepcopy(self.data_args.image_processor)
        image = Image.open(image_file).convert("RGB")

        visual_processed = processor.preprocess(image, return_tensors="pt")
        image_tensor = visual_processed["pixel_values"] 
        if isinstance(image_tensor, List):
            image_tensor = image_tensor[0]
        grid_thw = visual_processed["image_grid_thw"][0]
        if self.return_raw_vae: 
            try:
                raw_vae_img_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0 * 2 - 1  # [3, H, W], [-1, 1]
            except Exception:
                raw_vae_img_tensor = None
            return image_tensor, grid_thw, raw_vae_img_tensor
        return image_tensor, grid_thw

    # ---------- Reusable builders ----------
    def build_sources(self, pre_prompt: str, cur_prompt: str, user_pre_action, user_action) -> List[List[Dict[str, str]]]:
        return [[
            {"from": "user", "value": f"<image>{pre_prompt}{user_pre_action}"},
            {"from": "assistant", "value": ""},
            {"from": "user", "value": f"<image>{cur_prompt}{user_action}" + "<bev_query>" * 128 + "<lat_query>" * 32},
            {"from": "assistant", "value": ""},
        ]]

    def flatten_grid_thw(self, pre_grid_thw_merged: Optional[List[int]], grid_thw_merged: Optional[List[int]]) -> List[int]:
        flat: List[int] = []
        if pre_grid_thw_merged:
            flat.extend(pre_grid_thw_merged)
        if grid_thw_merged:
            flat.extend(grid_thw_merged)
        return flat

    def build_action_segments(
        self,
        pre_user_action_tokens: Optional[torch.Tensor],
        pre_wrapped_action_tokens: Optional[torch.Tensor],
        user_action_tokens: Optional[torch.Tensor],
        wrapped_action_tokens: Optional[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[str]]:
        segs: List[torch.Tensor] = []
        roles: List[str] = []
        if self.use_previous_actions and pre_user_action_tokens is not None:
            segs.append(pre_user_action_tokens)
            roles.append("user")
        if pre_wrapped_action_tokens is not None:
            segs.append(pre_wrapped_action_tokens)
            roles.append("assistant")
        if self.use_previous_actions and user_action_tokens is not None:
            segs.append(user_action_tokens)
            roles.append("user")
        if wrapped_action_tokens is not None:
            segs.append(wrapped_action_tokens)
            roles.append("assistant")
        return segs, roles

    def compute_action_tokens(
        self,
        actions: Optional[np.ndarray],
        use_previous: bool,
        cur_idx: int,
        future_len: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return (historical_tokens, future_wrapped_tokens) for a single stream.

        - historical_tokens: None if use_previous is False or no history
        - future_wrapped_tokens: None if no future available
        """
        if actions is None:
            return None, None
        hist_tokens = None
        fut_wrapped = None

        if len(actions) > cur_idx:
            if cur_idx > 0 and use_previous:
                hist_ids = self.process_actions(actions[:cur_idx])
                hist_tokens = torch.tensor(hist_ids, dtype=torch.long)

            fut_end = min(cur_idx + future_len, len(actions))
            fut_ids = self.process_actions(actions[cur_idx:fut_end])
            fut_wrapped = self.wrap_action_sequence(fut_ids)
        return hist_tokens, fut_wrapped

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        for attempt_idx in range(num_base_retries):
            try:
                sample = self._get_item(i)
                return sample
            except Exception as e:
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                time.sleep(1)

        # Try other samples
        for attempt_idx in range(num_base_retries):
            try:
                next_index = min(i + 1, len(self.data) - 1)
                sample = self._get_item(next_index)
                return sample
            except Exception as e:
                print(f"[Try other #{attempt_idx}] Failed to fetch sample {next_index}. Exception:", e)

        try:
            sample = self._get_item(i)
            return sample
        except Exception as e:
            raise e

    def _get_item(self, i) -> Dict[str, torch.Tensor]:
        scene = self.data[i]

        token = scene['token']
        
        # Get text prompts
        if "text" in scene:
            if isinstance(scene["text"], list):
                prompt = scene["text"][self.cur_idx] if self.cur_idx < len(scene["text"]) else scene["text"][0]
            else:
                prompt = scene["text"]
        else:
            prompt = "Describe the driving scene."
            
        if "pre_1s_text" in scene:
            if isinstance(scene["pre_1s_text"], list):
                pre_prompt = scene["pre_1s_text"][self.cur_idx] if self.cur_idx < len(scene["pre_1s_text"]) else scene["pre_1s_text"][0]
            else:
                pre_prompt = scene["pre_1s_text"]
        else:
            pre_prompt = prompt
        
        # Process image
        # 当前帧/前1s图像与可选 raw_vae
        image_tensor = grid_thw = pre_image_tensor = pre_grid_thw = None
        image_raw = pre_image_raw = None
        out_cur = self.load_image(scene, "image")
        out_pre = self.load_image(scene, "pre_1s_image")
        if self.return_raw_vae:
            if out_cur is not None and isinstance(out_cur, tuple) and len(out_cur) == 3:
                image_tensor, grid_thw, image_raw = out_cur
            else:
                image_tensor, grid_thw = out_cur if isinstance(out_cur, tuple) else (None, None)
            if out_pre is not None and isinstance(out_pre, tuple) and len(out_pre) == 3:
                pre_image_tensor, pre_grid_thw, pre_image_raw = out_pre
            else:
                pre_image_tensor, pre_grid_thw = out_pre if isinstance(out_pre, tuple) else (None, None)
        else:
            image_tensor, grid_thw = out_cur if isinstance(out_cur, tuple) else (None, None)
            pre_image_tensor, pre_grid_thw = out_pre if isinstance(out_pre, tuple) else (None, None)

        image = [image_tensor] if image_tensor is not None else None
        pre_image = [pre_image_tensor] if pre_image_tensor is not None else None

        # Process actions via unified helper
        user_action_tokens = None
        wrapped_action_tokens = None
        pre_user_action_tokens = None
        pre_wrapped_action_tokens = None
        if self.use_actions:
            if "action" in scene:
                user_action_tokens, wrapped_action_tokens = self.compute_action_tokens(
                    actions=scene["action"],
                    use_previous=self.use_previous_actions,
                    cur_idx=self.cur_idx,
                    future_len=self.future_nums,
                )
            if "pre_1s_action" in scene:
                pre_user_action_tokens, pre_wrapped_action_tokens = self.compute_action_tokens(
                    actions=scene["pre_1s_action"],
                    use_previous=self.use_previous_actions,
                    cur_idx=self.cur_idx,
                    future_len=self.pre_future_nums,
                )

        # (legacy chat_sources/pre_chat_sources removed)

        # Process grid_thw for tokenization
        grid_thw_merged = None
        pre_grid_thw_merged = None
        
        if grid_thw is not None:
            grid_thw_merged = copy.deepcopy(grid_thw)
            if not isinstance(grid_thw, SequenceType):
                grid_thw_merged = [grid_thw_merged]
                grid_thw = [grid_thw]
            grid_thw_merged = [
                merged_thw.prod() // self.data_args.image_processor.merge_size**2
                for merged_thw in grid_thw_merged
            ]
            
        if pre_grid_thw is not None:
            pre_grid_thw_merged = copy.deepcopy(pre_grid_thw)
            if not isinstance(pre_grid_thw, SequenceType):
                pre_grid_thw_merged = [pre_grid_thw_merged]
                pre_grid_thw = [pre_grid_thw]
            pre_grid_thw_merged = [
                merged_thw.prod() // self.data_args.image_processor.merge_size**2
                for merged_thw in pre_grid_thw_merged
            ]

        decode_pre_user_action = self.tokenizer.decode(pre_user_action_tokens, skip_special_tokens=False)
        decode_user_action = self.tokenizer.decode(user_action_tokens, skip_special_tokens=False)
        # Build a single source: pre (user→assistant) then cur (user→assistant)
        sources = self.build_sources(pre_prompt, prompt, decode_pre_user_action, decode_user_action)

        # Flattened grid list in the order of <image> appearances across sources
        grid_thw_image_flat: List[int] = self.flatten_grid_thw(pre_grid_thw_merged, grid_thw_merged)

        # Assemble action segments list and their target roles, in traversal order
        action_segments, action_roles = self.build_action_segments(
            pre_user_action_tokens, pre_wrapped_action_tokens, user_action_tokens, wrapped_action_tokens
        )

        data_dict = preprocess_qwen_2_visual_vla_sources(
            sources=sources,
            tokenizer=self.tokenizer,
            grid_thw_image=grid_thw_image_flat,
            action_segments=action_segments if len(action_segments) > 0 else None,
            action_roles=action_roles if len(action_roles) > 0 else None,
            # return_masks=self.return_masks,
            return_masks=True,
        )

        # Get position IDs
        all_grid_thw = []
        if pre_grid_thw:
            all_grid_thw.extend(pre_grid_thw)
        if grid_thw:
            all_grid_thw.extend(grid_thw)
            
        position_ids, _ = self.get_rope_index(
            self.data_args.image_processor.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.stack(all_grid_thw, dim=0) if all_grid_thw else None,
            video_grid_thw=None,
            second_per_grid_ts=None,
        )
        
        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [data_dict["input_ids"][0].size(0)]

        # Add image tensors
        all_images = []
        all_image_grid_thw = []
        
        if pre_image and pre_grid_thw:
            all_images.extend(pre_image)
            all_image_grid_thw.extend([thw.unsqueeze(0) for thw in pre_grid_thw])
            
        if image and grid_thw:
            all_images.extend(image)
            all_image_grid_thw.extend([thw.unsqueeze(0) for thw in grid_thw])
            
        if all_images:
            data_dict["pixel_values"] = torch.cat(all_images, dim=0)
            data_dict["image_grid_thw"] = torch.cat(all_image_grid_thw, dim=0)
            if self.return_raw_vae:
                T, N = 2, 1
                
                raw_shape = image_raw.shape
                raw_tensor = torch.zeros((T, N) + raw_shape, dtype=data_dict["pixel_values"].dtype)
                if pre_image_raw is not None:
                    raw_tensor[0, 0] = pre_image_raw
                raw_tensor[1, 0] = image_raw

                data_dict["raw_pixel_values_vae"] = raw_tensor
                data_dict["frame_image_counts"] = torch.tensor([1, 1], dtype=torch.long)

        bev_map = np.load(os.path.join(self.data_args.bev_maps_root, f"{token}.npy"))
        data_dict['bev_maps'] = torch.tensor(bev_map, dtype=torch.long).unsqueeze(0) # [1, 128, 256]
        data_dict['lat_token'] = torch.tensor(scene['dyn_lat'], dtype=torch.long).unsqueeze(0) # [1, 32]

        return data_dict
    

class LazySupervisedNavsim2VA_Lat_GRPO_Dataset(Dataset):

    def __init__(self, tokenizer: transformers.PreTrainedTokenizer, data_args):
        super(LazySupervisedNavsim2VA_Lat_GRPO_Dataset, self).__init__()

        # Check VLA tokens
        if not (hasattr(tokenizer, 'boa_token') and hasattr(tokenizer, 'eoa_token')):
            raise ValueError("Tokenizer missing BOA/EOA tokens. Call check_and_add_vla_tokens first.")

        self.fast_path = getattr(data_args, "action_tokenizer_path", None)
        self.action_tokenizer = AutoProcessor.from_pretrained(self.fast_path, trust_remote_code=True)

        
        # Action processing config
        self.use_actions = getattr(data_args, "use_actions", True)
        self.actions_format = getattr(data_args, "actions_format", "fast")
        
        # Get special token IDs
        mapping = prepare_action_tokenizer_mapping(tokenizer)
        self.boa_token_id = mapping["boa_token_id"]
        self.eoa_token_id = mapping["eoa_token_id"]
        self.last_vocab_idx = mapping["last_vocab_idx"]
        self.last_text_token_idx = mapping["last_vocab_idx"] - self.action_tokenizer.vocab_size
        
        rank0_print(f"VLA tokens: BOA={self.boa_token_id}, EOA={self.eoa_token_id}, last_vocab_idx={self.last_vocab_idx}")

        # Load data from pickle file
        with open(data_args.data_path, 'rb') as f:
            self.data = pickle.load(f)

        
        # Store additional config
        self.video_max_total_pixels = getattr(data_args, "video_max_total_pixels", 1664 * 28 * 28)
        self.video_min_total_pixels = getattr(data_args, "video_min_total_pixels", 256 * 28 * 28)
        self.model_type = data_args.model_type
        
        if data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        else:
            self.get_rope_index = get_rope_index_2
        
        # Driving specific config
        self.use_previous_actions = getattr(data_args, "use_previous_actions", False)
        self.cur_idx = getattr(data_args, "cur_frame_idx", 0)
        self.future_nums = getattr(data_args, "future_nums", 8)
        self.pre_future_nums = getattr(data_args, "pre_future_nums", 2)
        
        rank0_print("Formatting inputs...Skip in lazy mode")
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.data_args.image_processor.max_pixels = data_args.max_pixels
        self.data_args.image_processor.min_pixels = data_args.min_pixels
        
        
    def __len__(self):
        return len(self.data)

    @property
    def lengths(self):
        length_list = []
        for sample in self.data:
            img_tokens = 256 if "image" in sample and "pre_1s_image" in sample else 128  # Double for pre 1s
            action_tokens = 100 if self.use_actions else 0  # Estimate for pre + current
            try:
                text_tokens = 100  # Default estimate
                if "text" in sample:
                    if isinstance(sample["text"], list):
                        text_tokens = sum(len(str(t).split()) for t in sample["text"])
                    else:
                        text_tokens = len(str(sample["text"]).split())
                if "pre_1s_text" in sample:
                    if isinstance(sample["pre_1s_text"], list):
                        text_tokens += sum(len(str(t).split()) for t in sample["pre_1s_text"])
                    else:
                        text_tokens += len(str(sample["pre_1s_text"]).split())
                length_list.append(text_tokens + img_tokens + action_tokens)
            except:
                length_list.append(400)  # fallback
        return length_list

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

    def wrap_action_sequence(self, action_ids: List[int]) -> torch.Tensor:
        """Wrap action tokens with BOA/EOA"""
        wrapped = [self.boa_token_id] + action_ids + [self.eoa_token_id]
        return torch.tensor(wrapped, dtype=torch.long)

    def process_actions(self, actions: np.ndarray) -> List[int]:
        """Process continuous actions to token IDs"""
        if isinstance(actions, list):
            tensor_list = [torch.tensor(item).unsqueeze(0) for item in actions]
            action_tokens = torch.cat(tensor_list, dim=0)
        else:
            action_tokens = torch.tensor(actions) if isinstance(actions, np.ndarray) else actions
        
        action_ids = self.action_tokenizer(action_tokens)[0]
        mapped_action_ids = [self.last_vocab_idx - id for id in action_ids]
        
        return mapped_action_ids

    def load_image(self, scene, image_key, fallback_key=None):

        if image_key not in scene:
            return None, None
            
        image_paths = scene[image_key]
        image_file = image_paths[self.cur_idx]

        # 路径处理和图像加载
        image_file = self._construct_image_path(image_file)
        
        # 调用原有的图像处理逻辑
        return self.process_image_unified(image_file)
    
    
    def _construct_image_path(self, original_path):
        """
        硬编码路径构造逻辑：data_root + 后两位 + .jpg
        
        Args:
            original_path: 原始路径
            
        Returns:
            str: 构造的图像路径
        """
        # 分割路径获取后两位
        path_parts = original_path.split('/')
        
        if len(path_parts) >= 2:
            # 获取最后一个文件名并去掉.npy扩展名（如果存在）
            filename = path_parts[-1]
            if filename.endswith('.npy'):
                filename = filename[:-4]  # 去掉.npy
            
            # 获取最后两个路径组件
            last_two = os.path.join(path_parts[-2], "CAM_F0", filename)
        else:
            filename = path_parts[-1]
            if filename.endswith('.npy'):
                filename = filename[:-4]  # 去掉.npy
            last_two = filename
        
        # 构造实际路径
        data_root = self.data_args.data_root
        actual_path = os.path.join(data_root, last_two + '.jpg')
        
        if os.path.exists(actual_path):
            return actual_path
        
        # 尝试其他扩展名
        for ext in ['.jpeg', '.png']:
            alt_path = os.path.join(data_root, last_two + ext)
            if os.path.exists(alt_path):
                return alt_path
        
        # 如果都找不到，返回原始路径（让后续处理报错）
        print(f"Warning: Cannot resolve image path: {original_path}, trying original path")
        return original_path

    def process_image_unified(self, image_file):
        processor = copy.deepcopy(self.data_args.image_processor)
        image = Image.open(image_file).convert("RGB")

        visual_processed = processor.preprocess(image, return_tensors="pt")
        image_tensor = visual_processed["pixel_values"] 
        if isinstance(image_tensor, List):
            image_tensor = image_tensor[0]
        grid_thw = visual_processed["image_grid_thw"][0]

        return image_tensor, grid_thw, image

    # ---------- Reusable builders ----------
    def build_sources(self, pre_prompt: str, cur_prompt: str) -> List[List[Dict[str, str]]]:
        return [[
            {"from": "user", "value": f"<image>{pre_prompt}"},
            {"from": "assistant", "value": ""},
            {"from": "user", "value": f"<image>{cur_prompt}" + "<bev_query>" * 128 + "<lat_query>" * 32},
            {"from": "assistant", "value": ""},
        ]]
    
    def build_grpo_prompt(self, pre_prompt, cur_prompt, decode_user_pre_action, decode_pre_action, decode_user_action):
        sys_chat = "You are a helpful assistant."
        system = {"role": "system", "content": sys_chat}
        user_1 = {"role": "user", "content": [{"type":"image"},{"type":"text", "text":pre_prompt + decode_user_pre_action}]}
        assis_1 = {"role": "assistant", "content": decode_pre_action}
        user_2 = {"role": "user", "content": [{"type":"image"},{"type":"text", "text":cur_prompt + decode_user_action + "<bev_query>" * 128 + "<lat_query>" * 32}]}
        conversation = [system, user_1, assis_1, user_2]
        
        return conversation

    def flatten_grid_thw(self, pre_grid_thw_merged: Optional[List[int]], grid_thw_merged: Optional[List[int]]) -> List[int]:
        flat: List[int] = []
        if pre_grid_thw_merged:
            flat.extend(pre_grid_thw_merged)
        if grid_thw_merged:
            flat.extend(grid_thw_merged)
        return flat

    def build_action_segments(
        self,
        pre_user_action_tokens: Optional[torch.Tensor],
        pre_wrapped_action_tokens: Optional[torch.Tensor],
        user_action_tokens: Optional[torch.Tensor],
        wrapped_action_tokens: Optional[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[str]]:
        segs: List[torch.Tensor] = []
        roles: List[str] = []
        if self.use_previous_actions and pre_user_action_tokens is not None:
            segs.append(pre_user_action_tokens)
            roles.append("user")
        if pre_wrapped_action_tokens is not None:
            segs.append(pre_wrapped_action_tokens)
            roles.append("assistant")
        if self.use_previous_actions and user_action_tokens is not None:
            segs.append(user_action_tokens)
            roles.append("user")
        if wrapped_action_tokens is not None:
            segs.append(wrapped_action_tokens)
            roles.append("assistant")
        return segs, roles

    def compute_action_tokens(
        self,
        actions: Optional[np.ndarray],
        use_previous: bool,
        cur_idx: int,
        future_len: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:

        hist_ids = self.process_actions(actions[:cur_idx])
        hist_tokens = torch.tensor(hist_ids, dtype=torch.long)

        fut_end = min(cur_idx + future_len, len(actions))
        fut_ids = self.process_actions(actions[cur_idx:fut_end])
        fut_wrapped = self.wrap_action_sequence(fut_ids)

        return hist_tokens, fut_wrapped

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3
        for attempt_idx in range(num_base_retries):
            try:
                sample = self._get_item(i)
                return sample
            except Exception as e:
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                time.sleep(1)

        # Try other samples
        for attempt_idx in range(num_base_retries):
            try:
                next_index = min(i + 1, len(self.data) - 1)
                sample = self._get_item(next_index)
                return sample
            except Exception as e:
                print(f"[Try other #{attempt_idx}] Failed to fetch sample {next_index}. Exception:", e)

        try:
            sample = self._get_item(i)
            return sample
        except Exception as e:
            raise e

    def _get_item(self, i) -> Dict[str, torch.Tensor]:
        scene = self.data[i]

        token_hex = scene.get("token", None)
        if token_hex is None:
            raise ValueError(f"[GRPO Dataset] missing `token` at index={index}")
        b = bytes.fromhex(token_hex)
        bin_token = torch.tensor(list(b), dtype=torch.uint8)
        
        # Get text prompts
        prompt = scene["text"][self.cur_idx] if self.cur_idx < len(scene["text"]) else scene["text"][0]
        pre_prompt = scene["pre_1s_text"][self.cur_idx] if self.cur_idx < len(scene["pre_1s_text"]) else scene["pre_1s_text"][0]

        
        # Process image
        image_tensor, grid_thw, pil_image = self.load_image(scene, "image")
        pre_image_tensor, pre_grid_thw, pil_pre_image = self.load_image(scene, "pre_1s_image")
 
        # Process actions via unified helper
        user_action_tokens, wrapped_action_tokens = self.compute_action_tokens(
            actions=scene["action"],
            use_previous=self.use_previous_actions,
            cur_idx=self.cur_idx,
            future_len=self.future_nums,
        )

        pre_user_action_tokens, pre_wrapped_action_tokens = self.compute_action_tokens(
            actions=scene["pre_1s_action"],
            use_previous=self.use_previous_actions,
            cur_idx=self.cur_idx,
            future_len=self.pre_future_nums,
        )

        decode_user_action = self.tokenizer.decode(user_action_tokens, skip_special_tokens=False)
        decode_pre_action = self.tokenizer.decode(pre_wrapped_action_tokens, skip_special_tokens=False)
        decode_user_pre_action = self.tokenizer.decode(pre_user_action_tokens, skip_special_tokens=False)

        prompt_text = self.build_grpo_prompt(pre_prompt, prompt, decode_user_pre_action, decode_pre_action, decode_user_action)
        image = [pil_pre_image, pil_image]
        return {
            "prompt": prompt_text,
            "token": token_hex,
            "bin_token": bin_token,
            "images": image
        }
    

# Copy other classes from original file with VLA support
def pad_and_cat(tensor_list):
    max_length = max(tensor.shape[2] for tensor in tensor_list)
    padded_tensors = []
    for tensor in tensor_list:
        pad_length = max_length - tensor.shape[2]
        padded_tensor = torch.nn.functional.pad(tensor, (0, pad_length), "constant", 1)
        padded_tensors.append(padded_tensor)
    stacked_tensor = torch.cat(padded_tensors, dim=1)
    return stacked_tensor

@dataclass
class DataCollatorForSupervisedVLADataset(object):
    """Collate examples for supervised VLA fine-tuning."""
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids")
        )
        input_ids = [ids.squeeze(0) for ids in input_ids]
        labels = [ids.squeeze(0) for ids in labels]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        position_ids = pad_and_cat(position_ids)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        position_ids = position_ids[:, : self.tokenizer.model_max_length]
        
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        
        # Handle images/videos (same as original)
        images = list(instance["pixel_values"] for instance in instances if "pixel_values" in instance)
        videos = list(instance["pixel_values_videos"] for instance in instances if "pixel_values_videos" in instance)
        bev_maps = list(instance["bev_maps"] for instance in instances if "bev_maps" in instance)
        lat_token = list(instance["lat_token"] for instance in instances if "lat_token" in instance)

        if len(bev_maps) != 0:
            bev_maps = torch.cat(bev_maps, dim=0)
        if len(lat_token) != 0:
            lat_token = torch.cat(lat_token, dim=0)
        
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [instance["image_grid_thw"] for instance in instances if "image_grid_thw" in instance]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [instance["video_grid_thw"] for instance in instances if "video_grid_thw" in instance]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw
        batch["position_ids"] = position_ids
        batch["bev_maps"] = bev_maps
        batch["lat_token"] = lat_token
        
        # Handle raw VAE pixel values and frame counts
        raw_pixel_values_vae = [instance["raw_pixel_values_vae"] for instance in instances if "raw_pixel_values_vae" in instance]
        frame_image_counts = [instance["frame_image_counts"] for instance in instances if "frame_image_counts" in instance]
        
        if len(raw_pixel_values_vae) != 0:
            # raw_pixel_values_vae shape: [T, N, ...] -> concat along N (batch) dimension
            # Since each instance has N=1, we concat them to create actual batch dimension
            batch["raw_pixel_values_vae"] = torch.cat(raw_pixel_values_vae, dim=1)  # concat along N dimension
        else:
            batch["raw_pixel_values_vae"] = None
            
        if len(frame_image_counts) != 0:
            # frame_image_counts shape: [T] -> stack to create batch dimension
            batch["frame_image_counts"] = torch.stack(frame_image_counts, dim=0)  # create batch dimension
        else:
            batch["frame_image_counts"] = None
        
        # Handle image token masks and action future masks
        image_token_masks = [instance["image_token_masks"] for instance in instances if "image_token_masks" in instance]
        action_future_masks = [instance["action_future_masks"] for instance in instances if "action_future_masks" in instance]
        
        if len(image_token_masks) != 0 and len(action_future_masks) != 0:
            # 将变长的掩码在时间维(最后一维)对齐到同一长度，并在 batch 维度拼接
            max_img_len = max(mask.shape[-1] for mask in image_token_masks)
            max_act_len = max(mask.shape[-1] for mask in action_future_masks)
            target_length = max(max_img_len, max_act_len)

            padded_image_masks = []
            padded_action_masks = []
            for img_mask, act_mask in zip(image_token_masks, action_future_masks):
                pad_img = target_length - img_mask.shape[-1]
                pad_act = target_length - act_mask.shape[-1]

                if pad_img > 0:
                    img_mask = torch.nn.functional.pad(img_mask, (0, pad_img), mode='constant', value=0)
                if pad_act > 0:
                    act_mask = torch.nn.functional.pad(act_mask, (0, pad_act), mode='constant', value=0)

                padded_image_masks.append(img_mask)
                padded_action_masks.append(act_mask)

            batch["image_token_masks"] = torch.cat(padded_image_masks, dim=0)
            batch["action_future_masks"] = torch.cat(padded_action_masks, dim=0)
        else:
            batch["image_token_masks"] = None if len(image_token_masks) == 0 else image_token_masks
            batch["action_future_masks"] = None if len(action_future_masks) == 0 else action_future_masks
               
        return batch


def make_supervised_data_module_navsim2_vla_lat(tokenizer: transformers.PreTrainedTokenizer, data_args) -> Dict:
    train_dataset = LazySupervisedNavsim2VA_Lat_Dataset(tokenizer=tokenizer, data_args=data_args)
    data_collator = DataCollatorForSupervisedVLADataset(tokenizer=tokenizer)

    return {
        "train_dataset": train_dataset,
        "eval_dataset": None,
        "data_collator": data_collator,
    }
