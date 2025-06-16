import os, sys, yaml, json, pickle, argparse
import torch
import numpy as np
from tqdm import tqdm
import shutil
import numpy

CONFIG = {
        "train_meta_pkl": "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/meta/navsim_emu_vla_ego_command_and_lidar_test.pkl",
        "token_yaml": "data/navsim/processed_data/scene_files/scene_filter/navtest.yaml",
        "output_dir": "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/logs/train_navsim_774_use_only_lidar/json_output_with_lidar_rgb",
    }

with open(CONFIG["token_yaml"], 'r') as f:
    token_list = yaml.safe_load(f)['tokens']

with open(CONFIG["train_meta_pkl"], 'rb') as f:
        train_metas = pickle.load(f)

for idx, task_data in tqdm(enumerate(train_metas)):
    token_name = token_list[idx]

    image_list = task_data['image']
    lidar_list = task_data['lidar']
    action_list = task_data['action']
    text = task_data['text']
    cur_idx = 3

    lidar_file_name = os.path.join('/mnt/nvme0n1p1/yingyan.li/repo/OmniSim', lidar_list[cur_idx])
    lidar_rgb_file_name = lidar_file_name.replace('.npy', '.png').replace('lidar_vq_codes', 'lidar_rgb')

    dst_path = os.path.join(CONFIG["output_dir"], f"{token_name}_lidar_rgb.png")
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    shutil.copyfile(lidar_rgb_file_name, dst_path)
