import tensorflow_datasets as tfds
import numpy as np
from PIL import Image
import os
from tqdm import tqdm  # Import tqdm for progress bars
import tensorflow as tf
import json
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import relabel_bridge_actions, binarize_gripper_actions

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Load the dataset
dataset_dirs = "/share/project/lxh/datasets/tf_datasets/bridge_orig/1.0.0"
builder = tfds.builder_from_directory(dataset_dirs)

ds_all_dict = builder.as_dataset(split="train")

# Base directory where all episodes will be saved
base_output_dir = "/share/project/yuqi.wang/datasets/processed_data/oxembodiment/bridge"
os.makedirs(base_output_dir, exist_ok=True)

path = '/share/project/lxh/datasets/tf_datasets/bridge_orig/embodied_features_bridge.json'

with open(path, 'r', encoding='utf-8') as f:
    cot_data = json.load(f)

# Process the dataset and save with tqdm progress bar for episodes
count = 1
for episode in tqdm(ds_all_dict, desc="Processing episodes", unit="episode"):
    name = str(count)  # Use episode index as folder name
    
    # Create a directory for each episode
    episode_dir = os.path.join(base_output_dir, name)
    os.makedirs(episode_dir, exist_ok=True)
    
    key = episode['episode_metadata']['file_path'].numpy().decode('utf-8')
    episode_id = episode['episode_metadata']['episode_id'].numpy()

    cot_info = cot_data[key][f'{episode_id}']
    
    with open(os.path.join(episode_dir, 'cot.json'), 'w') as f:
        json.dump(cot_info, f)

    count += 1