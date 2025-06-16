import tensorflow_datasets as tfds
import numpy as np
from PIL import Image
import os
from tqdm import tqdm  # Import tqdm for progress bars
import tensorflow as tf
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import relabel_bridge_actions, binarize_gripper_actions, rel2abs_gripper_actions
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Load the dataset
dataset_dirs = "/share/project/lxh/datasets/tf_datasets/robo_net"
builder = tfds.builder_from_directory(dataset_dirs)

ds_all_dict = builder.as_dataset(split="train")

# Base directory where all episodes will be saved
base_output_dir = "/share/project/yuqi.wang/datasets/processed_data/oxembodiment/robo_net"
os.makedirs(base_output_dir, exist_ok=True)

# Process the dataset and save with tqdm progress bar for episodes
count = 1

for episode_index, episode in enumerate(ds_all_dict):
    print(f"Processing episode {episode_index + 1}/{len(ds_all_dict)}")
    try:
        name = str(count)  # Use episode index as folder name
        
        # Create directories
        episode_dir = os.path.join(base_output_dir, name)
        os.makedirs(episode_dir, exist_ok=True)
        
        image_dir = os.path.join(episode_dir, 'images')
        os.makedirs(image_dir, exist_ok=True)

        image1_dir = os.path.join(episode_dir, 'images1')
        os.makedirs(image1_dir, exist_ok=True)

        action_dir = os.path.join(episode_dir, 'actions')
        os.makedirs(action_dir, exist_ok=True)

        # Prepare to store data
        actions = []

        steps = episode["steps"]
        for i, step in enumerate(steps):
            observation = step["observation"]
            action = step["action"]

            # Process action
            step_action = tf.concat(
                (
                    action[:4],
                    tf.zeros_like(action[:2]),
                    action[4:],
                ),
                axis=0,
            )
            actions.append(step_action)

            # Process and save image
            image = Image.fromarray(observation["image"].numpy())
            image.save(os.path.join(image_dir, f"{i:04d}.jpg"))

            image1 = Image.fromarray(observation["image1"].numpy())
            image1.save(os.path.join(image1_dir, f"{i:04d}.jpg"))

            if i == 0:
                # Save instruction
                text = step["language_instruction"].numpy().decode()
                with open(os.path.join(episode_dir, "instruction.txt"), "w") as f:
                    f.write(text)

        # Save actions
        actions = np.array([a.numpy() for a in actions])
        np.save(os.path.join(action_dir, "actions.npy"), actions)

        count += 1  # only increase if successful

    except Exception as e:
        print(f"[Warning] Skipping episode {episode_index} due to error: {e}")