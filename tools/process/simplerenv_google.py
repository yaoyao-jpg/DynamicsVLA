import tensorflow_datasets as tfds
import numpy as np
from PIL import Image
import os
from tqdm import tqdm  # Import tqdm for progress bars
import tensorflow as tf
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils import rt1_dataset_transform

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Load the dataset
dataset_dirs = "/share/project/yuqi.wang/datasets/robotics/fractal20220817_data"
builder = tfds.builder_from_directory(dataset_dirs)

ds_all_dict = builder.as_dataset(split="train")

# Base directory where all episodes will be saved
base_output_dir = "/share/project/yuqi.wang/datasets/processed_data/simplerenv_google"
os.makedirs(base_output_dir, exist_ok=True)

count = 0
# Process the dataset and save with tqdm progress bar for episodes
for episode in tqdm(ds_all_dict, desc="Processing episodes", unit="episode"):
    name = str(count)  # Use episode index as folder name
    
    # Create a directory for each episode
    episode_dir = os.path.join(base_output_dir, name)
    os.makedirs(episode_dir, exist_ok=True)
    
    # Create a subdirectory for images
    image_dir = os.path.join(episode_dir, 'images')
    os.makedirs(image_dir, exist_ok=True)

    # Create a subdirectory for actions
    action_dir = os.path.join(episode_dir, 'actions')
    os.makedirs(action_dir, exist_ok=True)

    # Prepare to store images and text
    images = []
    languages = []
    actions = []
    
    # Process each step in the episode with tqdm for progress within the episode
    for i, step in tqdm(enumerate(episode["steps"]), desc=f"Processing episode {name}", total=len(episode["steps"]), unit="step"):
        observation = step["observation"]
        action = step["action"]

        # 提取动作的各个部分
        gripper_action = action["gripper_closedness_action"]
        world_vector = action["world_vector"]
        rotation_delta = action["rotation_delta"]

        # 拼接当前步骤的动作
        step_action = tf.concat(
            (
                world_vector,        # 世界向量
                rotation_delta,      # 旋转增量
                gripper_action,  # 夹持器动作
            ),
            axis=-1
        )

        actions.append(step_action)

        image = observation["image"]
        image = Image.fromarray(image.numpy())
        
        # Save images to the episode folder
        image_filename = os.path.join(image_dir, f"{i}.jpg")
        image.save(image_filename)
        
        if i == 0:  # Save text from the first step (natural language instruction)
            text = observation["natural_language_instruction"].numpy().decode()
            languages.append(text)
            
            # Save the language instruction as a text file in the episode folder
            text_filename = os.path.join(episode_dir, f"instruction.txt")
            with open(text_filename, "w") as text_file:
                text_file.write(text)
    
    # save actions
    actions = np.array(rt1_dataset_transform(actions))
    action_filename = os.path.join(action_dir, f"actions.npy")
    np.save(action_filename, actions)
    
    count += 1
