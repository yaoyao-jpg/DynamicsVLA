import tensorflow_datasets as tfds
import numpy as np
from PIL import Image
import os
from tqdm import tqdm  # Import tqdm for progress bars
import tensorflow as tf
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

# Load the dataset
root = '/share/project/yuqi.wang/datasets/robotics/ALOHA'
# split = 'BiPlay/aloha_play_dataset/1.0.0'
# split = 'aloha_dough_cut_dataset/1.0.0'
split = 'aloha_pen_uncap_diverse_dataset/1.0.0'
dataset_dirs = os.path.join(root, split)
builder = tfds.builder_from_directory(dataset_dirs)

ds_all_dict = builder.as_dataset(split="train")

# Base directory where all episodes will be saved
base_output_dir = "/share/project/yuqi.wang/datasets/processed_data/BiPlay_pen_uncap_diverse"
os.makedirs(base_output_dir, exist_ok=True)

count = 0
# Process the dataset and save with tqdm progress bar for episodes
for episode in tqdm(ds_all_dict, desc="Processing episodes", unit="episode"):
    name = f"{count:06d}" # Use episode index as folder name

    # Create a directory for each episode
    episode_dir = os.path.join(base_output_dir, name)
    os.makedirs(episode_dir, exist_ok=True)
    
    # Create a subdirectory for images
    image_dir = os.path.join(episode_dir, 'cam_high')
    image_dir1 = os.path.join(episode_dir, 'cam_low')
    image_dir2 = os.path.join(episode_dir, 'cam_left_wrist')
    image_dir3 = os.path.join(episode_dir, 'cam_right_wrist')

    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(image_dir1, exist_ok=True)
    os.makedirs(image_dir2, exist_ok=True)
    os.makedirs(image_dir3, exist_ok=True)

    # Create a subdirectory for actions
    action_dir = os.path.join(episode_dir, 'actions')
    os.makedirs(action_dir, exist_ok=True)

    # Prepare to store images and text
    images = []
    images1 = []
    images2 = []
    images3 = []
    languages = []
    actions = []
    states = []
    
    # Process each step in the episode with tqdm for progress within the episode
    for i, step in tqdm(enumerate(episode["steps"]), desc=f"Processing episode {name}", total=len(episode["steps"]), unit="step"):
        observation = step["observation"]
        action = step["action"]

        image = observation["cam_high"]
        image1 = observation["cam_low"]
        image2 = observation["cam_left_wrist"]
        image3 = observation["cam_right_wrist"]

        state = observation["state"]

        actions.append(action)
        states.append(state)

        image = Image.fromarray(image.numpy())
        image1 = Image.fromarray(image1.numpy())
        image2 = Image.fromarray(image2.numpy())
        image3 = Image.fromarray(image3.numpy())

        # Save images to the episode folder
        image_filename = os.path.join(image_dir, f"{i:06d}.jpg")
        image1_filename = os.path.join(image_dir1, f"{i:06d}.jpg")
        image2_filename = os.path.join(image_dir2, f"{i:06d}.jpg")
        image3_filename = os.path.join(image_dir3, f"{i:06d}.jpg")
        image.save(image_filename)
        image1.save(image1_filename)
        image2.save(image2_filename)
        image3.save(image3_filename)
        
        if i == 0:  # Save text from the first step (natural language instruction)
            text = step["global_instruction"].numpy().decode()
            text1 = step['clip_instruction'].numpy().decode()
            languages.append(text)
            
            # Save the language instruction as a text file in the episode folder
            text_filename = os.path.join(episode_dir, f"instruction.txt")
            with open(text_filename, "w") as text_file:
                text_file.write(text)
    
    # save actions
    actions = np.array(actions)
    action_filename = os.path.join(action_dir, f"actions.npy")
    np.save(action_filename, actions)
    count += 1
