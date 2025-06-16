import os
import torch
import json
import h5py
import cv2
import numpy as np

def load_pt_file(file_path):
    """
    读取 PyTorch .pt 文件
    
    Args:
        file_path: .pt 文件的路径
        
    Returns:
        加载的 PyTorch 对象
    """
    try:
        # 加载 .pt 文件
        data = torch.load(file_path)
        return data
    except Exception as e:
        print(f"无法加载文件 {file_path}: {e}")
        return None

def read_hdf5_file(file_path):
    """Read and return data from HDF5 file."""
    try:
        with h5py.File(file_path, 'r') as f:
            # Create a dictionary to store all datasets in the HDF5 file
            data_dict = {}
            
            # Helper function to recursively read groups and datasets
            def read_group(group, path=""):
                for key in group.keys():
                    item_path = f"{path}/{key}" if path else key
                    if isinstance(group[key], h5py.Group):
                        read_group(group[key], item_path)
                    else:
                        if key=='action' or key=='qpos':
                            data_dict[key] = group[key][()]
                        else:
                            data_dict[key] = group[key][()]
                            # Check if the dataset is an image
                            data_dict[key] = [cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR) for img in data_dict[key]]
                            
            # Start reading from root
            read_group(f)
            return data_dict
    except Exception as e:
        print(f"Error reading HDF5 file {file_path}: {e}")
        return None
        
data_root = '/share/project/yuqi.wang/datasets/robotics/Dataset'
save_root = '/share/project/yuqi.wang/datasets/processed_data/aloha'

tasks = [
    "fold_a_baby's_clothes_neatly",
    "fold_the_adult_shorts_neatly",
    "fold_the_towel_neatly",
    "pick_up_the_banana_on_the_table_with_your_right_gripper_and_put_it_on_the_plate",
    "pick_up_the_bread_on_the_table_with_your_right_gripper_and_put_it_on_the_plate",
    "pick_up_the_fruit_on_the_table_and_put_it_in_the_bag",
    "pick_up_the_spoon_on_the_table_with_your_right_gripper_and_put_it_on_the_plate",
    "pour_the_orange_juice_from_the_bottle_into_the_cup_with_a_handle",
    "pour_the_water_from_the_bottle_into_the_cup_with_a_handle",
    "pour_the_water_from_the_green_cup_into_the_white_cup",
]

split = 'train'


for task in tasks:
    task_dir = os.path.join(data_root, task)

    episodes = sorted(os.listdir(os.path.join(task_dir, split)))
    instructions_path = os.path.join(task_dir, 'expanded_instruction_gpt-4-turbo.json')
    with open(instructions_path, 'r') as f:
        instructions = json.load(f)

    instruction = instructions['instruction']

    save_dir = os.path.join(save_root, task)
    os.makedirs(save_dir, exist_ok=True)
    save_instruction_path = os.path.join(save_dir, 'instruction.txt')
    with open(save_instruction_path, 'w') as f:
        f.write(instruction)
    for episode in episodes:
        name = episode.split('.')[0]
        os.makedirs(os.path.join(save_dir, name), exist_ok=True)
        os.makedirs(os.path.join(save_dir, name, 'cam_high'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, name, 'cam_left_wrist'), exist_ok=True)
        os.makedirs(os.path.join(save_dir, name, 'cam_right_wrist'), exist_ok=True)
        episode_dir = os.path.join(task_dir, split, episode)
        data = read_hdf5_file(episode_dir)

        action = data['action']
        cam_high = data['cam_high']
        cam_left_wrist = data['cam_left_wrist']
        cam_right_wrist = data['cam_right_wrist']
        qpos = data['qpos']
        video_length = len(cam_high)

        # Save action and qpos as .npz file
        action_qpos_data = {
            'action': action,
            'qpos': qpos
        }
        npz_save_path = os.path.join(save_dir, name, f'{name}.npz')
        # 使用 np.savez 保存多个数组
        np.savez(npz_save_path, **action_qpos_data)
        for i in range(video_length):
            cam_high_img = cam_high[i]
            cam_left_wrist_img = cam_left_wrist[i]
            cam_right_wrist_img = cam_right_wrist[i]

            # Save images
            cv2.imwrite(os.path.join(save_dir, name, 'cam_high', f'cam_high_{i}.jpg'), cam_high_img)
            cv2.imwrite(os.path.join(save_dir, name, 'cam_left_wrist', f'cam_left_wrist_{i}.jpg'), cam_left_wrist_img)
            cv2.imwrite(os.path.join(save_dir, name, 'cam_right_wrist', f'cam_right_wrist_{i}.jpg'), cam_right_wrist_img)
        print(f"Saved {video_length} images for {name} in {task}")
        