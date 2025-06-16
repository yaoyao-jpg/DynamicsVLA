import os
import numpy as np
from PIL import Image
from tqdm import tqdm
import glob

DATA_ROOT = '/share/project/yuqi.wang/datasets/robotics/task_ABCD_D'
SAVE_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin_raw'

# DATA_ROOT = '/share/project/yuqi.wang/datasets/robotics/task_ABC_D'
# SAVE_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin_abc'

# DATA_ROOT = '/share/project/yuqi.wang/datasets/robotics/task_D_D'
# SAVE_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin_d'

split = 'training'

npz_files = sorted(glob.glob(os.path.join(DATA_ROOT, split,'*.npz')))


for idx in tqdm(npz_files, desc="Processing episodes"):
    name = os.path.basename(idx).split('.')[0]
    npz_file = idx
    # Load the .npz file
    obs_i = np.load(npz_file)

    # 提取数据
    rgb_static = obs_i['rgb_static']
    rgb_gripper = obs_i['rgb_gripper']

    actions = obs_i['actions']
    rel_actions = obs_i['rel_actions']
    robot_obs = obs_i['robot_obs']
    scene_obs = obs_i['scene_obs']

    rgb_static_dir = os.path.join(SAVE_ROOT, 'rgb_static')
    rgb_gripper_dir = os.path.join(SAVE_ROOT, 'rgb_gripper')

    os.makedirs(rgb_static_dir, exist_ok=True)
    os.makedirs(rgb_gripper_dir, exist_ok=True)

    # 保存 rgb_static 和 rgb_gripper 为图片
    rgb_static_path = os.path.join(rgb_static_dir, f'{name}.jpg')
    rgb_gripper_path = os.path.join(rgb_gripper_dir, f'{name}.jpg')

    # 假设 rgb_static 和 rgb_gripper 是一个 3D 数组 (H, W, C)，需要确保转换为图像格式
    Image.fromarray(rgb_static).save(rgb_static_path)
    Image.fromarray(rgb_gripper).save(rgb_gripper_path)

    # 创建保存 actions 等数据的 .npz 文件
    actions_data = {
        'actions': actions,
        'rel_actions': rel_actions,
        'robot_obs': robot_obs,
        'scene_obs': scene_obs
    }

    # 保存为 .npz 格式
    npz_save_path = os.path.join(SAVE_ROOT, 'actions', f'{name}.npz')
    os.makedirs(os.path.dirname(npz_save_path), exist_ok=True)

    # 使用 np.savez 保存多个数组
    np.savez(npz_save_path, **actions_data)
