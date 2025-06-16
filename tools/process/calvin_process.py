import os
import numpy as np
from PIL import Image
from tqdm import tqdm

# DATA_ROOT = '/share/project/yuqi.wang/datasets/robotics/task_ABCD_D'
# SAVE_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin'

# DATA_ROOT = '/share/project/yuqi.wang/datasets/robotics/task_ABC_D'
# SAVE_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin_abc'

DATA_ROOT = '/share/project/yuqi.wang/datasets/robotics/task_D_D'
SAVE_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin_d'

split = 'training'

lang_file = os.path.join(DATA_ROOT, split, 'lang_annotations', 'auto_lang_ann.npy')
ep_start_end_ids = np.load(os.path.join(DATA_ROOT,split,"ep_start_end_ids.npy"))

data = np.load(lang_file, allow_pickle=True).item()

episodes = data['info']['episodes']
epi_idx = data['info']['indx']

lang = data['language']['ann']
task = data['language']['task']

assert len(epi_idx) == len(lang)
for lan, idx in tqdm(zip(lang, epi_idx), total=len(lang), desc="Processing episodes"):

    video_name = 'video_' + str(idx[0]) + '_' + str(idx[1])
    video_dir = os.path.join(SAVE_ROOT, video_name)
    os.makedirs(video_dir, exist_ok=True)

    # save language
    lang_file = os.path.join(video_dir, 'instruction.txt')
    with open(lang_file, 'w') as f:
        f.write(lan)
    
    # save observation
    
    for i in range(idx[0], idx[1] + 1):
        # 构建文件名，确保文件名是 7 位的
        npz_name = f'episode_{i:07d}.npz'
        npz_file = os.path.join(DATA_ROOT, split, npz_name)
        
        # 检查文件是否存在
        assert os.path.exists(npz_file), f"{npz_file} does not exist"
        
        # 加载 .npz 文件
        obs_i = np.load(npz_file)

        # 打印文件中的键
        # print(f"Keys in {npz_name}: {obs_i.files}")

        # 提取数据
        rgb_static = obs_i['rgb_static']
        rgb_gripper = obs_i['rgb_gripper']

        actions = obs_i['actions']
        rel_actions = obs_i['rel_actions']
        robot_obs = obs_i['robot_obs']
        scene_obs = obs_i['scene_obs']

        rgb_static_dir = os.path.join(video_dir, 'rgb_static')
        rgb_gripper_dir = os.path.join(video_dir, 'rgb_gripper')

        os.makedirs(rgb_static_dir, exist_ok=True)
        os.makedirs(rgb_gripper_dir, exist_ok=True)

        # 保存 rgb_static 和 rgb_gripper 为图片
        rgb_static_path = os.path.join(rgb_static_dir, f'{i:07d}.jpg')
        rgb_gripper_path = os.path.join(rgb_gripper_dir, f'{i:07d}.jpg')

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
        npz_save_path = os.path.join(video_dir, 'actions', f'{i:07d}.npz')
        os.makedirs(os.path.dirname(npz_save_path), exist_ok=True)

        # 使用 np.savez 保存多个数组
        np.savez(npz_save_path, **actions_data)