import os
import os.path as osp
import pickle
from tqdm import tqdm
import numpy as np
import sys
import yaml

# project-specific imports
from pyquaternion import Quaternion
sys.path.append("tools/pickle_gen")
from navsim_coor import StateSE2, convert_absolute_to_relative_se2_array, normalize_angle


split = 'test' 
scene_filter = 'navtest'
# split = 'trainval'
# scene_filter = 'navtrain'

# --- 常量定义 ---
WINDOW = 12       # 从 -3 … +8 共 12 帧
CENTER_IDX = 3    # 当前帧在 window 中的索引

logs_path     = f'data/navsim/navsim_logs/{split}'
dataset_path  = "data/navsim/processed_data"
output_path   = "data/navsim/processed_data/meta"
vq_dir        = f"{dataset_path}/{split}_vq_codes"
lidar_vq_dir  = 'data/navsim/processed_data/lidar_vq_codes'
yaml_file     = f'data/navsim/processed_data/scene_files/scene_filter/{scene_filter}.yaml'
output_file_name = f"navsim_emu_vla_ego_command_and_lidar_{split}.pkl"

os.makedirs(output_path, exist_ok=True)

text_name_list = [
    "go left",
    "go straight",
    "go right",
    'unknown',
]

# --- 载入 token 列表 ---
with open(yaml_file, 'r') as f:
    scene_list = yaml.safe_load(f)
token_list = scene_list['tokens']

# --- Phase 1: 构建 scene_dict_all，包含 action_list & image_list ---
scene_dict_all = {}

for log_name in tqdm(os.listdir(logs_path), desc="Processing logs"):
    log_path = osp.join(logs_path, log_name)
    if not log_path.endswith('.pkl'):
        continue

    scene = pickle.load(open(log_path, "rb"))
    num_frames = len(scene)

    # 1. 读出所有全局 SE2 pose
    global_ego_poses = []
    for fi in scene:
        t = fi["ego2global_translation"]
        q = Quaternion(*fi["ego2global_rotation"])
        yaw = q.yaw_pitch_roll[0]
        global_ego_poses.append([t[0], t[1], yaw])
    global_ego_poses = np.array(global_ego_poses, dtype=np.float64)  # (N,3)

    # 2. 批量计算 rel_all[i,j]：(dx,dy,dθ)
    rel_all = []
    for i in range(num_frames):
        origin = StateSE2(*global_ego_poses[i])
        rel = convert_absolute_to_relative_se2_array(origin, global_ego_poses)
        rel_all.append(rel)
    rel_all = np.stack(rel_all, axis=0)  # (N, N, 3) # rel_all[i,j] = i as origin, j's pose

    # 3. 对每帧写入 relative_action 和 image_list
    for i, fi in enumerate(scene):
        # 3.1 构造 action_list
        idxs = list(range(i - CENTER_IDX, i - CENTER_IDX + WINDOW))
        action_list = []
        for j in idxs:
            if 0 <= j < num_frames-1:
                dx, dy, dtheta = rel_all[j, j+1] #only relative
            else:
                dx = dy = dtheta = 0.0
            action_list.append([float(dx), float(dy), float(dtheta)])
        fi["relative_action_list"] = action_list

        # 3.2 构造 image_list
        image_list = []
        for j in idxs:
            if 0 <= j < num_frames:
                cam_path = scene[j]['cams']['CAM_F0']['data_path']
                log_n, _, fname = cam_path.split('/')
                vq_name = fname.replace('jpg', 'npy')
                image_list.append(osp.join(vq_dir, log_n, vq_name))
            else:
                image_list.append(None)
        fi["image_vq_list"] = image_list

        # 3.3 构造 image_list
        lidar_list = []
        for j in idxs:
            if 0 <= j < num_frames:
                lidar_path = scene[j]['lidar_path']
                log_n, _, fname = lidar_path.split('/')
                lidar_vq_name = fname.replace('pcd', 'npy')
                lidar_list.append(osp.join(lidar_vq_dir, lidar_vq_name))
            else:
                lidar_list.append(None)
        fi["lidar_vq_list"] = lidar_list

        # 3.4 构造 text_list
        text_list = []
        for j in idxs:
            if 0 <= j < num_frames:
                driving_command = scene[j]['driving_command']
                driving_text_idx = scene[j]['driving_command'].nonzero()[0].item()
                text_driving_command_init = text_name_list[driving_text_idx]
                text_driving_command = f"{text_driving_command_init}."

                # ego status
                # ego_dynamic_state = scene[j]['ego_dynamic_state']
                # ego_velocity = ego_dynamic_state[:2]
                # ego_acceleration = ego_dynamic_state[2:4]
                # local_ego_pose = rel_all[i, j].tolist()

                # # text_local_ego_pose = f"Local ego car pose: x: {local_ego_pose[0]:.2f} m y: {local_ego_pose[1]:.2f} m yaw: {np.rad2deg(local_ego_pose[2]):.2f}."
                # text_ego_velocity = f"Local ego car velocity: x: {ego_velocity[0]:.2f} m/s y: {ego_velocity[1]:.2f} m/s." 
                # text_ego_acceleration = f"Local ego car acceleration: x: {ego_acceleration[0]:.2f} m/s^2  y: {ego_acceleration[1]:.2f} m/s^2."
                # text_ego_status = f"{text_ego_velocity} {text_ego_acceleration}"
                
                text = f"{text_driving_command}"
                text_list.append(text)
            else:
                text_list.append(None)
        fi["text_list"] = text_list

        # 3.5 存入 scene_dict_all
        token = fi.pop("token")
        scene_dict_all[token] = fi

# --- Phase 2: 按 token_list 顺序生成 result_file ---
result_file = []
for token in tqdm(token_list, desc="Generating result_file"):
    info = scene_dict_all[token]
    result_file.append({
        "text":   info["text_list"],                  # 可根据需求添加文本
        "image":  info["image_vq_list"],  # WINDOW 长度列表
        "lidar":  info["lidar_vq_list"],  # WINDOW 长度列表
        "action": info["relative_action_list"],
    })

print(f"Total number of scenes: {len(result_file)}")


# --- Phase 3: 归一化 action_list ---
sys.path.append("/mnt/nvme0n1p1/yingyan.li/repo/OmniSim")
from train.dataset.normalize_pi0 import RunningStats, save, load
normalizer_path = f"configs/normalizer_navsim_{split}"
os.makedirs(normalizer_path, exist_ok=True)

# Initialize RunningStats
normalizer = RunningStats()
# Aggregate action data
action_data = np.concatenate([scene["action"] for scene in result_file])

# Update statistics
normalizer.update(action_data)

# Get normalization statistics
norm_stats = normalizer.get_statistics()

# Print normalization parameters
print("Mean:", norm_stats.mean)
print("Standard Deviation:", norm_stats.std)
print("Q01 (1% quantile):", norm_stats.q01)
print("Q99 (99% quantile):", norm_stats.q99)

# Convert statistics to a JSON-compatible format
norm_stats_save = {
    "libero": norm_stats,
}

# Save normalizer parameters
save(normalizer_path, norm_stats_save)

# Normalize actions
for scene in result_file:
    action = scene["action"].copy()
    # Normalize and clip
    normalized = 2 * (action - norm_stats.q01) / (norm_stats.q99 - norm_stats.q01 + 1e-8) - 1
    scene["action"] = np.clip(normalized, -1, 1)
    # Decode check
    # action_decoded = 0.5 * (scene["action"] + 1) * (norm_stats.q99 - norm_stats.q01) + norm_stats.q01

# --- Phase 4: 保存 ---
output_file = osp.join(output_path, output_file_name)
with open(output_file, "wb") as f:
    pickle.dump(result_file, f)
