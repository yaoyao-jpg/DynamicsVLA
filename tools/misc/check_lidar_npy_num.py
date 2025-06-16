import pickle
import os
from tqdm import tqdm

log_pickle_path = '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/meta/navsim_emu_vla_ego_command_and_lidar_trainval.pkl'
scene_dict_list = pickle.load(open(log_pickle_path, "rb"))

total = len(scene_dict_list)
exists_counts = [0] * 12  # 用于统计0~11号lidar路径存在的数量

for scene_dict in tqdm(scene_dict_list):
    for i in range(12):
        lidar_path = scene_dict['lidar'][i]
        real_lidar_path = os.path.join('/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/', lidar_path)
        if os.path.exists(real_lidar_path):
            exists_counts[i] += 1

# 打印每一个索引对应的存在比例
for i in range(12):
    print(f"Index {i}: {exists_counts[i]}/{total} ({exists_counts[i] / total * 100:.2f}%)")
