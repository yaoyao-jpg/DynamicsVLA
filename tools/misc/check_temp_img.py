import os
import os.path as osp
import pickle
import yaml
from tqdm import tqdm

# 配置路径
split = 'trainval'
scene_filter = 'navtrain'
output_path = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/meta"
vq_dir = f"/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/{split}_vq_codes"
yaml_file = f'data/navsim/processed_data/scene_files/scene_filter/{scene_filter}.yaml'
scene_file = osp.join(output_path, f"navsim_emu_vla_ego_command_{split}.pkl")

# 加载 token 列表
with open(yaml_file, 'r') as f:
    scene_list = yaml.safe_load(f)
token_list = scene_list['tokens']

# 加载 result_file
with open(scene_file, "rb") as f:
    result_file = pickle.load(f)

# 统计变量
total_images = 0
missing_images = 0

print("Checking the first 3 images of each token...")
for i, token in tqdm(enumerate(token_list), total=len(token_list)):
    images = result_file[i]['image']
    for img_path in images[:3]:  # 前三张图
        total_images += 1
        if img_path is None or not osp.exists(img_path):
            missing_images += 1

print(f"Total checked images: {total_images}")
print(f"Missing images: {missing_images}")
print(f"Missing rate: {missing_images / total_images:.2%}")
