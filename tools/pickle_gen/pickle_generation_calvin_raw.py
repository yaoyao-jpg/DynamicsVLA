import os
import os.path as osp
import pickle
from tqdm import tqdm
import numpy as np
import sys

# specific to the project
sys.path.append("/share/project/yuqi.wang/OmniSim")
from train.dataset.normalizer import LinearNormalizer

dataset_path = "/share/project/yuqi.wang/datasets/processed_data"
output_path = "/share/project/yuqi.wang/datasets/processed_data/meta"

vq_dir = f"{dataset_path}/calvin_raw_codes"
gripper_vq_dir = f"{dataset_path}/calvin_raw_gripper_codes"

interval = 1
frames = 8  # filter at least 8 frames
raw_image = False

# Load scenes and process actions
result_file = []
for scene in tqdm(os.listdir(vq_dir)):
    if raw_image:
        img_files = [osp.join(language_dir, scene,'rgb_static', file) for file in sorted(os.listdir(osp.join(language_dir, scene, 'rgb_static')))]
        gripper_img_files = [osp.join(language_dir, scene,'rgb_gripper', file) for file in sorted(os.listdir(osp.join(language_dir, scene, 'rgb_gripper')))]
    else:
        img_files = [osp.join(vq_dir, scene, file) for file in sorted(os.listdir(osp.join(vq_dir, scene)))]
        gripper_img_files = [osp.join(gripper_vq_dir, scene, file) for file in sorted(os.listdir(osp.join(gripper_vq_dir, scene)))]
    # Filter scenes with less than 8 frames
    if len(img_files) < frames:
        continue
    result_file.append({"text": '', "image": img_files, "gripper_image": gripper_img_files})
print(f"Total number of scenes: {len(result_file)}")

# Save normalized result
with open(f"{output_path}/calvin_raw_video.pkl", "wb") as f:
    pickle.dump(result_file, f)
