import os
import os.path as osp
import pickle
from tqdm import tqdm
import numpy as np
import sys

# specific to the project
sys.path.append("/share/project/yuqi.wang/OmniSim")
from train.dataset.normalizer import LinearNormalizer
from train.dataset.normalize_pi0 import RunningStats, save, load

def sort_by_int(filename):
    return int(os.path.splitext(filename)[0])

dataset_path = "/share/project/yuqi.wang/datasets/processed_data"
output_path = "/share/project/yuqi.wang/datasets/processed_data/meta"
normalizer_path = "/share/project/yuqi.wang/OmniSim/configs/normalizer_real_robot"
os.makedirs(normalizer_path, exist_ok=True)

language_dir = "/share/project/zhangjb/dataset/processed_real_world_data/pour_water"
vq_dir = "/share/project/yuqi.wang/datasets/sft_data/aloha_pour_codes_256"

interval = 1
frames = 10

views = ["cam_high", "cam_left_wrist", "cam_right_wrist"]

# Load scenes and process actions
result_file = []
for scene in tqdm(os.listdir(language_dir)):
    text = "pour the water"
    # Load action data
    action = np.load(f"{language_dir}/{scene}/action.npy")[::interval]
    item = {}
    for view in views:
        # Load image files
        img_dir = osp.join(vq_dir, scene, view)
        img_files = [osp.join(img_dir, file) for file in sorted(os.listdir(img_dir))]
        item[view] = img_files
    item["text"] = text
    item["action"] = action
    result_file.append(item)
print(f"Total number of scenes: {len(result_file)}")

# Initialize RunningStats
normalizer = RunningStats()

# Ensure we have action data
if not result_file:
    raise ValueError("No valid action data found in the dataset.")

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
    "aloha_pour": norm_stats,
}

# Save normalizer parameters
# save(normalizer_path, norm_stats_save)

# Normalize actions
for scene in result_file:
    action = scene["action"].copy()
    # Normalize and clip
    normalized = 2 * (action - norm_stats.q01) / (norm_stats.q99 - norm_stats.q01 + 1e-8) - 1
    scene["action"] = np.clip(normalized, -1, 1)
    # Decode check
    # action_decoded = 0.5 * (scene["action"] + 1) * (norm_stats.q99 - norm_stats.q01) + norm_stats.q01

# Save processed data
output_file = osp.join(output_path, "real_robot_aloha_pour.pkl")
with open(output_file, "wb") as f:
    pickle.dump(result_file, f)
