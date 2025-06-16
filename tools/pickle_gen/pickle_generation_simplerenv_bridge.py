import os
import os.path as osp
import pickle
from tqdm import tqdm
import numpy as np
import sys
import json

# Project-specific imports
sys.path.append("/share/project/yuqi.wang/OmniSim")
from train.dataset.normalizer import LinearNormalizer
from train.dataset.normalize_pi0 import RunningStats, save, load

# Define paths
dataset_path = "/share/project/yuqi.wang/datasets/processed_data"
output_path = "/share/project/yuqi.wang/datasets/processed_data/meta"
normalizer_path = "/share/project/yuqi.wang/OmniSim/configs/normalizer_bridge"
os.makedirs(normalizer_path, exist_ok=True)

language_dir = f"{dataset_path}/oxembodiment/bridge"
vq_dir = "/share/project/yuqi.wang/datasets/sft_data/bridge_orig_codes_256"
interval = 1
frames = 10 * 2  # Minimum required frames

# Load scenes and process actions
result_file = []
for scene in tqdm(sorted(os.listdir(language_dir))):  # Ensure stable ordering
    try:
        # Load instruction text
        with open(f"{language_dir}/{scene}/instruction.txt", "r") as f:
            text = f.read()

        # Load action data
        action = np.load(f"{language_dir}/{scene}/actions/actions.npy")[::interval]

        # Load image files
        img_files = [osp.join(vq_dir, scene,'images',file) for file in sorted(os.listdir(osp.join(vq_dir, scene, 'images')))]
        img1_files = [osp.join(vq_dir, scene,'images1',file) for file in sorted(os.listdir(osp.join(vq_dir, scene, 'images1')))]
        
        # bridge (remove last frames)
        img_files = img_files[:-1]
        img1_files = img1_files[:-1]
        assert len(img_files) == len(action)
        
        if len(img_files) < frames:
            continue  # Skip scenes with insufficient frames
        
        result_file.append({"text": text, "image": img_files, "gripper_image": img1_files,"action": action})
    except Exception as e:
        print(f"Error processing scene {scene}: {e}")
        continue

print(f"Total number of valid scenes: {len(result_file)}")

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
    "bridge_robot": norm_stats,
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
# Save processed data
output_file = osp.join(output_path, "simplerenv_bridge.pkl")
with open(output_file, "wb") as f:
    pickle.dump(result_file, f)

print(f"Processed dataset saved to {output_file}")
