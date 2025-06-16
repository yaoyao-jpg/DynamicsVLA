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

language_dir = f"{dataset_path}/bridgev2"
vq_dir = f"{dataset_path}/bridgev2_codes_256_2hz"
interval = 3
frames = 8  # filter at least 8 frames

# Load scenes and process actions
result_file = []
for scene in tqdm(os.listdir(language_dir)):
    with open(f"{language_dir}/{scene}/instruction.txt", "r") as f:
        text = f.read()

    action = np.load(f"{language_dir}/{scene}/actions/actions.npy")[::interval]
    img_files = [osp.join(vq_dir, scene, file) for file in sorted(os.listdir(osp.join(vq_dir, scene)))][:len(action)]
    assert len(img_files) == len(action)
    # Filter scenes with less than 8 frames
    if len(img_files) < frames:
        continue
    result_file.append({"text": text, "image": img_files, "action": action})

print(f"Total number of scenes: {len(result_file)}")

# Fit normalizer
normalizer = LinearNormalizer(mode="limits")
action_data = np.concatenate([scene["action"] for scene in result_file])
normalizer.fit(action_data)
print("Fitted scale:", normalizer.params["scale"].data)
print("Fitted offset:", normalizer.params["offset"].data)
print("Input statistics:", normalizer.get_input_stats())

# Normalize actions
start_idx = 0
for scene in result_file:
    end_idx = start_idx + len(scene["action"])
    scene["action"] = normalizer.normalize(action_data[start_idx:end_idx])
    start_idx = end_idx

# Save normalized result
with open(f"{output_path}/bridgev2_action.pkl", "wb") as f:
    pickle.dump(result_file, f)
