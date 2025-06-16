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
vq_dataset_path = "/share/project/yuqi.wang/datasets/post_train_data"
output_path = "/share/project/yuqi.wang/datasets/processed_data/meta"

DATASETS_VQMAP = {'rt1':'rt1_codes_160_3hz',
                  'bridgev2':'bridgev2_codes_240_5hz',
                  'droid_fast': ['droid/exterior_image_1_left_codes_256_15hz',\
                            'droid/exterior_image_2_left_codes_256_15hz',\
                            'droid/wrist_image_left_codes_256_15hz']}

ALL_DATASETS = ["rt1", "bridgev2", "droid_fast"]

all_file = []
for dataset in ALL_DATASETS:
    if dataset=='rt1':
        frames = 24
    elif dataset=='bridgev2':
        frames = 40
    elif dataset=='droid_fast':
        frames = 120
    print(f"Processing dataset: {dataset}")
    language_dir = f"{dataset_path}/{dataset}"
    if isinstance(DATASETS_VQMAP[dataset], list):
        language_dir = f"{dataset_path}/{dataset}/language"
        action_dir = f"{dataset_path}/{dataset}/action"
        for item in DATASETS_VQMAP[dataset]:
            data_file = []
            vq_dir = f"{vq_dataset_path}/{item}"
            for scene in tqdm(os.listdir(language_dir)):
                scene_dict = {}
                # process the language instruction
                with open(f"{language_dir}/{scene}", "r") as f:
                    language = f.read()
                text = language.split(",")[0]
                # process the images
                scene_vq_dir = osp.join(vq_dir, f"{scene}".replace(".txt", ""))
                assert os.path.exists(scene_vq_dir)
                img_files = [osp.join(scene_vq_dir, file) for file in sorted(os.listdir(scene_vq_dir))]
                if len(img_files) < frames:
                    continue
                # process the action
                action_file = f"{action_dir}/{scene}".replace('txt', 'npy')
                action = np.load(action_file)
                data_file.append({"text": text, "image": img_files, "action": action})
            # fit normalizer [-1,1]
            normalizer = LinearNormalizer(mode="limits")
            action_data = np.concatenate([scene["action"] for scene in data_file])
            normalizer.fit(action_data)
            print("Fitted scale:", normalizer.params["scale"].data)
            print("Fitted offset:", normalizer.params["offset"].data)
            print("Input statistics:", normalizer.get_input_stats())
            # Normalize actions
            start_idx = 0
            for scene in data_file:
                end_idx = start_idx + len(scene["action"])
                scene["action"] = normalizer.normalize(action_data[start_idx:end_idx])
                start_idx = end_idx
            all_file.extend(data_file)
            
    else:
        data_file = []
        vq_dir = f"{vq_dataset_path}/{DATASETS_VQMAP[dataset]}"
        for scene in tqdm(os.listdir(language_dir)):
            with open(f"{language_dir}/{scene}/instruction.txt", "r") as f:
                text = f.read()
            action = np.load(f"{language_dir}/{scene}/actions/actions.npy")
            img_files = [osp.join(vq_dir, scene, file) for file in sorted(os.listdir(osp.join(vq_dir, scene)))]
            # Filter scenes with less than 8 frames
            if len(img_files) < frames:
                continue
            if len(img_files) != len(action):
                print(f"Image and action length mismatch, truncated image to match action length for scene: {scene}")
                img_files = img_files[:len(action)]
            data_file.append({"text": text, "image": img_files, "action": action})
        
        # fit normalizer [-1,1]
        normalizer = LinearNormalizer(mode="limits")
        action_data = np.concatenate([scene["action"] for scene in data_file])
        normalizer.fit(action_data)
        print("Fitted scale:", normalizer.params["scale"].data)
        print("Fitted offset:", normalizer.params["offset"].data)
        print("Input statistics:", normalizer.get_input_stats())
        # Normalize actions
        start_idx = 0
        for scene in data_file:
            end_idx = start_idx + len(scene["action"])
            scene["action"] = normalizer.normalize(action_data[start_idx:end_idx])
            start_idx = end_idx
        all_file.extend(data_file)
    
print(f"Total number of scenes: {len(all_file)}")

# Save normalized result
with open(f"{output_path}/post_train_robot_vla_v0.pkl", "wb") as f:
    pickle.dump(all_file, f)
