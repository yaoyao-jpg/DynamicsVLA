import os
import os.path as osp
import pickle
from tqdm import tqdm
import numpy as np

"""
DROID dataset processing and generation of pickle file for training
"""

dataset_path = "/share/project/yuqi.wang/datasets/processed_data/droid_fast"
output_path = "/share/project/yuqi.wang/datasets/processed_data/meta"

views = ['wrist_image_left', 'exterior_image_1_left', 'exterior_image_2_left']

language_dir = f"{dataset_path}/language"
action_dir = f"{dataset_path}/action"
frames = 8 # filter at least 8 frames
interval = 8 # action interval

result_file = []
for view in views:
    view_prompt = f"Observation at {view} view."
    vq_dir = f"{dataset_path}/{view}_codes_256_2hz"
    for scene in tqdm(os.listdir(language_dir)):
        scene_dict = {}
        # process the language instruction
        with open(f"{language_dir}/{scene}", "r") as f:
            language = f.read()
        text = language.split(",")[0]
        text = view_prompt + text
        # process the images
        scene_vq_dir = osp.join(vq_dir, f"{scene}".replace(".txt", ""))
        assert os.path.exists(scene_vq_dir)
        img_files = []
        for file in sorted(os.listdir(scene_vq_dir)):
            img_files.append(osp.join(scene_vq_dir, file))
        # if len(img_files) < frames:
        #     continue
        # process the action
        action_file = f"{action_dir}/{scene}".replace('txt', 'npy')
        action = np.load(action_file)[::interval]

        scene_dict["text"] = text
        scene_dict["image"] = img_files
        scene_dict["action"] = action
        result_file.append(scene_dict)

print(f"Total number of scenes: {len(result_file)}")


# save the result file
with open(f"{output_path}/droid_3views_2hz.pkl", "wb") as f:
    pickle.dump(result_file, f)

