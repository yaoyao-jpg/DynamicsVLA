import os
import os.path as osp
import pickle
from tqdm import tqdm
import numpy as np

dataset_path = "/share/project/yuqi.wang/datasets/processed_data"
output_path = "/share/project/yuqi.wang/datasets/processed_data/meta"

vq_dir = f"{dataset_path}/ego5m_256_codes"
language_dir = f"{dataset_path}/ego5m"

result_file = []
for scene in tqdm(os.listdir(vq_dir)):
    scene_dict = {}
   
    scene_vq_dir = osp.join(vq_dir, f"{scene}")
    assert os.path.exists(scene_vq_dir)
    
    img_files = []
    for file in sorted(os.listdir(scene_vq_dir)):
        img_files.append(osp.join(scene_vq_dir, file))
    
    with open(f"{language_dir}/{scene}/language.txt", "r") as f:
        text = f.read()
    
    scene_dict["text"] = text
    scene_dict["image"] = img_files
    result_file.append(scene_dict)

print(f"Total number of scenes: {len(result_file)}")

# save the result file
with open(f"{output_path}/ego5m_mini.pkl", "wb") as f:
    pickle.dump(result_file, f)

