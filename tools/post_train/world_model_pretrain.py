import os
import os.path as osp
import pickle
from tqdm import tqdm
import sys

# Add project path
sys.path.append("/share/project/yuqi.wang/OmniSim")

# ========== 设置项 ==========
debug = False  # 设为 True 启动调试模式，每个数据集只处理 10 个样本

# Paths
dataset_path = "/share/project/yuqi.wang/datasets/processed_data"
vq_dataset_path = "/share/project/yuqi.wang/datasets/post_train_data"
output_path = "/share/project/yuqi.wang/datasets/post_train_data/meta"
os.makedirs(output_path, exist_ok=True)

# Dataset config
DATASETS_VQMAP = {
    'rt1': 'rt1_codes_160_3hz',
    'droid_fast': [
        'droid/exterior_image_1_left_codes_256_15hz',
        'droid/exterior_image_2_left_codes_256_15hz',
        'droid/wrist_image_left_codes_256_15hz'
    ],
    'oxembodiment/bridge': 'bridge_orig_codes_256',
    'oxembodiment/toto': 'toto_codes_256',
    'oxembodiment/taco_play': 'taco_play_codes_256',
    'oxembodiment/fmb': 'fmb_codes_256',
    'oxembodiment/maniskill': 'maniskill_codes_256',
    'oxembodiment/kuka': 'kuka_codes_256',
    'oxembodiment/berkeley_autolab_ur5': 'berkeley_autolab_ur5_codes_256',
}

# add simulator data to merge dataset
calvin_pickle_path = "/share/project/yuqi.wang/datasets/processed_data/meta/calvin_gripper.pkl"
libero_pickle_path = "/share/project/yuqi.wang/datasets/processed_data/meta/libero_all_norm_aug.pkl"

ALL_DATASETS = list(DATASETS_VQMAP.keys())
minimum_frames = 6
all_samples = []
dataset_stats = {}

def get_required_frames(dataset_name):
    if dataset_name == 'rt1':
        return 3 * minimum_frames
    elif dataset_name == 'droid_fast':
        return 15 * minimum_frames
    elif dataset_name == 'oxembodiment/kuka':
        return 3 * minimum_frames
    else:
        return 5 * minimum_frames

for dataset in ALL_DATASETS:
    print(f"\nProcessing dataset: {dataset}")
    required_frames = get_required_frames(dataset)
    dataset_is_multi_vq = isinstance(DATASETS_VQMAP[dataset], list)
    valid_count = 0
    processed_count = 0

    if dataset_is_multi_vq:
        language_dir = osp.join(dataset_path, dataset, "language")
        for vq_name in DATASETS_VQMAP[dataset]:
            vq_dir = osp.join(vq_dataset_path, vq_name)
            for scene_file in tqdm(os.listdir(language_dir), desc=f"Processing {vq_name}"):
                if debug and processed_count >= 10:
                    break
                try:
                    scene_path = osp.join(language_dir, scene_file)
                    with open(scene_path, "r") as f:
                        instruction = f.read().strip().split(",")[0]
                except Exception as e:
                    print(f"Failed to read {scene_path}: {e}")
                    continue

                if instruction == "":
                    continue

                scene_name = scene_file.replace(".txt", "")
                scene_vq_path = osp.join(vq_dir, scene_name)
                if not osp.exists(scene_vq_path):
                    print(f"Missing VQ path: {scene_vq_path}")
                    continue

                image_files = [osp.join(scene_vq_path, f) for f in sorted(os.listdir(scene_vq_path))]
                if len(image_files) < required_frames:
                    continue

                all_samples.append({"text": instruction, "image": image_files, "dataset": dataset})
                valid_count += 1
                processed_count += 1

    else:
        language_dir = osp.join(dataset_path, dataset)
        vq_dir = osp.join(vq_dataset_path, DATASETS_VQMAP[dataset])

        for scene in tqdm(os.listdir(language_dir), desc=f"Processing {dataset}"):
            if debug and processed_count >= 10:
                break

            scene_path = osp.join(language_dir, scene, "instruction.txt")
            try:
                with open(scene_path, "r") as f:
                    instruction = f.read().strip()
            except Exception as e:
                print(f"Failed to read {scene_path}: {e}")
                continue

            if instruction == "":
                continue
            
            vq_scene_path = osp.join(vq_dir, scene)
            if not osp.exists(vq_scene_path):
                print(f"Missing VQ path: {vq_scene_path}")
                continue
            
            # Check if the scene has a subdirectory for images
            if osp.exists(osp.join(vq_scene_path, "images")):
                vq_scene_path = osp.join(vq_scene_path, "images")
    
            image_files = [osp.join(vq_scene_path, f) for f in sorted(os.listdir(vq_scene_path))]

            if len(image_files) < required_frames:
                continue

            all_samples.append({"text": instruction, "image": image_files, "dataset": dataset})
            valid_count += 1
            processed_count += 1

    dataset_stats[dataset] = valid_count

# 输出统计信息
print("\n=== Dataset Summary ===")
total = sum(dataset_stats.values())
for name, count in dataset_stats.items():
    print(f"{name:35s}: {count}")
print(f"\nTotal number of valid scenes: {total}")

with open(calvin_pickle_path, "rb") as f:
    calvin_data = pickle.load(f)
for sample in calvin_data:
    sample["dataset"] = "calvin"
print(f"\nAdded {len(calvin_data)} samples from calvin dataset.")
with open(libero_pickle_path, "rb") as f:
    libero_data = pickle.load(f)
for sample in libero_data:
    sample["dataset"] = "libero"
print(f"Added {len(libero_data)} samples from libero dataset.")

all_samples += calvin_data
all_samples += libero_data
print(f"Total number of valid scenes after merging: {len(all_samples)}")

# 保存结果
output_file = osp.join(output_path, "world_model_post_train.pkl")
with open(output_file, "wb") as f:
    pickle.dump(all_samples, f)
print(f"\nSaved processed dataset to: {output_file}")
