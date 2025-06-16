import tensorflow_datasets as tfds
import numpy as np
from PIL import Image
import os
from tqdm import tqdm 
from utils import droid_dataset_transform

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # 禁用GPU

# 设置保存的数据集名称，这会影响保存路径
SAVE_DATASET_NAME = "droid_fast"  # 可以修改为 "droid" 或其他名称

def save_gif(images, path="temp.gif"):
    # 将图片序列转换为 gif (控制频率为 15Hz)
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000/15), loop=0)

def save_images_in_batch(images, save_dir, scene_name):
    # 批量保存图像帧
    for i, img in enumerate(images):
        img.save(f"{save_dir}/{scene_name}_{i}.jpg")

def process_episode(episode, save_dirs, scene):
    images = []
    images2 = []
    images3 = []
    language = []
    actions = [] # 7-dim
    reward = []
    actions_dict = [] # detailed actions
    gripper_position = []

    # 获取第一个步骤的语言指令
    lang = []
    for i, step in enumerate(episode["steps"]):
        if i == 0:  # 只保留第一个步骤的语言指令
            if "language_instruction" in step and step["language_instruction"].numpy().decode() != "":
                lang.append(step["language_instruction"].numpy().decode())
            if "language_instruction_2" in step and step["language_instruction_2"].numpy().decode() != "":
                lang.append(step["language_instruction_2"].numpy().decode())
            if "language_instruction_3" in step and step["language_instruction_3"].numpy().decode() != "":
                lang.append(step["language_instruction_3"].numpy().decode())
        else:
            break

    # 无论语言指令是否为空，保存
    language.append(",".join(lang) if lang else "")

    
    # 处理图像数据
    for i, step in enumerate(episode["steps"]):
        images.append(Image.fromarray(step["observation"]["wrist_image_left"].numpy()))
        images2.append(Image.fromarray(step["observation"]["exterior_image_1_left"].numpy()))
        images3.append(Image.fromarray(step["observation"]["exterior_image_2_left"].numpy()))
        actions.append(step['action'])
        reward.append(step["reward"].numpy())
        gripper_position.append(step["action_dict"]['gripper_position'].numpy())
    
    # 为每个场景创建保存目录
    scene_video_dir = os.path.join(save_dirs['video_dir'], scene)
    scene_video2_dir = os.path.join(save_dirs['video2_dir'], scene)
    scene_video3_dir = os.path.join(save_dirs['video3_dir'], scene)
    
    os.makedirs(scene_video_dir, exist_ok=True)
    os.makedirs(scene_video2_dir, exist_ok=True)
    os.makedirs(scene_video3_dir, exist_ok=True)

    actions = np.array(droid_dataset_transform(actions))

    # 保存动作
    np.save(f"{save_dirs['action']}/{scene}.npy", actions)

    # 保存 GIF 动画
    # save_gif(images, f"{save_dirs['gif']}/{SAVE_DATASET_NAME}_{scene}_wrist.gif")
    # save_gif(images2, f"{save_dirs['gif']}/{SAVE_DATASET_NAME}_{scene}_exterior_image_1.gif")
    # save_gif(images3, f"{save_dirs['gif']}/{SAVE_DATASET_NAME}_{scene}_exterior_image_2.gif")

    # 批量保存图像帧
    # save_images_in_batch(images, scene_video_dir, scene)
    # save_images_in_batch(images2, scene_video2_dir, scene)
    # save_images_in_batch(images3, scene_video3_dir, scene)

    # 保存语言指令到文本文件，无论语言是否为空
    # with open(f"{save_dirs['language']}/{scene}.txt", "w") as f:
    #     f.write("\n".join(language))

    print(f"Finished processing scene {scene}")
    return 1

def main():
    # 设置保存路径
    root = "/share/project/yuqi.wang/datasets/robotics"
    ds = tfds.load("droid", data_dir=root, split="train")

    save_dir = f"/share/project/yuqi.wang/datasets/processed_data/{SAVE_DATASET_NAME}"
    os.makedirs(save_dir, exist_ok=True)

    save_dirs = {
        'gif': f"{save_dir}/gif",
        'video_dir': f"{save_dir}/wrist_image_left",
        'video2_dir': f"{save_dir}/exterior_image_1_left",
        'video3_dir': f"{save_dir}/exterior_image_2_left",
        'language': f"{save_dir}/language",
        'action': f"{save_dir}/action"
    }

    # 创建需要的文件夹
    for dir_path in save_dirs.values():
        os.makedirs(dir_path, exist_ok=True)

    episode_count = 0

    # 使用进度条并行处理每个episode
    for episode_index, episode in enumerate(tqdm(ds, desc="Processing episodes", unit="episode")):
        scene = episode["episode_metadata"]['recording_folderpath'].numpy().decode().split("/")[-3]
        # if os.path.exists(f"{save_dirs['video_dir']}/{scene}"):
        #     print(f"Scene {scene} already processed. Skipping...")
        #     continue
        result = process_episode(episode, save_dirs, scene)
        if result:
            episode_count += result

    print(f"Processed {episode_count} episodes.")

if __name__ == "__main__":
    main()
