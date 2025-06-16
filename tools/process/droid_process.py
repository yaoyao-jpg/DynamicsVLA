import tensorflow_datasets as tfds
import numpy as np
from PIL import Image
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

def as_gif(images, path="temp.gif"):
  # Render the images as the gif (15Hz control frequency):
  images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000/15), loop=0)
  gif_bytes = open(path,"rb").read()
  return gif_bytes

# load the dataset
root = "/share/project/yuqi.wang/datasets/robotics"
ds = tfds.load("droid", data_dir=root, split="train")

import pdb 
pdb.set_trace()

# process the dataset and save 
save_dir = "/share/project/yuqi.wang/datasets/processed_data/droid"
os.makedirs(save_dir, exist_ok=True)

save_dir_gif = f"{save_dir}/gif"
save_video_dir = f"{save_dir}/wrist_image_left"
save_video2_dir = f"{save_dir}/exterior_image_1_left"
save_video3_dir = f"{save_dir}/exterior_image_2_left"
save_language_dir = f"{save_dir}/language"

os.makedirs(save_dir_gif, exist_ok=True)
os.makedirs(save_video_dir, exist_ok=True)
os.makedirs(save_video2_dir, exist_ok=True)
os.makedirs(save_video3_dir, exist_ok=True)
os.makedirs(save_language_dir, exist_ok=True)

episode_count = 0

for episode in iter(ds):
    # if episode_count >= 1000:
    #     break
    images = []
    images2 = []
    images3 = []
    language = []
    scene = episode["episode_metadata"]['recording_folderpath'].numpy().decode().split("/")[-3]
    for i, step in enumerate(episode["steps"]):
        if i==0:
            # Check if language instructions exist before appending
            lang = []
            if "language_instruction" in step and step["language_instruction"].numpy().decode() != "":
                lang.append(step["language_instruction"].numpy().decode())
            if "language_instruction_2" in step and step["language_instruction_2"].numpy().decode() != "":
                lang.append(step["language_instruction_2"].numpy().decode())
            if "language_instruction_3" in step and step["language_instruction_3"].numpy().decode() != "":
                lang.append(step["language_instruction_3"].numpy().decode())
            
            # Only add the language if it contains at least one instruction
            if lang:
                language.append(",".join(lang))

        images.append(Image.fromarray(step["observation"]["wrist_image_left"].numpy()))
        images2.append(Image.fromarray(step["observation"]["exterior_image_1_left"].numpy()))
        images3.append(Image.fromarray(step["observation"]["exterior_image_2_left"].numpy()))
    # If no language instructions were found, skip this episode
    
    if not language:
        print(f"Skipping scene {scene} due to missing language instructions.")
        continue
    os.makedirs(f"{save_video_dir}/{scene}", exist_ok=True)
    os.makedirs(f"{save_video2_dir}/{scene}", exist_ok=True)
    os.makedirs(f"{save_video3_dir}/{scene}", exist_ok=True)
    images[0].save(f"{save_dir_gif}/droid_{scene}_wrist.gif", save_all=True, append_images=images[1:], duration=100, loop=0)
    images2[0].save(f"{save_dir_gif}/droid_{scene}_exterior_image_1.gif", save_all=True, append_images=images2[1:], duration=100, loop=0)
    images3[0].save(f"{save_dir_gif}/droid_{scene}_exterior_image_2.gif", save_all=True, append_images=images3[1:], duration=100, loop=0)
    
    # Save individual image frames
    for i, img in enumerate(images):
        img.save(f"{save_video_dir}/{scene}/{i}.jpg")
    for i, img in enumerate(images2):
        img.save(f"{save_video2_dir}/{scene}/{i}.jpg")
    for i, img in enumerate(images3):
        img.save(f"{save_video3_dir}/{scene}/{i}.jpg")
    
    # Save language instructions to a text file
    with open(f"{save_language_dir}/{scene}.txt", "w") as f:
        f.write("\n".join(language))
    
    print(f"Finished processing scene {scene}")
    episode_count += 1

print(f"Processed {episode_count} episodes.")