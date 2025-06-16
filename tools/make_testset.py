import os
import random
import re
from PIL import Image
import os.path as osp

def load_images(folder_path, interval=2):
    """Load and resize all images in the specified folder."""
    image_paths = sorted(os.listdir(folder_path),key=natural_sort_key)[::interval]
    images = [Image.open(osp.join(folder_path, img)) for img in image_paths]

    return images

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('(\d+)', s)]

# DROID
# root = '/share/project/yuqi.wang/datasets/processed_data/droid_fast/wrist_image_left'
# test_root = '/share/project/yuqi.wang/datasets/processed_data/droid_fast/testset'
# interval = 15

# RT1
root = '/share/project/yuqi.wang/datasets/processed_data/rt1'
test_root = '/share/project/yuqi.wang/datasets/processed_data/rt1_testset'
interval = 3

os.makedirs(test_root, exist_ok=True)
videos = sorted(os.listdir(root))

random.seed(0)
random.shuffle(videos)
testset = videos[:512]



for video in testset:
    # copy video to testset folder
    video_path = os.path.join(root, video,'images')
    # video_path = os.path.join(root, video)
    test_video_path = os.path.join(test_root, video)
    os.makedirs(test_video_path, exist_ok=True)
    img_list = load_images(video_path, interval=interval)
    for idx, img in enumerate(img_list):
        img.save(os.path.join(test_video_path, f"{idx:03d}.jpg"))
    print('finish', video)

    
