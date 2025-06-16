import os
import os.path as osp
import torch
from transformers import AutoModel, AutoImageProcessor
import numpy as np
import sys
import json
import re
import time
from tqdm import tqdm
import argparse
from PIL import Image, ImageEnhance
import random

def horizontal_flip(images):
    """
    对一个图像列表进行水平翻转
    :param images: List of PIL Images
    :return: 翻转后的图像列表
    """
    return [img.transpose(Image.FLIP_LEFT_RIGHT) for img in images]

def random_shift(images, max_shift=0.1):
    """
    对一个图像列表进行随机平移
    :param images: List of PIL Images (视频的每一帧)
    :param max_shift: 最大平移比例
    :return: 平移后的图像列表
    """
    width, height = images[0].size
    shift_x = random.uniform(-max_shift, max_shift) * width
    shift_y = random.uniform(-max_shift, max_shift) * height
    
    # 对每一帧图像应用相同的平移
    shifted_images = [
        image.transform(
            (width, height),
            Image.AFFINE,
            (1, 0, shift_x, 0, 1, shift_y),
            resample=Image.BICUBIC
        ) for image in images
    ]
    
    return shifted_images

def random_color_enhance(images):
    """
    对一个图像列表进行随机颜色增强
    :param images: List of PIL Images (视频的每一帧)
    :return: 颜色增强后的图像列表
    """
    factor = random.uniform(0.5, 1.5)  # 随机调整颜色的增强因子
    
    # 对每一帧图像应用相同的颜色增强
    color_enhanced_images = [
        ImageEnhance.Color(image).enhance(factor) for image in images
    ]
    
    return color_enhanced_images

def random_brightness_enhance(images):
    """
    对一个图像列表进行随机亮度增强
    :param images: List of PIL Images (视频的每一帧)
    :return: 亮度增强后的图像列表
    """
    factor = random.uniform(0.5, 1.5)  # 随机调整亮度的增强因子
    
    # 对每一帧图像应用相同的亮度增强
    brightness_enhanced_images = [
        ImageEnhance.Brightness(image).enhance(factor) for image in images
    ]
    
    return brightness_enhanced_images

def load_images(folder_path, size, interval=2, augmentation=None):
    """Load and resize all images in the specified folder."""
    image_paths = sorted(os.listdir(folder_path),key=natural_sort_key)[::interval]
    images = [Image.open(osp.join(folder_path, img)).resize(size) for img in image_paths]

    if augmentation is not None:
        images = augmentation(images)

    return images,image_paths

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower() for text in re.split('(\d+)', s)]

def load_images_from_json(json_path, video_root, size):
    """Load and resize images based on JSON paths."""
    with open(json_path, 'r') as f:
        image_paths = json.load(f)['images'][::2]
    images = [Image.open(osp.join(video_root, v)).resize(size) for v in image_paths]
    image_names = [osp.basename(v).split('.')[0] for v in image_paths]
    return images, image_names

def clip_level_enc_dec(images, model, processor, save_codes_path, save_recon_path, t=4):
    """Process images in batches and save codes and reconstructed images."""
    images_tensor = processor(images, return_tensors="pt")["pixel_values"].unsqueeze(0).cuda()
    num_frames = images_tensor.shape[1]
    num_batches = num_frames // t

    os.makedirs(save_codes_path, exist_ok=True)
    os.makedirs(save_recon_path, exist_ok=True)

    for batch in range(num_batches):
        image = images_tensor[:, batch * t : (batch + 1) * t]
        with torch.no_grad():
            codes = model.encode(image)
            x = codes.detach().cpu().numpy()
            np.save(f'{save_codes_path}/{batch:03d}.npy', x)
            recon = model.decode(codes)
        recon = recon.view(-1, *recon.shape[2:])
        recon_images = processor.postprocess(recon)["pixel_values"]
        for idx, im in enumerate(recon_images):
            im.save(f"{save_recon_path}/{batch * t + idx:03d}.jpg")

def image_level_enc_dec(images, model, processor, save_codes_path, save_recon_path, batch_size=1, image_paths=None):
    """Process images in batches: encode, decode, and save the reconstructed images and codes."""
    os.makedirs(save_codes_path, exist_ok=True)  # Ensure the codes directory exists
    # os.makedirs(save_recon_path, exist_ok=True) #A
    images_tensor = processor(images, return_tensors="pt")["pixel_values"].cuda()
    num_images = images_tensor.shape[0]
    for start_idx in range(0, num_images, batch_size):
        batch = images_tensor[start_idx:start_idx + batch_size]
        try:
            with torch.no_grad():
                # Encode the batch of images
                codes = model.encode(batch)
                # Decode the codes back to images
                # recon = model.decode(codes) #A
                # Save the encoded codes
                img_name = image_paths[start_idx].replace(".jpg", "").replace(".png", "").replace(".jpeg", "")
                np.save(f'{save_codes_path}/{img_name}.npy', codes.detach().cpu().numpy())
            
            # recon = recon.view(-1, *recon.shape[2:])
            # recon_images = processor.postprocess(recon)["pixel_values"]
            # for idx, im in enumerate(recon_images):
            #     im.save(f"{save_recon_path}/image_{start_idx + idx:03d}.jpg")
        except Exception as e:
            print(f"Error processing batch starting at image {start_idx}: {e}")


def image_level_enc(images, image_paths, model, processor, save_codes_path, batch_size=8):
    """Process images in batches: encode and save the codes."""
    t1 = time.time()
    os.makedirs(save_codes_path, exist_ok=True)  # Ensure the codes directory exists
    images_tensor = processor(images, return_tensors="pt")["pixel_values"].cuda()
    num_images = images_tensor.shape[0]
    t2 = time.time()
    print(f"Time to load images: {(t2 - t1) * 1000} ms")
    for start_idx in range(0, num_images, batch_size):
        batch = images_tensor[start_idx:start_idx + batch_size]
        try:
            with torch.no_grad():
                t1 = time.time()
                # Encode the batch of images
                codes = model.encode(batch)
                t2 = time.time()
                print(f"Time to encode: {(t2 - t1) * 1000} ms")
                # Save the encoded codes
                for idx, code in enumerate(codes):
                    np.save(f'{save_codes_path}/{image_paths[start_idx + idx]}.npy', code.detach().cpu().numpy())
                t3 = time.time()
                print(f"Time to save codes: {(t3 - t2) * 1000} ms")
        except Exception as e:
            print(f"Error processing batch starting at image {start_idx}: {e}")

data_config = {
    'navsim': {
        'min_pixels': 256 * 256,
        'interval': 1,
        'SIZE': (512, 288),
        # 'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/trainval',
        # 'VIDEO_CODES_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/processed_data/trainval_vq_codes',
        'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/test',
        'VIDEO_CODES_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/processed_data/test_vq_codes',
        'VIDEO_RECON_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/processed_data/recon'
    },
    'DROID': {
        'view': 'wrist_image_left',
        'min_pixels': 128 * 256,
        'interval': 1,
        'SIZE': (256, 144),
        'hz_func': lambda interval: 15 // interval,
        'VIDEO_ROOT': lambda view: f'/share/project/yuqi.wang/datasets/processed_data/droid_fast/{view}',
        'VIDEO_CODES_SAVE': lambda view, hz: f'/share/project/yuqi.wang/datasets/post_train_data/droid/{view}_codes_256_{hz}hz',
        'VIDEO_RECON_SAVE': lambda view, hz: f'/share/project/yuqi.wang/datasets/post_train_data/droid/{view}_recon_256_{hz}hz'
    },
    'RT1': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (160, 128),
        'hz_func': lambda interval: 3 // interval,
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/rt1',
        'VIDEO_CODES_SAVE': lambda hz: f'/share/project/yuqi.wang/datasets/post_train_data/rt1_codes_160_{hz}hz',
        'VIDEO_RECON_SAVE': lambda hz: f'/share/project/yuqi.wang/datasets/post_train_data/rt1_recon_160_{hz}hz'
    },
    '1X': {
        'min_pixels': 128 * 128,
        'interval': 15,
        'SIZE': (192, 192),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/1x-wm/video_format',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/processed_data/1x_codes_192_2hz',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/processed_data/1x_recon_192_2hz'
    },
    'BridgeV2': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (240, 180),
        'hz_func': lambda interval: 5 // interval,
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/bridgev2',
        'VIDEO_CODES_SAVE': lambda size, hz: f'/share/project/yuqi.wang/datasets/post_train_data/bridgev2_codes_{size[0]}_{hz}hz',
        'VIDEO_RECON_SAVE': lambda size, hz: f'/share/project/yuqi.wang/datasets/post_train_data/bridgev2_codes_{size[0]}_{hz}hz'
    },
    'Calvin': {
        'min_pixels': 80 * 80,
        'interval': 1,
        'SIZE': (80, 80),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/calvin_abc',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/processed_data/calvin_abc_gripper_codes_aug3',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/processed_data/calvin_abc_recon'
    },
    'Calvin_raw': {
        'min_pixels': 80 * 80,
        'interval': 1,
        'SIZE': (80, 80),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/calvin_raw_video/rgb_gripper',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/processed_data/calvin_raw_gripper_codes',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/processed_data/calvin_raw_recon'
    },
    'Ego5m': {
        'min_pixels': 128 * 128,
        'interval': 5,
        'SIZE': (256, 144),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/ego5m',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/processed_data/ego5m_256_codes',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/processed_data/ego5m_256_recon'
    },
    'libero': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (200, 200),
        'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/trainval',
        # 'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/trainval',
        'VIDEO_CODES_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/modified_libero_rlds/processed_data/libero_all_codes_200_augshift',
        'VIDEO_RECON_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/modified_libero_rlds/processed_data/libero_recon_256'
    },
    'aloha': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (256, 256),
        'TASK': 'pick_up_the_bread_on_the_table_with_your_right_gripper_and_put_it_on_the_plate',
        'VIDEO_ROOT': lambda task: os.path.join('/share/project/yuqi.wang/datasets/processed_data/aloha', task),
        'VIDEO_CODES_SAVE': lambda task: f'/share/project/yuqi.wang/datasets/sft_data/aloha_256_codes/{task}',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/sft_data/aloha_256_recon'
    },
    'bridge_orig': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (256, 256),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/oxembodiment/bridge',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/sft_data/bridge_orig_codes_256',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/sft_data/bridge_orig_recon'
    },
    'maniskill': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (256, 256),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/oxembodiment/maniskill',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/maniskill_codes_256',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/maniskill_recon'
    },
    'fmb': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (256, 256),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/oxembodiment/fmb',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/fmb_codes_256',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/fmb_recon'
    },
    'toto': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (256, 256),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/oxembodiment/toto',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/toto_codes_256',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/toto_recon'
    },
    'taco_play': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (256, 256),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/oxembodiment/taco_play',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/taco_play_codes_256',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/taco_play_recon'
    },
    'kuka': {
        'min_pixels': 128 * 128,
        'interval': 1,
        'SIZE': (256, 256),
        'VIDEO_ROOT': '/share/project/yuqi.wang/datasets/processed_data/oxembodiment/kuka',
        'VIDEO_CODES_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/kuka_codes_256',
        'VIDEO_RECON_SAVE': '/share/project/yuqi.wang/datasets/post_train_data/kuka_recon'
    },
}

def get_data_config(process_data):
    cfg = data_config[process_data]

    interval = cfg['interval']
    size = cfg['SIZE']
    min_pixels = cfg['min_pixels']
    hz = cfg['hz_func'](interval) if 'hz_func' in cfg else None

    if process_data == 'DROID':
        view = cfg['view']
        video_root = cfg['VIDEO_ROOT'](view)
        video_codes_save = cfg['VIDEO_CODES_SAVE'](view, hz)
        video_recon_save = cfg['VIDEO_RECON_SAVE'](view, hz)
    elif process_data == 'RT1':
        video_root = cfg['VIDEO_ROOT']
        video_codes_save = cfg['VIDEO_CODES_SAVE'](hz)
        video_recon_save = cfg['VIDEO_RECON_SAVE'](hz)
    elif process_data == 'BridgeV2':
        video_root = cfg['VIDEO_ROOT']
        video_codes_save = cfg['VIDEO_CODES_SAVE'](size, hz)
        video_recon_save = cfg['VIDEO_RECON_SAVE'](size, hz)
    elif process_data == 'aloha':
        task = cfg['TASK']
        video_root = cfg['VIDEO_ROOT'](task)
        video_codes_save = cfg['VIDEO_CODES_SAVE'](task)
        video_recon_save = cfg['VIDEO_RECON_SAVE']
    else:
        video_root = cfg['VIDEO_ROOT']
        video_codes_save = cfg['VIDEO_CODES_SAVE']
        video_recon_save = cfg['VIDEO_RECON_SAVE']

    return {
        'interval': interval,
        'min_pixels': min_pixels,
        'SIZE': size,
        'hz': hz,
        'VIDEO_ROOT': video_root,
        'VIDEO_CODES_SAVE': video_codes_save,
        'VIDEO_RECON_SAVE': video_recon_save
    }

if __name__ == "__main__":

    MODEL_HUB = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//pretrained_models/Emu3-VisionTokenizer"
    path = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//pretrained_models/Emu3-VisionTokenizer"
    # path = "/share/project/yuqi.wang/OmniSim/pretrain/Emu3-VisionVQ"

    # choose the dataset to process
    process_data = 'navsim'

    model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().cuda()
    processor = AutoImageProcessor.from_pretrained(MODEL_HUB, trust_remote_code=True)
    
    # Retrieve configuration for the selected dataset
    config = get_data_config(process_data)

    # Assign configuration values to variables used in your pipeline
    processor.min_pixels = config['min_pixels']  # Minimum valid pixel count
    interval = config['interval']                # Frame interval (e.g., sampling rate)
    SIZE = config['SIZE']                        # Desired image resolution (width, height)
    hz = config['hz']                            # Final video frequency (Hz)

    # Paths for loading raw video, saving codes, and reconstructed videos
    VIDEO_ROOT = config['VIDEO_ROOT']
    VIDEO_CODES_SAVE = config['VIDEO_CODES_SAVE']
    VIDEO_RECON_SAVE = config['VIDEO_RECON_SAVE']

    # 原始 codes 保存根目录
    os.makedirs(VIDEO_CODES_SAVE, exist_ok=True)
    # 新增：flip 版本的根目录
    VIDEO_CODES_SAVE_FLIP = VIDEO_CODES_SAVE.rstrip('/') + '_flip'
    os.makedirs(VIDEO_CODES_SAVE_FLIP, exist_ok=True)

    try:
        rank = int(sys.argv[1])
    except:
        rank = 0
    videos = sorted(os.listdir(VIDEO_ROOT))[rank::8]

    single_view_datasets = [...]
    multi_view_datasets = [...]

    for video in tqdm(videos, desc="Processing videos"):
        print("processing video:", video)

        # 1) 加载原始图像序列
        images, image_paths = load_images(
            osp.join(VIDEO_ROOT, video, 'CAM_F0'),
            SIZE, interval
        )

        if process_data not in multi_view_datasets:
            # 原始 codes 和 recon 路径
            processed_codes_path     = osp.join(VIDEO_CODES_SAVE,      video)
            recon_images_path        = osp.join(VIDEO_RECON_SAVE,      video)
            # flip 版本 codes 路径
            processed_codes_path_flip = osp.join(VIDEO_CODES_SAVE_FLIP, video)

            # 如果原始+flip 都已存在，就跳过
            if os.path.exists(processed_codes_path) and os.path.exists(processed_codes_path_flip):
                print(f"Skip {video}, both normal & flip exist.")
                continue

            # —— 2. 若原始 VQ index 不存在，则先生成原始版本 —— 
            if not os.path.exists(processed_codes_path):
                image_level_enc_dec(
                    images, model, processor,
                    processed_codes_path,
                    recon_images_path,
                    image_paths=image_paths
                )

            # —— 3. 若 flip 版 VQ index 不存在，则生成翻转版本 —— 
            if not os.path.exists(processed_codes_path_flip):
                # 生成翻转图像
                flipped_images = horizontal_flip(images)
                image_level_enc_dec(
                    flipped_images, model, processor,
                    processed_codes_path_flip,
                    recon_images_path,     # recon 参数可传原 recon 路径，函数内部已注释掉 recon 部分
                    image_paths=image_paths
                )