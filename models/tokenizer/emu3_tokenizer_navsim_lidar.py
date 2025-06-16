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
import os.path as osp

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

def load_images_from_list(folder_path, image_list, size, augmentation=None):
    """Load and resize only images specified in the image_list (relative paths)."""
    images = []
    valid_image_paths = []

    for rel_path in image_list:
        full_path = osp.join(folder_path, osp.basename(rel_path))
        if osp.exists(full_path):
            img = Image.open(full_path).resize(size)
            images.append(img)
            valid_image_paths.append(full_path)

    if augmentation is not None:
        images = augmentation(images)

    return images, valid_image_paths

def load_images(folder_path, size, interval=1, augmentation=None):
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

def image_level_enc_dec(images, image_paths, model, processor, save_codes_path, save_recon_path, batch_size=1):
    """Process images in batches: encode, decode, and save the reconstructed images and codes."""
    os.makedirs(save_codes_path, exist_ok=True)  # Ensure the codes directory exists
    os.makedirs(save_recon_path, exist_ok=True) #A
    images_tensor = processor(images, return_tensors="pt")["pixel_values"].cuda()
    num_images = images_tensor.shape[0]
    for start_idx in range(0, num_images, batch_size):
        batch = images_tensor[start_idx:start_idx + batch_size]

        with torch.no_grad():
            # Encode the batch of images
            codes = model.encode(batch)
            # Decode the codes back to images
            recon = model.decode(codes) #A
            # Save the encoded codes
            img_name = image_paths[start_idx].replace(".jpg", "").replace(".png", "").replace(".jpeg", "")
            np.save(f'{save_codes_path}/{img_name}.npy', codes.detach().cpu().numpy())
        
        # A
        recon = recon.view(-1, *recon.shape[2:])
        recon_images = processor.postprocess(recon)["pixel_values"]
        for idx, im in enumerate(recon_images):
            im.save(f"{save_recon_path}/{img_name}.jpg")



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
                    np.save(f'{save_codes_path}/{osp.basename(image_paths[start_idx + idx])}.npy'.replace(".jpg", "").replace(".png", "").replace(".jpeg", ""), code.detach().cpu().numpy())
                t3 = time.time()
                print(f"Time to save codes: {(t3 - t2) * 1000} ms")
        except Exception as e:
            print(f"Error processing batch starting at image {start_idx}: {e}")

data_config = {
    'navsim': {
        'min_pixels': 200 * 200,
        'interval': 1,
        'SIZE': (256, 256),
        # 'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/trainval',
        # 'VIDEO_CODES_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/processed_data/trainval_vq_codes',
        'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/test',
        'VIDEO_CODES_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/processed_data/test_vq_codes',
        'VIDEO_RECON_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/processed_data/lidar_recon'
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
    import torch.distributed as dist

    def setup(rank, world_size):
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(rank)

    def cleanup():
        dist.destroy_process_group()

    # Get distributed training arguments
    world_size = torch.cuda.device_count()
    rank = int(os.environ["RANK"])
    setup(rank, world_size)

    MODEL_HUB = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/pretrained_models/Emu3-VisionTokenizer"
    path = "/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/pretrained_models/Emu3-VisionTokenizer"

    # Dataset config
    process_data = 'navsim'
    model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().to(rank)
    processor = AutoImageProcessor.from_pretrained(MODEL_HUB, trust_remote_code=True)

    config = get_data_config(process_data)
    processor.min_pixels = config['min_pixels']
    interval = config['interval']
    SIZE = config['SIZE']
    hz = config['hz']

    VIDEO_ROOT = config['VIDEO_ROOT']
    VIDEO_CODES_SAVE = config['VIDEO_CODES_SAVE']
    VIDEO_RECON_SAVE = config['VIDEO_RECON_SAVE']

    os.makedirs(VIDEO_CODES_SAVE, exist_ok=True)
    os.makedirs(VIDEO_RECON_SAVE, exist_ok=True)

    # LiDAR encoding task
    LIDAR_RGB_ROOT = '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/lidar_rgb'
    LIDAR_VQ_CODES_SAVE = '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/lidar_vq_codes' 
    os.makedirs(LIDAR_VQ_CODES_SAVE, exist_ok=True)

    # 读取 JSON 中的路径列表
    with open('/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/lidar_rgb_i3_paths.json', 'r') as f:
        lidar_image_list = json.load(f)
    # Load all images and split by rank
    if rank == 0:
        print(f"[RANK 0] Loading all LiDAR RGB images from {LIDAR_RGB_ROOT}")
    # all_images, all_image_paths = load_images(LIDAR_RGB_ROOT, SIZE, interval=1)

    all_images, all_image_paths = load_images_from_list(LIDAR_RGB_ROOT, lidar_image_list, SIZE)
    images = all_images[rank::world_size]
    image_paths = all_image_paths[rank::world_size]

    print(f"[RANK {rank}] Processing {len(images)} images…")

    # Encode images to VQ codes
    image_level_enc(
        images,
        image_paths,
        model,
        processor,
        LIDAR_VQ_CODES_SAVE,
        batch_size=8
    )

    # image_level_enc_dec(
    #     images,
    #     image_paths,
    #     model,
    #     processor,
    #     LIDAR_VQ_CODES_SAVE,
    #     VIDEO_RECON_SAVE,
    # )

    # Optional: only RANK 0 prints final message
    if rank == 0:
        print("All LiDAR RGB → VQ indexing done.")

    cleanup()