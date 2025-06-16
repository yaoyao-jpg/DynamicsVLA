import os
import os.path as osp
from PIL import Image
import torch
from transformers import AutoModel, AutoImageProcessor
import numpy as np
import sys
import json
import re
import time
from tqdm import tqdm
import torch
from omegaconf import OmegaConf

sys.path.append("/share/project/wangwenxuan/projects/awesome_vla/OmniSim")
from models.tokenizer.ibq.ibq_output_id import IBQ_ID


def get_ibq_model_id_for_offline_tokenization(config_path="/share/project/wangwenxuan/weights/IBQ/ibqgan_16384/imagenet_ibqgan_16384.yaml", checkpoint_path="/share/project/wangwenxuan/weights/IBQ/ibqgan_16384/imagenet256_16384.ckpt"):

    config = OmegaConf.load(config_path)

    model = IBQ_ID(**config.model.init_args)

    if checkpoint_path is not None:
        
        checkpoint = torch.load(checkpoint_path, map_location="cpu")["state_dict"]
        model.load_state_dict(checkpoint, strict=False)
        
    return model.eval()



def load_images(folder_path, size, interval=2):
    """Load and resize all images in the specified folder."""
    image_paths = sorted(os.listdir(folder_path),key=natural_sort_key)[::interval]
    images = [Image.open(osp.join(folder_path, img)).resize(size) for img in image_paths]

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

def image_level_enc_dec(images, model, processor, save_codes_path, save_recon_path, batch_size=1):
    """Process images in batches: encode, decode, and save the reconstructed images and codes."""
    os.makedirs(save_codes_path, exist_ok=True)  # Ensure the codes directory exists
    os.makedirs(save_recon_path, exist_ok=True)
    images_tensor = processor(images, return_tensors="pt")["pixel_values"].cuda()
    num_images = images_tensor.shape[0]
    for start_idx in range(0, num_images, batch_size):
        batch = images_tensor[start_idx:start_idx + batch_size]
        try:
            with torch.no_grad():
                # Encode the batch of images
                quant, codes = model.encode_offline_tokenization(batch)
                # Decode the codes back to images
                recon = model.decode_offline_tokenization(quant)
                # Save the encoded codes
                np.save(f'{save_codes_path}/{start_idx:03d}.npy', codes.detach().cpu().numpy())
            
            recon = recon.view(-1, *recon.shape[2:])
            recon_images = processor.postprocess(recon)["pixel_values"]
            for idx, im in enumerate(recon_images):
                im.save(f"{save_recon_path}/image_{start_idx + idx:03d}.jpg")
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


if __name__ == "__main__":

    # MODEL_HUB = "BAAI/Emu3-VisionTokenizer"
    # path = "/share/project/yuqi.wang/OmniSim/pretrain/Emu3-VisionVQ"
    # model = AutoModel.from_pretrained(path, trust_remote_code=True).eval().cuda()
    # processor = AutoImageProcessor.from_pretrained(MODEL_HUB, trust_remote_code=True)

    model = get_ibq_model_id_for_offline_tokenization(config_path="/share/project/zhangfan/weights/Emu3.5-Tokenizer/IBQ-XL-f16c131k-FI/config.yaml", checkpoint_path="/share/project/zhangfan/weights/Emu3.5-Tokenizer/IBQ-XL-f16c131k-FI/model.ckpt").eval().cuda()
    processor = AutoImageProcessor.from_pretrained("pretrain/Emu3-VisionVQ", trust_remote_code=True)

    process_data = 'Calvin'
    assert process_data in ['RT1', 'DROID', '1X', 'BridgeV2', 'Calvin','Ego5m'], f"Invalid process_data: {process_data}"
    
    # DROID
    if process_data == 'DROID':
        view = 'exterior_image_2_left'
        processor.min_pixels = 128 * 256
        interval = 8 # Interval for selecting images, 15hz->1hz
        SIZE = (256, 144)
        VIDEO_ROOT = f'/share/project/yuqi.wang/datasets/processed_data/droid_fast/{view}'
        VIDEO_CODES_SAVE = f'/share/project/yuqi.wang/datasets/processed_data/droid_fast/{view}_codes_256_2hz'
        VIDEO_RECON_SAVE = f'/share/project/yuqi.wang/datasets/processed_data/droid_fast/{view}_recon_256_2hz'
    # RT1
    elif process_data == 'RT1':
        processor.min_pixels = 128 * 128
        interval = 3 # Interval for selecting images, 3hz->1hz
        SIZE = (160, 128)
        VIDEO_ROOT = '/share/project/yuqi.wang/datasets/processed_data/rt1'
        VIDEO_CODES_SAVE = '/share/project/yuqi.wang/datasets/processed_data/rt1_codes_160_1hz'
        VIDEO_RECON_SAVE = '/share/project/yuqi.wang/datasets/processed_data/rt1_recon_160_1hz'
    elif process_data == '1X':
        processor.min_pixels = 128 * 128
        interval = 15
        SIZE = (192, 192)
        VIDEO_ROOT = '/share/project/yuqi.wang/datasets/processed_data/1x-wm/video_format'
        VIDEO_CODES_SAVE = '/share/project/yuqi.wang/datasets/processed_data/1x_codes_192_2hz'
        VIDEO_RECON_SAVE = '/share/project/yuqi.wang/datasets/processed_data/1x_recon_192_2hz'
    elif process_data == 'BridgeV2':
        processor.min_pixels = 128 * 128
        interval = 3 
        SIZE = (256, 192)
        VIDEO_ROOT = '/share/project/yuqi.wang/datasets/processed_data/bridgev2'
        VIDEO_CODES_SAVE = '/share/project/yuqi.wang/datasets/processed_data/bridgev2_codes_256_2hz'
        VIDEO_RECON_SAVE = '/share/project/yuqi.wang/datasets/processed_data/bridgev2_recon_256_2hz'
    elif process_data == 'Calvin':

        processor.min_pixels = 80 * 80
        SIZE = (80, 80)
        interval = 1
        VIDEO_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin'
        VIDEO_CODES_SAVE = '/share/project/wangwenxuan/projects/awesome_vla/OmniSim/datasets/processed_data/calvin_abcd_gripper_codes'
        VIDEO_RECON_SAVE = '/share/project/wangwenxuan/projects/awesome_vla/OmniSim/datasets/processed_data/calvin_abcd_gripper_recon'

        # processor.min_pixels = 128 * 128
        # SIZE = (200, 200)
        # SIZE = (320, 320)   # 保证被vq下采倍数整除!!!
        # interval = 1
        # VIDEO_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin_abc'
        # VIDEO_CODES_SAVE = '/share/project/wangwenxuan/projects/awesome_vla/OmniSim/datasets/processed_data/calvin_abc_codes'
        # VIDEO_RECON_SAVE = '/share/project/wangwenxuan/projects/awesome_vla/OmniSim/datasets/processed_data/calvin_abc_recon'

        # VIDEO_ROOT = '/share/project/yuqi.wang/datasets/processed_data/calvin'
        # VIDEO_CODES_SAVE = '/share/project/wangwenxuan/projects/awesome_vla/OmniSim/datasets/processed_data/calvin_abcd_codes'
        # VIDEO_RECON_SAVE = '/share/project/wangwenxuan/projects/awesome_vla/OmniSim/datasets/processed_data/calvin_abcd_recon'

    elif process_data == 'Ego5m':
        processor.min_pixels = 128 * 128
        interval = 5
        SIZE = (256, 144)
        VIDEO_ROOT = '/share/project/yuqi.wang/datasets/processed_data/ego5m'
        VIDEO_CODES_SAVE = '/share/project/yuqi.wang/datasets/processed_data/ego5m_256_codes'
        VIDEO_RECON_SAVE = '/share/project/yuqi.wang/datasets/processed_data/ego5m_256_recon'

    os.makedirs(VIDEO_CODES_SAVE, exist_ok=True)
    os.makedirs(VIDEO_RECON_SAVE, exist_ok=True)

    try:
        rank = int(sys.argv[1])
    except Exception as e:
        print(f"Error parsing rank: {e}")
    videos = sorted(os.listdir(VIDEO_ROOT))[rank::8]
    
    for video in tqdm(videos, desc="Processing videos"):
        print("processing videos: ", video)
        # RT1
        if process_data == 'RT1' or process_data == 'BridgeV2' or process_data == 'Ego5m':
            images, image_paths = load_images(osp.join(VIDEO_ROOT, video,'images'), SIZE, interval)
        elif process_data == 'DROID' or process_data == '1X':
            images, image_paths = load_images(osp.join(VIDEO_ROOT, video), SIZE, interval)
        elif process_data == 'Calvin':
            # images, image_paths = load_images(osp.join(VIDEO_ROOT, video,'rgb_static'), SIZE, interval)
            images, image_paths = load_images(osp.join(VIDEO_ROOT, video,'rgb_gripper'), SIZE, interval)
        else:
            raise ValueError(f"Invalid process_data: {process_data}")
        # Enumerate all images in the folder
        processed_codes_path = osp.join(VIDEO_CODES_SAVE, video) 
        recon_images_path = osp.join(VIDEO_RECON_SAVE, video)
        if os.path.exists(processed_codes_path):
            print(f"Skipping video {video} as it has already been processed.")
            continue
        
        # Clip-level encoding and decoding
        # clip_level_enc_dec(images_enumerated, model, processor, processed_codes_path, recon_images_path)
        
        # Image-level encoding and decoding for all enumerated images
        image_level_enc_dec(images, model, processor, processed_codes_path, recon_images_path)