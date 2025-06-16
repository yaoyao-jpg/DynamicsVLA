#!/usr/bin/env python3
"""
process_lidar_to_rgb.py

将目录中的所有 LiDAR 点云（.pcd，numpy 格式）读入，转换为 2D 直方图 → 感知均匀 colormap RGB 图，
并保存到 processed_data/lidar_rgb，文件名与原点云文件名一致。
"""

import os
import sys
import glob
import numpy as np
import torch
import matplotlib.cm as cm
from PIL import Image
from tqdm import tqdm
# from transformers import AutoModel, AutoImageProcessor
import open3d as o3d
from pyntcloud import PyntCloud

def load_pcd_pynt(pcd_path: str) -> np.ndarray:
    """
    用 PyntCloud 读取 PCD 文件，返回 (N,3) numpy 数组。
    """
    cloud = PyntCloud.from_file(pcd_path)           # 读取 .pcd
    # 仅取 x,y,z 列
    pts = cloud.points[['x', 'y', 'z']].values
    return pts.astype(np.float32)

def get_lidar_feature(lidar_pc: np.ndarray, cfg) -> torch.Tensor:
    """
    把 (N,3) 点云投影到 2D 直方图上，返回 shape=(C,H,W) 的 torch.Tensor (float32, [0,1])。
    参数 cfg 需包含：
      lidar_min_x, lidar_max_x, lidar_min_y, lidar_max_y,
      pixels_per_meter, hist_max_per_pixel,
      max_height_lidar, lidar_split_height, use_ground_plane
    """
    def splat_points(pc):
        xbins = np.linspace(cfg['lidar_min_x'], cfg['lidar_max_x'],
                            int((cfg['lidar_max_x'] - cfg['lidar_min_x']) * cfg['pixels_per_meter']) + 1)
        ybins = np.linspace(cfg['lidar_min_y'], cfg['lidar_max_y'],
                            int((cfg['lidar_max_y'] - cfg['lidar_min_y']) * cfg['pixels_per_meter']) + 1)
        hist = np.histogramdd(pc[:, :2], bins=(xbins, ybins))[0]
        hist[hist > cfg['hist_max_per_pixel']] = cfg['hist_max_per_pixel']
        return hist / cfg['hist_max_per_pixel']

    # 过滤过高点
    lidar_pc = lidar_pc[lidar_pc[:,2] < cfg['max_height_lidar']]
    below = lidar_pc[lidar_pc[:,2] <= cfg['lidar_split_height']]
    above = lidar_pc[lidar_pc[:,2] >  cfg['lidar_split_height']]

    above_f = splat_points(above)
    if cfg['use_ground_plane']:
        below_f = splat_points(below)
        feat = np.stack([below_f, above_f], axis=-1)  # (H,W,2)
    else:
        feat = above_f[...,None]                     # (H,W,1)

    # to torch (C,H,W)
    feat = feat.transpose(2,0,1).astype(np.float32)
    return torch.from_numpy(feat)

def lidar_gray_to_rgb_colormap(gray: torch.Tensor, colormap_name: str = 'viridis') -> torch.Tensor:
    """
    single-channel 灰度 [0,1] (H,W) → 感知均匀 colormap RGB [0,1] (3,H,W)
    """
    arr = gray.clamp(0,1).cpu().numpy()
    cmap = cm.get_cmap(colormap_name)
    colored = cmap(arr)[...,:3]         # (H,W,3)
    rgb = torch.from_numpy(colored).permute(2,0,1).float()
    return rgb

def save_rgb(rgb: torch.Tensor, out_path: str):
    """
    保存 RGB Tensor (3,H,W) 到 out_path (PNG)。
    """
    img = (rgb.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img).save(out_path)

def load_pcd_o3d(pcd_path: str) -> np.ndarray:
    """
    用 Open3D 读取 PCD 文件，返回 (N,3) numpy 数组。
    """
    pcd = o3d.io.read_point_cloud(pcd_path)   # 支持 ASCII/Binary PCD
    return np.asarray(pcd.points, dtype=np.float32)

if __name__ == "__main__":
    config = {
        # LiDAR 范围（米）
        'lidar_min_x': -32.0,
        'lidar_max_x':  32.0,
        'lidar_min_y': -32.0,
        'lidar_max_y':  32.0,
        # 栅格：每米像素数
        'pixels_per_meter': 4.0,
        # 每个像素最大计数，超过后截断
        'hist_max_per_pixel': 5,
        # 丢弃车辆上方过高点的阈值（米）
        'max_height_lidar': 100.0,
        # 将高于此高度的点当作“above”，低于等于此高度的当作“below”
        'lidar_split_height': 0.2,
        # 是否保留“地面”通道（below）：
        #   True → 输出 (2, H, W)，[below, above]
        #   False→ 输出 (1, H, W)，[above]
        'use_ground_plane': False,

        # for video processing
        'min_pixels': 256 * 256,
        'interval': 1,
        'SIZE': (512, 288),
        # 'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/trainval',
        # 'VIDEO_CODES_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/trainval_vq_codes',
        'VIDEO_ROOT': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/sensor_blobs/test',
        'VIDEO_CODES_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim//data/navsim/processed_data/test_vq_codes',
        'VIDEO_RECON_SAVE': '/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/data/navsim/processed_data/recon'
    }

    VIDEO_ROOT         = config['VIDEO_ROOT']
    OUT_DIR_LIDAR_RGB  = os.path.join('data/navsim/processed_data', 'lidar_rgb')
    os.makedirs(OUT_DIR_LIDAR_RGB, exist_ok=True)

    # 支持分 rank 处理
    try:
        rank = int(sys.argv[1])
    except:
        rank = 0
    videos = sorted(os.listdir(VIDEO_ROOT))[rank::8]

    for vid in tqdm(videos, desc="Processing videos"):
        pc_dir = os.path.join(VIDEO_ROOT, vid, 'MergedPointCloud')
        if not os.path.isdir(pc_dir):
            continue

        for fname in sorted(os.listdir(pc_dir)):
            if not fname.endswith('.pcd'):
                continue
            src = os.path.join(pc_dir, fname)

            # 1) 用 PyntCloud 读取点云
            pts = load_pcd_pynt(src)                # (N,3)

            # 2) 生成 LiDAR 特征
            feat = get_lidar_feature(pts, config)   # (C,H,W)

            # 3) 灰度→RGB
            gray = feat[0]
            rgb  = lidar_gray_to_rgb_colormap(gray, 'viridis')

            # 4) 保存为 PNG，保留原文件名
            base = os.path.splitext(fname)[0]
            outp = os.path.join(OUT_DIR_LIDAR_RGB, f"{base}.png")
            save_rgb(rgb, outp)

    print("Done.")
