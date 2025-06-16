import json
import pathlib
import subprocess
import imageio
import numpy as np
from tqdm import tqdm 
import os
import shutil

def organize_frames(segment_idx, frame_dir, output_dir):
    """
    根据 segment_idx 重新组织帧图片。

    Args:
        segment_idx: 包含视频 ID 的列表或 numpy 数组。
        frame_dir: 包含原始帧图片的目录。
        output_dir: 输出目录，用于存放按视频 ID 组织好的帧。
    """

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for video_id in set(segment_idx): # 获得所有不重复的视频ID
        video_output_dir = os.path.join(output_dir, str(video_id)) # 创建对应video id 的文件夹
        if not os.path.exists(video_output_dir):
            os.makedirs(video_output_dir)
    
    total_frames = len(segment_idx)
    frame_count = 0

    with tqdm(total=total_frames, desc="Organizing frames") as pbar:  # 使用 tqdm 创建进度条
        for video_id in segment_idx:
            frame_filename = f"frame_{frame_count:04d}.jpg"
            frame_path = os.path.join(frame_dir, frame_filename)

            if os.path.exists(frame_path):
                video_output_dir = os.path.join(output_dir, str(video_id))
                # 重新命名复制后的文件
                video_frame_count= len([name for name in os.listdir(video_output_dir) if os.path.isfile(os.path.join(video_output_dir, name))]) + 1#统计当前文件夹下有多少文件，从而确定下一个frame的id
                new_frame_filename = f"frame_{video_frame_count:04d}.jpg"
                new_frame_path = os.path.join(video_output_dir, new_frame_filename)
                shutil.copy2(frame_path, new_frame_path)
            else:
                print(f"Warning: Frame file not found: {frame_path}")

            frame_count += 1
            pbar.update(1)  # 更新进度条


dir_path = pathlib.Path("/share/project/yuqi.wang/datasets/robotics/1x-tech-wm/train_v2.0_raw")

save_path = pathlib.Path("/share/project/yuqi.wang/datasets/processed_data/1x-wm")

for rank in range(100):
    # load metadata.json
    metadata = json.load(open(dir_path / "metadata.json"))
    metadata_shard = json.load(open(dir_path / 'metadata' / f"metadata_{rank}.json"))
    total_frames = metadata_shard["shard_num_frames"]

    frames_dir = save_path / f"video_{rank}" / "images"

    # 1. image extraction

    # video_path = dir_path / "videos" /f"video_{rank}.mp4"

    # print(f"Processing video {video_path} with {total_frames} frames.")

    # # Open the video file using imageio
    # reader = imageio.get_reader(str(video_path))

    # # Directory to save extracted frames
    # frames_dir.mkdir(parents=True, exist_ok=True)

    # # Create a tqdm progress bar
    # with tqdm(total=total_frames, desc="Extracting Frames", unit="frame") as pbar:
    #     # Extract frames and save them as images
    #     frame_count = 0
    #     for frame in reader:
    #         if frame_count >= total_frames:  # Stop if we reach the number of total frames
    #             break
    #         # Save the frame as an image
    #         frame_filename = frames_dir / f"frame_{frame_count:04d}.jpg"
    #         imageio.imwrite(str(frame_filename), frame)
    #         frame_count += 1
            
    #         # Update the progress bar
    #         pbar.update(1)

    # 2. video reorganization
    segment_idx = np.memmap(dir_path / "segment_indices" /f"segment_idx_{rank}.bin", dtype=np.int32, mode="r", shape=(total_frames,))
    assert segment_idx.shape[0] == total_frames
    organize_frames(segment_idx, frames_dir, save_path / "video_format")



