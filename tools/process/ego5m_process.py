import os
import pandas as pd
import re
import cv2
from tqdm import tqdm

# CSV 文件路径
file_path = '/share/project/yuqi.wang/datasets/general/egovid-text.csv'

# 视频文件根目录
EGO_ROOT = '/share/project/jinshengwang/datasets/EGO4D/full_scale'

# 结果保存路径
OUTPUT_DIR = '/share/project/yuqi.wang/datasets/processed_data/ego5m'

# 创建保存目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 读取 CSV 文件
df = pd.read_csv(file_path)

def process_video(row):
    video_id = row['video_id']
    video_name = video_id.split('_')[0] + '.mp4'
    video_path = os.path.join(EGO_ROOT, video_name)
    frame_idx = row['frame_idx']
    
    # 提取起始帧和结束帧
    numbers = re.findall(r'\d+', frame_idx)
    begin = int(numbers[0])
    end = int(numbers[1])
    
    language = row['llava_cap']
    if os.path.exists(video_path):
        # 打开视频
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Failed to open video: {video_path}")
            return
        
        # 视频保存目录
        video_output_dir = os.path.join(OUTPUT_DIR, video_id.split('.')[0])
        images_dir = os.path.join(video_output_dir, 'images')
        os.makedirs(images_dir, exist_ok=True)

        # save language to txt
        language_filename = os.path.join(video_output_dir, 'language.txt')
        with open(language_filename, 'w') as f:
            f.write(language)
        
        # 设置视频帧读取位置
        cap.set(cv2.CAP_PROP_POS_FRAMES, begin)  # 从开始帧读取
        
        frame_count = begin
        while frame_count <= end:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 保存帧到 images 子目录
            frame_filename = os.path.join(images_dir, f"frame_{frame_count}.jpg")
            cv2.imwrite(frame_filename, frame)
            
            frame_count += 1
        
        cap.release()
        print(f"Frames {begin}-{end} from {video_name} saved to {images_dir}")
    else:
        print(f"Video not found: {video_path}")

# 遍历 CSV 中的每一行
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing videos"):
    process_video(row)
