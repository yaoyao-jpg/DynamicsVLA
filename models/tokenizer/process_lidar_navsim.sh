CUDA_VISIBLE_DEVICES=0 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 0 & 
CUDA_VISIBLE_DEVICES=1 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 1 & 
CUDA_VISIBLE_DEVICES=2 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 2 & 
CUDA_VISIBLE_DEVICES=3 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 3 & 
CUDA_VISIBLE_DEVICES=4 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 4 & 
CUDA_VISIBLE_DEVICES=5 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 5 & 
CUDA_VISIBLE_DEVICES=6 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 6 & 
CUDA_VISIBLE_DEVICES=7 python3 models/tokenizer/process_lidar_to_rgb_navsim.py 7

