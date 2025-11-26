import numpy as np
import os.path as osp
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle

vq_root = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/vq_codes_low_res_corrected_merge"
data_navsim = pickle.load(open('/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data_w_lat.pkl', 'rb'))

all_diff_values = []
for item in tqdm(data_navsim, desc="Processing segments"):
    paths = item['image']      # list of 200 .npy relative paths
    # 加载 200 帧 → shape (200, 18, 32)
    frames = np.stack([
        np.load(osp.join(vq_root, p)).reshape(18, 32)
        for p in paths
    ])
    # 每段产生 199 个 diff
    diffs = [
        np.count_nonzero(frames[i] != frames[i+1])
        for i in range(len(frames) - 1)
    ]
    all_diff_values.extend(diffs)
# -------- 画直方图 --------
plt.figure(figsize=(6,4))
plt.hist(all_diff_values, bins=50)
plt.xlabel("Difference Count per Adjacent Pair")
plt.ylabel("Frequency")
plt.title("Global Diff Histogram Across All Segments")
plt.show()