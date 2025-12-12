import os
import glob
import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# ------ 配置 ------
DATA_DIR = "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/BEV_maps"
NUM_FILES = 10
# 要展示的层的索引（根据你的描述）
LAYER_INDICES = [3, 5, 7, 9, 11]

# 类别与名称（0 视为 background）
CLASS_NAMES = {
    0: "background",
    1: "road (polygon)",
    2: "walkways (polygon)",
    3: "centerline (linestring)",
    4: "static_objects (box)",
    5: "vehicles (box)",
    6: "pedestrians (box)",
}

# 为每个类指定颜色（可按需调整）
# 顺序必须从 0 到 6 对应 colormap 的索引
COLOR_LIST = [
    "#1f1f1f",  # 0 background - 深灰
    "#ffd700",  # 1 road - 金黄
    "#8dd3c7",  # 2 walkways - 青绿
    "#ff7f00",  # 3 centerline - 橙
    "#b15928",  # 4 static_objects - 棕
    "#377eb8",  # 5 vehicles - 蓝
    "#e41a1c",  # 6 pedestrians - 红
]
cmap = ListedColormap(COLOR_LIST)

# ------ 读取文件列表并随机选择 ------
pattern = os.path.join(DATA_DIR, "*.npy")
all_files = sorted(glob.glob(pattern))
if len(all_files) == 0:
    raise FileNotFoundError(f"目录中未找到任何 .npy 文件：{DATA_DIR}")

if len(all_files) <= NUM_FILES:
    chosen_files = all_files
else:
    chosen_files = random.sample(all_files, NUM_FILES)

print(f"找到 {len(all_files)} 个 .npy 文件，随机/选择 {len(chosen_files)} 个进行展示。")

# ------ 对每个文件做可视化 ------
for idx, fp in enumerate(chosen_files, start=1):
    arr = np.load(fp)  # 期望 shape (14, 128, 256)
    if arr.ndim != 3 or arr.shape[0] < max(LAYER_INDICES)+1:
        print(f"跳过文件（shape 不符合预期或层数不足）：{fp}, shape={arr.shape}")
        continue

    # 获取要展示的 5 个层 (每个为 2D 128x256)
    imgs = [arr[i] for i in LAYER_INDICES]

    # 创建 3x2 子图格局（第一行右侧留空）
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    fig.suptitle(f"BEV segmentation layers for file ({idx}): {os.path.basename(fp)}", fontsize=14)

    # 布局映射：按你的要求放置
    layout_positions = [
        (0, 0),         # 第一行： array[3] 放在 (0,0)
        # (0,1) 保留空白
        (1, 0), (1, 1), # 第二行： array[5], array[7]
        (2, 0), (2, 1), # 第三行： array[9], array[11]
    ]

    # 将图片放到对应子图
    for img, pos in zip(imgs, layout_positions):
        r, c = pos
        ax = axes[r, c]
        im = ax.imshow(img, cmap=cmap, vmin=0, vmax=len(COLOR_LIST)-1, interpolation='nearest')
        layer_idx = LAYER_INDICES[layout_positions.index(pos)]
        ax.set_title(f"array[{layer_idx}]")
        ax.axis('off')

    # 隐藏空白子图（第一行右侧）
    axes[0, 1].axis('off')

    # 添加图例（用 Patch 模拟）
    patches = [Patch(color=COLOR_LIST[k], label=f"{k}: {CLASS_NAMES.get(k, 'unknown')}") for k in sorted(CLASS_NAMES.keys())]
    # 将图例放在右侧
    plt.legend(handles=patches, bbox_to_anchor=(1.02, 0.5), loc='center left', borderaxespad=0.5)

    plt.tight_layout(rect=[0, 0, 0.88, 0.96])  # 为图例留空间
    plt.show()
