import os
import pickle
import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoModel, AutoImageProcessor


def map_local_path(path: str) -> str:
    path = path.replace("/home/yingyan.li/repo/VLA_Emu_Huawei", "/sda1/shuyao_shang/VLA_Emu_Huawei")
    path = path.replace("/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei", "/sda1/shuyao_shang/VLA_Emu_Huawei")
    return path


def load_token_grid(img_list, cur_idx: int) -> torch.Tensor:
    image_path = img_list[cur_idx]
    real_image_path = map_local_path(image_path)
    arr = np.load(real_image_path)  # expected shape [1, 18, 32]
    if arr.ndim == 2:
        arr = arr.reshape(1, arr.shape[0], arr.shape[1])
    return torch.from_numpy(arr)  # [1, H, W]


def build_vq_decoder(model_hub: str, device: torch.device):
    model = AutoModel.from_pretrained(model_hub, trust_remote_code=True).eval().to(device)
    processor = AutoImageProcessor.from_pretrained(model_hub, trust_remote_code=True)
    return model, processor


def decode_tokens_to_pil(model, processor, codes: torch.Tensor, device: torch.device):
    # codes: [1, H, W] int tokens -> model.decode expects [B, H, W]
    if codes.ndim == 3 and codes.shape[0] == 1:
        codes_bhw = codes.squeeze(0).unsqueeze(0).long().to(device)  # [1, H, W]
    elif codes.ndim == 2:
        codes_bhw = codes.unsqueeze(0).long().to(device)
    else:
        # already [B, H, W]
        codes_bhw = codes.long().to(device)

    with torch.no_grad():
        recon = model.decode(codes_bhw)  # [B, 3, H*, W*]

    # Convert to PIL using the paired processor
    images = processor.postprocess(recon)["pixel_values"]
    return images[0]


def main():
    parser = argparse.ArgumentParser(description="Decode and visualize o_{t-1} and o_t from token grids.")
    parser.add_argument(
        "--data_pkl",
        type=str,
        default="/sda1/shuyao_shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl",
        help="Path to the dataset pickle",
    )
    parser.add_argument("--index", type=int, default=-1, help="Optional: specific scene index to visualize (overrides random)")
    parser.add_argument("--cur_idx", type=int, default=3, help="Frame index inside a scene")
    parser.add_argument("--num_samples", type=int, default=3, help="Number of random scenes to visualize")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling scenes")
    parser.add_argument(
        "--model_hub",
        type=str,
        default="/sda1/shuyao_shang/VLA_Emu_Huawei/pretrained_models/Emu3-VisionTokenizer",
        help="Path or hub id for the Emu3 vision tokenizer",
    )
    parser.add_argument("--save", type=str, default=None, help="Optional path to save the figure")
    args = parser.parse_args()

    # Load data
    with open(args.data_pkl, "rb") as f:
        data = pickle.load(f)

    # 随机在1-10000中选择一个index
    args.index = np.random.randint(1, 10000)
    # Build decoder once
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = build_vq_decoder(args.model_hub, device)
    
    # Select indices: either a specific index, or random num_samples
    if args.index >= 0:
        indices = [args.index]
    else:
        rng = np.random.default_rng(args.seed)
        total = len(data)
        indices = rng.choice(total, size=min(args.num_samples, total), replace=False).tolist()

    n = len(indices)
    fig, axes = plt.subplots(nrows=n, ncols=2, figsize=(10, 5 * n))
    if n == 1:
        axes = np.array([axes])  # ensure 2D indexing

    for row, idx in enumerate(indices):
        scene = data[idx]
        image_tokens_path = scene["image"]           # current o_t list
        pre_image_tokens_path = scene["pre_1s_image"]  # previous o_{t-1} list

        # Load tokens as [1, H, W]
        codes_tminus1 = load_token_grid(pre_image_tokens_path, args.cur_idx)
        codes_t = load_token_grid(image_tokens_path, args.cur_idx)

        # Decode to PIL
        img_tminus1 = decode_tokens_to_pil(model, processor, codes_tminus1, device)
        img_t = decode_tokens_to_pil(model, processor, codes_t, device)

        # Plot: left is o_{t-1}, right is o_t
        axes[row, 0].imshow(img_tminus1)
        axes[row, 0].set_title(f"o_{{t-1}} (scene {idx})")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(img_t)
        axes[row, 1].set_title(f"o_t (scene {idx})")
        axes[row, 1].axis("off")

    plt.tight_layout()
    if args.save:
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        plt.savefig(args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
