"""
Offline dynamic code generator for nuPlan pickles.

- Loads an existing pickle produced for driving with keys like
  ['segment_id', 'image', 'action', 'text'].
- Iterates deterministically over every scene and every valid time index t
  such that t+10 exists, computes dynamic VQ indices between o_t and o_{t+10}
  using the raw-image-based LAT tokenizer on CUDA, and stores them into a
  new pickle alongside original fields.

Input pickle sample structure (per scene):
    {
        'segment_id': str,
        'image': List[str],         # paths to VQ .npy files (used to derive jpg path)
        'action': np.ndarray,       # (T, 8, 3) or similar (unused here)
        'text': List[str],          # (T,) strings
    }

Output adds:
    'dynamic': np.ndarray of shape (T, Q), dtype=int64
               For indices t where t+10 is invalid, filled with -1.

Usage:
    python tools/pickle_gen/Dyn_lat_nuplan_pickle_gen.py \
        --input <in.pkl> \
        --output <out.pkl> \
        --lat-path <path/to/lat/tokenizer> \
        --images-root </path/to/nuplan/images>

This script mirrors the dynamic token extraction logic from
Emu3DrivingNuplan6VDynADataset but performs a complete traversal instead of
random sampling.
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import pickle
from typing import List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# Import LAT tokenizer from repo reference path
from pathlib import Path
import sys

# Ensure reference/Emu3 in path relative to repo root
REPO_ROOT = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei"
EMU3_DIR = REPO_ROOT / "reference" / "Emu3"
if str(EMU3_DIR) not in sys.path:
    sys.path.append(str(EMU3_DIR))
from emu3.mllm import Emu3LatentActionTokenizer_raw_image_based  # noqa: E402


def npy_to_raw_image_path(npy_path: str, images_root: str) -> str:
    """Map a nuPlan VQ npy path to its raw image path.

    Expected npy_path example:
        .../<scene_id>/<stem>.npy

    Raw image path is:
        <images_root>/<scene_id>/CAM_F0/<stem>.jpg
    """
    scene = os.path.basename(os.path.dirname(npy_path))
    stem = os.path.splitext(os.path.basename(npy_path))[0]
    return os.path.join(images_root, scene, "CAM_F0", f"{stem}.jpg")


def load_raw_image_tensor(jpg_path: str) -> torch.Tensor:
    """Load a raw RGB image and normalize to [-1, 1].

    Returns a float tensor of shape (3, 144, 256).
    """
    img = Image.open(jpg_path).convert("RGB")
    img = img.resize((256, 144))  # (W, H)
    arr = np.asarray(img, dtype=np.uint8)
    ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0  # [3, 144, 256] in [0,1]
    ten = (ten - 0.5) / 0.5  # [-1, 1]
    return ten


@torch.inference_mode()
def extract_dynamic_indices_between_pairs(
    lat_tokenizer: Emu3LatentActionTokenizer_raw_image_based,
    cur_img: torch.Tensor,
    fut_img: torch.Tensor,
) -> torch.Tensor:
    """Compute dynamic VQ indices between two frames (o_t, o_{t+10}).

    cur_img, fut_img: [B, 3, 144, 256] on the same device as the tokenizer.
    Returns: indices tensor of shape [B, Q], dtype long.
    """
    # Patchify both frames
    cur_tokens_enc, H_p, W_p = lat_tokenizer._patchify(cur_img, lat_tokenizer.encoder_patch_embed)
    fut_tokens_enc, H2, W2 = lat_tokenizer._patchify(fut_img, lat_tokenizer.encoder_patch_embed)
    if (H_p != H2) or (W_p != W2):
        raise ValueError("LAT encoder patch grids mismatch between current and future frames")

    B = cur_tokens_enc.shape[0]
    Q = int(lat_tokenizer.num_latent_tokens)
    queries = lat_tokenizer.encoder_queries.unsqueeze(0).expand(B, -1, -1)
    enc_in_lat = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)
    enc_out_lat = lat_tokenizer._run_transformer(enc_in_lat, lat_tokenizer.encoder_layers)
    L_lat = H_p * W_p
    enc_q_lat = enc_out_lat[:, 2 * L_lat : 2 * L_lat + Q, :]
    z_lat = lat_tokenizer.vq_down_resampler(enc_q_lat)
    _, dynamic_token, _ = lat_tokenizer.vector_quantizer(z_lat)  # [B, Q]
    return dynamic_token  # [B, Q], long


def process_scene(
    scene: dict,
    lat_tokenizer: Emu3LatentActionTokenizer_raw_image_based,
    images_root: str,
    device: torch.device,
) -> np.ndarray:
    """Compute dynamic indices for all valid t in a single scene.

    Returns an array of shape (T, Q) filled with -1 for invalid tail positions.
    """
    img_list: List[str] = scene["image"]
    T = len(img_list)
    Q = int(lat_tokenizer.num_latent_tokens)

    dyn = -1 * np.ones((T, Q), dtype=np.int64)

    for t in range(0, T - 10):
        jpg_cur = npy_to_raw_image_path(img_list[t], images_root)
        jpg_fut = npy_to_raw_image_path(img_list[t + 10], images_root)

        cur = load_raw_image_tensor(jpg_cur).unsqueeze(0).to(device)
        fut = load_raw_image_tensor(jpg_fut).unsqueeze(0).to(device)

        indices = extract_dynamic_indices_between_pairs(lat_tokenizer, cur, fut)  # [1, Q]
        dyn[t, :] = indices.squeeze(0).detach().cpu().numpy().astype(np.int64)

        # release per-step tensors
        del cur, fut, indices
        if device.type == "cuda":
            torch.cuda.synchronize()

    return dyn


def main():
    parser = argparse.ArgumentParser(description="Offline dynamic code extractor for nuPlan pickles")
    parser.add_argument("--input", default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data.pkl",
                        help="Path to input pickle")
    parser.add_argument("--output", default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data_w_lat.pkl",
                        help="Path to output pickle")
    parser.add_argument(
        "--lat-path",
        required=True,
        help="Path to pretrained Emu3LatentActionTokenizer_raw_image_based",
    )
    parser.add_argument(
        "--images-root",
        default="/mnt/vdb1/weisong.liu/data/nuplan/images",
        help="Root directory of nuPlan raw images (scene/CAM_F0/*.jpg)",
    )
    parser.add_argument("--device", default="cuda", help="Device to run on (e.g., cuda, cuda:0, cpu)")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of scenes for debugging")

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or "cpu" not in args.device else "cpu")

    # Load data
    with open(args.input, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list):
        raise ValueError("Input pickle must be a list of scene dicts")

    # Build tokenizer and move to device
    lat_tokenizer = Emu3LatentActionTokenizer_raw_image_based.from_pretrained(
        args.lat_path, is_eval=True
    ).eval()
    for p in lat_tokenizer.parameters():
        p.requires_grad_(False)
    lat_tokenizer.to(device)

    out_data = []

    it = data if args.limit is None else data[: args.limit]
    for scene in tqdm(it, desc="Extracting dynamic codes"):
        dyn = process_scene(scene, lat_tokenizer, args.images_root, device)

        new_scene = dict(scene)
        new_scene["dynamic"] = dyn  # (T, Q), -1 in tail where t+10 invalid
        out_data.append(new_scene)

    # Save new pickle
    out_dir = osp.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(out_data, f)

    print(
        f"Done. Wrote {len(out_data)} scenes with dynamic codes to {args.output}. "
        f"LAT Q={int(lat_tokenizer.num_latent_tokens)}. Device={device}."
    )


if __name__ == "__main__":
    main()
