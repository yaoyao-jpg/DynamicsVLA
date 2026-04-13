"""
Offline dynamic latent generator for NavSim meta pickles.

Given a NavSim meta pickle (e.g.
    data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl
), each element is a dict with fields similar to:

    {
        "text": List[str],          # len 12
        "image": List[str],         # len 12, VQ-code .npy paths
        "action": np.ndarray,
        "pre_1s_text": List[str],
        "pre_1s_image": List[str],
        "pre_1s_action": np.ndarray,
    }

This script computes two dynamic latent code sequences per scene using the
raw-image-based LAT tokenizer:

    - pre_dyn_lat: dynamic between image[1] -> image[3]
    - dyn_lat:     dynamic between image[3] -> image[5]

Both are vectors of shape (Q,), where Q = lat_tokenizer.num_latent_tokens
(typically 8). The results are added to each scene dict as numpy int64
arrays with keys "pre_dyn_lat" and "dyn_lat", and a new pickle is saved.

The script supports single-GPU or multi-GPU execution via torchrun,
mirroring the structure used in Dyn_lat_nuplan_pickle_gen.py.
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import pickle
from typing import List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm

import sys

# Resolve repo root dynamically from this file location
_here = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_here, os.pardir, os.pardir))
EMU3_DIR = os.path.join(REPO_ROOT, "reference", "Emu3")

if EMU3_DIR not in sys.path:
    sys.path.insert(0, EMU3_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from emu3.mllm import Emu3LatentActionTokenizer_raw_image_based  # noqa: E402


def npy_to_raw_image_path(npy_path: str, images_root: str) -> str:
    """Map a NavSim VQ .npy path to the corresponding raw jpg image path.

    Expected npy_path:
        <vq_root>/<log_name>/<frame>.npy

    Raw image path:
        <images_root>/<log_name>/CAM_F0/<frame>.jpg
    """
    log_name = os.path.basename(os.path.dirname(npy_path))
    stem = os.path.splitext(os.path.basename(npy_path))[0]
    return os.path.join(images_root, log_name, "CAM_F0", f"{stem}.jpg")


def load_raw_image_tensor(jpg_path: str) -> torch.Tensor:
    """Load a raw RGB image and normalize to [-1, 1].

    Returns tensor of shape (3, 144, 256).
    """
    img = Image.open(jpg_path).convert("RGB")
    img = img.resize((256, 144))
    arr = np.array(img, dtype=np.uint8, copy=True)
    ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    ten = (ten - 0.5) / 0.5
    return ten


@torch.inference_mode()
def extract_dynamic_indices_between_pairs(
    lat_tokenizer: Emu3LatentActionTokenizer_raw_image_based,
    cur_img: torch.Tensor,
    fut_img: torch.Tensor,
) -> torch.Tensor:
    """Compute dynamic VQ indices between two frames (o_t, o_{t+Δ}).

    cur_img, fut_img: [B, 3, 144, 256] on the same device as the tokenizer.
    Returns: indices tensor of shape [B, Q], dtype long.
    """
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
    return dynamic_token


def process_scene(
    scene: dict,
    lat_tokenizer: Emu3LatentActionTokenizer_raw_image_based,
    images_root: str,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (pre_dyn_lat, dyn_lat) for a single NavSim scene.

    - pre_dyn_lat: between image[1] and image[3]
    - dyn_lat:     between image[3] and image[5]

    If any needed image is missing (None or index out of range), the
    corresponding vector is filled with -1.
    """
    img_list: List[str] = scene["image"]
    T = len(img_list)
    Q = int(lat_tokenizer.num_latent_tokens)

    pre_dyn = -1 * np.ones((Q,), dtype=np.int64)
    dyn = -1 * np.ones((Q,), dtype=np.int64)

    # Helper to compute a single pair
    def _compute_pair(idx_cur: int, idx_fut: int) -> np.ndarray:
        if idx_cur >= T or idx_fut >= T:
            raise ValueError(f"Invalid indices: {idx_cur}, {idx_fut}")
        p_cur = img_list[idx_cur]
        p_fut = img_list[idx_fut]
        if p_cur is None or p_fut is None:
            raise ValueError(f"Missing image at indices: {idx_cur}, {idx_fut}")

        jpg_cur = npy_to_raw_image_path(p_cur, images_root)
        jpg_fut = npy_to_raw_image_path(p_fut, images_root)

        cur = load_raw_image_tensor(jpg_cur).unsqueeze(0).to(device)
        fut = load_raw_image_tensor(jpg_fut).unsqueeze(0).to(device)

        idxs = extract_dynamic_indices_between_pairs(lat_tokenizer, cur, fut)
        out = idxs.squeeze(0).detach().cpu().numpy().astype(np.int64)

        del cur, fut, idxs
        if device.type == "cuda":
            torch.cuda.synchronize()
        return out

    # pre_dyn_lat: (image[1], image[3])
    pre_dyn = _compute_pair(1, 3)
    # dyn_lat: (image[3] -> image[5], image[5] -> image[7], image[7] -> image[9], image[9] -> image[11])
    dyn_3_5 = _compute_pair(3, 5)
    dyn_5_7 = _compute_pair(5, 7)
    dyn_7_9 = _compute_pair(7, 9)
    dyn_9_11 = _compute_pair(9, 11)
    dyn = np.concatenate([dyn_3_5, dyn_5_7, dyn_7_9, dyn_9_11], axis=0)

    # Make sure neither result contains -1.
    assert (pre_dyn != -1).all(), f"pre_dyn_lat is -1: {pre_dyn}"
    assert (dyn != -1).all(), f"dyn_lat is -1: {dyn}"

    return pre_dyn, dyn


def init_distributed_if_available(preferred_device: str) -> tuple[torch.device, int, int, bool]:
    """Initialize torch.distributed if launched under torchrun.

    Returns: (device, rank, world_size, is_master)
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        is_master = rank == 0
    else:
        device = torch.device(preferred_device if ("cuda" in preferred_device and torch.cuda.is_available()) else "cpu")
        rank, world_size, is_master = 0, 1, True
    return device, rank, world_size, is_master


def shard_indices(n: int, world_size: int, rank: int) -> List[int]:
    idx = np.arange(n, dtype=np.int64)
    shards = np.array_split(idx, world_size)
    return [int(x) for x in shards[rank]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline dynamic latent generator for NavSim meta pickle")
    parser.add_argument(
        "--input",
        default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s.pkl",
        help="Path to input NavSim meta pickle",
    )
    parser.add_argument(
        "--output",
        default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_lat.pkl",
        help="Path to output pickle with dynamic latents",
    )
    parser.add_argument(
        "--lat-path",
        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_nuplan_lat_300k",
        help="Path to pretrained Emu3LatentActionTokenizer_raw_image_based",
    )
    parser.add_argument(
        "--images-root",
        default="/mnt/vdb1/yingyan.li/repo/VLA/data/navsim/navsim_logs/trainval",
        help="Root directory of NavSim raw images (log_name/CAM_F0/*.jpg)",
    )
    parser.add_argument("--device", default="cuda", help="Device string, e.g. cuda, cuda:0, cpu")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of scenes for debugging")

    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True

    device, rank, world_size, is_master = init_distributed_if_available(args.device)

    with open(args.input, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list):
        raise ValueError("Input pickle must be a list of scene dicts")

    total_n = len(data)
    if args.limit is not None:
        total_n = min(total_n, int(args.limit))

    # Build LAT tokenizer
    lat_tokenizer = Emu3LatentActionTokenizer_raw_image_based.from_pretrained(args.lat_path, is_eval=True).eval()
    for p in lat_tokenizer.parameters():
        p.requires_grad_(False)
    lat_tokenizer.to(device)

    # Shard samples
    my_indices = shard_indices(total_n, world_size, rank)

    out_pairs: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for idx in tqdm(my_indices, desc=f"Rank {rank} extracting", disable=not is_master):
        scene = data[idx]
        pre_dyn, dyn = process_scene(scene, lat_tokenizer, args.images_root, device)
        out_pairs.append((idx, pre_dyn, dyn))

    # Gather to rank 0
    if world_size > 1:
        if is_master:
            gathered = [None for _ in range(world_size)]
            dist.gather_object(out_pairs, gathered, dst=0)
            base = [dict(data[i]) for i in range(total_n)]
            for part in gathered:
                if part is None:
                    continue
                for gi, pre_dyn, dyn in part:
                    if gi < total_n:
                        base[gi]["pre_dyn_lat"] = pre_dyn
                        base[gi]["dyn_lat"] = dyn
            out_data = base
        else:
            dist.gather_object(out_pairs, None, dst=0)
            out_data = None
        dist.barrier()
    else:
        out_data = []
        for gi, pre_dyn, dyn in out_pairs:
            sc = dict(data[gi])
            sc["pre_dyn_lat"] = pre_dyn
            sc["dyn_lat"] = dyn
            out_data.append(sc)

    # Save from master
    if is_master:
        missing = sum(1 for x in out_data if "pre_dyn_lat" not in x or "dyn_lat" not in x)
        if missing:
            print(f"[Warning] {missing} scenes missing dynamic latents; they will still be saved but with defaults.")

        out_dir = osp.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "wb") as f:
            pickle.dump(out_data, f)

        print(
            f"Done. Wrote {len(out_data)} NavSim scenes with pre_dyn_lat & dyn_lat to {args.output}. "
            f"LAT Q={int(lat_tokenizer.num_latent_tokens)}. WorldSize={world_size}."
        )


if __name__ == "__main__":
    main()
