"""
Offline dynamic code generator for nuPlan pickles (video LAT).

- Loads an existing pickle produced for driving with keys like
  ['segment_id', 'image', 'action', 'text'].
- Iterates deterministically over every scene and every valid time index t
  such that t+20 exists (future_T=4, stride=5), computes dynamic VQ indices
  for horizons o_{t+5},o_{t+10},o_{t+15},o_{t+20} using the video LAT tokenizer
  on CUDA, and stores them into a
  new pickle alongside original fields.

Input pickle sample structure (per scene):
    {
        'segment_id': str,
        'image': List[str],         # paths to VQ .npy files (used to derive jpg path)
        'action': np.ndarray,       # (T, 8, 3) or similar (unused here)
        'text': List[str],          # (T,) strings
    }

Output adds:
    'dynamic': np.ndarray of shape (T, future_T * Q), dtype=int64
               For indices t where horizon is invalid, filled with -1.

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
import datetime
import os
import os.path as osp
import pickle
from typing import List

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm

# Import LAT tokenizer from repo reference path
from pathlib import Path
import sys

# Resolve repo root dynamically from this file location
REPO_ROOT = "/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei"
EMU3_DIR = os.path.join(REPO_ROOT, "reference", "Emu3")

# Ensure paths are available (prepend for priority)
if EMU3_DIR not in sys.path:
    sys.path.insert(0, EMU3_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from emu3.mllm import Emu3LatentActionTokenizer_raw_video_based  # noqa: E402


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
    # Use a writeable copy to avoid PyTorch warning about non-writable NumPy arrays
    arr = np.array(img, dtype=np.uint8, copy=True)
    ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0  # [3, 144, 256] in [0,1]
    ten = (ten - 0.5) / 0.5  # [-1, 1]
    return ten


@torch.inference_mode()
def extract_dynamic_indices_video(
    lat_tokenizer: Emu3LatentActionTokenizer_raw_video_based,
    frames: torch.Tensor,
) -> torch.Tensor:
    """
    Compute dynamic VQ indices for a horizon of future frames using the video LAT tokenizer.
    frames: [B, T+1, 3, 144, 256], T = lat_tokenizer.future_T
    Returns: indices tensor of shape [B, T*Q], dtype long (concatenated per-step codes).
    """
    B, T1, C, H, W = frames.shape
    T = lat_tokenizer.future_T
    assert T1 == T + 1, f"Expected T+1 frames, got {T1}"

    tokens, H_p, W_p = lat_tokenizer._patchify(frames.reshape(B * (T + 1), C, H, W), lat_tokenizer.encoder_patch_embed)
    tokens = tokens.view(B, T + 1, -1, tokens.shape[-1])  # [B,T+1,L,D]
    L = tokens.shape[2]
    cur_tokens_enc = tokens[:, 0]
    fut_tokens = tokens[:, 1:]

    cur_q = lat_tokenizer.current_encoder_query.unsqueeze(0).expand(B, -1, -1)
    cur_seq = torch.cat([cur_tokens_enc, cur_q], dim=1)  # [B,L+Q,D]

    future_q_base = lat_tokenizer.future_encoder_query[:T].unsqueeze(0).expand(B, T, lat_tokenizer.num_latent_tokens, -1)
    pos = lat_tokenizer.future_pos_embedding.view(1, lat_tokenizer.future_T, 1, -1)[: , :T]
    future_q = future_q_base + pos  # [B,T,Q,D]

    fut_seq = torch.cat([fut_tokens, future_q], dim=2)  # [B,T,L+Q,D]
    enc_in = torch.cat([cur_seq.unsqueeze(1), fut_seq], dim=1)  # [B,1+T,L+Q,D]

    h = enc_in
    for layer in lat_tokenizer.video_encoder_layers:
        h = layer(h)

    fut_enc = h[:, 1:, :, :]  # [B,T,L+Q,D]
    fut_queries = fut_enc[:, :, -lat_tokenizer.num_latent_tokens:, :]  # [B,T,Q,D]

    z = lat_tokenizer.vq_down_resampler(fut_queries.reshape(B * T, lat_tokenizer.num_latent_tokens, -1))
    _, indices, _ = lat_tokenizer.vector_quantizer(z)  # [B*T, Q]
    indices = indices.view(B, T, lat_tokenizer.num_latent_tokens)
    return indices.reshape(B, T * lat_tokenizer.num_latent_tokens)


def process_scene(
    scene: dict,
    lat_tokenizer: Emu3LatentActionTokenizer_raw_video_based,
    images_root: str,
    device: torch.device,
) -> np.ndarray:
    """Compute dynamic indices for all valid t in a single scene.

    Returns an array of shape (T, T*Q) filled with -1 for invalid tail positions.
    """
    img_list: List[str] = scene["image"]
    T = len(img_list)
    horizon = int(lat_tokenizer.future_T)
    step = 5  # nuplan: 0.1s, we want 0.5s -> 5-step stride
    Q = int(lat_tokenizer.num_latent_tokens) * horizon

    dyn = -1 * np.ones((T, Q), dtype=np.int64)

    max_start = T - step * horizon
    for t in range(0, max_start):
        frame_paths = [img_list[t]] + [img_list[t + step * k] for k in range(1, horizon + 1)]
        frames = []
        for p in frame_paths:
            jpg_p = npy_to_raw_image_path(p, images_root)
            frames.append(load_raw_image_tensor(jpg_p))
        frames = torch.stack(frames, dim=0).unsqueeze(0).to(device)  # [1,T+1,3,144,256]

        indices = extract_dynamic_indices_video(lat_tokenizer, frames)  # [1, T*Q]
        dyn[t, :] = indices.squeeze(0).detach().cpu().numpy().astype(np.int64)

        # release per-step tensors
        del frames, indices
        if device.type == "cuda":
            torch.cuda.synchronize()

    return dyn


def init_distributed_if_available(preferred_device: str) -> tuple[torch.device, int, int, bool]:
    """Initialize torch.distributed if launched by torchrun.

    Returns: (device, rank, world_size, is_master)
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            # Longer timeout so slow ranks don't trip barrier/gather
            dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=12))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        is_master = rank == 0
    else:
        device = torch.device(
            preferred_device if ("cuda" in preferred_device and torch.cuda.is_available()) else "cpu"
        )
        rank, world_size, is_master = 0, 1, True
    return device, rank, world_size, is_master



def shard_indices(n: int, world_size: int, rank: int) -> List[int]:
    indices = np.arange(n, dtype=np.int64)
    shards = np.array_split(indices, world_size)
    return [int(x) for x in shards[rank]]


def main():
    parser = argparse.ArgumentParser(description="Offline dynamic code extractor for nuPlan pickles")
    parser.add_argument("--input", default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data.pkl",
                        help="Path to input pickle")
    parser.add_argument("--output", default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/data/nuplan/processed_data/meta/nuplan_processed_data_w_lat.pkl",
                        help="Path to output pickle")
    parser.add_argument(
        "--lat-path",
        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_nuplan_lat_300k",
        help="Path to pretrained Emu3LatentActionTokenizer_raw_video_based",
    )
    parser.add_argument(
        "--images-root",
        default="/mnt/vdb1/weisong.liu/data/nuplan/images",
        help="Root directory of nuPlan raw images (scene/CAM_F0/*.jpg)",
    )
    parser.add_argument("--device", default="cuda:0", help="Device to run on (e.g., cuda, cuda:0, cpu)")

    args = parser.parse_args()

    # cudnn tuning for speed
    torch.backends.cudnn.benchmark = True

    # initialize distributed (torchrun)
    device, rank, world_size, is_master = init_distributed_if_available(args.device)

    # Load data
    with open(args.input, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list):
        raise ValueError("Input pickle must be a list of scene dicts")

    # Build tokenizer and move to device
    lat_tokenizer = Emu3LatentActionTokenizer_raw_video_based.from_pretrained(
        args.lat_path, is_eval=True
    ).eval()
    for p in lat_tokenizer.parameters():
        p.requires_grad_(False)
    lat_tokenizer.to(device)

    # Determine my shard of indices
    total_n = len(data)
    my_indices = shard_indices(total_n, world_size, rank)
    print(f"[Rank {rank}] shard size={len(my_indices)} of {total_n}", flush=True)

    out_pairs = []  # list of (global_idx, dyn_array)
    for idx in tqdm(my_indices, desc=f"Rank {rank} extracting", disable=not is_master):
        scene = data[idx]
        try:
            dyn = process_scene(scene, lat_tokenizer, args.images_root, device)
        except Exception as e:
            # 这里不要让整个进程崩掉，打个 log 然后跳过
            print(f"[Rank {rank}] Error processing scene idx={idx}: {e}", flush=True)
            continue
        out_pairs.append((idx, dyn))

    # Each rank writes its shard locally; rank 0 merges shards to final output.
    merged_data = None
    missing = 0
    if world_size > 1:
        shard_path = f"{args.output}.rank{rank}.pkl"
        shard_dir = osp.dirname(shard_path)
        if shard_dir:
            os.makedirs(shard_dir, exist_ok=True)
        with open(shard_path, "wb") as f:
            pickle.dump(out_pairs, f)
        print(f"[Rank {rank}] wrote shard with {len(out_pairs)} scenes to {shard_path}", flush=True)

        # Wait for all ranks to finish writing shards
        dist.barrier()

        if is_master:
            base = [dict(data[i]) for i in range(total_n)]
            for r in range(world_size):
                rp = f"{args.output}.rank{r}.pkl"
                if not osp.exists(rp):
                    print(f"[Warning] shard file missing: {rp}; skipping.")
                    continue
                with open(rp, "rb") as f:
                    part = pickle.load(f)
                for gi, dyn in part:
                    if gi < total_n:
                        base[gi]["dynamic"] = dyn
            merged_data = [x for x in base if "dynamic" in x]
            missing = total_n - len(merged_data)
    else:
        # single process: write dynamics into scenes directly
        merged_data = []
        for gi, dyn in out_pairs:
            sc = dict(data[gi])
            sc["dynamic"] = dyn
            merged_data.append(sc)
        missing = total_n - len(merged_data)

    # Save new pickle
    # Only rank 0 writes final pickle
    if is_master and merged_data is not None:
        if missing:
            print(f"[Warning] {missing} scenes missing dynamic field; they will be dropped.")
        out_dir = osp.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "wb") as f:
            pickle.dump(merged_data, f)

        print(
            f"Done. Wrote {len(merged_data)} scenes with dynamic codes to {args.output}. "
            f"LAT Q={int(lat_tokenizer.num_latent_tokens)}. Device={device}. WorldSize={world_size}"
        )


if __name__ == "__main__":
    main()
