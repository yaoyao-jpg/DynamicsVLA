"""
Offline dynamic latent generator for bench2drive scenes.

For each valid route directory under:
  <base_root>/data/simlingo/*/*/*/Town*

we compute dynamic codes for every frame index idx where idx+8 exists:
  Dyn(idx, idx+4) and Dyn(idx+4, idx+8),
then concatenate to a single vector of length 2*Q.

The result is saved as <route_dir>/dynamic.pkl, containing:
  { idx (int): np.ndarray(shape=(2*Q,), dtype=int64) }
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import pickle
import gzip
import glob
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from tqdm import tqdm

import sys

_here = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_here, os.pardir, os.pardir))
EMU3_DIR = os.path.join(REPO_ROOT, "reference", "Emu3")

if EMU3_DIR not in sys.path:
    sys.path.insert(0, EMU3_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from emu3.mllm import Emu3LatentActionTokenizer_raw_image_bench2drive_based  # noqa: E402


def load_raw_image_tensor(jpg_path: str) -> torch.Tensor:
    img = Image.open(jpg_path).convert("RGB")
    img = img.resize((512, 256), resample=Image.BILINEAR)
    arr = np.array(img, dtype=np.uint8, copy=True)
    ten = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
    ten = (ten - 0.5) / 0.5
    return ten


@torch.inference_mode()
def extract_dynamic_indices_between_pairs(
    lat_tokenizer: Emu3LatentActionTokenizer_raw_image_bench2drive_based,
    cur_img: torch.Tensor,
    fut_img: torch.Tensor,
) -> torch.Tensor:
    cur_tokens_enc, H_p, W_p = lat_tokenizer._patchify(cur_img, lat_tokenizer.encoder_patch_embed)
    fut_tokens_enc, H2, W2 = lat_tokenizer._patchify(fut_img, lat_tokenizer.encoder_patch_embed)
    if (H_p != H2) or (W_p != W2):
        raise ValueError("LAT encoder patch grids mismatch between current and future frames")

    B = cur_tokens_enc.shape[0]
    Q = int(lat_tokenizer.num_latent_tokens)
    queries = lat_tokenizer.encoder_queries.unsqueeze(0).expand(B, -1, -1)
    enc_in = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)
    enc_out = lat_tokenizer._run_transformer(enc_in, lat_tokenizer.encoder_layers)
    L = H_p * W_p
    enc_q = enc_out[:, 2 * L : 2 * L + Q, :]
    z = lat_tokenizer.vq_down_resampler(enc_q)
    _, dynamic_token, _ = lat_tokenizer.vector_quantizer(z)
    return dynamic_token


def _load_gzip_json(path: str) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _filter_routes(route_dirs: List[str]) -> Tuple[List[str], Dict[str, int], int, int]:
    fail_reasons: Dict[str, int] = {}
    total_routes = 0
    crashed_routes = 0

    def _count_fail(key: str) -> None:
        fail_reasons[key] = fail_reasons.get(key, 0) + 1

    kept = []
    for route_dir in route_dirs:
        result_path = osp.join(route_dir, "results.json.gz")
        if not osp.isfile(result_path):
            total_routes += 1
            crashed_routes += 1
            _count_fail("no_results.json")
            continue

        total_routes += 1
        try:
            results_route = _load_gzip_json(result_path)
        except Exception:
            crashed_routes += 1
            _count_fail("results.json_load_error")
            continue

        scores = results_route.get("scores", {})
        score_composed = scores.get("score_composed", 0.0)
        if score_composed < 100.0:
            score_route = scores.get("score_route", 0.0)
            infractions = results_route.get("infractions", {})
            min_speed = infractions.get("min_speed_infractions", [])
            outside = infractions.get("outside_route_lanes", [])
            num_infractions = results_route.get("num_infractions", 0)
            cond1 = score_route > 94.0
            cond2 = num_infractions == (len(min_speed) + len(outside))
            if not (cond1 and cond2):
                crashed_routes += 1
                _count_fail("route_crashed")
                continue

        kept.append(route_dir)
    return kept, fail_reasons, total_routes, crashed_routes


def _index_files(folder: str, suffix: str) -> dict:
    if not osp.isdir(folder):
        return {}
    mapping = {}
    for path in glob.glob(osp.join(folder, f"*{suffix}")):
        name = osp.basename(path)
        if not name.endswith(suffix):
            continue
        stem = name[:-len(suffix)]
        if not stem.isdigit():
            continue
        mapping[int(stem)] = path
    return mapping


def init_distributed_if_available(preferred_device: str) -> tuple[torch.device, int, int, bool]:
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


def process_scene(
    route_dir: str,
    lat_tokenizer: Emu3LatentActionTokenizer_raw_image_bench2drive_based,
    device: torch.device,
    step: int = 4,
    min_frame_idx: int = 0,
) -> dict:
    img_map = _index_files(osp.join(route_dir, "rgb"), ".jpg")
    if not img_map:
        return {}

    valid = []
    for idx in img_map.keys():
        if idx < min_frame_idx:
            continue
        if (idx + 2 * step) in img_map:
            valid.append(idx)

    valid = sorted(valid)
    if not valid:
        return {}

    out = {}
    for idx in valid:
        img0 = load_raw_image_tensor(img_map[idx]).unsqueeze(0).to(device)
        img4 = load_raw_image_tensor(img_map[idx + step]).unsqueeze(0).to(device)
        img8 = load_raw_image_tensor(img_map[idx + 2 * step]).unsqueeze(0).to(device)

        dyn_0_4 = extract_dynamic_indices_between_pairs(lat_tokenizer, img0, img4)
        dyn_4_8 = extract_dynamic_indices_between_pairs(lat_tokenizer, img4, img8)
        codes = torch.cat([dyn_0_4, dyn_4_8], dim=1).squeeze(0).detach().cpu().numpy().astype(np.int64)

        out[int(idx)] = codes

        del img0, img4, img8, dyn_0_4, dyn_4_8
        if device.type == "cuda":
            torch.cuda.synchronize()

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline dynamic latent generator for bench2drive scenes")
    parser.add_argument("--data_path", required=True, help="Base root that contains data/simlingo")
    parser.add_argument("--repo_path", default="", help="Optional repo base for relative data_path")
    parser.add_argument("--lat-path", required=True, help="Path to pretrained bench2drive LAT model")
    parser.add_argument("--device", default="cuda", help="Device string, e.g. cuda, cuda:0, cpu")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of scenes for debugging")
    parser.add_argument("--min_frame_idx", type=int, default=0, help="Ignore frames before this index")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing dynamic.pkl")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True

    device, rank, world_size, is_master = init_distributed_if_available(args.device)

    base_root = args.data_path
    if not osp.isabs(base_root):
        base_root = osp.join(args.repo_path, base_root)
    base_root = osp.normpath(base_root)

    route_dirs = glob.glob(osp.join(base_root, "data", "simlingo", "*", "*", "*", "Town*"))
    route_dirs.sort()
    route_dirs, fail_reasons, total_routes, crashed_routes = _filter_routes(route_dirs)

    if is_master:
        print(f"[b2d] total_routes={total_routes}, crashed_routes={crashed_routes}, kept={len(route_dirs)}")
        if fail_reasons:
            print(f"[b2d] fail_reasons={fail_reasons}")

    if args.limit is not None:
        route_dirs = route_dirs[: int(args.limit)]

    lat_tokenizer = Emu3LatentActionTokenizer_raw_image_bench2drive_based.from_pretrained(
        args.lat_path, is_eval=True
    ).eval()
    for p in lat_tokenizer.parameters():
        p.requires_grad_(False)
    lat_tokenizer.to(device)

    my_indices = shard_indices(len(route_dirs), world_size, rank)
    for i in tqdm(my_indices, desc=f"Rank {rank} scenes", disable=not is_master):
        route_dir = route_dirs[i]
        out_path = osp.join(route_dir, "dynamic.pkl")
        if osp.exists(out_path) and not args.overwrite:
            continue

        dyn_map = process_scene(route_dir, lat_tokenizer, device, step=4, min_frame_idx=args.min_frame_idx)
        if not dyn_map:
            continue

        with open(out_path, "wb") as f:
            pickle.dump(dyn_map, f)

    if world_size > 1:
        dist.barrier()

    if is_master:
        print(f"[b2d] Done. WorldSize={world_size}.")


if __name__ == "__main__":
    main()
