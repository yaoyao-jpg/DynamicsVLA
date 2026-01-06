import os
import os.path as osp
import argparse
import json
import shutil
from typing import Optional, Set

import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# repo paths
import sys
from types import SimpleNamespace
from torch.utils.data import DataLoader

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.append(os.path.join(REPO_ROOT, "reference", "Emu3"))
sys.path.append(REPO_ROOT)

from emu3.mllm import Emu3Tokenizer  # noqa: E402
from emu3.mllm.modeling_emu3 import Emu3LatentActionTokenizer_raw_image_based  # noqa: E402
from train.driving_datasets import Emu3Driving_LatentActionTokenizer_raw_image_Dataset  # noqa: E402

import warnings
warnings.filterwarnings("ignore")


def tokens_to_hex_list(token_value) -> list:
    if token_value is None:
        return []
    if isinstance(token_value, torch.Tensor):
        token_np = token_value.detach().cpu().numpy()
    else:
        token_np = np.array(token_value)
    token_np = token_np.astype(np.uint8)
    if token_np.ndim == 1:
        token_np = token_np.reshape(1, -1)
    return [bytes(row.tolist()).hex() for row in token_np]


def load_dynamic_infer_from_dir(token_hex: str, json_dir: str, expected_len: int) -> Optional[list]:
    if not token_hex:
        raise ValueError("Token hex string is empty; cannot locate json file.")
    if not json_dir:
        raise ValueError("--token_json_path is required and must point to the directory with {token}.json files.")
    json_path = osp.join(json_dir, f"{token_hex}.json")
    if not os.path.isfile(json_path):
        print(f"[WARN] dynamic_infer json not found: {json_path}")
        return None
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    codes = data.get("dynamic_infer")
    if codes is None:
        print(f"[WARN] 'dynamic_infer' not found in {json_path}")
        return None
    codes_int = [int(x) for x in codes][:expected_len]
    if len(codes_int) != expected_len:
        print(f"[WARN] dynamic_infer length {len(codes_int)} != expected {expected_len} in {json_path}")
        return None
    return codes_int


def denorm_img(img_tensor: torch.Tensor) -> np.ndarray:
    x = (img_tensor * 0.5 + 0.5).clamp(0.0, 1.0)
    x = x.detach().cpu().permute(1, 2, 0).numpy()
    return x


@torch.no_grad()
def infer_one(model: Emu3LatentActionTokenizer_raw_image_based,
              sample: dict,
              device: torch.device,
              forced_vq_codes: Optional[list] = None):
    model.eval()
    img_cur_raw = sample["img_cur_raw"].unsqueeze(0).to(device)
    img_fut_raw = sample["img_fut_raw"].unsqueeze(0).to(device)

    cur_tokens_enc, H_p, W_p = model._patchify(img_cur_raw, model.encoder_patch_embed)
    fut_tokens_enc, H2, W2 = model._patchify(img_fut_raw, model.encoder_patch_embed)
    assert H_p == H2 and W_p == W2, "Encoder patch grids mismatch"
    B, L, D = cur_tokens_enc.shape

    queries = model.encoder_queries.unsqueeze(0).expand(B, -1, -1)
    enc_in = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)
    enc_out = model._run_transformer(enc_in, model.encoder_layers)
    q_start = 2 * L
    q_end = q_start + model.num_latent_tokens
    enc_q = enc_out[:, q_start:q_end, :]

    z = model.vq_down_resampler(enc_q)
    z_q, indices, _ = model.vector_quantizer(z)
    z_up = model.vq_up_resampler(z_q)

    img_cur_for_dec = img_cur_raw
    cur_tokens_dec, Hd_p, Wd_p = model._patchify(img_cur_for_dec, model.decoder_patch_embed)
    assert Hd_p == H_p and Wd_p == W_p, "Decoder patch grids mismatch"

    pooled = model.decoder_query_pool(z_up.reshape(B, -1))
    add_feat = pooled.unsqueeze(1).expand(B, L, D)
    dec_in = cur_tokens_dec + add_feat

    dec_out = model._run_transformer(dec_in, model.decoder_layers)
    feat_2d = dec_out.transpose(1, 2).reshape(B, D, H_p, W_p)
    recons_pred = model.pixel_decoder(feat_2d)

    recons_forced = None
    if forced_vq_codes is not None:
        codes = torch.tensor(forced_vq_codes, dtype=torch.long, device=device)
        if codes.ndim == 1:
            codes = codes.view(1, -1)
        Q = model.num_latent_tokens
        if codes.shape[1] != Q:
            raise ValueError(f"Forced VQ length {codes.shape[1]} != num_latent_tokens {Q}")
        z_forced = model.vector_quantizer.get_codebook_entry(codes)
        z_up_forced = model.vq_up_resampler(z_forced)
        pooled_f = model.decoder_query_pool(z_up_forced.reshape(B, -1))
        add_feat_f = pooled_f.unsqueeze(1).expand(B, L, D)
        dec_in_f = cur_tokens_dec + add_feat_f
        dec_out_f = model._run_transformer(dec_in_f, model.decoder_layers)
        feat_2d_f = dec_out_f.transpose(1, 2).reshape(B, D, H_p, W_p)
        recons_forced = model.pixel_decoder(feat_2d_f)

    return (
        recons_pred.squeeze(0),
        indices.squeeze(0),
        (None if recons_forced is None else recons_forced.squeeze(0)),
    )


def build_dataset(args, tokenizer: Emu3Tokenizer, target_tokens):
    data_args = SimpleNamespace(
        data_path=args.test_data_pkl,
        random_frame_sampling=True,
        raw_image=False,
        frames=1,
        VL=False,
        actions=False,
        actions_format="openvla",
        action_frames=8,
        use_gripper=False,
        action_tokenizer_path=None,
        video_format=None,
        post_training=False,
        datasets_weight=False,
        without_text=False,
        real_robot=False,
        driving=True,
        use_previous_actions=False,
        use_only_lidar=False,
        use_lidar_and_image=False,
        use_flip=False,
        cur_frame_idx=args.cur_idx,
        action_dim=3,
        pre_action_frames=3,
        visual_token_pattern="<|visual token {token_id:0>6d}|>",
        codebook_size=32768,
        ignore_index=-100,
    )
    ds = Emu3Driving_LatentActionTokenizer_raw_image_Dataset(
        data_args, tokenizer=tokenizer, is_train=False
    )
    data_list = []
    for d in ds.data:
        if d["token"] in target_tokens:
            data_list.append(d)
    print(f"Processd data_list len:{len(data_list)}")
    ds.data = data_list
    ds.indices = np.arange(len(ds.data))
    print(f"Processd Dataset len:{len(ds)}")
    return ds


def read_score_csv(csv_path: str) -> pd.DataFrame:
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    if "token" not in df.columns or "score" not in df.columns:
        raise ValueError(f"CSV missing required columns 'token' or 'score': {csv_path}")
    df["token"] = df["token"].astype(str).str.strip()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    return df[["token", "score"]]


def build_target_tokens(ours_csv: str, baseline_csv: str,
                        ours_thresh: float, baseline_value: float) -> Set[str]:
    ours_df = read_score_csv(ours_csv)
    baseline_df = read_score_csv(baseline_csv)
    ours_tokens = set(ours_df.loc[ours_df["score"] > ours_thresh, "token"].dropna().tolist())
    baseline_tokens = set(baseline_df.loc[baseline_df["score"] == baseline_value, "token"].dropna().tolist())
    return ours_tokens & baseline_tokens


def copy_image_if_exists(src_dir: str, token_hex: str, dst_path: str) -> bool:
    src_path = osp.join(src_dir, f"{token_hex}.png")
    if not os.path.isfile(src_path):
        print(f"[WARN] Image not found: {src_path}")
        return False
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copy2(src_path, dst_path)
    return True


def save_rgb_image(img: np.ndarray, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.imsave(save_path, img)


def _read_png(path: str) -> Optional[np.ndarray]:
    if path and os.path.isfile(path):
        return plt.imread(path)
    return None


def _first_not_none(*values):
    for v in values:
        if v is not None:
            return v
    return None


def save_general_view(baseline_img: np.ndarray, ours_img: np.ndarray,
                      o_t: np.ndarray, o_t1_forced: np.ndarray,
                      save_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for ax, img in zip(axes.ravel(), [baseline_img, ours_img, o_t, o_t1_forced]):
        ax.imshow(img)
        ax.axis("off")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_base_2dyna_1s_size_128_num_8_w_bev_reg_w_dual_query",
                        help="Path to the trained model directory")
    parser.add_argument("--test_data_pkl", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_lat_4s.pkl",
                        help="Pickle file for test dataset")
    parser.add_argument("--output_dir", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/compare_w_fut_dec",
                        help="Output directory for visualizations")
    parser.add_argument("--token_json_path", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_base_2dyna_1s_size_128_num_8_w_bev_reg_w_dual_query/json_output",
                        help="Directory containing {token}.json with dynamic_infer codes")
    parser.add_argument("--baseline_csv", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/exp/train_navsim_ar_10k/2025.11.08.10.03.36/2025.11.08.10.07.46.csv",
                        help="Baseline CSV path")
    parser.add_argument("--ours_csv", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/exp/train_navsim_base_2dyna_1s_size_128_num_8_w_bev_reg_w_dual_query/2025.12.29.02.06.36/2025.12.29.02.07.47.csv",
                        help="Ours CSV path")
    parser.add_argument("--baseline_img_dir", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_ar_vava_10k/json_output",
                        help="Directory containing baseline {token}.png images")
    parser.add_argument("--ours_img_dir", type=str,
                        default="/mnt/nvme0n1p1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_base_2dyna_1s_size_128_num_8_w_bev_reg_w_dual_query/json_output",
                        help="Directory containing our {token}.png images")
    parser.add_argument("--ours_score_thresh", type=float, default=0.9,
                        help="Threshold for ours score (strictly greater than)")
    parser.add_argument("--baseline_score_value", type=float, default=0.0,
                        help="Baseline score value to match")
    parser.add_argument("--dynamic_len", type=int, default=8,
                        help="Length of dynamic_infer codes to use")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cur_idx", type=int, default=3)
    args = parser.parse_args()

    if not args.model_dir or not args.test_data_pkl or not args.output_dir:
        raise ValueError("Please provide --model_dir, --test_data_pkl, and --output_dir.")
    if not os.path.isdir(args.token_json_path):
        raise ValueError(f"--token_json_path must be a directory: {args.token_json_path}")

    target_tokens = build_target_tokens(
        args.ours_csv, args.baseline_csv, args.ours_score_thresh, args.baseline_score_value
    )
    if not target_tokens:
        print("[WARN] No tokens found for the given score conditions.")
        return
    print(f"[INFO] Target tokens: {len(target_tokens)}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    tok = Emu3Tokenizer.from_pretrained(args.model_dir, use_fast=False)
    model = Emu3LatentActionTokenizer_raw_image_based.from_pretrained(args.model_dir)
    model.to(device).eval()

    if args.dynamic_len != model.num_latent_tokens:
        raise ValueError(
            f"--dynamic_len {args.dynamic_len} != model.num_latent_tokens {model.num_latent_tokens}"
        )

    dataset = build_dataset(args, tok, target_tokens)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(args.output_dir, exist_ok=True)
    general_dir = osp.join(args.output_dir, "general_view")
    os.makedirs(general_dir, exist_ok=True)

    saved = 0
    for i, batch in enumerate(tqdm(loader, total=len(dataset), desc="Save", unit="img")):
        sample = {k: (v[0] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        tokens_list = tokens_to_hex_list(sample.get("token"))
        if len(tokens_list) == 0:
            print(f"[WARN] Missing token for sample {i + 1}.")
            continue
        token_hex = tokens_list[0]
        if token_hex not in target_tokens:
            raise ValueError

        forced_codes = load_dynamic_infer_from_dir(token_hex, args.token_json_path, args.dynamic_len)
        if forced_codes is None:
            raise ValueError

        recons, indices, recons_forced = infer_one(model, sample, device, forced_codes)

        o_t = denorm_img(sample["img_cur_raw"])
        o_t1_gt = denorm_img(sample["img_fut_raw"])
        o_t1_pred = denorm_img(recons)
        o_t1_forced = denorm_img(recons_forced) if recons_forced is not None else None

        token_dir = osp.join(args.output_dir, token_hex)
        os.makedirs(token_dir, exist_ok=True)

        baseline_dst = osp.join(token_dir, "baseline.png")
        ours_dst = osp.join(token_dir, "ours.png")
        copy_image_if_exists(args.baseline_img_dir, token_hex, baseline_dst)
        copy_image_if_exists(args.ours_img_dir, token_hex, ours_dst)

        save_rgb_image(o_t, osp.join(token_dir, "o_t.png"))
        save_rgb_image(o_t1_gt, osp.join(token_dir, "o_t1_gt.png"))
        save_rgb_image(o_t1_pred, osp.join(token_dir, "o_t1_pred.png"))
        if o_t1_forced is not None:
            save_rgb_image(o_t1_forced, osp.join(token_dir, "o_t1_forced.png"))
        else:
            print(f"[WARN] Missing forced reconstruction for {token_hex}")

        baseline_img = _first_not_none(
            _read_png(baseline_dst),
            _read_png(osp.join(args.baseline_img_dir, f"{token_hex}.png")),
        )
        ours_img = _first_not_none(
            _read_png(ours_dst),
            _read_png(osp.join(args.ours_img_dir, f"{token_hex}.png")),
        )
        if baseline_img is not None and ours_img is not None and o_t1_forced is not None:
            general_path = osp.join(general_dir, f"{token_hex}.png")
            save_general_view(baseline_img, ours_img, o_t, o_t1_forced, general_path)
        else:
            print(f"[WARN] Skip general_view for {token_hex} due to missing images.")

        saved += 1

    print(f"[INFO] Done. Saved tokens: {saved}")


if __name__ == "__main__":
    main()
