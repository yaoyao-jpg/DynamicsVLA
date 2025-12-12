import os
import os.path as osp
import argparse
import json
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# repo paths
import sys
import pandas as pd
import shutil

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.append(os.path.join(REPO_ROOT, "reference", "Emu3"))
sys.path.append(REPO_ROOT)

from emu3.mllm import Emu3Tokenizer  # noqa: E402
from emu3.mllm.modeling_emu3 import Emu3LatentActionTokenizer_raw_image_based  # noqa: E402
from train.driving_datasets import Emu3Driving_LatentActionTokenizer_raw_image_Dataset  # noqa: E402
from types import SimpleNamespace
from torch.utils.data import DataLoader

import warnings

warnings.filterwarnings("ignore")


def tokens_to_hex_list(token_value) -> list:
    """
    Convert stored scene token(s) to a list of hex strings.
    Matches the reference pattern: bytes(row.tolist()).hex() for each row.
    """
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


def load_dynamic_infer_from_dir(token_hex: str, json_dir: str, expected_len: int) -> list:
    """
    Load dynamic_infer list from {json_dir}/{token_hex}.json and validate length.
    """
    if not token_hex:
        raise ValueError("Token hex string is empty; cannot locate json file.")
    if not json_dir:
        raise ValueError("--token_json_path is required and must point to the directory with {token}.json files.")
    json_path = osp.join(json_dir, f"{token_hex}.json")
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"dynamic_infer json not found: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    codes = data.get("dynamic_infer")
    if codes is None:
        raise ValueError(f"'dynamic_infer' not found in {json_path}")
    codes_int = [int(x) for x in codes][:expected_len]
    if len(codes_int) != expected_len:
        print(f"[WARN] dynamic_infer length {len(codes_int)} != num_latent_tokens {expected_len} in {json_path}, skip this scene.")
        return None

    return codes_int


def denorm_img(img_tensor: torch.Tensor) -> np.ndarray:
    # img_tensor: [C,H,W], in [-1,1]
    x = (img_tensor * 0.5 + 0.5).clamp(0.0, 1.0)
    x = x.detach().cpu().permute(1, 2, 0).numpy()
    return x


@torch.no_grad()
def infer_one(model: Emu3LatentActionTokenizer_raw_image_based,
              sample: dict,
              device: torch.device,
              forced_vq_codes: Optional[list] = None):
    model.eval()
    # Move inputs
    img_cur_raw = sample["img_cur_raw"].unsqueeze(0).to(device)  # [1,C,H,W]
    img_fut_raw = sample["img_fut_raw"].unsqueeze(0).to(device)  # [1,C,H,W]

    # 1) Patchify encoder inputs
    cur_tokens_enc, H_p, W_p = model._patchify(img_cur_raw, model.encoder_patch_embed)
    fut_tokens_enc, H2, W2 = model._patchify(img_fut_raw, model.encoder_patch_embed)
    assert H_p == H2 and W_p == W2, "Encoder patch grids mismatch"
    B, L, D = cur_tokens_enc.shape

    # 2) Encoder input and transformer (match model's branch)
    queries = model.encoder_queries.unsqueeze(0).expand(B, -1, -1)
    enc_in = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)  # [B,2L+Q,D]
    enc_out = model._run_transformer(enc_in, model.encoder_layers)
    q_start = 2 * L
    q_end = q_start + model.num_latent_tokens
    enc_q = enc_out[:, q_start:q_end, :]

    # 3) VQ bottleneck
    z = model.vq_down_resampler(enc_q)
    z_q, indices, _ = model.vector_quantizer(z)  # [B,Q,C_vq], [B,Q]
    z_up = model.vq_up_resampler(z_q)

    # 4) Decoder fusion on current frame tokens
    # Match model: decoder patchify uses raw current image without extra padding
    img_cur_for_dec = img_cur_raw
    cur_tokens_dec, Hd_p, Wd_p = model._patchify(img_cur_for_dec, model.decoder_patch_embed)
    assert Hd_p == H_p and Wd_p == W_p, "Decoder patch grids mismatch"

    pooled = model.decoder_query_pool(z_up.reshape(B, -1))
    add_feat = pooled.unsqueeze(1).expand(B, L, D)
    dec_in = cur_tokens_dec + add_feat

    # 5) Decoder transformer and unpatchify (pred path)
    dec_out = model._run_transformer(dec_in, model.decoder_layers)
    feat_2d = dec_out.transpose(1, 2).reshape(B, D, H_p, W_p)
    recons_pred = model.pixel_decoder(feat_2d)

    # Optionally decode with forced VQ codes
    recons_forced = None
    if forced_vq_codes is not None:
        codes = torch.tensor(forced_vq_codes, dtype=torch.long, device=device)
        if codes.ndim == 1:
            codes = codes.view(1, -1)
        Q = model.num_latent_tokens
        if codes.shape[1] != Q:
            raise ValueError(f"Forced VQ length {codes.shape[1]} != num_latent_tokens {Q}")
        z_forced = model.vector_quantizer.get_codebook_entry(codes)  # [1,Q,C_vq]
        z_up_forced = model.vq_up_resampler(z_forced)  # [1,Q,D]
        pooled_f = model.decoder_query_pool(z_up_forced.reshape(B, -1))  # [B,D]
        add_feat_f = pooled_f.unsqueeze(1).expand(B, L, D)
        dec_in_f = cur_tokens_dec + add_feat_f
        dec_seq_f = dec_in_f
        dec_out_f = model._run_transformer(dec_seq_f, model.decoder_layers)
        feat_2d_f = dec_out_f.transpose(1, 2).reshape(B, D, H_p, W_p)
        recons_forced = model.pixel_decoder(feat_2d_f)

    return recons_pred.squeeze(0), indices.squeeze(0), (None if recons_forced is None else recons_forced.squeeze(0))


def visualize(o_t: np.ndarray, o_t1_gt: np.ndarray, o_t1_pred: np.ndarray,
              o_t1_forced: Optional[np.ndarray], pred_codes: list,
              forced_codes: Optional[list], save_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.10, wspace=0.03, hspace=0.08)

    # Fixed layout:
    # TL: GT O_t, BL: GT O_{t+1}, TR: LAT self-infer O_{t+1}, BR: JSON infer O_{t+1}
    axes[0, 0].imshow(o_t)
    axes[0, 0].set_title("GT O_t", pad=2)
    axes[0, 0].axis('off')

    axes[1, 0].imshow(o_t1_gt)
    axes[1, 0].set_title("GT O_{t+1}", pad=2)
    axes[1, 0].axis('off')

    axes[0, 1].imshow(o_t1_pred)
    axes[0, 1].set_title("O_{t+1} (LAT self-infer)", pad=2)
    axes[0, 1].axis('off')

    if o_t1_forced is not None:
        axes[1, 1].imshow(o_t1_forced)
    axes[1, 1].set_title("O_{t+1} (JSON infer)", pad=2)
    axes[1, 1].axis('off')

    # Show VQ codes at the bottom (compact bottom margin)
    pred_str = ", ".join(str(int(c)) for c in pred_codes)
    if forced_codes is not None:
        forced_str = ", ".join(str(int(c)) for c in forced_codes)
        footer = f"Pred VQ: [{pred_str}]  |  JSON dynamic_infer: [{forced_str}]"
    else:
        footer = f"VQ Codes: [{pred_str}]"
    fig.text(0.5, 0.04, footer, ha='center', va='bottom', fontsize=11)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)


def build_dataset(args, tokenizer: Emu3Tokenizer):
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
    ds = Emu3Driving_LatentActionTokenizer_raw_image_Dataset(data_args, tokenizer=tokenizer, is_train=False)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="/sda1/shuyao_shang/VLA_Emu_Huawei/logs/train_nuplan_lat_300k",
                        help="Path to the trained model directory")
    parser.add_argument("--test_data_pkl", type=str,
                        default="/sda1/shuyao_shang/VLA_Emu_Huawei/data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_lat_4s.pkl",
                        help="Pickle file for test dataset")
    parser.add_argument("--output_dir", type=str, default="/sda1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_base_2dyna_dyn_1s_va_pt/lat_dec",
                        help="Output directory for visualizations")
    parser.add_argument("--token_json_path", type=str,
                        default="/sda1/shuyao_shang/VLA_Emu_Huawei/logs/train_navsim_base_2dyna_dyn_1s_va_pt/json_output_infer_dyn",
                        help="Directory containing {token}.json with dynamic_infer codes")
    parser.add_argument("--csv_file", type=str,
                        default="/sda1/shuyao_shang/navsim_workspace/exp/train_navsim_base_2dyna_dyn_1s_va_pt/2025.12.05.01.40.20/2025.12.05.01.41.28.csv",
                        help="Directory containing {token}.json with dynamic_infer codes")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cur_idx", type=int, default=3)
    parser.add_argument("--split_by_direction", default=True, help="Save into left/straight/right subfolders")
    parser.add_argument("--thresh", type=float, default=0.3, help="Threshold for left/right split on y_13")
    parser.add_argument("--stop_thresh", type=float, default=0.05, help="Threshold for stop split on x_13")
    args = parser.parse_args()

    if not args.model_dir or not args.test_data_pkl or not args.output_dir or not args.token_json_path:
        raise ValueError("Please provide --model_dir, --test_data_pkl, --output_dir, and --token_json_path (directory).")
    if not os.path.isdir(args.token_json_path):
        raise ValueError(f"--token_json_path must be a directory containing {{token}}.json files: {args.token_json_path}")

    # 读取 csv 中 token -> score 的映射（容错处理）
    csv_token_score = {}
    if args.csv_file:
        if os.path.isfile(args.csv_file):
            try:
                df_csv = pd.read_csv(args.csv_file, dtype=str)  # 先按字符串读入，兼容各种格式
                # 规范字段名与去空白
                df_csv.columns = [c.strip() for c in df_csv.columns]
                if 'token' in df_csv.columns and 'score' in df_csv.columns:
                    df_csv['token'] = df_csv['token'].astype(str).str.strip()
                    df_csv['score'] = df_csv['score'].astype(str).str.strip()
                    for _, r in df_csv.iterrows():
                        t = r['token']
                        s = r['score']
                        try:
                            csv_token_score[t] = float(s)
                        except Exception:
                            # 如果不能转为 float，保留原始字符串（后面再尝试转换）
                            csv_token_score[t] = s
                else:
                    print(f"[WARN] CSV missing required columns 'token' or 'score': {args.csv_file}")
            except Exception as e:
                print(f"[WARN] Failed to read CSV {args.csv_file}: {e}")
        else:
            print(f"[WARN] CSV file not found: {args.csv_file}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    # Load tokenizer (just to satisfy dataset constructor)
    tok = Emu3Tokenizer.from_pretrained(args.model_dir, use_fast=False)

    # Load model
    model = Emu3LatentActionTokenizer_raw_image_based.from_pretrained(args.model_dir)
    model.to(device).eval()

    # Dataset/loader
    dataset = build_dataset(args, tok)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(osp.join(args.output_dir, "fail_case"), exist_ok=True)

    total = len(dataset)
    for i, batch in enumerate(tqdm(loader, total=total, desc="Save", unit="img")):
        # Remove batch dim for dict entries
        sample = {k: (v[0] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        tokens_list = tokens_to_hex_list(sample.get("token"))
        if len(tokens_list) == 0:
            raise ValueError("Sample token is missing; cannot locate dynamic_infer json.")
        token_hex = tokens_list[0]
        forced_codes = load_dynamic_infer_from_dir(token_hex, args.token_json_path, model.num_latent_tokens)
        if forced_codes is None:
            print(f"[WARN] Skip sample {i + 1} due to invalid dynamic_infer length for token {token_hex}.")
            continue

        _score_val = csv_token_score.get(token_hex)
        is_fail = False
        if _score_val is not None:
            try:
                if float(_score_val) == 0.0:
                    is_fail = True
            except Exception:
                if str(_score_val).strip() in ("0", "0.0"):
                    is_fail = True

        if not is_fail:
            continue

        recons, indices, recons_forced = infer_one(model, sample, device, forced_codes)
        vq_codes = indices.detach().cpu().tolist()

        # Denorm images
        o_t = denorm_img(sample["img_cur_raw"])  # [H,W,3]
        o_t1_gt = denorm_img(sample["img_fut_raw"])  # [H,W,3]
        o_t1_pred = denorm_img(recons)

        # Direction-based split using future actions (optional)
        if args.split_by_direction:
            fut_action = sample.get("fut_action")
            subdir = None
            if isinstance(fut_action, torch.Tensor):
                fa = fut_action.detach().cpu().numpy()
                _Q01 = dataset._Q01
                _Q99 = dataset._Q99
                rel = 0.5 * (fa + 1.0) * (_Q99 - _Q01) + _Q01
                x = y = yaw = 0.0
                for dx, dy, dyaw in rel:
                    c, s = np.cos(yaw), np.sin(yaw)
                    x += c * dx - s * dy
                    y += s * dx + c * dy
                    yaw += dyaw
                y_13 = y;
                x_13 = x
                if y_13 > args.thresh:
                    subdir = "left"
                elif y_13 < -args.thresh:
                    subdir = "right"
                else:
                    subdir = "straight" if x_13 > args.stop_thresh else "stop"
            out_dir = osp.join(args.output_dir, subdir if subdir is not None else "unknown")
            os.makedirs(out_dir, exist_ok=True)
            save_path = osp.join(out_dir, f"{i + 1:05d}.jpg")
        else:
            save_path = osp.join(args.output_dir, f"{i + 1:05d}.jpg")

        o_t1_forced = denorm_img(recons_forced) if recons_forced is not None else None
        visualize(o_t, o_t1_gt, o_t1_pred, o_t1_forced, vq_codes, forced_codes, save_path)
        print(f"[{i + 1}] Saved to {save_path}")

        # 检查 csv 中该 token 的 score 是否为 0，如果是则复制一份到 fail_case_{token}.jpg
        if is_fail:
            fail_path = osp.join(args.output_dir, "fail_case", f"{token_hex}.jpg")
            try:
                visualize(o_t, o_t1_gt, o_t1_pred, o_t1_forced, vq_codes, forced_codes, fail_path)
            except Exception as e_vis:
                print(f"[WARN] Failed to write fail_case image for {token_hex}: {e_vis}")


if __name__ == "__main__":
    main()
