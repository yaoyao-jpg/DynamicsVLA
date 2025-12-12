import os
import os.path as osp
import argparse
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# repo paths
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.append(os.path.join(REPO_ROOT, "reference", "Emu3"))
sys.path.append(REPO_ROOT)

from emu3.mllm import Emu3Tokenizer  # noqa: E402
from emu3.mllm.modeling_emu3 import Emu3LatentActionTokenizer_raw_video_based  # noqa: E402
from train.driving_datasets import Emu3Driving_LatentActionTokenizer_raw_video_Dataset  # noqa: E402
from types import SimpleNamespace
from torch.utils.data import DataLoader

import warnings
warnings.filterwarnings("ignore")

def denorm_img(img_tensor: torch.Tensor) -> np.ndarray:
    # img_tensor: [C,H,W], in [-1,1]
    x = (img_tensor * 0.5 + 0.5).clamp(0.0, 1.0)
    x = x.detach().cpu().permute(1, 2, 0).numpy()
    return x


@torch.no_grad()
def infer_one(model: Emu3LatentActionTokenizer_raw_video_based,
              sample: dict,
              device: torch.device,
              forced_vq_codes: Optional[list] = None):
    model.eval()
    img_cur_raw = sample["img_cur_raw"].unsqueeze(0).to(device)             # [1,C,H,W]
    img_fut_raw_video = sample["img_fut_raw_video"].unsqueeze(0).to(device) # [1,T,C,H,W]
    B, T, C, H, W = img_fut_raw_video.shape
    Q = model.num_latent_tokens

    # Patchify all frames at once
    frames = torch.cat([img_cur_raw.unsqueeze(1), img_fut_raw_video], dim=1)  # [B, T+1, C, H, W]
    tokens, H_p, W_p = model._patchify(frames.reshape(B * (T + 1), C, H, W), model.encoder_patch_embed)
    tokens = tokens.view(B, T + 1, -1, tokens.shape[-1])  # [B, T+1, L, D]
    L = tokens.shape[2]
    cur_tokens_enc = tokens[:, 0]
    fut_tokens = tokens[:, 1:]  # [B, T, L, D]

    # Build sequences with per-step queries
    cur_q = model.current_encoder_query.unsqueeze(0).expand(B, -1, -1)          # [B,Q,D]
    cur_seq = torch.cat([cur_tokens_enc, cur_q], dim=1)                         # [B,L+Q,D]
    future_q_base = model.future_encoder_query[:T].unsqueeze(0).expand(B, T, Q, -1)
    pos = model.future_pos_embedding.view(1, model.future_T, 1, -1)[: , :T]     # [1,T,1,D]
    future_q = future_q_base + pos                                              # [B,T,Q,D]
    fut_seq = torch.cat([fut_tokens, future_q], dim=2)                          # [B,T,L+Q,D]
    enc_in = torch.cat([cur_seq.unsqueeze(1), fut_seq], dim=1)                  # [B,1+T,L+Q,D]

    # Spatio-temporal encoder
    h = enc_in
    for layer in model.video_encoder_layers:
        h = layer(h)

    # Queries for each future step
    fut_enc = h[:, 1:, :, :]                              # [B,T,L+Q,D]
    fut_queries = fut_enc[:, :, -Q:, :]                   # [B,T,Q,D]

    # VQ bottleneck (flatten batch/time)
    z = model.vq_down_resampler(fut_queries.reshape(B * T, Q, -1))
    z_q, indices, _ = model.vector_quantizer(z)           # z_q: [B*T,Q,C_vq], indices: [B*T,Q]

    # Optional forced codes
    if forced_vq_codes is not None:
        codes = torch.tensor(forced_vq_codes, dtype=torch.long, device=device)
        if codes.numel() != B * T * Q:
            raise ValueError(f"--force_vq_codes expects {B*T*Q} codes (T*Q), got {codes.numel()}")
        codes = codes.view(B * T, Q)
        z_forced = model.vector_quantizer.get_codebook_entry(codes, B=B * T, N=Q)  # [B*T,Q,C_vq]
        z_up = model.vq_up_resampler(z_forced).view(B, T, Q, -1)
        used_forced = True
    else:
        z_up = model.vq_up_resampler(z_q).view(B, T, Q, -1)
        used_forced = False

    # Decoder: concat o_t tokens with per-step z_up
    cur_tokens_dec, Hd_p, Wd_p = model._patchify(img_cur_raw, model.decoder_patch_embed)  # [B,L,D]
    assert Hd_p == H_p and Wd_p == W_p, "Decoder patch grids mismatch."
    dec_tokens = torch.cat([cur_tokens_dec.unsqueeze(1).expand(B, T, L, -1), z_up], dim=2)  # [B,T,L+Q,D]

    dec_in = dec_tokens.reshape(B * T, L + Q, -1)
    dec_out = model._run_transformer(dec_in, model.video_decoder_layers)  # [B*T, L+Q, D]
    dec_out = dec_out.view(B, T, L + Q, -1)
    dec_spatial = dec_out[:, :, :L, :].reshape(B * T, L, -1)
    feat_2d = dec_spatial.transpose(1, 2).reshape(B * T, -1, H_p, W_p)
    recons = model.pixel_decoder(feat_2d).view(B, T, C, H, W)

    return recons.squeeze(0), indices.view(T, Q), used_forced


def visualize(o_t: np.ndarray, fut_gt: np.ndarray, fut_pred: np.ndarray,
              fut_pred_forced: Optional[np.ndarray], pred_codes: np.ndarray,
              forced_codes: Optional[np.ndarray], save_path: str):
    """
    fut_gt/pred/pred_forced: [T,H,W,3]
    Row1: O_t (repeated across T cols)
    Row2: GT future frames
    Row3: Pred future frames (or forced if provided)
    """
    T = fut_gt.shape[0]
    fig, axes = plt.subplots(3, T, figsize=(4 * T, 9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.06, wspace=0.05, hspace=0.15)

    if T == 1:
        axes = np.array([[axes[0]], [axes[1]], [axes[2]]])

    for t in range(T):
        axes[0, t].imshow(o_t)
        axes[0, t].set_title("O_t", pad=2)
        axes[0, t].axis("off")

        axes[1, t].imshow(fut_gt[t])
        axes[1, t].set_title(f"GT t+{t+1}", pad=2)
        axes[1, t].axis("off")

        to_show = fut_pred_forced if fut_pred_forced is not None else fut_pred
        axes[2, t].imshow(to_show[t])
        axes[2, t].set_title(f"Pred t+{t+1}" + (" (forced)" if fut_pred_forced is not None else ""), pad=2)
        axes[2, t].axis("off")

    pred_str = "; ".join(", ".join(str(int(c)) for c in row) for row in pred_codes)
    footer = f"Pred VQ (per step): [{pred_str}]"
    if forced_codes is not None:
        forced_str = "; ".join(", ".join(str(int(c)) for c in row) for row in forced_codes)
        footer += f" | Forced VQ: [{forced_str}]"
    fig.text(0.5, 0.025, footer, ha="center", va="bottom", fontsize=11)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.05)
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
    ds = Emu3Driving_LatentActionTokenizer_raw_video_Dataset(data_args, tokenizer=tokenizer, is_train=False)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="Path to the trained model directory")
    parser.add_argument("--test_data_pkl", type=str, required=True, help="Pickle file for test dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for visualizations")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cur_idx", type=int, default=3)
    parser.add_argument("--split_by_direction", action="store_true", help="Save into left/straight/right subfolders")
    parser.add_argument("--thresh", type=float, default=0.3, help="Threshold for left/right split on y_13")
    parser.add_argument("--stop_thresh", type=float, default=0.05, help="Threshold for stop split on x_13")
    parser.add_argument("--force_vq_codes", type=str, default=None, help="Comma-separated list of VQ indices (length == T*num_latent_tokens) to force in decoding")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    # Load tokenizer (just to satisfy dataset constructor)
    tok = Emu3Tokenizer.from_pretrained(args.model_dir, use_fast=False)

    # Load model
    model = Emu3LatentActionTokenizer_raw_video_based.from_pretrained(args.model_dir)
    model.to(device).eval()

    # Dataset/loader
    dataset = build_dataset(args, tok)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(args.output_dir, exist_ok=True)
    total = len(dataset)
    for i, batch in enumerate(tqdm(loader, total=total, desc="Save", unit="img")):
        sample = {k: (v[0] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        forced_codes = None
        forced_codes_arr = None
        if args.force_vq_codes is not None and len(args.force_vq_codes.strip()) > 0:
            forced_codes = [int(x) for x in args.force_vq_codes.split(',') if x.strip() != '']

        recons, indices, used_forced = infer_one(model, sample, device, forced_codes)
        vq_codes = indices.detach().cpu().numpy()  # [T,Q]

        o_t = denorm_img(sample["img_cur_raw"])  # [H,W,3]
        fut_gt = sample["img_fut_raw_video"].detach().cpu().numpy()  # [T,3,H,W]
        fut_gt = (fut_gt * 0.5 + 0.5).transpose(0, 2, 3, 1).clip(0, 1)

        fut_pred = recons.detach().cpu()
        fut_pred = (fut_pred * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).numpy()

        fut_pred_forced = None
        if used_forced:
            fut_pred_forced = fut_pred
            if forced_codes is not None:
                forced_codes_arr = np.array(forced_codes, dtype=int).reshape(vq_codes.shape)

        if args.split_by_direction:
            fut_action = sample.get("abs_fut_action")
            subdir = None
            if isinstance(fut_action, torch.Tensor):
                fa = fut_action.detach().cpu().numpy()
                y_final = fa[-1][1]
                x_final = fa[-1][0]
                if y_final > args.thresh:
                    subdir = "left"
                elif y_final < -args.thresh:
                    subdir = "right"
                else:
                    subdir = "straight" if x_final > args.stop_thresh else "stop"
            out_dir = osp.join(args.output_dir, subdir if subdir is not None else "unknown")
            os.makedirs(out_dir, exist_ok=True)
            save_path = osp.join(out_dir, f"{i+1:05d}.jpg")
        else:
            save_path = osp.join(args.output_dir, f"{i+1:05d}.jpg")

        visualize(o_t, fut_gt, fut_pred, fut_pred_forced, vq_codes, forced_codes_arr, save_path)
        print(f"[{i+1}] Saved to {save_path}")


if __name__ == "__main__":
    main()
