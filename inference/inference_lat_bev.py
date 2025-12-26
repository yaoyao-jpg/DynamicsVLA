import os
import os.path as osp
import argparse
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tqdm.auto import tqdm

import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.append(os.path.join(REPO_ROOT, "reference", "Emu3"))
sys.path.append(REPO_ROOT)

from emu3.mllm import Emu3Tokenizer  # noqa: E402
from emu3.mllm.modeling_emu3 import Emu3LatentActionTokenizer_bev_based  # noqa: E402
from train.driving_datasets import Emu3Driving_LatentActionTokenizer_bev_Dataset  # noqa: E402
from types import SimpleNamespace
from torch.utils.data import DataLoader

import warnings
warnings.filterwarnings("ignore")


@torch.no_grad()
def infer_one(model: Emu3LatentActionTokenizer_bev_based,
              sample: dict,
              device: torch.device,
              forced_vq_codes: Optional[list] = None):
    model.eval()
    bev_cur_map = sample["bev_cur_map"].unsqueeze(0).to(device)  # [1,H,W]
    bev_fut_map = sample["bev_fut_map"].unsqueeze(0).to(device)  # [1,H,W]

    # Convert BEV maps to one-hot
    cur_one_hot = model._one_hot(bev_cur_map)
    fut_one_hot = model._one_hot(bev_fut_map)

    # Encoder
    cur_tokens_enc, H_p, W_p = model._patchify(cur_one_hot, model.encoder_patch_embed)
    fut_tokens_enc, H2, W2 = model._patchify(fut_one_hot, model.encoder_patch_embed)
    assert H_p == H2 and W_p == W2, "Encoder patch grids mismatch"
    B, L, D = cur_tokens_enc.shape

    queries = model.encoder_queries.unsqueeze(0).expand(B, -1, -1)
    enc_in = torch.cat([cur_tokens_enc, fut_tokens_enc, queries], dim=1)  # [B,2L+Q,D]
    enc_out = model._run_transformer(enc_in, model.encoder_layers)
    q_start = 2 * L
    q_end = q_start + model.num_latent_tokens
    enc_q = enc_out[:, q_start:q_end, :]

    # VQ bottleneck
    z = model.vq_down_resampler(enc_q)
    z_q, indices, _ = model.vector_quantizer(z)  # [B,Q,C_vq], [B,Q]
    z_up = model.vq_up_resampler(z_q)

    # Decoder
    cur_tokens_dec, Hd_p, Wd_p = model._patchify(cur_one_hot, model.decoder_patch_embed)
    assert Hd_p == H_p and Wd_p == W_p, "Decoder patch grids mismatch"

    pooled = model.decoder_query_pool(z_up.reshape(B, -1))
    add_feat = pooled.unsqueeze(1).expand(B, L, D)
    dec_in = cur_tokens_dec + add_feat
    dec_out = model._run_transformer(dec_in, model.decoder_layers)
    feat_2d = dec_out.transpose(1, 2).reshape(B, D, H_p, W_p)
    bev_logits = model.pixel_decoder(feat_2d)
    bev_pred = bev_logits.argmax(dim=1).squeeze(0).cpu()

    # Optional forced codes
    bev_forced = None
    if forced_vq_codes is not None:
        codes = torch.tensor(forced_vq_codes, dtype=torch.long, device=device)
        if codes.ndim == 1:
            codes = codes.view(1, -1)
        Q = model.num_latent_tokens
        if codes.shape[1] != Q:
            raise ValueError(f"--force_vq_codes length {codes.shape[1]} != num_latent_tokens {Q}")
        z_forced = model.vector_quantizer.get_codebook_entry(codes)
        z_up_forced = model.vq_up_resampler(z_forced)
        pooled_f = model.decoder_query_pool(z_up_forced.reshape(B, -1))
        add_feat_f = pooled_f.unsqueeze(1).expand(B, L, D)
        dec_in_f = cur_tokens_dec + add_feat_f
        dec_out_f = model._run_transformer(dec_in_f, model.decoder_layers)
        feat_2d_f = dec_out_f.transpose(1, 2).reshape(B, D, H_p, W_p)
        bev_logits_f = model.pixel_decoder(feat_2d_f)
        bev_forced = bev_logits_f.argmax(dim=1).squeeze(0).cpu()

    return bev_pred, indices.squeeze(0).cpu(), bev_forced


def visualize_bev(bev_t: np.ndarray, bev_t1_gt: np.ndarray, bev_t1_pred: np.ndarray,
                  bev_t1_forced: Optional[np.ndarray], pred_codes: list,
                  forced_codes: Optional[list], save_path: str, num_classes: int = 7):
    # Custom palette for BEV semantics (0 background + 1..6 classes)
    palette = [
        (0.1, 0.1, 0.1),      # 0 background (dark gray)
        (0.31, 0.78, 0.47),   # 1 road (greenish)
        (0.55, 0.55, 0.90),   # 2 walkways (lavender)
        (0.98, 0.74, 0.18),   # 3 centerline (orange/yellow)
        (0.75, 0.29, 0.54),   # 4 static_objects (magenta-ish)
        (0.18, 0.47, 0.85),   # 5 vehicles (blue)
        (0.87, 0.35, 0.19),   # 6 pedestrians (red/orange)
    ]
    cmap = plt.matplotlib.colors.ListedColormap(palette[:num_classes])
    norm = plt.matplotlib.colors.BoundaryNorm(boundaries=list(range(num_classes + 1)), ncolors=num_classes)

    # 先上下翻转
    bev_t = np.flipud(bev_t)
    bev_t1_gt = np.flipud(bev_t1_gt)
    bev_t1_pred = np.flipud(bev_t1_pred)
    bev_t1_forced = np.flipud(bev_t1_forced) if bev_t1_forced is not None else None

    # 再左右翻转
    bev_t = np.fliplr(bev_t)
    bev_t1_gt = np.fliplr(bev_t1_gt)
    bev_t1_pred = np.fliplr(bev_t1_pred)
    bev_t1_forced = np.fliplr(bev_t1_forced) if bev_t1_forced is not None else None

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.10, wspace=0.03, hspace=0.08)

    if bev_t1_forced is None:
        axes[0, 0].imshow(bev_t, cmap=cmap, norm=norm)
        axes[0, 0].set_title("BEV_t", pad=2)
        axes[0, 0].axis('off')

        axes[0, 1].imshow(bev_t1_gt, cmap=cmap, norm=norm)
        axes[0, 1].set_title("BEV_{t+1} (GT)", pad=2)
        axes[0, 1].axis('off')

        axes[1, 0].imshow(bev_t, cmap=cmap, norm=norm)
        axes[1, 0].set_title("BEV_t", pad=2)
        axes[1, 0].axis('off')

        axes[1, 1].imshow(bev_t1_pred, cmap=cmap, norm=norm)
        axes[1, 1].set_title("BEV_{t+1} (Inference)", pad=2)
        axes[1, 1].axis('off')
    else:
        axes[0, 0].imshow(bev_t, cmap=cmap, norm=norm)
        axes[0, 0].set_title("BEV_t", pad=2)
        axes[0, 0].axis('off')

        axes[1, 0].imshow(bev_t1_gt, cmap=cmap, norm=norm)
        axes[1, 0].set_title("BEV_{t+1} (GT)", pad=2)
        axes[1, 0].axis('off')

        axes[0, 1].imshow(bev_t1_pred, cmap=cmap, norm=norm)
        axes[0, 1].set_title("BEV_{t+1} (Inference)", pad=2)
        axes[0, 1].axis('off')

        axes[1, 1].imshow(bev_t1_forced, cmap=cmap, norm=norm)
        axes[1, 1].set_title("BEV_{t+1} (Forced VQ)", pad=2)
        axes[1, 1].axis('off')

    def add_bottom_center_marker(ax, width=0.14, height=0.02, y=-0.04):
        """
        在每个子图下方正中间画一个小矩形（axes 坐标系）。
        width/height/y 都是相对于子图宽高的比例。
        """
        x = 0.5 - width / 2.0
        rect = Rectangle(
            (x, y), width, height,
            transform=ax.transAxes,
            clip_on=False,
            facecolor='crimson',
            edgecolor='none'
        )
        ax.add_patch(rect)

    # 在四个 BEV 子图下面各画一个小矩形
    for ax in axes.ravel():
        add_bottom_center_marker(ax, width=0.05, height=0.08, y=-0.00)

    pred_str = ", ".join(str(int(c)) for c in pred_codes)
    if forced_codes is not None:
        forced_str = ", ".join(str(int(c)) for c in forced_codes)
        footer = f"Pred VQ: [{pred_str}]  |  Forced VQ: [{forced_str}]"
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
        bev_root=args.bev_root,
        bev_future_offset=args.bev_future_offset,
        bev_num_classes=args.bev_num_classes,
    )
    ds = Emu3Driving_LatentActionTokenizer_bev_Dataset(data_args, tokenizer=tokenizer, is_train=False)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="Path to the trained BEV model directory")
    parser.add_argument("--test_data_pkl", type=str, required=True, help="Pickle file for BEV test dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for visualizations")
    parser.add_argument("--device", type=str, default="cuda:7")
    parser.add_argument("--cur_idx", type=int, default=3)
    parser.add_argument("--bev_root", type=str, required=True, help="Root directory containing BEV .npy files")
    parser.add_argument("--bev_future_offset", type=int, default=2, help="Future offset for BEV target frame")
    parser.add_argument("--bev_num_classes", type=int, default=7, help="Number of BEV classes")
    parser.add_argument("--force_vq_codes", type=str, default=None, help="Comma-separated list of VQ indices (length == num_latent_tokens)")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    # Load tokenizer (used by dataset constructor)
    tok = Emu3Tokenizer.from_pretrained(args.model_dir, use_fast=False)

    # Load model
    model = Emu3LatentActionTokenizer_bev_based.from_pretrained(args.model_dir)
    model.to(device).eval()

    # Dataset/loader
    dataset = build_dataset(args, tok)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    os.makedirs(args.output_dir, exist_ok=True)

    forced_codes = None
    if args.force_vq_codes is not None and len(args.force_vq_codes.strip()) > 0:
        forced_codes = [int(x) for x in args.force_vq_codes.split(',') if x.strip() != '']

    total = len(dataset)
    for i, batch in enumerate(tqdm(loader, total=total, desc="Save", unit="bev")):
        sample = {k: (v[0] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        bev_pred, indices, bev_forced = infer_one(model, sample, device, forced_codes)
        vq_codes = indices.detach().cpu().tolist()

        bev_cur = sample["bev_cur_map"].cpu().numpy()
        bev_fut = sample["bev_fut_map"].cpu().numpy()

        save_path = osp.join(args.output_dir, f"{i+1:05d}_BEV.jpg")
        visualize_bev(
            bev_cur,
            bev_fut,
            bev_pred.numpy(),
            bev_forced.numpy() if bev_forced is not None else None,
            vq_codes,
            forced_codes,
            save_path,
            num_classes=args.bev_num_classes,
        )
        print(f"[{i+1}] Saved to {save_path}")


if __name__ == "__main__":
    main()
