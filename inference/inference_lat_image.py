import os
import os.path as osp
import argparse
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm.auto import tqdm

# repo paths
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
sys.path.append(os.path.join(REPO_ROOT, "reference", "Emu3"))
sys.path.append(REPO_ROOT)

from emu3.mllm import Emu3Tokenizer, Emu3Config  # noqa: E402
from emu3.mllm.modeling_emu3 import Emu3LatentActionTokenizer_raw_image_based  # noqa: E402
from train.driving_datasets import Emu3Driving_LatentActionTokenizer_raw_image_Dataset  # noqa: E402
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
def infer_one(model: Emu3LatentActionTokenizer_raw_image_based,
              sample: dict,
              device: torch.device,
              forced_vq_codes: Optional[list] = None):
    model.eval()
    # Move inputs
    img_cur_raw = sample["img_cur_raw"].unsqueeze(0).to(device)   # [1,C,H,W]
    img_fut_raw = sample["img_fut_raw"].unsqueeze(0).to(device)   # [1,C,H,W]
    bev_cur_map = sample.get("bev_cur_map")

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
    bev_pred = None
    bev_forced = None
    if forced_vq_codes is not None:
        codes = torch.tensor(forced_vq_codes, dtype=torch.long, device=device)
        if codes.ndim == 1:
            codes = codes.view(1, -1)
        Q = model.num_latent_tokens
        if codes.shape[1] != Q:
            raise ValueError(f"--force_vq_codes length {codes.shape[1]} != num_latent_tokens {Q}")
        z_forced = model.vector_quantizer.get_codebook_entry(codes)      # [1,Q,C_vq]
        z_up_forced = model.vq_up_resampler(z_forced)                    # [1,Q,D]
        pooled_f = model.decoder_query_pool(z_up_forced.reshape(B, -1))  # [B,D]
        add_feat_f = pooled_f.unsqueeze(1).expand(B, L, D)
        dec_in_f = cur_tokens_dec + add_feat_f
        dec_seq_f = dec_in_f
        dec_out_f = model._run_transformer(dec_seq_f, model.decoder_layers)
        feat_2d_f = dec_out_f.transpose(1, 2).reshape(B, D, H_p, W_p)
        recons_forced = model.pixel_decoder(feat_2d_f)
        if bev_cur_map is not None and getattr(model, "bev_aux_head", None) is not None:
            bev_cur_t = bev_cur_map.unsqueeze(0).to(device)
            bev_logits_f, _ = model.bev_aux_head(bev_cur_t, z_forced, None)
            bev_forced = bev_logits_f.argmax(dim=1).squeeze(0).cpu()

    if bev_cur_map is not None and getattr(model, "bev_aux_head", None) is not None:
        bev_cur_t = bev_cur_map.unsqueeze(0).to(device)
        bev_logits, _ = model.bev_aux_head(bev_cur_t, z_q, None)
        bev_pred = bev_logits.argmax(dim=1).squeeze(0).cpu()

    return (
        recons_pred.squeeze(0),
        indices.squeeze(0),
        (None if recons_forced is None else recons_forced.squeeze(0)),
        bev_pred,
        bev_forced,
    )


def visualize(o_t: np.ndarray, o_t1_gt: np.ndarray, o_t1_pred: np.ndarray,
              o_t1_forced: Optional[np.ndarray], pred_codes: list,
              forced_codes: Optional[list], save_path: str):
    # If no forced codes, keep the original layout:
    # TL=O_t, TR=O_{t+1}(GT), BL=O_t, BR=O_{t+1}(Inference)
    # If forced codes provided, use new layout:
    # TL=O_t, BL=O_{t+1}(GT), TR=O_{t+1}(Inference), BR=O_{t+1}(Forced VQ)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.10, wspace=0.03, hspace=0.08)

    if o_t1_forced is None:
        # Original layout
        axes[0, 0].imshow(o_t)
        axes[0, 0].set_title("O_t", pad=2)
        axes[0, 0].axis('off')

        axes[0, 1].imshow(o_t1_gt)
        axes[0, 1].set_title("O_{t+1} (GT)", pad=2)
        axes[0, 1].axis('off')

        axes[1, 0].imshow(o_t)
        axes[1, 0].set_title("O_t", pad=2)
        axes[1, 0].axis('off')

        axes[1, 1].imshow(o_t1_pred)
        axes[1, 1].set_title("O_{t+1} (Inference)", pad=2)
        axes[1, 1].axis('off')
    else:
        # New layout with forced VQ comparison
        axes[0, 0].imshow(o_t)
        axes[0, 0].set_title("O_t", pad=2)
        axes[0, 0].axis('off')

        axes[1, 0].imshow(o_t1_gt)
        axes[1, 0].set_title("O_{t+1} (GT)", pad=2)
        axes[1, 0].axis('off')

        axes[0, 1].imshow(o_t1_pred)
        axes[0, 1].set_title("O_{t+1} (Inference)", pad=2)
        axes[0, 1].axis('off')

        axes[1, 1].imshow(o_t1_forced)
        axes[1, 1].set_title("O_{t+1} (Forced VQ)", pad=2)
        axes[1, 1].axis('off')

    # Show VQ codes at the bottom (compact bottom margin)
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
        add_bottom_center_marker(ax, width=0.05, height=0.02, y=-0.00)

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
        bev_root=args.bev_root if args.use_bev else None,
        bev_future_offset=args.bev_future_offset,
        bev_num_classes=args.bev_num_classes,
    )
    ds = Emu3Driving_LatentActionTokenizer_raw_image_Dataset(data_args, tokenizer=tokenizer, is_train=False)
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
    parser.add_argument("--force_vq_codes", type=str, default=None, help="Comma-separated list of VQ indices (length == num_latent_tokens) to force in decoding")
    parser.add_argument("--test_performance", action="store_true", help="If set, compute PSNR/SSIM over dataset instead of saving images")
    parser.add_argument("--use_bev", action="store_true", help="Enable BEV inputs/outputs for aux BEV visualization")
    parser.add_argument("--bev_model_config_path", type=str, default=None, help="Path to BEV model config (for aux BEV visualization)")
    parser.add_argument("--bev_root", type=str, default=None, help="Root directory containing BEV .npy files")
    parser.add_argument("--bev_future_offset", type=int, default=2, help="Future offset for BEV target frame")
    parser.add_argument("--bev_num_classes", type=int, default=7, help="Number of BEV classes")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    # Load tokenizer (just to satisfy dataset constructor)
    tok = Emu3Tokenizer.from_pretrained(args.model_dir, use_fast=False)
    bev_model_config = Emu3Config.from_pretrained(args.bev_model_config_path)

    # Load model
    model = Emu3LatentActionTokenizer_raw_image_based.from_pretrained(args.model_dir, is_eval=True, bev_aux_config=bev_model_config)
    model.to(device).eval()

    # Dataset/loader
    dataset = build_dataset(args, tok)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    if args.test_performance:
        # Mutually exclusive: cannot specify forced VQ codes when testing performance
        assert not (args.force_vq_codes and len(args.force_vq_codes.strip()) > 0), "--force_vq_codes and --test_performance cannot be used together."

        # Evaluate PSNR/SSIM over the dataset (with progress bar)
        total = len(dataset)
        psnr_sum = 0.0
        ssim_sum = 0.0
        n = 0

        forced_codes = None  # disabled in performance mode

        for i, batch in enumerate(tqdm(loader, total=total, desc="Eval", unit="img")):
            sample = {k: (v[0] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            recons, indices, _, _, _ = infer_one(model, sample, device, forced_codes)

            # Denorm
            o_t1_gt = denorm_img(sample["img_fut_raw"])  # [H,W,3]
            o_t1_pred = denorm_img(recons)

            # Metrics
            psnr_pred = psnr(o_t1_gt, o_t1_pred, data_range=1.0)
            ssim_pred = ssim(o_t1_gt, o_t1_pred, data_range=1.0, channel_axis=2)
            psnr_sum += float(psnr_pred)
            ssim_sum += float(ssim_pred)
            n += 1

        print("=== Performance (PSNR/SSIM) ===")
        print(f"Samples: {n}")
        print(f"Avg PSNR(pred) = {psnr_sum / max(1,n):.3f}, Avg SSIM(pred) = {ssim_sum / max(1,n):.4f}")

    else:
        os.makedirs(args.output_dir, exist_ok=True)
        total = len(dataset)
        for i, batch in enumerate(tqdm(loader, total=total, desc="Save", unit="img")):
            # Remove batch dim for dict entries
            sample = {k: (v[0] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            forced_codes = None
            if args.force_vq_codes is not None and len(args.force_vq_codes.strip()) > 0:
                forced_codes = [int(x) for x in args.force_vq_codes.split(',') if x.strip() != '']

            recons, indices, recons_forced, bev_pred, bev_forced = infer_one(model, sample, device, forced_codes)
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
                    y_13 = y; x_13 = x
                    if y_13 > args.thresh:
                        subdir = "left"
                    elif y_13 < -args.thresh:
                        subdir = "right"
                    else:
                        subdir = "straight" if x_13 > args.stop_thresh else "stop"
                out_dir = osp.join(args.output_dir, subdir if subdir is not None else "unknown")
                os.makedirs(out_dir, exist_ok=True)
                save_path = osp.join(out_dir, f"{i+1:05d}.jpg")
            else:
                save_path = osp.join(args.output_dir, f"{i+1:05d}.jpg")

            o_t1_forced = denorm_img(recons_forced) if recons_forced is not None else None
            visualize(o_t, o_t1_gt, o_t1_pred, o_t1_forced, vq_codes, forced_codes, save_path)
            if args.use_bev and "bev_cur_map" in sample and "bev_fut_map" in sample and bev_pred is not None:
                bev_cur = sample["bev_cur_map"].cpu().numpy()
                bev_fut = sample["bev_fut_map"].cpu().numpy()
                bev_pred_np = bev_pred.numpy()
                bev_forced_np = bev_forced.numpy() if bev_forced is not None else None
                bev_save_path = save_path.replace(".jpg", "_BEV.jpg")
                visualize_bev(
                    bev_cur,
                    bev_fut,
                    bev_pred_np,
                    bev_forced_np,
                    vq_codes,
                    forced_codes,
                    bev_save_path,
                    num_classes=args.bev_num_classes,
                )
                print(f"[{i+1}] Saved to {save_path} and {bev_save_path}")
            else:
                print(f"[{i+1}] Saved to {save_path}")


if __name__ == "__main__":
    main()
