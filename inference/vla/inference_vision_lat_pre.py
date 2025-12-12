import os
import os.path as osp
import argparse
from typing import List

import numpy as np
import torch
import matplotlib.pyplot as plt

# make local Emu3 importable
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(os.path.dirname(CURRENT_DIR))  # repo root/train sibling
sys.path.append(os.path.join(PARENT_DIR, "reference", "Emu3"))
sys.path.append(PARENT_DIR)  # allow importing train.*

from emu3.mllm import Emu3Tokenizer  # noqa: E402
from emu3.mllm.modeling_emu3 import Emu3LatentActionTokenizer  # noqa: E402
from transformers import AutoModel, AutoImageProcessor, GenerationConfig  # for vision decode
from transformers import LogitsProcessor
from tqdm.auto import tqdm
from train.driving_datasets import Emu3Driving_LatentActionTokenizer_Dataset  # noqa: E402
from types import SimpleNamespace
from torch.utils.data import DataLoader


class VisionIDConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        self.allowed_token_ids = allowed_token_ids

    def __call__(self, input_ids, scores):
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if scores.ndim == 1:
            mask[self.allowed_token_ids] = True
        else:
            mask[:, self.allowed_token_ids] = True
        scores[~mask] = -float("inf")
        return scores


@torch.no_grad()
def infer_one(model: Emu3LatentActionTokenizer,
              tokenizer: Emu3Tokenizer,
              sample: dict,
              device: torch.device):
    # Use tokens from dataset
    img_cur_input_ids = sample["img_cur_input_ids"].unsqueeze(0).to(device)  # [1, L_cur]
    img_fut_input_ids = sample["img_fut_input_ids"].unsqueeze(0).to(device)  # [1, L_fut]
    encoder_input_ids = sample["encoder_input_ids"].unsqueeze(0).to(device)
    encoder_attention_mask = torch.ones_like(encoder_input_ids)

    # Autoregressive decode of the trailing <t> segment using decoder.generate with inputs_embeds
    BOV = int(getattr(model, "bov_token_id", 151854))
    EOV = int(getattr(model, "eov_token_id", 184621))
    Nq = int(getattr(model, "num_latent_tokens"))

    # Build decoder prefix embeds: <img_cur><bod><VQ><eod>
    cur_emb = model.decoder.embed_tokens(img_cur_input_ids)  # [1, CUR, H]
    # Compute latent VQ codes from encoder path for consistency with training
    bod_id = int(getattr(model, "bod_token_id"))
    eod_id = int(getattr(model, "eod_token_id"))

    enc_embeds = model.encoder.embed_tokens(encoder_input_ids)
    B, S, H = enc_embeds.shape
    bod_ids = torch.full((B, 1), bod_id, dtype=torch.long, device=device)
    eod_ids = torch.full((B, 1), eod_id, dtype=torch.long, device=device)
    bod_emb = model.encoder.embed_tokens(bod_ids)
    eod_emb = model.encoder.embed_tokens(eod_ids)
    queries = model.encoder_queries.unsqueeze(0).expand(B, -1, -1)
    enc_inputs = torch.cat([enc_embeds, bod_emb, queries, eod_emb], dim=1)
    add_len = 1 + Nq + 1
    enc_attn = torch.ones(B, S + add_len, device=device, dtype=torch.long)
    bod_idx_enc = S
    eod_idx_enc = bod_idx_enc + 1 + Nq
    dyn_win_enc = torch.tensor([bod_idx_enc, eod_idx_enc], device=device, dtype=torch.long).view(1, 2).expand(B, -1)
    enc_out = model.encoder(
        input_ids=None,
        attention_mask=enc_attn,
        inputs_embeds=enc_inputs,
        dynamic_window=dyn_win_enc,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    h_enc = enc_out.last_hidden_state
    h_q = h_enc[:, bod_idx_enc + 1: eod_idx_enc, :]
    z = model.encoder_proj(h_q)
    z_q, _, enc_indices, _ = model.vq(z)
    vq_indices = enc_indices[0].detach().cpu().tolist()
    lat_emb = model.decoder_proj(z_q)  # [1,Nq,H]

    # Decoder prefix embeds (<img_cur><bod><VQ><eod><header_of_img_fut>)
    bod_emb_dec = model.decoder.embed_tokens(torch.full((1, 1), bod_id, dtype=torch.long, device=device))
    eod_emb_dec = model.decoder.embed_tokens(torch.full((1, 1), eod_id, dtype=torch.long, device=device))

    # Header prefill from img_fut tokens: slice up to first visual token
    BOV = int(getattr(model, "bov_token_id", 151854))
    EOV = int(getattr(model, "eov_token_id", 184621))
    vis_mask_fut = (img_fut_input_ids >= BOV) & (img_fut_input_ids <= EOV)
    first_vis_pos = int(torch.nonzero(vis_mask_fut[0], as_tuple=False)[0, 0].item())
    header_ids = img_fut_input_ids[:, :first_vis_pos]
    header_emb = model.decoder.embed_tokens(header_ids)
    prefix_emb = torch.cat([cur_emb, bod_emb_dec, lat_emb, eod_emb_dec, header_emb], dim=1)  # [1, P, H]

    # Number of visual tokens equals total visual ids count in img_fut
    FUT_len = int(vis_mask_fut.sum().item())
    CUR_len = img_cur_input_ids.size(1)
    bod_idx_dec = CUR_len
    eod_idx_dec = bod_idx_dec + 1 + Nq
    dyn_win_dec = torch.tensor([bod_idx_dec, eod_idx_dec], device=device, dtype=torch.long)

    max_new_tokens = FUT_len
    gen_cfg = GenerationConfig(
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        do_sample=False,
    )
    vision_processor = VisionIDConstraintLogitsProcessor(list(range(BOV, EOV + 1)))
    outputs = model.generate(
        input_ids=None,
        inputs_embeds=prefix_emb,
        max_new_tokens=max_new_tokens,
        generation_config=gen_cfg,
        logits_processor=[vision_processor],
        dynamic_window=dyn_win_dec.view(1, 2),
        do_sample=False,
    )
    gen_ids_total = outputs[0].detach().cpu().tolist()
    # Take the last H*W tokens as the generated visual tokens
    gen_ids = gen_ids_total[-max_new_tokens:]
    codes = (np.array(gen_ids, dtype=np.int64) - BOV).clip(min=0)

    return codes, vq_indices


def decode_grid_to_pil(vision_tokenizer_path: str, grid_codes: np.ndarray, device: torch.device):
    # grid_codes: [H, W], int
    vae = AutoModel.from_pretrained(vision_tokenizer_path, trust_remote_code=True).eval().to(device)
    proc = AutoImageProcessor.from_pretrained(vision_tokenizer_path, trust_remote_code=True)
    codes = torch.from_numpy(grid_codes).to(device).long().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    with torch.no_grad():
        recon = vae.decode(codes)
    recon = recon.view(-1, *recon.shape[2:])
    pil = proc.postprocess(recon)["pixel_values"][0]
    return pil


def make_vis(gt_cur_img, gt_fut_img, recon_fut_img, vq_indices: List[int], save_path: str):
    plt.figure(figsize=(12, 6))
    # top row images
    for i, im in enumerate([gt_cur_img, gt_fut_img, recon_fut_img], start=1):
        plt.subplot(1, 3, i)
        plt.imshow(im)
        title = ["GT o_t", "GT o_t+1", "Reconstructed o_t+1"][i - 1]
        plt.title(title)
        plt.axis("off")
    # bottom caption with N integers
    caption = "Latent VQ codes (N={}): {}".format(len(vq_indices), " ".join(str(int(x)) for x in vq_indices))
    plt.figtext(0.5, 0.02, caption, ha='center', fontsize=10)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(save_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="LAT inference: given V_{t}, V_{t+1} → infer VQ; decode to O_t.")
    parser.add_argument("--emu_hub", type=str, required=True, help="Path to trained LAT checkpoint (dir)")
    parser.add_argument("--test_data_pkl", type=str, required=True, help="Path to dataset pickle")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save visualization")
    parser.add_argument("--vision_tokenizer_path", type=str,
                        default="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/pretrained_models/Emu3-VisionTokenizer")
    parser.add_argument("--cur_idx", type=int, default=3)
    parser.add_argument(
        "--split_by_direction",
        type=lambda s: str(s).lower() in ["1", "true", "t", "yes", "y"],
        default=True,
        help="Whether to save images into left/straight/right folders by cmd (default: true).",
    )
    # Iterate all samples; no single index by default
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load tokenizer and model
    tok = Emu3Tokenizer.from_pretrained(
        "/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/logs/train_nuplan_6va_v0.2_multi_node",
        model_max_length=1500,
        padding_side="right",
        use_fast=False,
    )
    model, info = Emu3LatentActionTokenizer.from_pretrained(args.emu_hub,
                                                            pretrain_vlm_path="/mnt/nvme0n1p1/yingyan.li/repo/VLA_Emu_Huawei/logs/train_nuplan_6va_v0.2_multi_node",
                                                            torch_dtype=torch.bfloat16,
                                                            output_loading_info=True, )
    print("[VQ] Missing keys:", info.get("missing_keys"))
    print("[VQ] Unexpected keys:", info.get("unexpected_keys"))
    print("[VQ] Mismatched sizes:", info.get("mismatched_keys"))
    model.eval().to(device)

    # Build dataset/dataloader (reuse train pipeline)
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
    dataset = Emu3Driving_LatentActionTokenizer_Dataset(data_args, tokenizer=tok)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    os.makedirs(args.output_dir, exist_ok=True)
    total = len(dataset)
    BOV_conf = int(getattr(model, "bov_token_id", 151854))
    EOV_conf = int(getattr(model, "eov_token_id", 184621))
    EOL_ID = 151846
    for idx, batch in enumerate(tqdm(loader, total=total, desc="Infer LAT", unit="img"), start=1):
        # flatten batch dim
        sample = {k: v[0] if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        # Infer VQ codes
        codes_pred, vq_indices = infer_one(model, tok, sample, device)

        # Rebuild GT grids from token ids
        ids_cur = sample["img_cur_input_ids"].cpu().numpy()
        ids_fut = sample["img_fut_input_ids"].cpu().numpy()
        vis_cur = ids_cur[(ids_cur >= BOV_conf) & (ids_cur <= EOV_conf)] - BOV_conf
        vis_fut = ids_fut[(ids_fut >= BOV_conf) & (ids_fut <= EOV_conf)] - BOV_conf
        H_cur = H_fut = 18
        W_cur = int(vis_cur.shape[0] // H_cur)
        W_fut = int(vis_fut.shape[0] // H_fut)
        grid_cur = vis_cur.reshape(H_cur, W_cur)
        grid_fut = vis_fut.reshape(H_fut, W_fut)
        codes_grid = codes_pred.reshape(H_fut, W_fut)

        # Decode to PIL
        gt_cur_img = decode_grid_to_pil(args.vision_tokenizer_path, grid_cur, device)
        gt_fut_img = decode_grid_to_pil(args.vision_tokenizer_path, grid_fut, device)
        recon_fut_img = decode_grid_to_pil(args.vision_tokenizer_path, codes_grid, device)
        y_13 = None

        # Save visualization (optionally split by driving direction)
        if args.split_by_direction:
            use_cmd = False

            if use_cmd:
                cmd_vec = sample.get("cmd", None)
                subdir = None
                if isinstance(cmd_vec, torch.Tensor) and cmd_vec.numel() == 4:
                    cls_idx = int(torch.argmax(cmd_vec).item())
                    if cls_idx == 0:
                        subdir = "left"
                    elif cls_idx == 1:
                        subdir = "straight"
                    elif cls_idx == 2:
                        subdir = "right"
                    else:
                        subdir = None  # unknown -> ignore
                if subdir is None:
                    # Unknown or invalid cmd; skip saving
                    continue
            else:
                fut_action = sample.get("fut_action").cpu().numpy()
                # 固定分位点
                _Q01 = np.array([-0.01789146974507183, -0.19088272509455573, -0.1892357842470911], dtype=np.float64)
                _Q99 = np.array([6.199554522088146, 0.24262804072441968, 0.1804889553518122], dtype=np.float64)
                # 反归一化两步得到 Δx,Δy,Δyaw
                rel = 0.5 * (fut_action + 1.0) * (_Q99 - _Q01) + _Q01  # (2,3)
                # 从 (0,0,0) 开始累计，仅关心 1->3 的 y（第二步结束后的世界系 y）
                x = y = yaw = 0.0
                for dx, dy, dyaw in rel:
                    c, s = np.cos(yaw), np.sin(yaw)  # ego -> world
                    x += c * dx - s * dy
                    y += s * dx + c * dy
                    yaw += dyaw
                y_13 = y  # 第二步结束后的 y（世界系）
                thresh = 0.3  # 阈值
                if y_13 > thresh:
                    subdir = "left"
                elif y_13 < -thresh:
                    subdir = "right"
                else:
                    subdir = "straight"

            out_dir = osp.join(args.output_dir, subdir)
            os.makedirs(out_dir, exist_ok=True)
            save_path = osp.join(out_dir, f"{idx}.jpg")
        else:
            save_path = osp.join(args.output_dir, f"{idx}.jpg")
        make_vis(gt_cur_img, gt_fut_img, recon_fut_img, vq_indices, save_path)
        print(f"[{idx}/{total}], Δy is {y_13}. Saved visualization to {save_path}")


if __name__ == "__main__":
    main()
