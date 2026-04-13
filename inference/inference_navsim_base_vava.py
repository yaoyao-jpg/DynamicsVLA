import os, sys, yaml, json, pickle, argparse
import torch
import torch.distributed as dist
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import GenerationConfig, AutoProcessor, LogitsProcessor


def _parse_root_args():
    default_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project_root", type=str, default=default_project_root)
    parser.add_argument("--data_root", type=str, default=default_project_root)
    return parser.parse_known_args()[0]


_ROOT_ARGS = _parse_root_args()
project_root = _ROOT_ARGS.project_root
data_root = _ROOT_ARGS.data_root


train_dir = os.path.join(project_root, "train")
if train_dir not in sys.path:
    sys.path.insert(0, train_dir)

# Add the 'reference/Emu3' directory for Emu3 models
emu3_path = os.path.join(project_root, "reference", "Emu3")
if emu3_path not in sys.path:
    sys.path.insert(0, emu3_path)

from emu3.mllm import Emu3Config, Emu3Tokenizer, Emu3ForCausalLM, Emu3Base, Emu3MoEConfig
from emu3.mllm.modeling_emu3 import Emu3Base, Emu3BaseQuery
from train_base import DataArguments
from driving_datasets import Emu3Driving_Navsim_2VA_Dataset, Emu3Driving_Navsim_2VDynA_Query_Dataset


class ActionIDConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        self.allowed_token_ids = allowed_token_ids

    def __call__(self, input_ids, scores):
        mask = torch.zeros_like(scores, dtype=torch.bool)
        if scores.ndim == 2:
            mask[:, self.allowed_token_ids] = True
        else:
            mask[self.allowed_token_ids] = True
        scores[~mask] = -float("inf")
        return scores

class NavsimDynActionGrammarLogitsProcessor(LogitsProcessor):
    """
    Grammar (prompt ends with <bod>):
      dyn_token x expected_dyn_tokens
      <eod>
      <boa>
      action_token (variable length, <= max_action_tokens)
      <eoa>  (model decides when to stop, after min_action_tokens)
    """

    def __init__(
        self,
        *,
        bod_id: int,
        eod_id: int,
        boa_id: int,
        eoa_id: int,
        dyn_start: int,
        dyn_end: int,
        action_start: int,
        action_end: int,
        expected_dyn_tokens: int,
        max_action_tokens: int,
        min_action_tokens: int = 1,
    ):
        self.bod_id = int(bod_id)
        self.eod_id = int(eod_id)
        self.boa_id = int(boa_id)
        self.eoa_id = int(eoa_id)

        self.expected_dyn_tokens = int(expected_dyn_tokens)
        self.max_action_tokens = int(max_action_tokens)
        self.min_action_tokens = int(min_action_tokens)

        self._dyn_ids = torch.arange(int(dyn_start), int(dyn_end) + 1, dtype=torch.long)
        self._act_ids = torch.arange(int(action_start), int(action_end) + 1, dtype=torch.long)

    def _keep_only(self, row_scores: torch.Tensor, allowed: torch.Tensor):
        keep = row_scores.index_select(0, allowed)
        row_scores.fill_(float("-inf"))
        row_scores.index_copy_(0, allowed, keep)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        B = scores.size(0)
        device = scores.device
        dyn_ids = self._dyn_ids.to(device)
        act_ids = self._act_ids.to(device)
        eoa_only = torch.tensor([self.eoa_id], device=device, dtype=torch.long)

        for b in range(B):
            ids = input_ids[b]

            # locate the last <bod>
            bod_pos = (ids == self.bod_id).nonzero(as_tuple=False)
            if bod_pos.numel() == 0:
                # If the prompt does not contain <bod>, do not force-insert it;
                # simply skip applying this constraint.
                continue
            last_bod = int(bod_pos[-1].item())
            after_bod = int(ids.numel() - last_bod - 1)  # tokens generated after <bod>

            # dyn tokens: exactly expected_dyn_tokens
            if after_bod < self.expected_dyn_tokens:
                self._keep_only(scores[b], dyn_ids)
                continue

            # then force <eod>
            if after_bod == self.expected_dyn_tokens:
                self._keep_only(scores[b], torch.tensor([self.eod_id], device=device, dtype=torch.long))
                continue

            # then force <boa>
            if after_bod == self.expected_dyn_tokens + 1:
                self._keep_only(scores[b], torch.tensor([self.boa_id], device=device, dtype=torch.long))
                continue

            # action segment (variable length)
            boa_pos = (ids == self.boa_id).nonzero(as_tuple=False)
            if boa_pos.numel() == 0:
                # still waiting for <boa>
                self._keep_only(scores[b], torch.tensor([self.boa_id], device=device, dtype=torch.long))
                continue

            last_boa = int(boa_pos[-1].item())
            tail = ids[last_boa + 1 :]  # tokens after <boa>

            # already ended -> no constraint
            if (tail == self.eoa_id).any():
                continue

            act_count = int(tail.numel())

            # hard cap -> force <eoa>
            if act_count >= self.max_action_tokens:
                self._keep_only(scores[b], eoa_only)
                continue

            # before min length -> disallow <eoa>
            if act_count < self.min_action_tokens:
                self._keep_only(scores[b], act_ids)
                continue

            # normal: allow action vocab + <eoa>
            allowed = torch.cat([act_ids, eoa_only], dim=0)
            self._keep_only(scores[b], allowed)

        return scores


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emu_hub", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--train_meta_pkl", required=True, type=str)
    parser.add_argument("--project_root", type=str, default=project_root)
    parser.add_argument("--data_root", type=str, default=data_root)
    parser.add_argument("--input_num_frame", type=int, default=1)
    parser.add_argument("--data_type", type=str, default="navsim_vava")
    parser.add_argument("--num_latent_tokens", type=int, default=0)
    parser.add_argument("--use_fut_num", type=int, default=0)
    parser.add_argument("--dyna_latent_size", type=int, default=0)
    return parser.parse_args()


def setup_distributed():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size


def main():
    args = parse_args()

    CONFIG = {
        "emu_hub": args.emu_hub,
        "output_dir": args.output_dir,
        "train_meta_pkl": args.train_meta_pkl,
        "vq_hub": f"{args.data_root}/pretrained_models/Emu3-Stage1",
        "vision_hub": f"{args.data_root}/pretrained_models/Emu3-VisionTokenizer",
        "fast_tokenizer": f"{args.data_root}/pretrained_models/fast",
        "norm_config": f"{args.data_root}/configs/normalizer_navsim_trainval/norm_stats.json",
        "token_yaml": f"{args.data_root}/data/navsim/processed_data/scene_files/scene_filter/navtest.yaml",
    }

    action_predict_frame = 8
    DEBUG = True

    rank, world_size = setup_distributed()
    device = f"cuda:{rank}"

    with open(CONFIG["token_yaml"], "r") as f:
        token_list = yaml.safe_load(f)["tokens"]

    norm_cfg = json.load(open(CONFIG["norm_config"], "r"))
    action_low = torch.tensor(norm_cfg["norm_stats"]["libero"]["q01"]).to(device)
    action_high = torch.tensor(norm_cfg["norm_stats"]["libero"]["q99"]).to(device)

    # Build DataArguments and Dataset (matching training navsim_vava setup)
    data_args = DataArguments(
        data_path=CONFIG["train_meta_pkl"],
        actions=True,
        driving=True,
        use_previous_actions=True,
        actions_format="fast",
        action_tokenizer_path=CONFIG["fast_tokenizer"],
        frames=1,
        action_frames=action_predict_frame,
        cur_frame_idx=3,
        data_type=args.data_type,
        use_flip=False,
        num_latent_tokens=args.num_latent_tokens,
        use_fut_num=args.use_fut_num,
    )

    if data_args.data_type == "navsim_2dyna_query":
        model = (
            Emu3BaseQuery.from_pretrained(
                CONFIG["emu_hub"],
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
            .to(device)
            .eval()
        )
    else:
        model = (
            Emu3Base.from_pretrained(
                CONFIG["emu_hub"],
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=True,
            )
            .to(device)
            .eval()
        )

    tokenizer = Emu3Tokenizer.from_pretrained(CONFIG["vq_hub"], model_max_length=1400, use_fast=False)
    action_tokenizer = AutoProcessor.from_pretrained(
        CONFIG["fast_tokenizer"], trust_remote_code=True
    )

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    last_token_id = tokenizer.pad_token_id - 1
    V = int(action_tokenizer.vocab_size)
    dyna_latent_size = int(args.dyna_latent_size)

    # special ids
    boa_token_id = tokenizer.encode(tokenizer.boa_token)[0]
    bod_token_id = tokenizer.encode(tokenizer.bod_token)[0]
    eod_token_id = tokenizer.encode(tokenizer.eod_token)[0]
    eoa_token_id = tokenizer.encode(tokenizer.eoa_token)[0]

    # Vocab bands, kept consistent with the band logic used during training
    action_start = last_token_id - V + 1
    action_end = last_token_id
    dyn_end = action_start - 1
    dyn_start = dyn_end - dyna_latent_size + 1

    expected_dyn_tokens = int(args.num_latent_tokens * args.use_fut_num)

    if "dyn" in data_args.data_type:
        # Staged grammar constraint: fixed-length dyn tokens + <eod><boa> +
        # variable-length action tokens + <eoa>
        logits_processor = [
            NavsimDynActionGrammarLogitsProcessor(
                bod_id=bod_token_id,
                eod_id=eod_token_id,
                boa_id=boa_token_id,
                eoa_id=eoa_token_id,
                dyn_start=dyn_start,
                dyn_end=dyn_end,
                action_start=action_start,
                action_end=action_end,
                expected_dyn_tokens=expected_dyn_tokens,
                max_action_tokens=15,  # Recommended to stay consistent with training / FAST decoding
                min_action_tokens=2,  # Prevent empty actions; set to 0 if empty actions should be allowed
            )
        ]
    else:
        # Non-dyn case: keep the original simple band constraint
        # (action vocab + <eoa>)
        allowed_token_ids = list(range(action_start, action_end + 1)) + [eoa_token_id]
        logits_processor = [ActionIDConstraintLogitsProcessor(allowed_token_ids)]

    dataset = Emu3Driving_Navsim_2VDynA_Query_Dataset(data_args, tokenizer=tokenizer)

    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=False
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=12,
        pin_memory=True,
        collate_fn=getattr(dataset, "collate_fn", None),
    )

    rank_indices = list(sampler)
    pbar = tqdm(
        zip(dataloader, rank_indices),
        total=len(rank_indices),
        desc=f"Rank {rank}",
        position=rank,
    )

    GENERATION_CONFIG = GenerationConfig(
        pad_token_id=model.config.pad_token_id,
        bos_token_id=model.config.bos_token_id,
        eos_token_id=eoa_token_id,  # <eoa>
        do_sample=False,
    )

    for batch, original_idx in pbar:
        # Move tensors to device
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)

        input_ids = batch["input_ids"]  # [1, L]
        attention_mask = batch["attention_mask"]  # [1, L]

        ids_1d = input_ids[0]
        mask_1d = attention_mask[0]

        # Find boa positions and cut at the second boa (inclusive)
        boa_positions = (ids_1d == boa_token_id).nonzero(as_tuple=False).flatten()
        if boa_positions.numel() != 2:
            raise ValueError

        if "dyn" in data_args.data_type:
            bod_positions = (ids_1d == bod_token_id).nonzero(as_tuple=False).flatten()
            if bod_positions.numel() != 1:
                raise ValueError
            cut_idx = bod_positions[0].item()
        else:
            cut_idx = boa_positions[1].item()

        prompt_ids = ids_1d[: cut_idx + 1].unsqueeze(0)
        prompt_mask = mask_1d[: cut_idx + 1].unsqueeze(0)

        outputs = model.generate(
            prompt_ids,
            GENERATION_CONFIG,
            max_new_tokens=50,
            logits_processor=logits_processor,
            attention_mask=prompt_mask,
            do_sample=False,
        )

        dyn_infer_values = None
        if "dyn" in data_args.data_type:
            generated_tokens = outputs[:, prompt_ids.shape[1] :]
            eod_pos = (generated_tokens[0] == eod_token_id).nonzero(as_tuple=False).flatten()
            boa_pos = (generated_tokens[0] == boa_token_id).nonzero(as_tuple=False).flatten()
            dyn_end = generated_tokens.size(1)
            if eod_pos.numel() > 0:
                dyn_end = eod_pos[0].item()
            elif boa_pos.numel() > 0:
                dyn_end = boa_pos[0].item()

            dyn_token_ids = generated_tokens[0, :dyn_end]
            last_dynamic_token_id = last_token_id - action_tokenizer.vocab_size
            dyn_infer_values = (last_dynamic_token_id - dyn_token_ids).cpu().tolist()

        # Drop the prompt and final eos
        outputs = outputs[:, boa_positions[1].item() + 1 : -1]

        processed_outputs = torch.tensor(last_token_id, device=outputs.device) - outputs
        processed_output_list = processed_outputs.cpu().numpy().tolist()

        action = torch.from_numpy(
            action_tokenizer.decode(
                processed_output_list,
                time_horizon=action_predict_frame,
                action_dim=3,
            )[0]
        ).to(device)

        action_denorm = 0.5 * (action + 1) * (action_high - action_low) + action_low

        token_name = token_list[original_idx]
        output_dict = {"action": action_denorm.cpu().numpy().tolist()}
        if dyn_infer_values is not None:
            output_dict["dynamic_infer"] = dyn_infer_values

        if DEBUG:
            gt_action = batch["action"].squeeze(0)
            gt_action_denorm = (
                0.5 * (gt_action + 1) * (action_high - action_low) + action_low
            )
            output_dict["action_gt_denorm"] = gt_action_denorm.cpu().numpy().tolist()

            action_gt_id = action_tokenizer(gt_action.cpu())
            action_gt_decode = action_tokenizer.decode(
                action_gt_id,
                time_horizon=action_predict_frame,
                action_dim=3,
            )
            action_gt_decode = torch.tensor(action_gt_decode, device=device)[0]
            gt_action_denorm_decode = (
                0.5 * (action_gt_decode + 1) * (action_high - action_low) + action_low
            )
            output_dict["action_gt_denorm_decode"] = (
                gt_action_denorm_decode.cpu().numpy().tolist()
            )

        output_path = os.path.join(CONFIG["output_dir"], f"{token_name}.json")
        with open(output_path, "w") as f:
            json.dump(output_dict, f, indent=4)

        pbar.set_postfix_str(f"Saved {token_name}.json")

    pbar.close()

    dist.barrier()
    if rank == 0:
        print("All processes done.")


if __name__ == "__main__":
    main()
