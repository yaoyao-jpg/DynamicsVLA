# DynVLA-Qwen: Qwen2.5-VL Branch for Action Reasoning in Autonomous Driving

<div align="center">

**Shuyao Shang\*, Bing Zhan\*, Yunfei Yan, Yuqi Wang, Yingyan Li, Yasong An,  
Xiaoman Wang, Jierui Liu, Lu Hou, Lue Fan†, Zhaoxiang Zhang†, Tieniu Tan**

</div>

---

This branch contains the **Qwen2.5-VL implementation** of DynVLA for NavSim policy learning. Compared with the Emu-based version, this branch keeps the policy stages centered on:

- **SFT** for supervised policy training
- **GRPO** for reward-driven policy fine-tuning

The current codebase assumes the latent-augmented NavSim pickle files are already prepared and focuses on the two downstream policy stages.

- 🌐 **Project Page:** https://yaoyao-jpg.github.io/dynvla/
- 📄 **arXiv:** https://arxiv.org/abs/2603.11041

---

## Installation

Run the commands below from the repository root.

### 1. Install CUDA 12.4
If CUDA 12.4 is already installed on your machine, you can skip this step.

```bash
wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda_12.4.0_550.54.14_linux.run
bash cuda_12.4.0_550.54.14_linux.run --silent --toolkit

export CUDA_HOME=/usr/local/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

### 2. Create the conda environment

```bash
conda create -n dynvla_qwen python=3.10 -y
conda activate dynvla_qwen
```

### 3. Install PyTorch

```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install Python dependencies

Install the repo dependencies and make sure your environment uses a `transformers` version that supports `Qwen2.5-VL`.

```bash
pip install -r requirements.txt
pip install -U transformers
pip install trl deepspeed hydra-core omegaconf pandas
```

### 5. Install NAVSIM v1.1

This repository vendors NAVSIM under `inference/navsim/navsim`.

```bash
pip install -e inference/navsim/navsim
```

## Data Preparation

Download the training assets from the ModelScope dataset repository `ShuyaoShang/DynVLA_Training_Data`:

https://www.modelscope.cn/datasets/ShuyaoShang/DynVLA_Training_Data

This Qwen branch does **not** regenerate latent pickles. Instead, it expects the processed NavSim pickle files used by SFT and GRPO to already exist.

By default, the current bash scripts contain absolute paths at the top of each file. Before running training or inference, update those paths to match your local machine. We recommend organizing the data with the following layout:

```bash
CODE_DIR=/the/path/to/dyn_qwen
DATA_DIR=/the/path/to/dyn_qwen
PRETRAINED_ROOT=${DATA_DIR}/pretrained_models
LOG_ROOT=${CODE_DIR}/logs
```

Recommended runtime layout:

```text
/the/path/to/dyn_qwen
├── data
│   ├── navsim
│   │   ├── BEV_maps
│   │   ├── metric_cache
│   │   │   ├── train
│   │   │   └── test
│   │   ├── processed_data
│   │   │   └── meta
│   │   └── sensor_blobs
│   │       └── test
│   └── nuplan
│       └── images
├── pretrained_models
│   ├── Qwen2.5-VL-7B-Instruct
│   └── fast
└── logs
    ├── qwen25vl_7b_lat
    └── qwen25vl_fast_7b_lat_grpo
```

The main files used by this branch are:

- `data/navsim/processed_data/meta/navsim_emu_vla_256_144_trainval_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl`
- `data/navsim/processed_data/meta/navsim_emu_vla_256_144_test_pre_1s_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl`
- `configs/normalizer_navsim_trainval/norm_stats.json`
- `pretrained_models/Qwen2.5-VL-7B-Instruct`
- `pretrained_models/fast`

Directory-to-file mapping:

- `data/navsim/processed_data/meta`: NavSim training and test pickle files used by SFT and GRPO.
- `data/navsim/BEV_maps`: BEV labels consumed by the Qwen data pipeline.
- `data/navsim/sensor_blobs/test`: raw front-camera images used during test-time inference.
- `data/navsim/metric_cache/train`: metric cache used by GRPO reward computation.
- `data/navsim/metric_cache/test`: metric cache used by NavSim evaluation.
- `data/nuplan/images`: raw images used by training and some inference settings.
- `pretrained_models/Qwen2.5-VL-7B-Instruct`: base Qwen2.5-VL checkpoint used to initialize SFT.
- `pretrained_models/fast`: FAST action tokenizer used by SFT, GRPO, and inference.

### Prepare NAVSIM metric cache

Following the official NAVSIM workflow, we recommend storing the caches under:

```bash
/the/path/to/dyn_qwen/data/navsim/metric_cache
```

You can generate the caches with the vendored NAVSIM devkit in this repository:

```bash
export NAVSIM_DEVKIT_ROOT=/the/path/to/dyn_qwen/inference/navsim/navsim
export OPENSCENE_DATA_ROOT=/the/path/to/dyn_qwen/data/navsim
export NUPLAN_MAPS_ROOT=/the/path/to/dyn_qwen/data/navsim/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0

mkdir -p /the/path/to/dyn_qwen/data/navsim/metric_cache/train
mkdir -p /the/path/to/dyn_qwen/data/navsim/metric_cache/test

python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_metric_caching.py \
  train_test_split=navtrain \
  cache.cache_path=/the/path/to/dyn_qwen/data/navsim/metric_cache/train

python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_metric_caching.py \
  train_test_split=navtest \
  cache.cache_path=/the/path/to/dyn_qwen/data/navsim/metric_cache/test
```

These cache locations match the defaults in `scripts/grpo_train.sh`, `scripts/sft_test.sh`, and `scripts/grpo_test.sh`.

## NavSim Training Pipeline

This branch keeps the downstream policy workflow in two stages:

1. Stage 1 performs supervised policy training with Qwen2.5-VL.
2. Stage 2 performs GRPO fine-tuning on top of the SFT checkpoint.

Reference hardware used in our experiments:

- SFT was trained on `8 x 48GB` NVIDIA L20 GPUs.
- GRPO was trained on `8 x 140GB` NVIDIA H800 GPUs.

Unlike the Emu branch, this repository does **not** include the latent-token generation stage. The SFT and GRPO stages both assume the latent-augmented NavSim pickle is already available.

### Stage 1: SFT / base policy training

```bash
bash scripts/sft_train.sh
bash scripts/sft_infer.sh
bash scripts/sft_test.sh
```

What these scripts do:

1. Initialize from `pretrained_models/Qwen2.5-VL-3B-Instruct` and use `pretrained_models/fast` as the FAST action tokenizer.
2. Train the SFT policy with `train/train_qwen_vla.py`.
3. Save the SFT checkpoint to `logs/qwen25vl_3b_lat`.
4. Run inference with `inference/qwen/navsim/infer_qwen_vla_2va_bev_lat_query.py`, writing predictions to `logs/qwen25vl_3b_lat/json_output`.
5. Run NavSim metric evaluation with `scripts/sft_test.sh`.

### Stage 2: GRPO fine-tuning

```bash
bash scripts/grpo_train.sh
bash scripts/grpo_infer.sh
bash scripts/grpo_test.sh
```

What these scripts do:

1. Load an SFT checkpoint as the GRPO initialization model.
2. Run GRPO training with `train/train_qwen_vla_grpo.py`.
3. Save the GRPO checkpoint to `logs/qwen25vl_fast_3b_lat_grpo`.
4. Run inference with `inference/qwen/navsim/infer_qwen_vla_2va_bev_lat_query.py`, writing predictions to `logs/qwen25vl_fast_3b_lat_grpo/infer_checkpoint-*`.
5. Run NavSim metric evaluation with `scripts/grpo_test.sh`.

Before launching Stage 2, make sure the following paths at the top of `scripts/grpo_train.sh` point to your actual SFT artifacts:

- `MODEL_PATH`: the SFT checkpoint to continue from
- `REFERENCE_CONFIG_PATH`: the `config.json` associated with the SFT checkpoint

If your GPUs do not have enough memory for GRPO, reduce `PER_DEVICE_TRAIN_BATCH_SIZE`, `GRAD_ACCUM_STEPS`, or `NUM_GENERATIONS` in `scripts/grpo_train.sh`.

## Notes

- This branch starts from the policy stages and assumes the latent-augmented NavSim pickle is already prepared.
- The custom Qwen2.5-VL model code used by training and inference lives in `reference/Qwen2.5-VL/model`.
- The main training entrypoints are `train/train_qwen_vla.py` and `train/train_qwen_vla_grpo.py`.
- The main workflow scripts are split into `train`, `infer`, and `test` files under `scripts/`.
- Most dataset, checkpoint, cache, and output paths are configured at the top of each bash script.
- Use an official `transformers` installation that supports `Qwen2.5-VL`.

## Code Structure

```text
dyn_qwen
├── configs      # normalization stats and config files
├── inference    # NavSim inference and evaluation helpers
├── reference    # Qwen2.5-VL reference code and local model extension
├── scripts      # SFT and GRPO train / infer / test scripts
├── train        # Qwen SFT and GRPO training entrypoints
├── requirements.txt
└── README.md
```

## Citation

If you find this work useful, please consider citing:

```bibtex
@article{shang2026dynvla,
  title={DynVLA: Learning World Dynamics for Action Reasoning in Autonomous Driving},
  author={Shang, Shuyao and Zhan, Bing and Yan, Yunfei and Wang, Yuqi and Li, Yingyan and An, Yasong and Wang, Xiaoman and Liu, Jierui and Hou, Lu and Fan, Lue and Zhang, Zhaoxiang and Tan, Tieniu},
  journal={arXiv preprint arXiv:2603.11041},
  year={2026}
}
```
