# DynVLA: Learning World Dynamics for Action Reasoning in Autonomous Driving (ICML 2026)

<div align="center">

**Shuyao Shang\*, Bing Zhan\*, Yunfei Yan, Yuqi Wang, Yingyan Li, Yasong An,  
Xiaoman Wang, Jierui Liu, Lu Hou, Lue Fan†, Zhaoxiang Zhang†, Tieniu Tan**

</div>

---

DynVLA introduces **Dynamics Chain-of-Thought (Dynamics CoT)** for autonomous driving Vision-Language-Action models, enabling compact and efficient reasoning over future world dynamics before action generation.

This branch provides the Emu3-backbone code. For the Qwen-backbone code, please see the `qwen` branch.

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
conda create -n dyn_vla python=3.10 -y
conda activate dyn_vla
```

### 3. Install PyTorch
```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
```

### 4. Install the remaining dependencies from `environment.yml`
```bash
conda env update -n dyn_vla -f environment.yml
```

### 5. Install NAVSIM v1.1
This repository vendors NAVSIM `v1.1.0` under `inference/navsim/navsim`.

```bash
pip install -e inference/navsim/navsim
```
## Data Preparation

Download the training assets from the ModelScope dataset repository `ShuyaoShang/DynVLA_Training_Data`:

https://www.modelscope.cn/datasets/ShuyaoShang/DynVLA_Training_Data

The files in that repository should be unpacked into the runtime layout expected by this codebase.

By default, all provided scripts assume:

```bash
CODE_DIR=/the/path/to/DynamicsVLA
DATA_DIR=/the/path/to/DynamicsVLA
PRETRAINED_ROOT=${DATA_DIR}/pretrained_models
LOG_ROOT=${CODE_DIR}/logs
```

That means the default open-source layout is:

```text
/the/path/to/DynamicsVLA
├── data
│   ├── navsim
│   │   ├── BEV_maps
│   │   ├── metric_cache
│   │   └── processed_data/meta
│   └── nuplan
│       ├── images
│       └── processed_data/vq_codes_low_res_corrected_merge
├── pretrained_models
│   ├── Emu3-Stage1
│   ├── fast
│   └── train_nuplan_6va_v0.2_multi_node
└── logs
    ├── train_navsim_lat_200k_size_128_num_8_w_bev_reg
    ├── train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query
    └── train_navsim_dyn_grpo
```

If you cloned the ModelScope dataset to a separate location, for example:

```bash
SOURCE_DATA_ROOT=/the/path/to/DynVLA_Training_Data
```

you can reorganize the files with:

```bash
mkdir -p ${DATA_DIR}/data/navsim/processed_data/meta
mkdir -p ${DATA_DIR}/data/navsim
mkdir -p ${DATA_DIR}/data/nuplan/processed_data
mkdir -p ${DATA_DIR}/pretrained_models
mkdir -p ${CODE_DIR}/logs

cp ${SOURCE_DATA_ROOT}/meta/*.pkl ${DATA_DIR}/data/navsim/processed_data/meta/

tar -xzf ${SOURCE_DATA_ROOT}/BEV/BEV_maps.tar.gz -C ${DATA_DIR}/data/navsim
tar -xzf ${SOURCE_DATA_ROOT}/image_vq/vq_codes_low_res_corrected_merge.tar.gz -C ${DATA_DIR}/data/nuplan/processed_data

cat ${SOURCE_DATA_ROOT}/image/nuplan_images_256x144.tar.gz.part-* > ${DATA_DIR}/data/nuplan/nuplan_images_256x144.tar.gz
tar -xzf ${DATA_DIR}/data/nuplan/nuplan_images_256x144.tar.gz -C ${DATA_DIR}/data/nuplan
mv ${DATA_DIR}/data/nuplan/nuplan_images_256x144 ${DATA_DIR}/data/nuplan/images

tar -xzf ${SOURCE_DATA_ROOT}/models/Emu3-Stage1.tar.gz -C ${DATA_DIR}/pretrained_models
tar -xzf ${SOURCE_DATA_ROOT}/models/fast.tar.gz -C ${DATA_DIR}/pretrained_models
tar -xzf ${SOURCE_DATA_ROOT}/models/train_nuplan_6va_v0.2_multi_node.tar.gz -C ${DATA_DIR}/pretrained_models
```

Optional released checkpoints can be unpacked to `logs/` if you want to skip a training stage and only run the downstream stage or inference:

```bash
tar -xzf ${SOURCE_DATA_ROOT}/models/train_navsim_lat_200k_size_128_num_8_w_bev_reg.tar.gz -C ${CODE_DIR}/logs
tar -xzf ${SOURCE_DATA_ROOT}/models/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query.tar.gz -C ${CODE_DIR}/logs
```

Directory-to-file mapping:

- `data/navsim/processed_data/meta`: all released Navsim pickle files, including the stage-1 outputs `navsim_emu_vla_256_144_*_w_navsim_lat_4s_size_128_num_8_w_bev_reg.pkl`.
- `data/navsim/BEV_maps`: BEV labels used by Stage 1 and Stage 2.
- `data/nuplan/images`: raw front-camera images used by Stage 1.
- `data/nuplan/processed_data/vq_codes_low_res_corrected_merge`: VQ codes used by Stage 2.
- `pretrained_models/train_nuplan_6va_v0.2_multi_node`: the released DriveVLA-W0 checkpoint used to initialize Stage 1 and Stage 2 training.
- `pretrained_models/fast`: the FAST action tokenizer used by Stage 2 and Stage 3.
- `pretrained_models/Emu3-Stage1`: the Emu3 tokenizer checkpoint used by Navsim inference/evaluation.

### Prepare NAVSIM metric cache

Following the official NAVSIM v1.1 caching workflow, we recommend storing the metric cache under:

```bash
/the/path/to/DynamicsVLA/data/navsim/metric_cache
```

You can generate the caches with the vendored NAVSIM devkit in this repository:

```bash
export NAVSIM_DEVKIT_ROOT=/the/path/to/DynamicsVLA/inference/navsim/navsim
export OPENSCENE_DATA_ROOT=/the/path/to/DynamicsVLA/data/navsim
export NUPLAN_MAPS_ROOT=/the/path/to/DynamicsVLA/data/navsim/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0

mkdir -p /the/path/to/DynamicsVLA/data/navsim/metric_cache/trainval
mkdir -p /the/path/to/DynamicsVLA/data/navsim/metric_cache/test_cache/metric_cache

python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_metric_caching.py \
  train_test_split=navtrain \
  cache.cache_path=/the/path/to/DynamicsVLA/data/navsim/metric_cache/trainval

python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_metric_caching.py \
  train_test_split=navtest \
  cache.cache_path=/the/path/to/DynamicsVLA/data/navsim/metric_cache/test_cache/metric_cache
```

These default cache locations match `scripts/train_navsim_base.sh` and `scripts/train_navsim_base_grpo.sh`.


## Navsim Training Pipeline

The Navsim workflow is organized into three stages:

1. Stage 1 trains the latent action tokenizer and exports latent-augmented pickles for later stages.
2. Stage 2 performs supervised policy training.
3. Stage 3 performs GRPO fine-tuning on top of the stage-2 checkpoint.

Reference hardware used in our experiments:

- Stage 1 and Stage 2 were trained on `8 x 48GB` NVIDIA L20 GPUs.
- Stage 3 was trained on `8 x 140GB` NVIDIA H800 GPUs.

For the policy stages, the bash scripts are end-to-end workflow scripts: they include training, inference, and Navsim metric evaluation in one file. The LAT stage ends with latent pickle generation, which prepares the inputs used by the next two stages.

### Stage 1: LAT training
```
bash scripts/train_navsim_lat.sh
```

What this script does:

1. Initialize from `pretrained_models/train_nuplan_6va_v0.2_multi_node` (DriveVLA-W0) and train the LAT model with `train/train_lat.py`.
2. Save the stage-1 checkpoint to `logs/train_navsim_lat_200k_size_128_num_8_w_bev_reg`.
3. Export dynamic latent tokens with `tools/pickle_gen/dyn_lat_navsim_pickle_gen_4s.py`.
4. Regenerate the train/test Navsim pickle files under `data/navsim/processed_data/meta`, which are consumed by Stage 2 and Stage 3.

The released checkpoint `train_navsim_lat_200k_size_128_num_8_w_bev_reg.tar.gz` can be unpacked to `logs/` if you want to reuse our stage-1 model without retraining.

### Stage 2: SFT / base policy training
```
bash scripts/train_navsim_base.sh
```

What this script does:

1. Initialize from `pretrained_models/train_nuplan_6va_v0.2_multi_node` (DriveVLA-W0) and use `pretrained_models/fast` as the FAST action tokenizer.
2. Train the SFT policy with `train/train_base.py`.
3. Save the stage-2 checkpoint to `logs/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query`.
4. Run inference with `inference/inference_navsim_base_vava.py`, writing predictions to `logs/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query/json_output`.
5. Run Navsim metric evaluation and write the planning scores.

The released stage-2 checkpoint `train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query.tar.gz` can be unpacked to `logs/` and used directly for inference or as the initialization checkpoint for Stage 3.

### Stage 3: GRPO fine-tuning
```
bash scripts/train_navsim_base_grpo.sh
```

What this script does:

1. Load the stage-2 SFT checkpoint from `logs/train_navsim_base_2dyna_2s_size_128_num_8_w_bev_reg_w_dual_query`.
2. Run GRPO training with `train/train_base_grpo.py`.
3. Save the GRPO checkpoint to `logs/train_navsim_dyn_grpo`.
4. Run inference with `inference/inference_navsim_base_vava.py`, writing predictions to `logs/train_navsim_dyn_grpo/json_output`.
5. Run Navsim metric evaluation and write the planning scores.

If your GPUs do not have enough memory for Stage 3, reduce `per_device_train_batch_size` and `gradient_accumulation_steps` in `scripts/train_navsim_base_grpo.sh`.

## Notes

- Stage 2 and Stage 3 both depend on the latent-augmented Navsim pickle produced in Stage 1.
- All training outputs are written under `logs/` by default.
- Most dataset, checkpoint, cache, and output paths are configured at the top of each bash script.
- The installation commands above assume CUDA 12.4 and a working directory at the repository root.

## Code Structure
```
DynamicsVLA
├── configs      # model and training configurations
├── inference    # Navsim inference and evaluation helpers
├── reference    # third-party and reference code
├── scripts      # stage-wise training entry scripts
├── tools        # data preprocessing and pickle generation
├── train        # training code and datasets
└── README.md
```

## 📬 Citation

If you find this work useful, please consider citing:

```bibtex
@article{shang2026dynvla,
  title={DynVLA: Learning World Dynamics for Action Reasoning in Autonomous Driving},
  author={Shang, Shuyao and Zhan, Bing and Yan, Yunfei and Wang, Yuqi and Li, Yingyan and An, Yasong and Wang, Xiaoman and Liu, Jierui and Hou, Lu and Fan, Lue and Zhang, Zhaoxiang and Tan, Tieniu},
  journal={arXiv preprint arXiv:2603.11041},
  year={2026}
}
