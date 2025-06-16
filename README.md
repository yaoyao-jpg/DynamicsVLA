# UniVLA

- **Motivation**: Exploring World Models for Vision-Language-Action Models
- **Model**: Unified Vision-Language-Action Model
- **Application**: End-to-end Driving & Robot Manipulation

## Install
### CUDA install
```
wget https://developer.download.nvidia.com/compute/cuda/12.4.0/local_installers/cuda_12.4.0_550.54.14_linux.run
bash cuda_12.4.0_550.54.14_linux.run --silent --toolkit --toolkitpath=/data2/yingyan.li/cuda-12.4
export CUDA_HOME=/mnt/nvme0n1p1/yingyan.li/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=/mnt/nvme0n1p1/yingyan.li/repo/OmniSim/reference/Emu3:$PYTHONPATH
```

### Conda 
```
conda create -n emu_vla python=3.10
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install "transformers[torch]"
pip install deepspeed
pip install scipy
pip install tensorboard==2.14.0
pip install wandb
```

## Download pretrain model from huggingface
```
pip install huggingface_hub
export HF_ENDPOINT=https://hf-mirror.com
mkdir pretrained_models
bash scripts/misc/download_emu3_pretrain.sh
```

## Processing
```markdown
1. Download the navsim dataset
2. Extract the VQ codes for the dataset
bash models/tokenizer/extract_vq_emu3_navsim.sh
3. pickle generation
python tools/pickle_gen/pickle_generation_navsim.py
```

## Training
```
bash scripts/simulator/navsim_quick/train_navsim_790.sh
```

## Testing
First, inference to get the action json file.
```
bash inference/vla/infer_navsim.sh
```
Then, run the evaluation script to get the metrics.(using the navsim conda environments)
```
bash inference/vla/run_emu_vla_navsim_metric.sh
```

## Code Structure
```
OmniSim
├── configs # model configurations
├── models  # model implementations
├── train  # training implementations
├── reference  # reference codes
   ├── Emu3
   ├── RoboVLMs 
├── scripts # scripts for training and evaluation
├── tools # data processing
├── data/navsim/precessed_data 
├── pretrained_models 
README.md
```