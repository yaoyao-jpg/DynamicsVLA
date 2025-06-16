## Install
### CUDA install
```
wget https://developer.download.nvidia.com/compute/cuda/12.8.1/local_installers/cuda_12.8.1_570.124.06_linux.run
bash cuda_12.8.1_570.124.06_linux.run  --silent --toolkit --toolkitpath=/mnt/nvme0n1p1/yingyan.li/cuda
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

## Download pretrain model
```
pip install huggingface_hub
export HF_ENDPOINT=https://hf-mirror.com
mkdir pretrained_models
bash scripts/misc/download.sh
```


### training
```
bash scripts/simulator/navsim_quick/train_navsim_790.sh
```

### testing
First, inference to get the action json file.
```
bash inference/vla/infer_navsim.sh
```
Then, run the evaluation script to get the metrics.(using the navsim conda env)
```
bash inference/vla/run_emu_vla_navsim_metric.sh
```