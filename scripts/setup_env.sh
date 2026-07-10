#!/bin/bash
# FastWAM 环境一键安装脚本
# 包含所有已知的版本兼容性修复和库路径配置
set -e

ENV_NAME="${1:-fastwam}"
CONDA_BASE="${CONDA_PREFIX:-/opt/miniconda3}"
MIRROR="https://pypi.tuna.tsinghua.edu.cn/simple"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

echo "=== Step 1: 创建 conda 环境 ==="
conda create -n $ENV_NAME python=3.10 -y
source $(conda info --base)/etc/profile.d/conda.sh
conda activate $ENV_NAME

echo "=== Step 2: PyTorch ==="
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url $TORCH_INDEX -i $MIRROR

echo "=== Step 3: CUDA 依赖（清华源最新版，兼容 torch 2.7.1） ==="
pip install nvidia-cublas-cu12 nvidia-cuda-cupti-cu12 nvidia-cuda-nvrtc-cu12     nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12     nvidia-curand-cu12 nvidia-cusolver-cu12 nvidia-cusparse-cu12     nvidia-cusparselt-cu12 nvidia-nccl-cu12 nvidia-nvtx-cu12     nvidia-nvjitlink-cu12 nvidia-cufile-cu12 triton -i $MIRROR

echo "=== Step 4: fastwam 及其依赖 ==="
cd /mnt/auwomo-data/danjiao/WAM_models/FastWAM
pip install --no-deps -e .

echo "=== Step 5: 安装运行时依赖（精确版本，避免兼容性问题） ==="
# 关键：这些版本不能动！
pip install --no-deps     datasets==3.6.0     numpy==1.26.4     pyarrow==23.0.0     av==16.0.1     torchcodec==0.5     "antlr4-python3-runtime==4.9.*"     "tokenizers>=0.21,<0.22"     -i $MIRROR

echo "=== Step 6: 安装其余依赖 ==="
pip install --no-deps     accelerate deepspeed einops gitpython "huggingface-hub<0.30"     hydra-core imageio imageio-ffmpeg jsonlines modelscope omegaconf     packaging "pandas<2.3" pillow regex rich safetensors termcolor     tqdm "transformers<4.50" wandb boto3 botocore jmespath s3transfer     gitdb smmap httpx modelscope-hub platformdirs pyyaml hjson msgpack     ninja py-cpuinfo pydantic attrs urllib3 requests dill xxhash     multiprocess psutil python-dateutil pytz tzdata markdown-it-py     pygments click protobuf sentry-sdk aiohttp annotated-types     pydantic-core typing-inspection six charset_normalizer idna certifi     -i $MIRROR

echo "=== Step 7: 安装系统 ffmpeg（torchcodec 需要） ==="
apt-get install -y ffmpeg 2>/dev/null || echo "跳过（非 root）"

echo "=== Step 8: 配置 LD_LIBRARY_PATH ==="
SITE_PKGS="$(python -c 'import site; print(site.getsitepackages()[0])')"
mkdir -p $CONDA_BASE/envs/$ENV_NAME/etc/conda/activate.d
cat > $CONDA_BASE/envs/$ENV_NAME/etc/conda/activate.d/env_vars.sh << LDEOF
#!/bin/sh
NVIDIA_LIBS=""
for d in cublas cudnn cusparse cusparselt cufft curand cusolver nccl nvjitlink cuda_nvrtc cuda_runtime cuda_cupti cufile; do
    NVIDIA_LIBS="${SITE_PKGS}/nvidia/${d}/lib:${NVIDIA_LIBS}"
done
export LD_LIBRARY_PATH="${NVIDIA_LIBS}${SITE_PKGS}/av.libs:$LD_LIBRARY_PATH"
LDEOF

echo "=== 完成！==="
echo "激活环境: conda activate $ENV_NAME"
echo "验证: python -c 'import torch; print(torch.cuda.is_available())'"
