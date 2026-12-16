#!/usr/bin/env bash
# Creates the conda environments TRIAGE uses, as prefixes under <repo>/envs/ (the code calls envs/<name>/bin/python):
#   scout        the scout, TRIAGE fitting/testing/evaluation (Python 3.12, torch 2.5.1, mamba-ssm 2.2.4)
#   nnunet       nnU-Net v2 heavy model (Python 3.11, torch 2.5.1)
#   umamba       U-Mamba-Bot heavy model (Python 3.10, torch 2.0.1, mamba-ssm 1.2.0.post1, U-Mamba's nnunetv2)
#   monai        SegResNet heavy model (Python 3.10, torch 2.3.1, MONAI 1.3.2)
#   bratsmetrics official BraTS 2023 lesion-wise metrics (Python 3.9)
#   kitsmetrics  official KiTS23 metrics (Python 3.11)
# Environment variables: CUDA_HOME (default /usr/local/cuda), TORCH_CUDA_ARCH_LIST (default 8.9), MAX_JOBS (default 16).
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cd "$ROOT"
mkdir -p envs third_party logs
exec >> logs/00_setup.log 2>&1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export MAX_JOBS="${MAX_JOBS:-16}"

pipi() {
  local i
  for i in 1 2 3 4 5 6 7 8; do
    pip install --resume-retries 30 --timeout 120 "$@" && return 0
    echo "pip retry $i: $*"
    sleep 20
  done
  return 1
}

clone() {
  local name="$1" url="$2" rev="${3:-}"
  if [ ! -d "third_party/$name/.git" ]; then
    git clone -q "$url" "third_party/$name"
    if [ -n "$rev" ]; then git -C "third_party/$name" checkout -q "$rev"; fi
  fi
}
# Commits used for the paper.
clone nnUNet https://github.com/MIC-DKFZ/nnUNet 202f6baa0adc2ef5f7b615df19cc4da970412cc0
clone U-Mamba https://github.com/bowang-lab/U-Mamba 28459e33ca03769800dd35e23c6e62491d1925b5
clone BraTS-2023-Metrics https://github.com/rachitsaluja/BraTS-2023-Metrics
clone kits23 https://github.com/neheller/kits23 c1088353084c17b8882a11db71429e7c022b7785

mkenv() {
  local name="$1" py="$2"
  if [ ! -x "envs/$name/bin/python" ]; then
    conda create -y -q -p "envs/$name" "python=$py" pip
  fi
}

if [ ! -f envs/scout/.ok ]; then
  mkenv scout 3.12
  conda activate "$ROOT/envs/scout"
  pipi -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  pipi -q packaging ninja wheel setuptools einops
  pipi -q --no-build-isolation causal-conv1d==1.5.0.post8
  pipi -q --no-build-isolation mamba-ssm==2.2.4
  pipi -q "transformers<4.47"
  pipi -q -r requirements.txt
  pipi -q --no-deps -e "$ROOT"
  python -c "import torch, mamba_ssm, causal_conv1d; assert torch.cuda.is_available()"
  touch envs/scout/.ok
  conda deactivate
fi

if [ ! -f envs/nnunet/.ok ]; then
  mkenv nnunet 3.11
  conda activate "$ROOT/envs/nnunet"
  pipi -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  pipi -q -e third_party/nnUNet
  pipi -q nibabel pandas pyyaml
  python -c "import nnunetv2, torch; assert torch.cuda.is_available()"
  touch envs/nnunet/.ok
  conda deactivate
fi

if [ ! -f envs/umamba/.ok ]; then
  mkenv umamba 3.10
  conda activate "$ROOT/envs/umamba"
  pipi -q torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
  pipi -q "setuptools<70" packaging ninja wheel "numpy<2"
  pipi -q --no-build-isolation causal-conv1d==1.2.0.post2
  pipi -q --no-build-isolation mamba-ssm==1.2.0.post1
  pipi -q "transformers<4.47"
  pipi -q -e third_party/U-Mamba/umamba
  pipi -q "numpy<2" nibabel pyyaml
  python -c "import torch, mamba_ssm, nnunetv2; assert torch.cuda.is_available()"
  touch envs/umamba/.ok
  conda deactivate
fi

if [ ! -f envs/monai/.ok ]; then
  mkenv monai 3.10
  conda activate "$ROOT/envs/monai"
  pipi -q torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
  pipi -q monai==1.3.2 nibabel SimpleITK scipy scikit-image pandas pyyaml einops "numpy<2"
  python -c "import torch, monai; assert torch.cuda.is_available()"
  touch envs/monai/.ok
  conda deactivate
fi

if [ ! -f envs/bratsmetrics/.ok ]; then
  mkenv bratsmetrics 3.9
  conda activate "$ROOT/envs/bratsmetrics"
  pipi -q -r third_party/BraTS-2023-Metrics/requirements.txt
  python -c "import cc3d, pandas, nibabel, scipy"
  touch envs/bratsmetrics/.ok
  conda deactivate
fi

if [ ! -f envs/kitsmetrics/.ok ]; then
  mkenv kitsmetrics 3.11
  conda activate "$ROOT/envs/kitsmetrics"
  pipi -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  pipi -q -e third_party/nnUNet
  pipi -q -e third_party/kits23
  python -c "import kits23"
  touch envs/kitsmetrics/.ok
  conda deactivate
fi

echo "setup complete"
