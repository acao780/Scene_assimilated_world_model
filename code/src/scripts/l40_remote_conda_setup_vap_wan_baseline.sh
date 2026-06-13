#!/usr/bin/env bash
set -euo pipefail

export http_proxy="${http_proxy:-http://localhost:7890}"
export https_proxy="${https_proxy:-http://localhost:7890}"
export all_proxy="${all_proxy:-socks5://localhost:7890}"
export ALL_PROXY="${ALL_PROXY:-socks5://localhost:7890}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$HOME/hdd/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME="${TORCH_HOME:-$HOME/hdd/.cache/torch}"

PROJECT_DIR="${PROJECT_DIR:-$HOME/ssd/da_final_project}"
BASELINE_DIR="${BASELINE_DIR:-$HOME/ssd/baselines/Video-As-Prompt}"
MODEL_DIR="${MODEL_DIR:-$HOME/hdd/models/Video-As-Prompt-Wan2.1-14B}"
ENV_PREFIX="${ENV_PREFIX:-$HOME/ssd/.conda/envs/video_as_prompt_infer}"
REQ_FILE="${REQ_FILE:-$PROJECT_DIR/scripts/requirements_vap_wan_smoketest.txt}"
RUN_NAME="${RUN_NAME:-vap_wan_demo_$(date +%Y%m%d_%H%M%S)}"
NUM_FRAMES="${NUM_FRAMES:-25}"

mkdir -p "$(dirname "$ENV_PREFIX")" "$HOME/hdd/logs" "$HF_HOME" "$TORCH_HOME"

if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  /opt/miniconda3/bin/conda create -y -p "$ENV_PREFIX" python=3.10 pip
fi

source /opt/miniconda3/etc/profile.d/conda.sh
conda activate "$ENV_PREFIX"

python -m pip install --upgrade pip setuptools wheel
python -m pip install \
  --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
  torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
python -m pip install -r "$REQ_FILE"
python -m pip install -e "$BASELINE_DIR/diffusers" --no-deps

cd "$PROJECT_DIR"
ENV_NAME="$(basename "$ENV_PREFIX")" \
VENV_DIR="$ENV_PREFIX" \
MODEL_DIR="$MODEL_DIR" \
BASELINE_DIR="$BASELINE_DIR" \
NUM_FRAMES="$NUM_FRAMES" \
RUN_NAME="$RUN_NAME" \
sbatch scripts/submit_vap_wan_baseline_l40.slurm | tee "$HOME/hdd/logs/vap_wan_demo_submit.txt"
