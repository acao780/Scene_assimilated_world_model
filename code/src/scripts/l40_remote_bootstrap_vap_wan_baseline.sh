#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/ssd/da_final_project}"
TOOLS_DIR="${TOOLS_DIR:-$HOME/ssd/tools}"
BASELINE_ROOT="${BASELINE_ROOT:-$HOME/ssd/baselines}"
BASELINE_DIR="${BASELINE_DIR:-$BASELINE_ROOT/Video-As-Prompt}"
MODEL_DIR="${MODEL_DIR:-$HOME/hdd/models/Video-As-Prompt-Wan2.1-14B}"
MODEL_COMPLETE_MARKER="${MODEL_COMPLETE_MARKER:-$MODEL_DIR/.download_complete}"
LOG_DIR="${LOG_DIR:-$HOME/hdd/logs}"
HF_HOME="${HF_HOME:-$HOME/hdd/.cache/huggingface}"
TORCH_HOME="${TORCH_HOME:-$HOME/hdd/.cache/torch}"
ENV_NAME="${ENV_NAME:-video_as_prompt}"
VENV_DIR="${VENV_DIR:-$HOME/ssd/venvs/$ENV_NAME}"
PYTHON_BIN="${PYTHON_BIN:-/opt/miniconda3/bin/python3}"
SMOKETEST_REQUIREMENTS="${SMOKETEST_REQUIREMENTS:-$PROJECT_DIR/scripts/requirements_vap_wan_smoketest.txt}"
LAUNCH_DEMO="${LAUNCH_DEMO:-1}"
NUM_FRAMES="${NUM_FRAMES:-25}"

export http_proxy="http://localhost:7890"
export https_proxy="http://localhost:7890"
export all_proxy="socks5://localhost:7890"
export ALL_PROXY="socks5://localhost:7890"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME

mkdir -p "$BASELINE_ROOT" "$LOG_DIR" "$HF_HOME" "$TORCH_HOME" "$HOME/ssd/tmp"
mkdir -p "$(dirname "$VENV_DIR")"

log() {
  printf "[%s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*"
}

if [[ ! -x "$PYTHON_BIN" ]]; then
  log "Expected Python at $PYTHON_BIN"
  exit 1
fi

if [[ ! -f "$BASELINE_DIR/requirements.txt" ]]; then
  log "Expected staged Video-As-Prompt repo at $BASELINE_DIR, but requirements.txt is missing"
  exit 1
fi
log "Using staged Video-As-Prompt repo at $BASELINE_DIR"

if [[ ! -f "$SMOKETEST_REQUIREMENTS" ]]; then
  log "Missing smoketest requirements file at $SMOKETEST_REQUIREMENTS"
  exit 1
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  log "Creating virtualenv at $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
log "Installing baseline inference dependencies into $VENV_DIR"
python -m pip install --upgrade pip setuptools wheel
# Pin the official PyTorch trio to avoid resolver backtracking across mismatched torchvision/torchaudio releases.
python -m pip install \
  --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://mirrors.aliyun.com/pypi/simple/ \
  torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
python -m pip install -r "$SMOKETEST_REQUIREMENTS"
python -m pip install -e "$BASELINE_DIR/diffusers" --no-deps

if [[ ! -f "$MODEL_COMPLETE_MARKER" ]]; then
  log "Expected fully staged model at $MODEL_DIR, but completion marker is missing"
  exit 1
fi
log "Using staged model at $MODEL_DIR"

if [[ "$LAUNCH_DEMO" == "1" ]]; then
  log "Submitting VAP Wan demo inference job"
  cd "$PROJECT_DIR"
  ENV_NAME="$ENV_NAME" \
  VENV_DIR="$VENV_DIR" \
  MODEL_DIR="$MODEL_DIR" \
  BASELINE_DIR="$BASELINE_DIR" \
  NUM_FRAMES="$NUM_FRAMES" \
  RUN_NAME="vap_wan_demo_$(date '+%Y%m%d_%H%M%S')" \
  sbatch scripts/submit_vap_wan_baseline_l40.slurm | tee "$LOG_DIR/vap_wan_demo_submit.txt"
else
  log "LAUNCH_DEMO=0, setup only"
fi
