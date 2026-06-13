#!/bin/bash
#SBATCH --job-name=openvid_lb_index
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_openvid_index_%j.out
#SBATCH --error=slurm_openvid_index_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/ssd/da_final_project}"
VENV_DIR="${VENV_DIR:-$HOME/ssd/.conda/envs/video_as_prompt_infer}"
OPENVID_ROOT="${OPENVID_ROOT:-$HOME/hdd/datasets/OpenVid-1M-subset-extracted}"
OPENVID_MANIFEST="${OPENVID_MANIFEST:-}"
OPENVID_INDEX_DIR="${OPENVID_INDEX_DIR:-$HOME/hdd/indexes/openvid_languagebind}"
MAX_VIDEOS="${MAX_VIDEOS:-}"
BATCH_SIZE="${BATCH_SIZE:-4}"
DEVICE="${DEVICE:-cuda}"
LANGUAGEBIND_CACHE_DIR="${LANGUAGEBIND_CACHE_DIR:-$HOME/hdd/.cache/languagebind}"
LANGUAGEBIND_VIDEO_TYPE="${LANGUAGEBIND_VIDEO_TYPE:-$HOME/hdd/models/LanguageBind_Video_FT}"
LANGUAGEBIND_TOKENIZER="${LANGUAGEBIND_TOKENIZER:-lb203/LanguageBind_Image}"
LANGUAGEBIND_REPO_DIR="${LANGUAGEBIND_REPO_DIR:-$HOME/ssd/baselines/LanguageBind}"
SKIP_ERRORS="${SKIP_ERRORS:-1}"

export HF_HOME="${HF_HOME:-$HOME/hdd/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME="${TORCH_HOME:-$HOME/hdd/.cache/torch}"
export LANGUAGEBIND_MODEL_ROOT="${LANGUAGEBIND_MODEL_ROOT:-$HOME/hdd/models}"
export LOCAL_TMP="${LOCAL_TMP:-$HOME/ssd/tmp}"
if [[ -d "$LANGUAGEBIND_REPO_DIR" ]]; then
  export PYTHONPATH="$LANGUAGEBIND_REPO_DIR:${PYTHONPATH:-}"
fi
mkdir -p "$LOCAL_TMP" "$OPENVID_INDEX_DIR"

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  source "${VENV_DIR}/bin/activate"
else
  export PATH="${VENV_DIR}/bin:${PATH}"
  export LD_LIBRARY_PATH="${VENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "$PROJECT_DIR"
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"
nvidia-smi || true

cmd=(
  python -u scripts/build_openvid_languagebind_index.py
  --openvid-root "$OPENVID_ROOT"
  --index-dir "$OPENVID_INDEX_DIR"
  --batch-size "$BATCH_SIZE"
  --device "$DEVICE"
  --languagebind-cache-dir "$LANGUAGEBIND_CACHE_DIR"
  --languagebind-video-type "$LANGUAGEBIND_VIDEO_TYPE"
  --languagebind-tokenizer "$LANGUAGEBIND_TOKENIZER"
)

if [[ -n "$OPENVID_MANIFEST" ]]; then
  cmd+=(--manifest "$OPENVID_MANIFEST")
fi
if [[ -n "$MAX_VIDEOS" ]]; then
  cmd+=(--max-videos "$MAX_VIDEOS")
fi
if [[ "$SKIP_ERRORS" == "1" ]]; then
  cmd+=(--skip-errors)
fi

srun "${cmd[@]}"
