#!/bin/bash
#SBATCH --job-name=rgda_openvid
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_rgda_openvid_%j.out
#SBATCH --error=slurm_rgda_openvid_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/ssd/da_final_project}"
VENV_DIR="${VENV_DIR:-$HOME/ssd/.conda/envs/video_as_prompt_infer}"
INPUT_IMAGE="${INPUT_IMAGE:?Set INPUT_IMAGE to the starting image path}"
PROMPT="${PROMPT:?Set PROMPT to the text prompt}"
VAP_MODEL_DIR="${VAP_MODEL_DIR:-$HOME/hdd/models/Video-As-Prompt-Wan2.1-14B}"
WAN_MODEL_DIR="${WAN_MODEL_DIR:-$VAP_MODEL_DIR}"
OPENVID_INDEX_DIR="${OPENVID_INDEX_DIR:-$HOME/hdd/indexes/openvid_languagebind}"
OPENVID_ROOT="${OPENVID_ROOT:-}"
OPENVID_MANIFEST="${OPENVID_MANIFEST:-}"
AUTO_BUILD_INDEX="${AUTO_BUILD_INDEX:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/outputs/rgda_openvid_runs}"
RUN_NAME="${RUN_NAME:-rgda_openvid_${SLURM_JOB_ID}}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
NUM_FRAMES="${NUM_FRAMES:-25}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-5.0}"
FPS="${FPS:-16}"
SEED="${SEED:-42}"
WAN_STEPS="${WAN_STEPS:-40}"
LANGUAGEBIND_CACHE_DIR="${LANGUAGEBIND_CACHE_DIR:-$HOME/hdd/.cache/languagebind}"
LANGUAGEBIND_VIDEO_TYPE="${LANGUAGEBIND_VIDEO_TYPE:-$HOME/hdd/models/LanguageBind_Video_FT}"
LANGUAGEBIND_IMAGE_TYPE="${LANGUAGEBIND_IMAGE_TYPE:-$HOME/hdd/models/LanguageBind_Image}"
LANGUAGEBIND_REPO_DIR="${LANGUAGEBIND_REPO_DIR:-$HOME/ssd/baselines/LanguageBind}"
QUERY_TEXT_WEIGHT="${QUERY_TEXT_WEIGHT:-0.5}"
QUERY_IMAGE_WEIGHT="${QUERY_IMAGE_WEIGHT:-0.5}"

export HF_HOME="${HF_HOME:-$HOME/hdd/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME="${TORCH_HOME:-$HOME/hdd/.cache/torch}"
export LOCAL_TMP="${LOCAL_TMP:-$HOME/ssd/tmp}"
export WAN22_REPO_DIR="${WAN22_REPO_DIR:-$HOME/ssd/baselines/Wan2.2}"
if [[ -d "$LANGUAGEBIND_REPO_DIR" ]]; then
  export PYTHONPATH="$LANGUAGEBIND_REPO_DIR:${PYTHONPATH:-}"
fi
mkdir -p "$LOCAL_TMP" "$OUTPUT_ROOT"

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
  python -u scripts/run_rgda_openvid_pipeline.py
  --image "$INPUT_IMAGE"
  --prompt "$PROMPT"
  --output-root "$OUTPUT_ROOT"
  --run-name "$RUN_NAME"
  --openvid-index-dir "$OPENVID_INDEX_DIR"
  --wan-model-dir "$WAN_MODEL_DIR"
  --vap-model-dir "$VAP_MODEL_DIR"
  --height "$HEIGHT"
  --width "$WIDTH"
  --num-frames "$NUM_FRAMES"
  --guidance-scale "$GUIDANCE_SCALE"
  --fps "$FPS"
  --seed "$SEED"
  --wan-num-inference-steps "$WAN_STEPS"
  --languagebind-cache-dir "$LANGUAGEBIND_CACHE_DIR"
  --languagebind-video-type "$LANGUAGEBIND_VIDEO_TYPE"
  --languagebind-image-type "$LANGUAGEBIND_IMAGE_TYPE"
  --query-text-weight "$QUERY_TEXT_WEIGHT"
  --query-image-weight "$QUERY_IMAGE_WEIGHT"
)

if [[ "$AUTO_BUILD_INDEX" == "1" ]]; then
  cmd+=(--auto-build-index)
fi
if [[ -n "$OPENVID_ROOT" ]]; then
  cmd+=(--openvid-root "$OPENVID_ROOT")
fi
if [[ -n "$OPENVID_MANIFEST" ]]; then
  cmd+=(--openvid-manifest "$OPENVID_MANIFEST")
fi

srun "${cmd[@]}"
