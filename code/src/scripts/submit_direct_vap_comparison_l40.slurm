#!/bin/bash
#SBATCH --job-name=direct_vap_cmp
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_direct_vap_cmp_%j.out
#SBATCH --error=slurm_direct_vap_cmp_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/ssd/da_final_project}"
VENV_DIR="${VENV_DIR:-$HOME/ssd/.conda/envs/video_as_prompt_infer}"
PYTHON_BIN="${PYTHON_BIN:-$VENV_DIR/bin/python}"

INPUT_IMAGE="${INPUT_IMAGE:?Set INPUT_IMAGE to the input image path}"
REF_VIDEO="${REF_VIDEO:?Set REF_VIDEO to the retrieved/reference video path}"
PROMPT="${PROMPT:?Set PROMPT to the text prompt}"
REF_CAPTION="${REF_CAPTION:-$PROMPT}"

WAN_MODEL_DIR="${WAN_MODEL_DIR:-$HOME/hdd/models/Wan2.2-TI2V-5B}"
VAP_MODEL_DIR="${VAP_MODEL_DIR:-$HOME/hdd/models/Video-As-Prompt-Wan2.1-14B}"
WAN22_REPO_DIR="${WAN22_REPO_DIR:-$HOME/ssd/baselines/Wan2.2}"
WAN22_PYTHON="${WAN22_PYTHON:-$PYTHON_BIN}"
WAN22_TASK="${WAN22_TASK:-ti2v-5B}"
WAN22_SIZE="${WAN22_SIZE:-1280*704}"

OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_DIR/outputs/qualitative_comparisons}"
RUN_NAME="${RUN_NAME:-direct_vap_cmp_${SLURM_JOB_ID}}"
NUM_FRAMES="${NUM_FRAMES:-17}"
WAN_STEPS="${WAN_STEPS:-20}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-5.0}"
FPS="${FPS:-16}"
SEED="${SEED:-42}"
WAN_HEIGHT="${WAN_HEIGHT:-704}"
WAN_WIDTH="${WAN_WIDTH:-1280}"
VAP_HEIGHT="${VAP_HEIGHT:-480}"
VAP_WIDTH="${VAP_WIDTH:-832}"
WAN_OFFLOAD="${WAN_OFFLOAD:-sequential}"
VAP_OFFLOAD="${VAP_OFFLOAD:-sequential}"
FRAMES_SELECTION="${FRAMES_SELECTION:-evenly}"

export http_proxy="http://localhost:7890"
export https_proxy="http://localhost:7890"
export all_proxy="socks5://localhost:7890"
export ALL_PROXY="socks5://localhost:7890"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$HOME/hdd/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME}"
export TORCH_HOME="${TORCH_HOME:-$HOME/hdd/.cache/torch}"
export LOCAL_TMP="${LOCAL_TMP:-$HOME/ssd/tmp}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WAN22_REPO_DIR WAN22_PYTHON WAN22_TASK WAN22_SIZE

mkdir -p "$LOCAL_TMP" "$OUTPUT_ROOT"

if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  source "${VENV_DIR}/bin/activate"
else
  export PATH="${VENV_DIR}/bin:${PATH}"
  export LD_LIBRARY_PATH="${VENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "$PROJECT_DIR"
echo "Slurm Job ID: ${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "Input image: ${INPUT_IMAGE}"
echo "Reference video: ${REF_VIDEO}"
echo "Prompt: ${PROMPT}"
echo "Wan2.2 model: ${WAN_MODEL_DIR}"
echo "VAP model: ${VAP_MODEL_DIR}"
echo "Output run: ${OUTPUT_ROOT}/${RUN_NAME}"
nvidia-smi || true
"$PYTHON_BIN" -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"

srun "$PYTHON_BIN" -u scripts/run_direct_vap_comparison.py \
  --image "$INPUT_IMAGE" \
  --ref-video "$REF_VIDEO" \
  --prompt "$PROMPT" \
  --ref-caption "$REF_CAPTION" \
  --output-root "$OUTPUT_ROOT" \
  --run-name "$RUN_NAME" \
  --wan-model-dir "$WAN_MODEL_DIR" \
  --vap-model-dir "$VAP_MODEL_DIR" \
  --python-bin "$PYTHON_BIN" \
  --wan-height "$WAN_HEIGHT" \
  --wan-width "$WAN_WIDTH" \
  --vap-height "$VAP_HEIGHT" \
  --vap-width "$VAP_WIDTH" \
  --num-frames "$NUM_FRAMES" \
  --wan-num-inference-steps "$WAN_STEPS" \
  --guidance-scale "$GUIDANCE_SCALE" \
  --fps "$FPS" \
  --seed "$SEED" \
  --wan-offload "$WAN_OFFLOAD" \
  --vap-offload "$VAP_OFFLOAD" \
  --frames-selection "$FRAMES_SELECTION"
