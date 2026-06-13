#!/bin/bash
#SBATCH --job-name=vap_wan_demo
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_vap_wan_%j.out
#SBATCH --error=slurm_vap_wan_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/ssd/da_final_project}"
ENV_NAME="${ENV_NAME:-video_as_prompt}"
VENV_DIR="${VENV_DIR:-$HOME/ssd/venvs/${ENV_NAME}}"
MODEL_DIR="${MODEL_DIR:-$HOME/hdd/models/Video-As-Prompt-Wan2.1-14B}"
BASELINE_DIR="${BASELINE_DIR:-$HOME/ssd/baselines/Video-As-Prompt}"
RUN_NAME="${RUN_NAME:-vap_wan_demo_${SLURM_JOB_ID}}"
NUM_FRAMES="${NUM_FRAMES:-25}"
HEIGHT="${HEIGHT:-480}"
WIDTH="${WIDTH:-832}"
OFFLOAD_MODE="${OFFLOAD_MODE:-sequential}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-5.0}"
FPS="${FPS:-16}"
SEED="${SEED:-42}"

export http_proxy="http://localhost:7890"
export https_proxy="http://localhost:7890"
export all_proxy="socks5://localhost:7890"
export ALL_PROXY="socks5://localhost:7890"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$HOME/hdd/.cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HOME/hdd/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$HOME/hdd/.cache/torch}"
export LOCAL_TMP="${LOCAL_TMP:-$HOME/ssd/tmp}"
mkdir -p "${LOCAL_TMP}"
if [[ -f "${VENV_DIR}/bin/activate" ]]; then
  source "${VENV_DIR}/bin/activate"
elif [[ -d "${VENV_DIR}/bin" ]]; then
  # Conda env prefixes do not ship a virtualenv-style activate file, but PATH-based activation is sufficient here.
  export CONDA_PREFIX="${VENV_DIR}"
  export PATH="${VENV_DIR}/bin:${PATH}"
  export LD_LIBRARY_PATH="${VENV_DIR}/lib:${LD_LIBRARY_PATH:-}"
else
  echo "Missing environment at ${VENV_DIR}"
  exit 1
fi

cd "${PROJECT_DIR}"
mkdir -p "outputs/${RUN_NAME}"

IMAGE_PATH="${BASELINE_DIR}/assets/images/demo/woman-7.jpg"
REF_VIDEO_PATH="${BASELINE_DIR}/assets/videos/demo/man-534.mp4"
OUTPUT_MP4="${PROJECT_DIR}/outputs/${RUN_NAME}/wan_vap_demo.mp4"
OUTPUT_JSON="${PROJECT_DIR}/outputs/${RUN_NAME}/wan_vap_demo.json"

echo "Slurm Job ID: ${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "Project: ${PROJECT_DIR}"
echo "Model dir: ${MODEL_DIR}"
echo "Baseline dir: ${BASELINE_DIR}"
echo "Output: ${OUTPUT_MP4}"
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"

srun python -u scripts/run_vap_wan_demo.py \
  --model-dir "${MODEL_DIR}" \
  --image "${IMAGE_PATH}" \
  --ref-video "${REF_VIDEO_PATH}" \
  --output "${OUTPUT_MP4}" \
  --output-json "${OUTPUT_JSON}" \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  --num-frames "${NUM_FRAMES}" \
  --guidance-scale "${GUIDANCE_SCALE}" \
  --fps "${FPS}" \
  --seed "${SEED}" \
  --offload "${OFFLOAD_MODE}"
