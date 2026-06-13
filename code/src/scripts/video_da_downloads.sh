#!/usr/bin/env bash
set -euo pipefail

DOWNLOADER="/home/yudanni/ssd/tools/hf-downloader.sh"
CHECKER="/home/yudanni/ssd/tools/check_video_da_downloads.sh"

MODEL_ROOT="/home/yudanni/hdd/models"
DATASET_ROOT="/home/yudanni/hdd/datasets"
LOG_ROOT="/home/yudanni/hdd/logs"
STATE_ROOT="${LOG_ROOT}/video_da_state"

HF_ENDPOINT="https://hf-mirror.com"
HF_HOME="/home/yudanni/hdd/.cache/huggingface"
TRANSFORMERS_CACHE="/home/yudanni/hdd/.cache/huggingface"
TORCH_HOME="/home/yudanni/hdd/.cache/torch"
PYTHON_BIN="/opt/miniconda3/bin/python3"

PID_FILE="${LOG_ROOT}/video_da_downloads.pid"
REPORTER_PID_FILE="${LOG_ROOT}/video_da_reporter.pid"
REPORT_MD="${LOG_ROOT}/video_da_download_progress.md"
CURRENT_ASSET_FILE="${STATE_ROOT}/current_asset"

ASSETS=(
  wan_ti2v_5b
  languagebind_video_ft
  languagebind_image
  languagebind_depth
  depth_anything_v2_large
  msr_vtt
  openvid_subset
  raft_large
)

timestamp() {
  date -Is
}

setup_env() {
  export http_proxy="http://localhost:7890"
  export https_proxy="http://localhost:7890"
  # aria2c rejects socks5:// in all_proxy; http_proxy/https_proxy carry the tunneled proxy.
  export all_proxy="http://localhost:7890"
  export ALL_PROXY="http://localhost:7890"
  export HF_ENDPOINT="${HF_ENDPOINT}"
  export HF_HOME="${HF_HOME}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
  export TORCH_HOME="${TORCH_HOME}"
}

asset_repo() {
  case "$1" in
    wan_ti2v_5b) echo "Wan-AI/Wan2.2-TI2V-5B" ;;
    languagebind_video_ft) echo "LanguageBind/LanguageBind_Video_FT" ;;
    languagebind_image) echo "LanguageBind/LanguageBind_Image" ;;
    languagebind_depth) echo "LanguageBind/LanguageBind_Depth" ;;
    depth_anything_v2_large) echo "depth-anything/Depth-Anything-V2-Large-hf" ;;
    msr_vtt) echo "VLM2Vec/MSR-VTT" ;;
    openvid_subset) echo "lodestones/OpenVid-1M" ;;
    raft_large) echo "__torchvision__/raft_large" ;;
    *)
      echo "Unknown asset: $1" >&2
      exit 1
      ;;
  esac
}

asset_pretty() {
  case "$1" in
    wan_ti2v_5b) echo "Wan-AI/Wan2.2-TI2V-5B" ;;
    languagebind_video_ft) echo "LanguageBind/LanguageBind_Video_FT" ;;
    languagebind_image) echo "LanguageBind/LanguageBind_Image" ;;
    languagebind_depth) echo "LanguageBind/LanguageBind_Depth" ;;
    depth_anything_v2_large) echo "depth-anything/Depth-Anything-V2-Large-hf" ;;
    msr_vtt) echo "VLM2Vec/MSR-VTT" ;;
    openvid_subset) echo "lodestones/OpenVid-1M subset" ;;
    raft_large) echo "torchvision RAFT Large" ;;
  esac
}

asset_target() {
  case "$1" in
    wan_ti2v_5b) echo "${MODEL_ROOT}/Wan2.2-TI2V-5B" ;;
    languagebind_video_ft) echo "${MODEL_ROOT}/LanguageBind_Video_FT" ;;
    languagebind_image) echo "${MODEL_ROOT}/LanguageBind_Image" ;;
    languagebind_depth) echo "${MODEL_ROOT}/LanguageBind_Depth" ;;
    depth_anything_v2_large) echo "${MODEL_ROOT}/Depth-Anything-V2-Large-hf" ;;
    msr_vtt) echo "${DATASET_ROOT}/MSR-VTT" ;;
    openvid_subset) echo "${DATASET_ROOT}/OpenVid-1M-subset" ;;
    raft_large) echo "${TORCH_HOME}" ;;
    *)
      echo "Unknown asset: $1" >&2
      exit 1
      ;;
  esac
}

asset_is_dataset() {
  case "$1" in
    msr_vtt|openvid_subset) return 0 ;;
    *) return 1 ;;
  esac
}

asset_is_raft() {
  [[ "$1" == "raft_large" ]]
}

asset_log() {
  echo "${LOG_ROOT}/video_da_$1.log"
}

done_marker() {
  echo "${STATE_ROOT}/$1.done"
}

blocked_marker() {
  echo "${STATE_ROOT}/$1.blocked"
}

cleanup() {
  local rc=$?

  rm -f "${PID_FILE}" "${CURRENT_ASSET_FILE}"

  if [[ -f "${REPORTER_PID_FILE}" ]] && kill -0 "$(cat "${REPORTER_PID_FILE}")" 2>/dev/null; then
    kill "$(cat "${REPORTER_PID_FILE}")" 2>/dev/null || true
  fi
  rm -f "${REPORTER_PID_FILE}"

  exit "${rc}"
}

trap cleanup EXIT

detect_auth_blocker() {
  local logf="$1"
  [[ -f "${logf}" ]] || return 1
  tail -n 50 "${logf}" | grep -Eiq \
    'requires authentication|needs a username for git auth|Unexpected HTTP status.*(401|403)|HTTP status.*(401|403)'
}

detect_disk_blocker() {
  local logf="$1"
  [[ -f "${logf}" ]] || return 1
  tail -n 50 "${logf}" | grep -Eiq \
    'No space left on device|Disk quota exceeded|disk full|quota exceeded'
}

start_reporter() {
  [[ -x "${CHECKER}" ]] || return 0

  if [[ -f "${REPORTER_PID_FILE}" ]] && kill -0 "$(cat "${REPORTER_PID_FILE}")" 2>/dev/null; then
    kill "$(cat "${REPORTER_PID_FILE}")" 2>/dev/null || true
  fi

  nohup bash -lc "while true; do '${CHECKER}' --report-md >> '${REPORT_MD}'; sleep 3600; done" \
    >> "${LOG_ROOT}/video_da_reporter.log" 2>&1 < /dev/null &
  echo $! > "${REPORTER_PID_FILE}"
}

run_raft_prefetch() {
  local logf="$1"
  local rc

  {
    printf "[%s] Prefetching torchvision RAFT Large weights\n" "$(timestamp)"
    set +e
    "${PYTHON_BIN}" - <<'PY'
import os
os.environ.setdefault("TORCH_HOME", "/home/yudanni/hdd/.cache/torch")
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

weights = Raft_Large_Weights.DEFAULT
model = raft_large(weights=weights)
model.eval()
print("weights", weights)
print("model_ready", model.__class__.__name__)
PY
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
      printf "[%s] RAFT prefetch complete\n" "$(timestamp)"
    else
      printf "[%s] RAFT prefetch failed rc=%s\n" "$(timestamp)" "${rc}"
    fi
  } >> "${logf}" 2>&1
  return "${rc}"
}

run_hf_asset() {
  local id="$1"
  local logf="$2"
  local repo target idx rc
  local -a cmd

  repo="$(asset_repo "${id}")"
  target="$(asset_target "${id}")"

  mkdir -p "$(dirname "${target}")"

  cmd=("${DOWNLOADER}" "${repo}")
  if asset_is_dataset "${id}"; then
    cmd+=("--dataset")
  fi
  cmd+=("--local-dir" "${target}" "-x" "16")

  if [[ "${id}" == "openvid_subset" ]]; then
    cmd+=("--include" ".gitattributes" "OpenVid-1M.png")
    for idx in $(seq 0 23); do
      cmd+=("OpenVid_part${idx}.zip")
    done
  fi

  {
    printf "[%s] Command: " "$(timestamp)"
    printf "%q " "${cmd[@]}"
    printf "\n"
    set +e
    "${cmd[@]}"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
      printf "[%s] Download complete\n" "$(timestamp)"
    else
      printf "[%s] Download failed rc=%s\n" "$(timestamp)" "${rc}"
    fi
  } >> "${logf}" 2>&1
  return "${rc}"
}

run_asset_until_done() {
  local id="$1"
  local logf attempt

  logf="$(asset_log "${id}")"
  attempt=0

  rm -f "$(blocked_marker "${id}")"
  if [[ -f "$(done_marker "${id}")" ]]; then
    printf "[%s] Skip %s: already done\n" "$(timestamp)" "${id}" >> "${logf}"
    return 0
  fi

  echo "${id}" > "${CURRENT_ASSET_FILE}"

  while true; do
    attempt=$((attempt + 1))
    printf "[%s] Starting %s attempt %s\n" "$(timestamp)" "${id}" "${attempt}" >> "${logf}"

    if asset_is_raft "${id}"; then
      if run_raft_prefetch "${logf}"; then
        touch "$(done_marker "${id}")"
        return 0
      fi
    else
      if run_hf_asset "${id}" "${logf}"; then
        touch "$(done_marker "${id}")"
        return 0
      fi
    fi

    if detect_auth_blocker "${logf}"; then
      printf "Hugging Face auth required for %s\n" "$(asset_repo "${id}")" > "$(blocked_marker "${id}")"
      printf "[%s] BLOCKED: Hugging Face auth required\n" "$(timestamp)" >> "${logf}"
      return 2
    fi

    if detect_disk_blocker "${logf}"; then
      printf "Disk full while downloading %s\n" "$(asset_pretty "${id}")" > "$(blocked_marker "${id}")"
      printf "[%s] BLOCKED: disk full\n" "$(timestamp)" >> "${logf}"
      return 3
    fi

    printf "[%s] Transient failure for %s; retrying in 60s\n" "$(timestamp)" "${id}" >> "${logf}"
    sleep 60
  done
}

main() {
  mkdir -p "${MODEL_ROOT}" "${DATASET_ROOT}" "${LOG_ROOT}" "${STATE_ROOT}" "${HF_HOME}" "${TORCH_HOME}"
  setup_env

  [[ -x "${DOWNLOADER}" ]] || {
    printf "Missing %s\n" "${DOWNLOADER}" >&2
    exit 1
  }

  echo $$ > "${PID_FILE}"
  start_reporter

  for id in "${ASSETS[@]}"; do
    run_asset_until_done "${id}"
  done

  if [[ -x "${CHECKER}" ]]; then
    "${CHECKER}" --report-md >> "${REPORT_MD}" 2>/dev/null || true
  fi
  printf "[%s] All assets done\n" "$(timestamp)" >> "${LOG_ROOT}/video_da_runner.log"
}

main "$@"
