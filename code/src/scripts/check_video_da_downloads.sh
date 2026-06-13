#!/usr/bin/env bash
set -euo pipefail

MODEL_ROOT="/home/yudanni/hdd/models"
DATASET_ROOT="/home/yudanni/hdd/datasets"
LOG_ROOT="/home/yudanni/hdd/logs"
STATE_ROOT="${LOG_ROOT}/video_da_state"

HF_ENDPOINT="https://hf-mirror.com"
HF_HOME="/home/yudanni/hdd/.cache/huggingface"
TRANSFORMERS_CACHE="/home/yudanni/hdd/.cache/huggingface"
TORCH_HOME="/home/yudanni/hdd/.cache/torch"

PID_FILE="${LOG_ROOT}/video_da_downloads.pid"
REPORTER_PID_FILE="${LOG_ROOT}/video_da_reporter.pid"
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
  export all_proxy="http://localhost:7890"
  export ALL_PROXY="http://localhost:7890"
  export HF_ENDPOINT="${HF_ENDPOINT}"
  export HF_HOME="${HF_HOME}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
  export TORCH_HOME="${TORCH_HOME}"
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
    *)
      echo "$1"
      ;;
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
      echo "$1"
      ;;
  esac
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

runner_pid() {
  [[ -f "${PID_FILE}" ]] && cat "${PID_FILE}" || true
}

reporter_pid() {
  [[ -f "${REPORTER_PID_FILE}" ]] && cat "${REPORTER_PID_FILE}" || true
}

pid_summary() {
  local pid="$1"

  if [[ -z "${pid}" ]]; then
    echo "none"
  elif kill -0 "${pid}" 2>/dev/null; then
    echo "${pid}"
  else
    echo "stale:${pid}"
  fi
}

current_asset() {
  [[ -f "${CURRENT_ASSET_FILE}" ]] && cat "${CURRENT_ASSET_FILE}" || true
}

asset_status() {
  local id="$1"
  local current runner

  if [[ -f "$(done_marker "${id}")" ]]; then
    echo "done"
    return
  fi

  if [[ -f "$(blocked_marker "${id}")" ]]; then
    echo "blocked"
    return
  fi

  current="$(current_asset)"
  runner="$(runner_pid)"

  if [[ "${current}" == "${id}" ]] && [[ -n "${runner}" ]] && kill -0 "${runner}" 2>/dev/null; then
    echo "running"
  else
    echo "pending"
  fi
}

dir_size() {
  local path="$1"

  if [[ -e "${path}" ]]; then
    du -sh "${path}" 2>/dev/null | awk '{print $1}'
  else
    echo "0"
  fi
}

tunnel_status() {
  setup_env
  if curl -fsSIL --max-time 20 "${HF_ENDPOINT}" >/dev/null 2>&1; then
    echo "up"
  else
    echo "down"
  fi
}

print_markdown() {
  local tstate current id status

  tstate="$(tunnel_status)"
  current="$(current_asset)"

  printf "\n## %s\n\n" "$(timestamp)"
  printf -- "- tunnel status: %s\n" "${tstate}"
  printf -- "- download pid: %s\n" "$(pid_summary "$(runner_pid)")"
  printf -- "- reporter pid: %s\n" "$(pid_summary "$(reporter_pid)")"
  printf -- "- current asset: %s\n\n" "${current:-none}"

  printf "### Asset Status\n"
  for id in "${ASSETS[@]}"; do
    status="$(asset_status "${id}")"
    printf -- "- %s: %s\n" "$(asset_pretty "${id}")" "${status}"
  done

  printf "\n### Directory Sizes\n"
  for id in "${ASSETS[@]}"; do
    printf -- "- %s: %s\n" "$(asset_target "${id}")" "$(dir_size "$(asset_target "${id}")")"
  done

  printf "\n### Disk Summary\n"
  printf '%s\n' '```text'
  df -h "${MODEL_ROOT}" "${DATASET_ROOT}" "${LOG_ROOT}" 2>/dev/null | awk '!seen[$0]++'
  printf '%s\n' '```'

  printf "\n### Active Log Tail\n"
  if [[ -n "${current}" ]] && [[ -f "$(asset_log "${current}")" ]]; then
    printf '%s\n' '```text'
    tail -n 10 "$(asset_log "${current}")" 2>/dev/null || true
    printf '%s\n' '```'
  else
    printf -- "- none\n"
  fi
}

print_text() {
  local tstate current id

  tstate="$(tunnel_status)"
  current="$(current_asset)"

  printf "timestamp: %s\n" "$(timestamp)"
  printf "tunnel: %s\n" "${tstate}"
  printf "download pid: %s\n" "$(pid_summary "$(runner_pid)")"
  printf "reporter pid: %s\n" "$(pid_summary "$(reporter_pid)")"
  printf "current asset: %s\n\n" "${current:-none}"

  for id in "${ASSETS[@]}"; do
    printf "%-34s  %-8s  %s  %s\n" \
      "$(asset_pretty "${id}")" \
      "$(asset_status "${id}")" \
      "$(dir_size "$(asset_target "${id}")")" \
      "$(asset_target "${id}")"
  done

  printf "\n--- disk ---\n"
  df -h "${MODEL_ROOT}" "${DATASET_ROOT}" "${LOG_ROOT}" 2>/dev/null | awk '!seen[$0]++'

  printf "\n--- active log tail ---\n"
  if [[ -n "${current}" ]] && [[ -f "$(asset_log "${current}")" ]]; then
    tail -n 20 "$(asset_log "${current}")"
  else
    printf "none\n"
  fi
}

main() {
  if [[ "${1:-}" == "--report-md" ]]; then
    print_markdown
  else
    print_text
  fi
}

main "$@"
