#!/usr/bin/env bash
set -euo pipefail

TOOLS_DIR="${TOOLS_DIR:-/home/yudanni/ssd/tools}"
DOWNLOADER="${DOWNLOADER:-/home/yudanni/ssd/tools/hf-downloader.sh}"
RUNNER="${RUNNER:-/home/yudanni/ssd/tools/run_video_da_downloads.sh}"
WATCHDOG="${WATCHDOG:-/home/yudanni/ssd/tools/watch_video_da_downloads.sh}"
REPORTER="${REPORTER:-/home/yudanni/ssd/tools/report_video_da_download_progress.sh}"

MODEL_ROOT="${MODEL_ROOT:-/home/yudanni/hdd/models}"
DATASET_ROOT="${DATASET_ROOT:-/home/yudanni/hdd/datasets}"
LOG_ROOT="${LOG_ROOT:-/home/yudanni/hdd/logs}"
STATE_ROOT="${STATE_ROOT:-/home/yudanni/hdd/logs/video_da_download_state}"
HF_HOME="${HF_HOME:-/home/yudanni/hdd/.cache/huggingface}"
TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-/home/yudanni/hdd/.cache/huggingface}"
TORCH_HOME="${TORCH_HOME:-/home/yudanni/hdd/.cache/torch}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PYTHON_BIN="${PYTHON_BIN:-/opt/miniconda3/bin/python3}"

ASSET_IDS=(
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
  date "+%Y-%m-%d %H:%M:%S %Z"
}

timestamp_iso() {
  date -Is
}

ensure_layout() {
  mkdir -p \
    "${TOOLS_DIR}" \
    "${MODEL_ROOT}" \
    "${DATASET_ROOT}" \
    "${LOG_ROOT}" \
    "${STATE_ROOT}" \
    "${HF_HOME}" \
    "${TORCH_HOME}"
}

setup_env() {
  export http_proxy="http://localhost:7890"
  export https_proxy="http://localhost:7890"
  export all_proxy="socks5://localhost:7890"
  export ALL_PROXY="socks5://localhost:7890"
  export HF_ENDPOINT="${HF_ENDPOINT}"
  export HF_HOME="${HF_HOME}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE}"
  export TORCH_HOME="${TORCH_HOME}"
}

runner_pidfile() {
  printf "%s\n" "${LOG_ROOT}/video_da_downloads.pid"
}

watchdog_pidfile() {
  printf "%s\n" "${LOG_ROOT}/video_da_watchdog.pid"
}

reporter_pidfile() {
  printf "%s\n" "${LOG_ROOT}/video_da_reporter.pid"
}

runner_log() {
  printf "%s\n" "${LOG_ROOT}/video_da_runner.log"
}

watchdog_log() {
  printf "%s\n" "${LOG_ROOT}/video_da_watchdog.log"
}

reporter_log() {
  printf "%s\n" "${LOG_ROOT}/video_da_reporter.log"
}

report_markdown() {
  printf "%s\n" "${LOG_ROOT}/video_da_download_progress.md"
}

current_asset_file() {
  printf "%s\n" "${STATE_ROOT}/current_asset"
}

all_done_file() {
  printf "%s\n" "${STATE_ROOT}/all.done"
}

asset_done_file() {
  printf "%s/%s.done\n" "${STATE_ROOT}" "$1"
}

asset_blocked_file() {
  printf "%s/%s.blocked\n" "${STATE_ROOT}" "$1"
}

asset_pidfile() {
  printf "%s/%s.pid\n" "${STATE_ROOT}" "$1"
}

asset_log() {
  printf "%s/video_da_%s.log\n" "${LOG_ROOT}" "$1"
}

asset_repo() {
  case "$1" in
    wan_ti2v_5b) printf "%s\n" "Wan-AI/Wan2.2-TI2V-5B" ;;
    languagebind_video_ft) printf "%s\n" "LanguageBind/LanguageBind_Video_FT" ;;
    languagebind_image) printf "%s\n" "LanguageBind/LanguageBind_Image" ;;
    languagebind_depth) printf "%s\n" "LanguageBind/LanguageBind_Depth" ;;
    depth_anything_v2_large) printf "%s\n" "depth-anything/Depth-Anything-V2-Large-hf" ;;
    msr_vtt) printf "%s\n" "VLM2Vec/MSR-VTT" ;;
    openvid_subset) printf "%s\n" "lodestones/OpenVid-1M" ;;
    raft_large) printf "%s\n" "__torchvision__/raft_large" ;;
    *)
      printf "Unknown asset id: %s\n" "$1" >&2
      return 1
      ;;
  esac
}

asset_pretty() {
  case "$1" in
    wan_ti2v_5b) printf "%s\n" "Wan-AI/Wan2.2-TI2V-5B" ;;
    languagebind_video_ft) printf "%s\n" "LanguageBind/LanguageBind_Video_FT" ;;
    languagebind_image) printf "%s\n" "LanguageBind/LanguageBind_Image" ;;
    languagebind_depth) printf "%s\n" "LanguageBind/LanguageBind_Depth" ;;
    depth_anything_v2_large) printf "%s\n" "depth-anything/Depth-Anything-V2-Large-hf" ;;
    msr_vtt) printf "%s\n" "VLM2Vec/MSR-VTT" ;;
    openvid_subset) printf "%s\n" "lodestones/OpenVid-1M subset" ;;
    raft_large) printf "%s\n" "torchvision RAFT Large weights" ;;
    *)
      printf "%s\n" "$1"
      ;;
  esac
}

asset_target() {
  case "$1" in
    wan_ti2v_5b) printf "%s\n" "${MODEL_ROOT}/Wan2.2-TI2V-5B" ;;
    languagebind_video_ft) printf "%s\n" "${MODEL_ROOT}/LanguageBind_Video_FT" ;;
    languagebind_image) printf "%s\n" "${MODEL_ROOT}/LanguageBind_Image" ;;
    languagebind_depth) printf "%s\n" "${MODEL_ROOT}/LanguageBind_Depth" ;;
    depth_anything_v2_large) printf "%s\n" "${MODEL_ROOT}/Depth-Anything-V2-Large-hf" ;;
    msr_vtt) printf "%s\n" "${DATASET_ROOT}/MSR-VTT" ;;
    openvid_subset) printf "%s\n" "${DATASET_ROOT}/OpenVid-1M-subset" ;;
    raft_large) printf "%s\n" "${TORCH_HOME}" ;;
    *)
      printf "Unknown asset id: %s\n" "$1" >&2
      return 1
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

read_pidfile() {
  local path="$1"
  if [[ -f "${path}" ]]; then
    tr -d ' \n' < "${path}"
  fi
}

pid_is_alive() {
  local pid="${1:-}"
  [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

pid_summary() {
  local path="$1"
  local pid
  pid="$(read_pidfile "${path}")"
  if [[ -z "${pid}" ]]; then
    printf "%s\n" "none"
  elif pid_is_alive "${pid}"; then
    printf "%s\n" "${pid}"
  else
    printf "stale:%s\n" "${pid}"
  fi
}

current_asset() {
  if [[ -f "$(current_asset_file)" ]]; then
    cat "$(current_asset_file)"
  fi
}

set_current_asset() {
  printf "%s\n" "$1" > "$(current_asset_file)"
}

clear_current_asset() {
  rm -f "$(current_asset_file)"
}

asset_include_args() {
  local id="$1"
  if [[ "${id}" != "openvid_subset" ]]; then
    return 0
  fi

  printf "%s\n" ".gitattributes"
  printf "%s\n" "OpenVid-1M.png"

  local idx
  for idx in $(seq 0 23); do
    printf "OpenVid_part%s.zip\n" "${idx}"
  done
}

build_hf_command() {
  local id="$1"
  local cmd=("${DOWNLOADER}" "$(asset_repo "${id}")")
  local includes=()

  if asset_is_dataset "${id}"; then
    cmd+=("--dataset")
  fi

  cmd+=("--local-dir" "$(asset_target "${id}")" "-x" "16")

  if [[ "${id}" == "openvid_subset" ]]; then
    mapfile -t includes < <(asset_include_args "${id}")
    cmd+=("--include")
    cmd+=("${includes[@]}")
  fi

  printf "%q " "${cmd[@]}"
  printf "\n"
}

detect_auth_blocker() {
  local log_path="$1"
  [[ -f "${log_path}" ]] || return 1
  tail -n 50 "${log_path}" | grep -Eiq \
    'requires authentication|needs a username for git auth|HTTP status.*(401|403)|Unexpected HTTP status.*(401|403)'
}

detect_disk_blocker() {
  local log_path="$1"
  [[ -f "${log_path}" ]] || return 1
  tail -n 50 "${log_path}" | grep -Eiq \
    'No space left on device|Disk quota exceeded|disk full|quota exceeded'
}

mark_blocked() {
  local id="$1"
  local reason="$2"
  printf "%s\n" "${reason}" > "$(asset_blocked_file "${id}")"
}

blocked_reason() {
  local id="$1"
  local path
  path="$(asset_blocked_file "${id}")"
  if [[ -f "${path}" ]]; then
    cat "${path}"
  fi
}

list_unfinished_assets() {
  local id
  for id in "${ASSET_IDS[@]}"; do
    if [[ ! -f "$(asset_done_file "${id}")" ]]; then
      printf "%s\n" "${id}"
    fi
  done
}

first_unfinished_asset() {
  local id
  while IFS= read -r id; do
    printf "%s\n" "${id}"
    return 0
  done < <(list_unfinished_assets)
  return 1
}

runner_pid() {
  read_pidfile "$(runner_pidfile)"
}

watchdog_pid() {
  read_pidfile "$(watchdog_pidfile)"
}

reporter_pid() {
  read_pidfile "$(reporter_pidfile)"
}

asset_status() {
  local id="$1"
  local current
  local active_runner_pid

  if [[ -f "$(asset_done_file "${id}")" ]]; then
    printf "%s\n" "done"
    return 0
  fi

  if [[ -f "$(asset_blocked_file "${id}")" ]]; then
    printf "%s\n" "blocked"
    return 0
  fi

  current="$(current_asset 2>/dev/null || true)"
  active_runner_pid="$(runner_pid 2>/dev/null || true)"

  if [[ -n "${current}" && "${current}" == "${id}" ]] && pid_is_alive "${active_runner_pid}"; then
    printf "%s\n" "running"
    return 0
  fi

  printf "%s\n" "pending"
}

tunnel_probe() {
  setup_env
  curl -fsSIL --max-time 20 "${HF_ENDPOINT}" >/dev/null
}
