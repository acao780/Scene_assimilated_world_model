#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/video_da_download_common.sh"

ACTIVE_ASSET=""

runner_cleanup() {
  local rc=$?

  rm -f "$(runner_pidfile)"
  if [[ -n "${ACTIVE_ASSET}" ]]; then
    rm -f "$(asset_pidfile "${ACTIVE_ASSET}")"
  fi

  if [[ ${rc} -eq 0 ]]; then
    clear_current_asset
  fi

  exit "${rc}"
}

trap runner_cleanup EXIT

log_line() {
  local target_log="$1"
  shift
  printf "[%s] %s\n" "$(timestamp_iso)" "$*" | tee -a "${target_log}"
}

run_raft_prefetch() {
  local log_path="$1"
  local child_pid

  {
    {
      printf "[%s] Prefetching torchvision RAFT Large weights into %s\n" "$(timestamp_iso)" "${TORCH_HOME}"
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
      printf "[%s] Prefetch complete\n" "$(timestamp_iso)"
    } >> "${log_path}" 2>&1 &
    child_pid=$!
    printf "%s\n" "${child_pid}" > "$(asset_pidfile "${ACTIVE_ASSET}")"
    wait "${child_pid}"
  }
}

run_hf_asset() {
  local id="$1"
  local log_path="$2"
  local cmd_string
  local child_pid

  cmd_string="$(build_hf_command "${id}")"
  {
    {
      printf "[%s] Running asset=%s target=%s\n" "$(timestamp_iso)" "${id}" "$(asset_target "${id}")"
      printf "[%s] Command: %s\n" "$(timestamp_iso)" "${cmd_string}"
      eval "${cmd_string}"
      printf "[%s] Asset completed successfully\n" "$(timestamp_iso)"
    } >> "${log_path}" 2>&1 &
    child_pid=$!
    printf "%s\n" "${child_pid}" > "$(asset_pidfile "${ACTIVE_ASSET}")"
    wait "${child_pid}"
  }
}

run_asset() {
  local id="$1"
  local log_path

  ensure_layout
  setup_env

  log_path="$(asset_log "${id}")"
  mkdir -p "$(dirname "$(asset_target "${id}")")"

  if [[ -f "$(asset_done_file "${id}")" ]]; then
    log_line "${log_path}" "Skipping ${id}: already done"
    return 0
  fi

  rm -f "$(asset_blocked_file "${id}")"
  ACTIVE_ASSET="${id}"
  set_current_asset "${id}"
  printf "%s\n" "$$" > "$(asset_pidfile "${id}")"

  if asset_is_raft "${id}"; then
    run_raft_prefetch "${log_path}"
  else
    run_hf_asset "${id}" "${log_path}"
  fi

  touch "$(asset_done_file "${id}")"
  rm -f "$(asset_blocked_file "${id}")"
  rm -f "$(asset_pidfile "${id}")"
}

resume_all() {
  local id

  rm -f "$(all_done_file)"

  for id in "${ASSET_IDS[@]}"; do
    if [[ -f "$(asset_done_file "${id}")" ]]; then
      continue
    fi

    if ! run_asset "${id}"; then
      if detect_auth_blocker "$(asset_log "${id}")"; then
        mark_blocked "${id}" "Hugging Face auth required for $(asset_repo "${id}")"
        printf "[%s] Blocking on Hugging Face auth for %s\n" "$(timestamp_iso)" "$(asset_repo "${id}")" >> "$(asset_log "${id}")"
        return 2
      fi

      if detect_disk_blocker "$(asset_log "${id}")"; then
        mark_blocked "${id}" "Disk full while downloading $(asset_pretty "${id}")"
        printf "[%s] Blocking on disk capacity for %s\n" "$(timestamp_iso)" "$(asset_pretty "${id}")" >> "$(asset_log "${id}")"
        return 3
      fi

      printf "[%s] Transient failure for %s; runner exiting for watchdog restart\n" "$(timestamp_iso)" "${id}" >> "$(asset_log "${id}")"
      return 1
    fi
  done

  touch "$(all_done_file)"
  return 0
}

main() {
  ensure_layout
  printf "%s\n" "$$" > "$(runner_pidfile)"

  case "${1:-resume}" in
    resume)
      resume_all
      ;;
    asset)
      if [[ $# -lt 2 ]]; then
        printf "Usage: %s asset <asset_id>\n" "$0" >&2
        exit 64
      fi
      run_asset "$2"
      ;;
    status)
      local id
      for id in "${ASSET_IDS[@]}"; do
        printf "%-24s %s\n" "${id}" "$(asset_status "${id}")"
      done
      ;;
    *)
      printf "Usage: %s [resume|asset <asset_id>|status]\n" "$0" >&2
      exit 64
      ;;
  esac
}

main "$@"
