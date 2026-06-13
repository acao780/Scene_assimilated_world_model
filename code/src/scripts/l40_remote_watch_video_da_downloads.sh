#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/video_da_download_common.sh"

WATCH_INTERVAL_SECONDS="${WATCH_INTERVAL_SECONDS:-300}"

watchdog_cleanup() {
  local rc=$?
  rm -f "$(watchdog_pidfile)"
  exit "${rc}"
}

trap watchdog_cleanup EXIT

watch_log() {
  printf "[%s] %s\n" "$(timestamp_iso)" "$*" >> "$(watchdog_log)"
}

diagnose_log() {
  local id="$1"
  local log_path

  log_path="$(asset_log "${id}")"
  if detect_auth_blocker "${log_path}"; then
    printf "%s\n" "auth"
    return 0
  fi

  if detect_disk_blocker "${log_path}"; then
    printf "%s\n" "disk"
    return 0
  fi

  if [[ -f "${log_path}" ]] && tail -n 50 "${log_path}" | grep -Eiq \
    'timed out|Connection reset|Temporary failure|Unexpected HTTP status|Connection closed|network'; then
    printf "%s\n" "network"
    return 0
  fi

  printf "%s\n" "unknown"
}

restart_runner() {
  local mode="$1"
  local target="${2:-}"
  local pid

  if [[ "${mode}" == "asset" ]]; then
    nohup "${RUNNER}" asset "${target}" >> "$(runner_log)" 2>&1 < /dev/null &
  else
    nohup "${RUNNER}" resume >> "$(runner_log)" 2>&1 < /dev/null &
  fi

  pid=$!
  printf "%s\n" "${pid}" > "$(runner_pidfile)"

  if [[ -n "${target}" ]]; then
    watch_log "runner_restarted pid=${pid} mode=${mode} target=${target}"
  else
    watch_log "runner_restarted pid=${pid} mode=${mode}"
  fi
}

main() {
  local runner_pid_value
  local target_asset
  local diagnosis
  local child_pid

  ensure_layout
  printf "%s\n" "$$" > "$(watchdog_pidfile)"
  touch "$(watchdog_log)"

  while true; do
    if [[ -f "$(all_done_file)" ]]; then
      watch_log "all_assets_done=true watchdog_exiting=true"
      exit 0
    fi

    target_asset="$(current_asset 2>/dev/null || true)"
    if [[ -z "${target_asset}" ]]; then
      target_asset="$(first_unfinished_asset 2>/dev/null || true)"
    fi

    if [[ -n "${target_asset}" && -f "$(asset_blocked_file "${target_asset}")" ]]; then
      watch_log "blocked_asset=${target_asset} reason=$(blocked_reason "${target_asset}")"
      exit 2
    fi

    runner_pid_value="$(runner_pid 2>/dev/null || true)"
    if pid_is_alive "${runner_pid_value}"; then
      if [[ -n "${target_asset}" ]]; then
        child_pid="$(read_pidfile "$(asset_pidfile "${target_asset}")")"
      else
        child_pid=""
      fi

      if tunnel_probe; then
        watch_log "heartbeat runner_pid=${runner_pid_value} active_asset=${target_asset:-none} asset_pid=${child_pid:-none} tunnel=up"
      else
        watch_log "heartbeat runner_pid=${runner_pid_value} active_asset=${target_asset:-none} asset_pid=${child_pid:-none} tunnel=down"
      fi

      if [[ -n "${target_asset}" && -n "${child_pid}" ]] && ! pid_is_alive "${child_pid}" && [[ ! -f "$(asset_done_file "${target_asset}")" ]]; then
        watch_log "runner_alive_but_asset_process_missing target_asset=${target_asset} asset_pid=${child_pid}"
      fi

      sleep "${WATCH_INTERVAL_SECONDS}"
      continue
    fi

    if [[ -z "${target_asset}" ]]; then
      watch_log "no_unfinished_assets_found=true watchdog_exiting=true"
      touch "$(all_done_file)"
      exit 0
    fi

    if ! tunnel_probe; then
      watch_log "runner_missing target_asset=${target_asset} tunnel=down waiting_for_recovery=true"
      sleep "${WATCH_INTERVAL_SECONDS}"
      continue
    fi

    if [[ -f "$(asset_log "${target_asset}")" ]]; then
      {
        printf "\n[%s] Last 50 log lines for %s\n" "$(timestamp_iso)" "${target_asset}"
        tail -n 50 "$(asset_log "${target_asset}")" 2>/dev/null || true
      } >> "$(watchdog_log)"
    fi

    diagnosis="$(diagnose_log "${target_asset}")"
    case "${diagnosis}" in
      auth)
        mark_blocked "${target_asset}" "Hugging Face auth required for $(asset_repo "${target_asset}")"
        watch_log "blocked_asset=${target_asset} repo=$(asset_repo "${target_asset}") reason=auth_required"
        exit 2
        ;;
      disk)
        mark_blocked "${target_asset}" "Disk full while downloading $(asset_pretty "${target_asset}")"
        watch_log "blocked_asset=${target_asset} reason=disk_full"
        exit 2
        ;;
      *)
        watch_log "runner_missing target_asset=${target_asset} diagnosis=${diagnosis} action=restart"
        restart_runner asset "${target_asset}"
        ;;
    esac

    sleep "${WATCH_INTERVAL_SECONDS}"
  done
}

main "$@"
