#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/video_da_download_common.sh"

REPORT_INTERVAL_SECONDS="${REPORT_INTERVAL_SECONDS:-3600}"

reporter_cleanup() {
  local rc=$?
  rm -f "$(reporter_pidfile)"
  exit "${rc}"
}

trap reporter_cleanup EXIT

directory_size() {
  local path="$1"
  if [[ -d "${path}" ]]; then
    du -sh "${path}" 2>/dev/null | awk '{print $1}'
  else
    printf "%s\n" "0"
  fi
}

append_report() {
  local tunnel_state
  local id
  local status
  local active_assets=()

  ensure_layout
  if tunnel_probe; then
    tunnel_state="up"
  else
    tunnel_state="down"
  fi

  {
    printf "\n## %s\n\n" "$(timestamp_iso)"
    printf -- "- tunnel status: %s\n" "${tunnel_state}"
    printf -- "- runner pid: %s\n" "$(pid_summary "$(runner_pidfile)")"
    printf -- "- watchdog pid: %s\n" "$(pid_summary "$(watchdog_pidfile)")"
    printf -- "- reporter pid: %s\n\n" "$$"

    printf "### Asset Status\n"
    for id in "${ASSET_IDS[@]}"; do
      status="$(asset_status "${id}")"
      printf -- "- %s: %s\n" "$(asset_pretty "${id}")" "${status}"
      if [[ "${status}" == "running" ]]; then
        active_assets+=("${id}")
      fi
    done

    printf "\n### Directory Sizes\n"
    for id in "${ASSET_IDS[@]}"; do
      printf -- "- %s: %s\n" "$(asset_target "${id}")" "$(directory_size "$(asset_target "${id}")")"
    done

    printf "\n### Disk Summary\n"
    printf "```text\n"
    df -h "${MODEL_ROOT}" "${DATASET_ROOT}" "${LOG_ROOT}" 2>/dev/null | awk '!seen[$0]++'
    printf "```\n"

    printf "\n### Active Log Tails\n"
    if [[ ${#active_assets[@]} -eq 0 ]]; then
      printf -- "- none\n"
    else
      for id in "${active_assets[@]}"; do
        printf "\n#### %s\n" "$(asset_pretty "${id}")"
        printf "```text\n"
        tail -n 10 "$(asset_log "${id}")" 2>/dev/null || true
        printf "```\n"
      done
    fi
  } >> "$(report_markdown)"
}

main() {
  ensure_layout
  printf "%s\n" "$$" > "$(reporter_pidfile)"
  touch "$(report_markdown)" "$(reporter_log)"

  append_report
  while true; do
    sleep "${REPORT_INTERVAL_SECONDS}"
    append_report
  done
}

main "$@"
