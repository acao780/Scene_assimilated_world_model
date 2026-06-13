#!/usr/bin/env bash
set -euo pipefail

LOCAL_PROJECT_ROOT="${LOCAL_PROJECT_ROOT:-/Volumes/UBag/Documents/Homeworks/DA/final_project}"
LOCAL_DOWNLOADER="${LOCAL_DOWNLOADER:-/Volumes/UBag/Documents/Researches/WorldModel/l40server/hf-downloader.sh}"
SSH_KEY="${SSH_KEY:-/Users/danielyu/.ssh/id_ed25519_l40}"
SSH_HOST="${SSH_HOST:-172.16.43.21}"
SSH_PORT="${SSH_PORT:-2222}"
SSH_USER="${SSH_USER:-yudanni}"

REMOTE_TOOLS_DIR="${REMOTE_TOOLS_DIR:-/home/yudanni/ssd/tools}"
REMOTE_MODEL_ROOT="${REMOTE_MODEL_ROOT:-/home/yudanni/hdd/models}"
REMOTE_DATASET_ROOT="${REMOTE_DATASET_ROOT:-/home/yudanni/hdd/datasets}"
REMOTE_LOG_ROOT="${REMOTE_LOG_ROOT:-/home/yudanni/hdd/logs}"
REMOTE_HF_CACHE="${REMOTE_HF_CACHE:-/home/yudanni/hdd/.cache/huggingface}"
REMOTE_TORCH_CACHE="${REMOTE_TORCH_CACHE:-/home/yudanni/hdd/.cache/torch}"

LOCAL_STATE_DIR="${LOCAL_STATE_DIR:-${LOCAL_PROJECT_ROOT}/outputs/l40_video_da_setup}"
LOCAL_TUNNEL_LOG="${LOCAL_TUNNEL_LOG:-${LOCAL_STATE_DIR}/video_da_tunnel.log}"
LOCAL_TUNNEL_PID="${LOCAL_TUNNEL_PID:-${LOCAL_STATE_DIR}/video_da_tunnel.pid}"
LOCAL_CONTROL_PATH="${LOCAL_CONTROL_PATH:-${LOCAL_STATE_DIR}/video_da_tunnel.sock}"

SSH_BASE=(
  ssh
  -F /dev/null
  -S "${LOCAL_CONTROL_PATH}"
  -i "${SSH_KEY}"
  -p "${SSH_PORT}"
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
  -o ExitOnForwardFailure=yes
  "${SSH_USER}@${SSH_HOST}"
)

RSYNC_SSH="ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"

timestamp() {
  date "+%Y-%m-%d %H:%M:%S %Z"
}

log() {
  printf "[%s] %s\n" "$(timestamp)" "$*"
}

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    printf "Missing required file: %s\n" "${path}" >&2
    exit 1
  fi
}

check_local_proxy() {
  python3 - <<'PY'
import socket
s = socket.create_connection(("127.0.0.1", 7890), timeout=5)
s.close()
print("local_proxy_socket_ok")
PY
}

capture_tunnel_pid() {
  local pid
  pid="$(pgrep -n -f "ssh .* -R 7890:localhost:7890 .*${SSH_USER}@${SSH_HOST}" || true)"
  if [[ -z "${pid}" ]]; then
    pid="$(pgrep -n -f "autossh .* -R 7890:localhost:7890 .*${SSH_USER}@${SSH_HOST}" || true)"
  fi

  if [[ -z "${pid}" ]]; then
    printf "Unable to capture reverse tunnel PID\n" >&2
    return 1
  fi

  printf "%s\n" "${pid}" > "${LOCAL_TUNNEL_PID}"
}

existing_tunnel_pid() {
  pgrep -n -f "autossh .* -R 7890:localhost:7890 .*${SSH_USER}@${SSH_HOST}" || \
    pgrep -n -f "ssh .* -R 7890:localhost:7890 .*${SSH_USER}@${SSH_HOST}" || true
}

start_tunnel() {
  local existing_pid

  mkdir -p "${LOCAL_STATE_DIR}"
  touch "${LOCAL_TUNNEL_LOG}"

  if [[ -S "${LOCAL_CONTROL_PATH}" ]] && ssh -S "${LOCAL_CONTROL_PATH}" -O check "${SSH_USER}@${SSH_HOST}" >/dev/null 2>&1; then
    log "Reusing existing control-master tunnel"
    existing_pid="$(existing_tunnel_pid)"
    if [[ -n "${existing_pid}" ]]; then
      printf "%s\n" "${existing_pid}" > "${LOCAL_TUNNEL_PID}"
    fi
    return 0
  fi

  existing_pid="$(existing_tunnel_pid)"
  if [[ -n "${existing_pid}" ]] && kill -0 "${existing_pid}" 2>/dev/null; then
    log "Stopping stale reverse tunnel pid=${existing_pid} before creating control master"
    kill "${existing_pid}" 2>/dev/null || true
    sleep 1
  fi

  if command -v autossh >/dev/null 2>&1; then
    log "Starting autossh reverse tunnel"
    AUTOSSH_GATETIME=0 AUTOSSH_LOGFILE="${LOCAL_TUNNEL_LOG}" \
      nohup autossh -M 0 -N \
        -F /dev/null \
        -i "${SSH_KEY}" \
        -p "${SSH_PORT}" \
        -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null \
        -o ServerAliveInterval=30 \
        -o ServerAliveCountMax=3 \
        -o ExitOnForwardFailure=yes \
        -R 7890:localhost:7890 \
        "${SSH_USER}@${SSH_HOST}" \
        >> "${LOCAL_TUNNEL_LOG}" 2>&1 &
    printf "%s\n" "$!" > "${LOCAL_TUNNEL_PID}"
    return 0
  fi

  rm -f "${LOCAL_CONTROL_PATH}"
  log "autossh unavailable, falling back to ssh control-master reverse tunnel"
  ssh -M -f -N \
    -F /dev/null \
    -S "${LOCAL_CONTROL_PATH}" \
    -i "${SSH_KEY}" \
    -p "${SSH_PORT}" \
    -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/dev/null \
    -o ControlMaster=yes \
    -o ControlPersist=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    -o ExitOnForwardFailure=yes \
    -R 7890:localhost:7890 \
    "${SSH_USER}@${SSH_HOST}" \
    >> "${LOCAL_TUNNEL_LOG}" 2>&1
  capture_tunnel_pid
}

remote_shell() {
  "${SSH_BASE[@]}" "$@"
}

verify_remote_proxy() {
  remote_shell \
    'export http_proxy="http://localhost:7890"; export https_proxy="http://localhost:7890"; export all_proxy="socks5://localhost:7890"; export ALL_PROXY="socks5://localhost:7890"; export HF_ENDPOINT="https://hf-mirror.com"; curl -fsSIL --max-time 20 "$HF_ENDPOINT" >/dev/null'
}

prepare_remote_dirs() {
  remote_shell \
    "mkdir -p '${REMOTE_TOOLS_DIR}' '${REMOTE_MODEL_ROOT}' '${REMOTE_DATASET_ROOT}' '${REMOTE_LOG_ROOT}' '${REMOTE_HF_CACHE}' '${REMOTE_TORCH_CACHE}'"
}

stage_files() {
  rsync -av -e "${RSYNC_SSH}" "${LOCAL_DOWNLOADER}" "${SSH_USER}@${SSH_HOST}:${REMOTE_TOOLS_DIR}/hf-downloader.sh"
  rsync -av -e "${RSYNC_SSH}" \
    "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_video_da_download_common.sh" \
    "${SSH_USER}@${SSH_HOST}:${REMOTE_TOOLS_DIR}/video_da_download_common.sh"
  rsync -av -e "${RSYNC_SSH}" \
    "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_run_video_da_downloads.sh" \
    "${SSH_USER}@${SSH_HOST}:${REMOTE_TOOLS_DIR}/run_video_da_downloads.sh"
  rsync -av -e "${RSYNC_SSH}" \
    "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_watch_video_da_downloads.sh" \
    "${SSH_USER}@${SSH_HOST}:${REMOTE_TOOLS_DIR}/watch_video_da_downloads.sh"
  rsync -av -e "${RSYNC_SSH}" \
    "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_report_video_da_download_progress.sh" \
    "${SSH_USER}@${SSH_HOST}:${REMOTE_TOOLS_DIR}/report_video_da_download_progress.sh"

  remote_shell \
    "chmod +x '${REMOTE_TOOLS_DIR}/hf-downloader.sh' '${REMOTE_TOOLS_DIR}/video_da_download_common.sh' '${REMOTE_TOOLS_DIR}/run_video_da_downloads.sh' '${REMOTE_TOOLS_DIR}/watch_video_da_downloads.sh' '${REMOTE_TOOLS_DIR}/report_video_da_download_progress.sh'"
}

launch_remote_background_jobs() {
  remote_shell "
    if [[ -f '${REMOTE_LOG_ROOT}/video_da_downloads.pid' ]] && kill -0 \$(cat '${REMOTE_LOG_ROOT}/video_da_downloads.pid') 2>/dev/null; then kill \$(cat '${REMOTE_LOG_ROOT}/video_da_downloads.pid') 2>/dev/null || true; fi
    if [[ -f '${REMOTE_LOG_ROOT}/video_da_watchdog.pid' ]] && kill -0 \$(cat '${REMOTE_LOG_ROOT}/video_da_watchdog.pid') 2>/dev/null; then kill \$(cat '${REMOTE_LOG_ROOT}/video_da_watchdog.pid') 2>/dev/null || true; fi
    if [[ -f '${REMOTE_LOG_ROOT}/video_da_reporter.pid' ]] && kill -0 \$(cat '${REMOTE_LOG_ROOT}/video_da_reporter.pid') 2>/dev/null; then kill \$(cat '${REMOTE_LOG_ROOT}/video_da_reporter.pid') 2>/dev/null || true; fi
    sleep 1
    nohup '${REMOTE_TOOLS_DIR}/run_video_da_downloads.sh' resume >> '${REMOTE_LOG_ROOT}/video_da_runner.log' 2>&1 < /dev/null &
    echo \$! > '${REMOTE_LOG_ROOT}/video_da_downloads.pid'
    nohup '${REMOTE_TOOLS_DIR}/watch_video_da_downloads.sh' >> '${REMOTE_LOG_ROOT}/video_da_watchdog.log' 2>&1 < /dev/null &
    echo \$! > '${REMOTE_LOG_ROOT}/video_da_watchdog.pid'
    nohup '${REMOTE_TOOLS_DIR}/report_video_da_download_progress.sh' >> '${REMOTE_LOG_ROOT}/video_da_reporter.log' 2>&1 < /dev/null &
    echo \$! > '${REMOTE_LOG_ROOT}/video_da_reporter.pid'
  "
}

show_monitoring_commands() {
  cat <<EOF
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'ps -fp \$(cat ${REMOTE_LOG_ROOT}/video_da_downloads.pid ${REMOTE_LOG_ROOT}/video_da_watchdog.pid ${REMOTE_LOG_ROOT}/video_da_reporter.pid 2>/dev/null)'
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'tail -n 80 ${REMOTE_LOG_ROOT}/video_da_download_progress.md'
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'du -sh ${REMOTE_MODEL_ROOT}/* ${REMOTE_DATASET_ROOT}/* 2>/dev/null | sort -h'
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'tail -n 80 ${REMOTE_LOG_ROOT}/video_da_*.log'
EOF
}

main() {
  require_file "${LOCAL_DOWNLOADER}"
  require_file "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_video_da_download_common.sh"
  require_file "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_run_video_da_downloads.sh"
  require_file "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_watch_video_da_downloads.sh"
  require_file "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_report_video_da_download_progress.sh"

  check_local_proxy
  start_tunnel
  verify_remote_proxy
  prepare_remote_dirs
  stage_files
  launch_remote_background_jobs
  show_monitoring_commands
}

main "$@"
