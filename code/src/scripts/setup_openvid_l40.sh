#!/usr/bin/env bash
set -euo pipefail

LOCAL_PROJECT_ROOT="${LOCAL_PROJECT_ROOT:-/Volumes/UBag/Documents/Homeworks/DA/final_project}"
LOCAL_DOWNLOADER="${LOCAL_DOWNLOADER:-/Volumes/UBag/Documents/Researches/WorldModel/l40server/hf-downloader.sh}"
SSH_KEY="${SSH_KEY:-/Users/danielyu/.ssh/id_ed25519_l40}"
SSH_HOST="${SSH_HOST:-172.16.43.21}"
SSH_PORT="${SSH_PORT:-2222}"
SSH_USER="${SSH_USER:-yudanni}"

REMOTE_TOOLS_DIR="${REMOTE_TOOLS_DIR:-/home/yudanni/ssd/tools}"
REMOTE_DATASET_ROOT="${REMOTE_DATASET_ROOT:-/home/yudanni/hdd/datasets}"
REMOTE_LOG_ROOT="${REMOTE_LOG_ROOT:-/home/yudanni/hdd/logs}"
REMOTE_HF_CACHE="${REMOTE_HF_CACHE:-/home/yudanni/hdd/.cache/huggingface}"

LOCAL_STATE_DIR="${LOCAL_STATE_DIR:-${LOCAL_PROJECT_ROOT}/outputs/l40_openvid_setup}"
LOCAL_TUNNEL_LOG="${LOCAL_TUNNEL_LOG:-${LOCAL_STATE_DIR}/openvid_tunnel.log}"
LOCAL_TUNNEL_PID="${LOCAL_TUNNEL_PID:-${LOCAL_STATE_DIR}/openvid_tunnel.pid}"
# Keep the control socket short; macOS Unix-domain socket paths have a small
# limit and the project path is too deep for OpenSSH's temporary suffix.
LOCAL_CONTROL_PATH="${LOCAL_CONTROL_PATH:-/tmp/l40_openvid_${USER:-codex}.sock}"

REMOTE_DOWNLOADER="${REMOTE_TOOLS_DIR}/hf-downloader.sh"
REMOTE_SCRIPT="${REMOTE_TOOLS_DIR}/openvid_subset_download.sh"
REMOTE_PID="${REMOTE_LOG_ROOT}/openvid_subset_download.pid"
REMOTE_LAUNCHER_LOG="${REMOTE_LOG_ROOT}/openvid_subset_launcher.log"

SSH_COMMON=(
  -F /dev/null
  -S "${LOCAL_CONTROL_PATH}"
  -i "${SSH_KEY}"
  -p "${SSH_PORT}"
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
)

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

start_tunnel() {
  mkdir -p "${LOCAL_STATE_DIR}"
  touch "${LOCAL_TUNNEL_LOG}"

  if [[ -S "${LOCAL_CONTROL_PATH}" ]] && ssh -F /dev/null -S "${LOCAL_CONTROL_PATH}" -O check -p "${SSH_PORT}" "${SSH_USER}@${SSH_HOST}" >/dev/null 2>&1; then
    log "Reusing existing OpenVid control-master tunnel"
    return 0
  fi

  rm -f "${LOCAL_CONTROL_PATH}"
  log "Starting OpenVid reverse proxy control-master tunnel"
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

  pgrep -n -f "ssh .* -R 7890:localhost:7890 .*${SSH_USER}@${SSH_HOST}" > "${LOCAL_TUNNEL_PID}" || true
}

remote_shell() {
  ssh "${SSH_COMMON[@]}" "${SSH_USER}@${SSH_HOST}" "$@"
}

stage_files() {
  local rsync_ssh

  rsync_ssh="ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"
  remote_shell "mkdir -p '${REMOTE_TOOLS_DIR}' '${REMOTE_DATASET_ROOT}' '${REMOTE_LOG_ROOT}' '${REMOTE_HF_CACHE}'"
  rsync -av -e "${rsync_ssh}" "${LOCAL_DOWNLOADER}" "${SSH_USER}@${SSH_HOST}:${REMOTE_DOWNLOADER}"
  rsync -av -e "${rsync_ssh}" "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_openvid_subset_download.sh" "${SSH_USER}@${SSH_HOST}:${REMOTE_SCRIPT}"
  remote_shell "chmod +x '${REMOTE_DOWNLOADER}' '${REMOTE_SCRIPT}'"
}

launch_openvid() {
  remote_shell "
    if [[ -f '${REMOTE_PID}' ]] && kill -0 \$(cat '${REMOTE_PID}') 2>/dev/null; then
      echo 'OpenVid runner already active: '\"\$(cat '${REMOTE_PID}')\"
      exit 0
    fi
    nohup '${REMOTE_SCRIPT}' >> '${REMOTE_LAUNCHER_LOG}' 2>&1 < /dev/null &
    echo \$! > '${REMOTE_PID}'
    echo 'OpenVid runner started: '\"\$(cat '${REMOTE_PID}')\"
  "
}

print_monitoring_commands() {
  cat <<EOF
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'ps -fp \$(cat ${REMOTE_PID} 2>/dev/null)'
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'tail -n 80 ${REMOTE_LOG_ROOT}/openvid_subset_download.log'
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'du -sh ${REMOTE_DATASET_ROOT}/OpenVid-1M-subset ${REMOTE_DATASET_ROOT}/OpenVid-1M-subset.zip 2>/dev/null || true'
ssh -F /dev/null -S '${LOCAL_CONTROL_PATH}' -i '${SSH_KEY}' -p '${SSH_PORT}' '${SSH_USER}@${SSH_HOST}' 'cat ${REMOTE_LOG_ROOT}/openvid_subset_summary.json 2>/dev/null || true'
EOF
}

main() {
  require_file "${LOCAL_DOWNLOADER}"
  require_file "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_openvid_subset_download.sh"

  check_local_proxy
  start_tunnel
  remote_shell 'export http_proxy="http://localhost:7890"; export https_proxy="http://localhost:7890"; export all_proxy="socks5://localhost:7890"; export ALL_PROXY="socks5://localhost:7890"; curl -fsSIL --max-time 20 https://hf-mirror.com >/dev/null'
  stage_files
  launch_openvid
  print_monitoring_commands
}

main "$@"
