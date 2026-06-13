#!/usr/bin/env bash
set -euo pipefail

LOCAL_PROJECT_ROOT="${LOCAL_PROJECT_ROOT:-/Volumes/UBag/Documents/Homeworks/DA/final_project}"
LOCAL_DOWNLOADER="${LOCAL_DOWNLOADER:-/Volumes/UBag/Documents/Researches/WorldModel/l40server/hf-downloader.sh}"
LOCAL_BASELINE_CACHE="${LOCAL_BASELINE_CACHE:-${LOCAL_PROJECT_ROOT}/outputs/l40_vap_setup/Video-As-Prompt}"
LOCAL_BASELINE_ARCHIVE="${LOCAL_BASELINE_ARCHIVE:-${LOCAL_PROJECT_ROOT}/outputs/l40_vap_setup/Video-As-Prompt.tar.gz}"
LOCAL_MODEL_DIR="${LOCAL_MODEL_DIR:-${LOCAL_PROJECT_ROOT}/outputs/l40_vap_setup/model_assets/Video-As-Prompt-Wan2.1-14B}"
LOCAL_MODEL_COMPLETE_MARKER="${LOCAL_MODEL_COMPLETE_MARKER:-${LOCAL_MODEL_DIR}/.download_complete}"
SSH_KEY="${SSH_KEY:-/Users/danielyu/.ssh/id_ed25519_l40}"
SSH_HOST="${SSH_HOST:-172.16.43.21}"
SSH_PORT="${SSH_PORT:-2222}"
SSH_USER="${SSH_USER:-yudanni}"
REMOTE_PROJECT_DIR="${REMOTE_PROJECT_DIR:-/home/yudanni/ssd/da_final_project}"
REMOTE_TOOLS_DIR="${REMOTE_TOOLS_DIR:-/home/yudanni/ssd/tools}"
REMOTE_SCRIPTS_DIR="${REMOTE_SCRIPTS_DIR:-${REMOTE_PROJECT_DIR}/scripts}"
REMOTE_BASELINE_ROOT="${REMOTE_BASELINE_ROOT:-/home/yudanni/ssd/baselines}"
REMOTE_BASELINE_DIR="${REMOTE_BASELINE_DIR:-${REMOTE_BASELINE_ROOT}/Video-As-Prompt}"
REMOTE_BASELINE_ARCHIVE="${REMOTE_BASELINE_ARCHIVE:-${REMOTE_BASELINE_ROOT}/Video-As-Prompt.tar.gz}"
REMOTE_MODEL_ROOT="${REMOTE_MODEL_ROOT:-/home/yudanni/hdd/models}"
REMOTE_MODEL_DIR="${REMOTE_MODEL_DIR:-${REMOTE_MODEL_ROOT}/Video-As-Prompt-Wan2.1-14B}"
REMOTE_MODEL_COMPLETE_MARKER="${REMOTE_MODEL_COMPLETE_MARKER:-${REMOTE_MODEL_DIR}/.download_complete}"
REMOTE_BOOTSTRAP="${REMOTE_BOOTSTRAP:-${REMOTE_TOOLS_DIR}/bootstrap_vap_wan_baseline.sh}"
REMOTE_LOG_DIR="${REMOTE_LOG_DIR:-/home/yudanni/hdd/logs}"
BOOTSTRAP_LOG="${BOOTSTRAP_LOG:-${REMOTE_LOG_DIR}/vap_wan_bootstrap.log}"
BOOTSTRAP_PID_FILE="${BOOTSTRAP_PID_FILE:-${REMOTE_LOG_DIR}/vap_wan_bootstrap.pid}"
LOCAL_STATE_DIR="${LOCAL_STATE_DIR:-${LOCAL_PROJECT_ROOT}/outputs/l40_vap_setup}"
LOCAL_TUNNEL_LOG="${LOCAL_TUNNEL_LOG:-${LOCAL_STATE_DIR}/vap_reverse_tunnel.log}"
LOCAL_TUNNEL_PID_FILE="${LOCAL_TUNNEL_PID_FILE:-${LOCAL_STATE_DIR}/vap_reverse_tunnel.pid}"
LOCAL_CONTROL_PATH="${LOCAL_CONTROL_PATH:-/tmp/codex_vap_tunnel.sock}"

SSH_CMD=(ssh -F /dev/null -S "$LOCAL_CONTROL_PATH" -i "$SSH_KEY" -p "$SSH_PORT" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "${SSH_USER}@${SSH_HOST}")
RSYNC_RSH="ssh -F /dev/null -S ${LOCAL_CONTROL_PATH} -i ${SSH_KEY} -p ${SSH_PORT} -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Missing required file: $path" >&2
    exit 1
  fi
}

require_file "$LOCAL_DOWNLOADER"
require_file "${LOCAL_PROJECT_ROOT}/scripts/run_vap_wan_demo.py"
require_file "${LOCAL_PROJECT_ROOT}/scripts/submit_vap_wan_baseline_l40.slurm"
require_file "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_bootstrap_vap_wan_baseline.sh"
require_file "${LOCAL_PROJECT_ROOT}/scripts/download_vap_wan_model_local.py"
require_file "${LOCAL_PROJECT_ROOT}/scripts/requirements_vap_wan_smoketest.txt"

prepare_local_baseline_repo() {
  mkdir -p "$(dirname "${LOCAL_BASELINE_CACHE}")"
  if [[ ! -d "${LOCAL_BASELINE_CACHE}/.git" ]]; then
    echo "Cloning Video-As-Prompt locally into ${LOCAL_BASELINE_CACHE}"
    git clone --depth 1 https://github.com/bytedance/Video-As-Prompt "${LOCAL_BASELINE_CACHE}"
  else
    echo "Updating local Video-As-Prompt cache at ${LOCAL_BASELINE_CACHE}"
    git -C "${LOCAL_BASELINE_CACHE}" fetch --depth 1 origin
    git -C "${LOCAL_BASELINE_CACHE}" reset --hard origin/HEAD
  fi
}

package_local_baseline_repo() {
  mkdir -p "$(dirname "${LOCAL_BASELINE_ARCHIVE}")"
  rm -f "${LOCAL_BASELINE_ARCHIVE}"
  echo "Packaging local Video-As-Prompt snapshot at ${LOCAL_BASELINE_ARCHIVE}"
  COPYFILE_DISABLE=1 COPY_EXTENDED_ATTRIBUTES_DISABLE=1 tar \
    --exclude '.git' \
    --exclude '__pycache__' \
    --exclude '.pytest_cache' \
    -czf "${LOCAL_BASELINE_ARCHIVE}" \
    -C "$(dirname "${LOCAL_BASELINE_CACHE}")" \
    "$(basename "${LOCAL_BASELINE_CACHE}")"
}

prepare_local_model_assets() {
  mkdir -p "$(dirname "${LOCAL_MODEL_DIR}")"
  if [[ ! -f "${LOCAL_MODEL_COMPLETE_MARKER}" ]]; then
    echo "Downloading Video-As-Prompt Wan2.1 model locally into ${LOCAL_MODEL_DIR}"
    if command -v aria2c >/dev/null 2>&1 || command -v wget >/dev/null 2>&1; then
      bash "${LOCAL_DOWNLOADER}" ByteDance/Video-As-Prompt-Wan2.1-14B --local-dir "${LOCAL_MODEL_DIR}" -x 16
      touch "${LOCAL_MODEL_COMPLETE_MARKER}"
    else
      python3 "${LOCAL_PROJECT_ROOT}/scripts/download_vap_wan_model_local.py" --local-dir "${LOCAL_MODEL_DIR}"
    fi
  else
    echo "Reusing local staged model at ${LOCAL_MODEL_DIR}"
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

existing_tunnel_pid() {
  pgrep -n -f "ssh .* -S ${LOCAL_CONTROL_PATH} .* -R 7890:localhost:7890 .*${SSH_USER}@${SSH_HOST}" || \
    pgrep -n -f "ssh .* -R 7890:localhost:7890 .*${SSH_USER}@${SSH_HOST}" || true
}

start_tunnel() {
  mkdir -p "${LOCAL_STATE_DIR}"
  touch "${LOCAL_TUNNEL_LOG}"

  if [[ -S "${LOCAL_CONTROL_PATH}" ]] && ssh -S "${LOCAL_CONTROL_PATH}" -O check "${SSH_USER}@${SSH_HOST}" >/dev/null 2>&1; then
    local existing_pid
    existing_pid="$(existing_tunnel_pid)"
    if [[ -n "${existing_pid}" ]]; then
      echo "${existing_pid}" > "${LOCAL_TUNNEL_PID_FILE}"
      echo "Reusing existing control-master reverse tunnel pid=${existing_pid}"
      return 0
    fi
  fi

  local existing_pid
  existing_pid="$(existing_tunnel_pid)"
  if [[ -n "${existing_pid}" ]] && kill -0 "${existing_pid}" 2>/dev/null; then
    kill "${existing_pid}" 2>/dev/null || true
    sleep 1
  fi

  rm -f "${LOCAL_CONTROL_PATH}"
  echo "Starting control-master reverse tunnel for remote proxy"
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
  local new_pid
  new_pid="$(existing_tunnel_pid)"
  if [[ -n "${new_pid}" ]]; then
    echo "${new_pid}" > "${LOCAL_TUNNEL_PID_FILE}"
  fi
  sleep 2
  if [[ ! -S "${LOCAL_CONTROL_PATH}" ]] || ! ssh -S "${LOCAL_CONTROL_PATH}" -O check "${SSH_USER}@${SSH_HOST}" >/dev/null 2>&1; then
    echo "Failed to establish persistent reverse tunnel. See ${LOCAL_TUNNEL_LOG}" >&2
    exit 1
  fi
}

check_local_proxy
prepare_local_baseline_repo
package_local_baseline_repo
prepare_local_model_assets
start_tunnel

echo "Preparing remote directories"
"${SSH_CMD[@]}" "mkdir -p '${REMOTE_PROJECT_DIR}' '${REMOTE_SCRIPTS_DIR}' '${REMOTE_TOOLS_DIR}' '${REMOTE_LOG_DIR}' '${REMOTE_PROJECT_DIR}/outputs' '${REMOTE_BASELINE_ROOT}' '${REMOTE_MODEL_ROOT}'"

echo "Staging baseline runner scripts"
rsync -av -e "$RSYNC_RSH" \
  "${LOCAL_PROJECT_ROOT}/scripts/run_vap_wan_demo.py" \
  "${LOCAL_PROJECT_ROOT}/scripts/submit_vap_wan_baseline_l40.slurm" \
  "${LOCAL_PROJECT_ROOT}/scripts/requirements_vap_wan_smoketest.txt" \
  "${SSH_USER}@${SSH_HOST}:${REMOTE_SCRIPTS_DIR}/"

echo "Staging packaged Video-As-Prompt repo snapshot"
rsync -av -e "$RSYNC_RSH" \
  "${LOCAL_BASELINE_ARCHIVE}" \
  "${SSH_USER}@${SSH_HOST}:${REMOTE_BASELINE_ARCHIVE}"

echo "Extracting staged Video-As-Prompt repo snapshot on remote"
"${SSH_CMD[@]}" "
  rm -rf '${REMOTE_BASELINE_DIR}' '${REMOTE_BASELINE_DIR}.tmp'
  mkdir -p '${REMOTE_BASELINE_ROOT}'
  tar -xzf '${REMOTE_BASELINE_ARCHIVE}' -C '${REMOTE_BASELINE_ROOT}'
  test -f '${REMOTE_BASELINE_DIR}/requirements.txt'
"

echo "Staging hf-downloader and bootstrap script"
rsync -av -e "$RSYNC_RSH" "$LOCAL_DOWNLOADER" "${SSH_USER}@${SSH_HOST}:${REMOTE_TOOLS_DIR}/hf-downloader.sh"
rsync -av -e "$RSYNC_RSH" \
  "${LOCAL_PROJECT_ROOT}/scripts/l40_remote_bootstrap_vap_wan_baseline.sh" \
  "${SSH_USER}@${SSH_HOST}:${REMOTE_BOOTSTRAP}"

echo "Staging local Video-As-Prompt model snapshot"
rsync -av --partial --append-verify -e "$RSYNC_RSH" \
  "${LOCAL_MODEL_DIR}/" \
  "${SSH_USER}@${SSH_HOST}:${REMOTE_MODEL_DIR}/"

"${SSH_CMD[@]}" "chmod +x '${REMOTE_TOOLS_DIR}/hf-downloader.sh' '${REMOTE_BOOTSTRAP}'"

echo "Launching remote VAP Wan baseline bootstrap in background"
"${SSH_CMD[@]}" "
  if [[ -f '${BOOTSTRAP_PID_FILE}' ]] && kill -0 \$(cat '${BOOTSTRAP_PID_FILE}') 2>/dev/null; then
    echo 'bootstrap already running with pid' \$(cat '${BOOTSTRAP_PID_FILE}')
    exit 0
  fi
  nohup '${REMOTE_BOOTSTRAP}' > '${BOOTSTRAP_LOG}' 2>&1 < /dev/null &
  echo \$! > '${BOOTSTRAP_PID_FILE}'
  echo 'bootstrap_pid='\"\$(cat '${BOOTSTRAP_PID_FILE}')\"
  echo 'bootstrap_log=${BOOTSTRAP_LOG}'
"

cat <<EOF

Monitor bootstrap:
ssh -i ${SSH_KEY} -p ${SSH_PORT} ${SSH_USER}@${SSH_HOST} 'tail -n 80 ${BOOTSTRAP_LOG}'

Check bootstrap PID:
ssh -i ${SSH_KEY} -p ${SSH_PORT} ${SSH_USER}@${SSH_HOST} 'cat ${BOOTSTRAP_PID_FILE} && ps -fp \$(cat ${BOOTSTRAP_PID_FILE})'

Local reverse tunnel PID:
cat ${LOCAL_TUNNEL_PID_FILE}

Once the setup submits the Slurm job, check it with:
ssh -i ${SSH_KEY} -p ${SSH_PORT} ${SSH_USER}@${SSH_HOST} 'cat ${REMOTE_LOG_DIR}/vap_wan_demo_submit.txt; squeue -u ${SSH_USER}'
EOF
