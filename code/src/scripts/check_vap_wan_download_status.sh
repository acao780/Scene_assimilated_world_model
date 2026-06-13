#!/usr/bin/env bash
set -euo pipefail

LOCAL_ROOT="/Volumes/UBag/Documents/Homeworks/DA/final_project/outputs/l40_vap_setup"
LOCAL_MODEL_DIR="${LOCAL_ROOT}/model_assets/Video-As-Prompt-Wan2.1-14B"
LOCAL_MODEL_MARKER="${LOCAL_MODEL_DIR}/.download_complete"
LOCAL_MODEL_LOG="${LOCAL_ROOT}/local_vap_model_download.log"
PIPELINE_LOG="${LOCAL_ROOT}/setup_vap_wan_localfirst.log"

REMOTE_MODEL_DIR="/home/yudanni/hdd/models/Video-As-Prompt-Wan2.1-14B"
REMOTE_MODEL_MARKER="${REMOTE_MODEL_DIR}/.download_complete"
REMOTE_BOOTSTRAP_LOG="/home/yudanni/hdd/logs/vap_wan_bootstrap.log"
REMOTE_SUBMIT_LOG="/home/yudanni/hdd/logs/vap_wan_demo_submit.txt"

print_size() {
  local path="$1"
  if [[ -e "$path" ]]; then
    du -sh "$path" 2>/dev/null | awk '{print $1}'
  else
    echo "0"
  fi
}

count_incomplete() {
  local root="$1"
  if [[ -d "$root/.cache/huggingface/download" ]]; then
    find "$root/.cache/huggingface/download" -name '*.incomplete' | wc -l | tr -d ' '
  else
    echo "0"
  fi
}

screen_summary() {
  screen -ls 2>/dev/null | grep 'vap_' || true
}

remote_status() {
  if ssh -F /dev/null -S /tmp/codex_vap_tunnel.sock \
      -i /Users/danielyu/.ssh/id_ed25519_l40 \
      -p 2222 \
      -o StrictHostKeyChecking=no \
      -o UserKnownHostsFile=/dev/null \
      yudanni@172.16.43.21 \
      "echo REMOTE_MODEL_STATUS=\$([[ -f '${REMOTE_MODEL_MARKER}' ]] && echo complete || echo incomplete);
       if [[ -e '${REMOTE_MODEL_DIR}' ]]; then
         echo REMOTE_MODEL_SIZE=\$(du -sh '${REMOTE_MODEL_DIR}' 2>/dev/null | awk '{print \$1}')
       else
         echo REMOTE_MODEL_SIZE=0
       fi;
       echo REMOTE_SUBMIT_STATUS=\$([[ -f '${REMOTE_SUBMIT_LOG}' ]] && echo present || echo missing)" \
      2>/dev/null; then
    :
  else
    echo "REMOTE_MODEL_STATUS=unknown"
    echo "REMOTE_MODEL_SIZE=0"
    echo "REMOTE_SUBMIT_STATUS=unknown"
  fi
}

main() {
  echo "LOCAL_MODEL_STATUS=$([[ -f "${LOCAL_MODEL_MARKER}" ]] && echo complete || echo incomplete)"
  echo "LOCAL_MODEL_SIZE=$(print_size "${LOCAL_MODEL_DIR}")"
  echo "LOCAL_MODEL_INCOMPLETE_COUNT=$(count_incomplete "${LOCAL_MODEL_DIR}")"
  echo "PIPELINE_LOG_STATUS=$([[ -f "${PIPELINE_LOG}" ]] && echo present || echo missing)"
  echo "MODEL_LOG_STATUS=$([[ -f "${LOCAL_MODEL_LOG}" ]] && echo present || echo missing)"
  echo "SCREEN_SESSIONS<<EOF"
  screen_summary
  echo "EOF"
  remote_status
}

main "$@"
