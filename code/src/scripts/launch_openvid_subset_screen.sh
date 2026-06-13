#!/usr/bin/env bash
set -euo pipefail

SSH_KEY="${SSH_KEY:-/Users/danielyu/.ssh/id_ed25519_l40}"
SSH_PORT="${SSH_PORT:-2222}"
SSH_USER="${SSH_USER:-yudanni}"
SSH_HOST="${SSH_HOST:-172.16.43.21}"
DOWNLOADER="${DOWNLOADER:-/home/yudanni/hf-downloader.sh}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
DOWNLOAD_TOOL="${DOWNLOAD_TOOL:-wget}"
DOWNLOAD_THREADS="${DOWNLOAD_THREADS:-1}"
SSH_SOCKET="${SSH_SOCKET:-/tmp/l40_openvid_proxy.sock}"

if ! ssh -S "${SSH_SOCKET}" -O check -i "${SSH_KEY}" -p "${SSH_PORT}" "${SSH_USER}@${SSH_HOST}" >/dev/null 2>&1; then
  ssh -f -N -M -S "${SSH_SOCKET}" \
    -i "${SSH_KEY}" \
    -p "${SSH_PORT}" \
    -R 7890:localhost:7890 \
    -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 \
    -o ServerAliveCountMax=3 \
    "${SSH_USER}@${SSH_HOST}"
fi

ssh -i "${SSH_KEY}" -p "${SSH_PORT}" "${SSH_USER}@${SSH_HOST}" <<EOF
set -euo pipefail
rm -f \
  /home/yudanni/hdd/logs/openvid_subset_launcher.log \
  /home/yudanni/hdd/logs/openvid_subset_download.log \
  /home/yudanni/hdd/logs/openvid_subset_sha256.tsv \
  /home/yudanni/hdd/logs/openvid_subset_summary.json
pkill -f /home/yudanni/ssd/tools/l40_remote_openvid_subset_download.sh || true
screen -S openvid_subset -X quit >/dev/null 2>&1 || true
screen -dmS openvid_subset bash -lc '
  export http_proxy="http://localhost:7890"
  export https_proxy="http://localhost:7890"
  export all_proxy="http://localhost:7890"
  export ALL_PROXY="http://localhost:7890"
  export DOWNLOADER="${DOWNLOADER}"
  export HF_ENDPOINT="${HF_ENDPOINT}"
  export DOWNLOAD_TOOL="${DOWNLOAD_TOOL}"
  export DOWNLOAD_THREADS="${DOWNLOAD_THREADS}"
  exec bash /home/yudanni/ssd/tools/l40_remote_openvid_subset_download.sh >> /home/yudanni/hdd/logs/openvid_subset_launcher.log 2>&1
'
sleep 3
screen -ls | grep openvid_subset || true
echo ---
tail -n 30 /home/yudanni/hdd/logs/openvid_subset_launcher.log 2>/dev/null || true
echo ---
du -sh /home/yudanni/hdd/datasets/OpenVid-1M-subset /home/yudanni/hdd/datasets/OpenVid-1M-subset-extracted 2>/dev/null || true
EOF
