#!/usr/bin/env bash
set -euo pipefail

SSH_KEY="${SSH_KEY:-/Users/danielyu/.ssh/id_ed25519_l40}"
SSH_PORT="${SSH_PORT:-2222}"
SSH_USER="${SSH_USER:-yudanni}"
SSH_HOST="${SSH_HOST:-172.16.43.21}"
INTERVAL="${INTERVAL:-5}"
MODE="${1:-once}"

remote_cmd=$'python3 - <<\'PY\'\nfrom pathlib import Path\nimport re\nimport subprocess\n\nlog_path = Path("/home/yudanni/hdd/logs/openvid_subset_launcher.log")\ndataset_path = "/home/yudanni/hdd/datasets/OpenVid-1M-subset"\nansi = re.compile(r\"\\x1B\\[[0-?]*[ -/]*[@-~]\")\nwget_prog = re.compile(r\"\\d+%\\s+[0-9.]+[KMG]?\\s+\\d\")\n\nspeed_line = \"no speed line yet\"\nif log_path.exists():\n    text = log_path.read_text(errors=\"ignore\").replace(\"\\r\", \"\\n\")\n    cleaned = [ansi.sub(\"\", line).strip() for line in text.splitlines()]\n    aria2_lines = [line for line in cleaned if \"DL:\" in line]\n    if aria2_lines:\n        speed_line = aria2_lines[-1]\n    else:\n        wget_lines = [line for line in cleaned if wget_prog.search(line)]\n        if wget_lines:\n            speed_line = wget_lines[-1]\n\ntry:\n    size = subprocess.check_output([\"du\", \"-sh\", dataset_path], text=True).split()[0]\nexcept Exception:\n    size = \"unknown\"\n\nprint(speed_line)\nprint(f\"dataset_size={size}\")\nPY'

run_once() {
  ssh -i "${SSH_KEY}" -p "${SSH_PORT}" "${SSH_USER}@${SSH_HOST}" "${remote_cmd}"
}

run_watch() {
  while true; do
    printf '[%s]\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
    run_once || true
    printf '\n'
    sleep "${INTERVAL}"
  done
}

case "${MODE}" in
  once)
    run_once
    ;;
  watch|--watch)
    run_watch
    ;;
  *)
    printf 'Usage: %s [once|watch]\n' "$0" >&2
    exit 1
    ;;
esac
