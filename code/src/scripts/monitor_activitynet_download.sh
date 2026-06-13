#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-172.16.43.21}"
PORT="${PORT:-2222}"
REMOTE_USER="${REMOTE_USER:-yudanni}"
KEY_PATH="${KEY_PATH:-/Users/danielyu/.ssh/id_ed25519_l40}"
DOWNLOAD_PID="${DOWNLOAD_PID:-1922351}"
REMOTE_DIR="${REMOTE_DIR:-/home/yudanni/ssd/datasets/ActivityNet_Captions_hf}"
REMOTE_LOG="${REMOTE_LOG:-/home/yudanni/ssd/datasets/ActivityNet_Captions_hf_download.log}"
INTERVAL_SECONDS="${INTERVAL_SECONDS:-300}"
OUT_LOG="${OUT_LOG:-/Volumes/UBag/Documents/Homeworks/DA/final_project/outputs/dataset_downloads/activitynet_monitor.log}"

mkdir -p "$(dirname "$OUT_LOG")"

timestamp() {
  date "+%F %T"
}

poll_remote() {
  ssh -F /dev/null \
    -o BatchMode=yes \
    -o ConnectTimeout=15 \
    -o ConnectionAttempts=1 \
    -i "$KEY_PATH" \
    -p "$PORT" \
    "${REMOTE_USER}@${HOST}" \
    /usr/bin/env python3 - "$DOWNLOAD_PID" "$REMOTE_DIR" "$REMOTE_LOG" <<'PY'
import glob
import json
import os
import subprocess
import sys
from collections import deque

pid = int(sys.argv[1])
root = sys.argv[2]
remote_log = sys.argv[3]
expected = [
    ".gitattributes",
    "ActivityNet_Videos.tar.part-000",
    "ActivityNet_Videos.tar.part-001",
    "ActivityNet_Videos.tar.part-002",
    "ActivityNet_Videos.tar.part-003",
    "ActivityNet_Videos.tar.part-004",
    "ActivityNet_Videos.tar.part-005",
    "ActivityNet_Videos.tar.part-006",
    "ActivityNet_Videos.tar.part-007",
    "README.md",
    "activitynet_captions_train.json",
    "activitynet_captions_val1.json",
    "activitynet_captions_val2.json",
    "raw_data/readme.txt",
    "raw_data/test_ids.json",
    "raw_data/train.json",
    "raw_data/train_ids.json",
    "raw_data/val_1.json",
    "raw_data/val_2.json",
    "raw_data/val_ids.json",
]

def run(cmd):
    return subprocess.check_output(cmd, text=True).strip()

pid_alive = subprocess.call(
    ["bash", "-lc", f"ps -p {pid} >/dev/null 2>&1"]
) == 0

try:
    size_bytes = int(run(["du", "-sb", root]).split()[0])
except Exception:
    size_bytes = 0

present = [path for path in expected if os.path.exists(os.path.join(root, path))]
missing = [path for path in expected if path not in present]
incomplete = glob.glob(os.path.join(root, ".cache", "huggingface", "download", "*.incomplete"))

log_tail = []
if os.path.exists(remote_log):
    with open(remote_log, "r", encoding="utf-8", errors="replace") as fh:
        log_tail = list(deque((line.rstrip() for line in fh), maxlen=3))

print(json.dumps({
    "pid_alive": pid_alive,
    "size_bytes": size_bytes,
    "present_count": len(present),
    "expected_count": len(expected),
    "missing_count": len(missing),
    "incomplete_count": len(incomplete),
    "missing_sample": missing[:5],
    "log_tail": log_tail,
}))
PY
}

echo "[$(timestamp)] monitor_started pid=${DOWNLOAD_PID} host=${HOST} remote_dir=${REMOTE_DIR}" >> "$OUT_LOG"

while true; do
  now="$(timestamp)"
  if ! status_raw="$(poll_remote 2>&1)"; then
    echo "[$now] poll_error $(printf '%q' "$status_raw")" | tee -a "$OUT_LOG"
    sleep "$INTERVAL_SECONDS"
    continue
  fi

  status_json="$(python - "$status_raw" <<'PY'
import sys

raw = sys.argv[1]
for line in reversed(raw.splitlines()):
    line = line.strip()
    if line.startswith("{") and line.endswith("}"):
        print(line)
        break
PY
)"
  if [[ -z "$status_json" ]]; then
    echo "[$now] poll_error no_json_payload $(printf '%q' "$status_raw")" | tee -a "$OUT_LOG"
    sleep "$INTERVAL_SECONDS"
    continue
  fi

  summary="$(python - "$status_json" <<'PY'
import json
import sys
data = json.loads(sys.argv[1])
size_gb = data["size_bytes"] / 1024 / 1024 / 1024
tail = " | ".join(data["log_tail"][-2:]) if data["log_tail"] else ""
print(
    f'pid_alive={data["pid_alive"]} '
    f'size_gb={size_gb:.2f} '
    f'present={data["present_count"]}/{data["expected_count"]} '
    f'incomplete={data["incomplete_count"]} '
    f'missing_sample={data["missing_sample"]} '
    f'log_tail="{tail}"'
)
PY
)"
  echo "[$now] $summary" | tee -a "$OUT_LOG"

  if python - "$status_json" <<'PY'
import json
import sys
data = json.loads(sys.argv[1])
complete = data["present_count"] == data["expected_count"] and data["incomplete_count"] == 0
sys.exit(0 if complete else 1)
PY
  then
    echo "[$now] monitor_completed download_complete=true" | tee -a "$OUT_LOG"
    exit 0
  fi

  if python - "$status_json" <<'PY'
import json
import sys
data = json.loads(sys.argv[1])
failed = (not data["pid_alive"]) and (data["present_count"] < data["expected_count"])
sys.exit(0 if failed else 1)
PY
  then
    echo "[$now] monitor_stopped download_process_missing_before_completion=true" | tee -a "$OUT_LOG"
    exit 2
  fi

  sleep "$INTERVAL_SECONDS"
done
