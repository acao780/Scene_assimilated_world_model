#!/usr/bin/env bash
set -euo pipefail

LOCAL_DIR="${1:-/Volumes/UBag/Documents/Homeworks/DA/final_project/outputs/l40_vap_setup/model_assets/Video-As-Prompt-Wan2.1-14B}"
REMOTE_DIR="${2:-/home/yudanni/hdd/models/Video-As-Prompt-Wan2.1-14B}"
RSYNC_PID="${3:-65342}"
INTERVAL_SECONDS="${4:-30}"
LOG_PATH="${5:-/Volumes/UBag/Documents/Homeworks/DA/final_project/outputs/l40_vap_setup/vap_upload_monitor.log}"
RSYNC_LOG_PATH="${6:-/Volumes/UBag/Documents/Homeworks/DA/final_project/outputs/l40_vap_setup/stage_vap_model_to_l40.log}"

SSH_KEY="/Users/danielyu/.ssh/id_ed25519_l40"
SSH_PORT="2222"
SSH_USER_HOST="yudanni@172.16.43.21"

mkdir -p "$(dirname "$LOG_PATH")"

local_kib="$(du -sk "$LOCAL_DIR" | awk '{print $1}')"

sample_remote_kib() {
  python3 - "$SSH_KEY" "$SSH_PORT" "$SSH_USER_HOST" "$REMOTE_DIR" <<'PY'
import subprocess
import sys

ssh_key, ssh_port, ssh_user_host, remote_dir = sys.argv[1:5]
cmd = [
    "ssh",
    "-i", ssh_key,
    "-p", ssh_port,
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=5",
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    ssh_user_host,
    f"du -sk {remote_dir} 2>/dev/null | cut -f1",
]
try:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
except subprocess.TimeoutExpired:
    print("TIMEOUT")
    sys.exit(2)

stdout = [line.strip() for line in res.stdout.splitlines() if line.strip()]
if res.returncode == 0 and stdout:
    print(stdout[-1])
    sys.exit(0)

stderr = res.stderr.strip().replace("\n", " | ")
if stderr:
    print(f"ERROR:{stderr}")
else:
    print("ERROR:remote-size-unavailable")
sys.exit(1)
PY
}

latest_rsync_progress_line() {
  python3 - "$RSYNC_LOG_PATH" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
if not path.exists():
    sys.exit(0)

data = path.read_bytes()[-120000:]
text = data.decode("utf-8", errors="ignore").replace("\r", "\n")
lines = [ln.strip() for ln in text.splitlines() if "%" in ln and ("KB/s" in ln or "MB/s" in ln)]
if lines:
    print(lines[-1])
PY
}

prev_remote_kib=""
prev_ts=""

while true; do
  now_ts="$(date '+%Y-%m-%d %H:%M:%S')"
  remote_sample="$(sample_remote_kib || true)"
  rsync_alive="yes"
  if ! ps -p "$RSYNC_PID" >/dev/null 2>&1; then
    rsync_alive="no"
  fi

  if [[ "$remote_sample" =~ ^[0-9]+$ ]]; then
    remote_kib="$remote_sample"
    progress_pct="$(python3 - "$remote_kib" "$local_kib" <<'PY'
import sys
remote_kib = float(sys.argv[1])
local_kib = float(sys.argv[2])
print(f"{(remote_kib / local_kib) * 100:.2f}")
PY
)"

    speed_mib_s="n/a"
    delta_kib="n/a"
    status="ok"
    if [[ -n "$prev_remote_kib" && -n "$prev_ts" ]]; then
      speed_line="$(python3 - "$remote_kib" "$prev_remote_kib" "$now_ts" "$prev_ts" <<'PY'
from datetime import datetime
import sys
remote_kib = float(sys.argv[1])
prev_remote_kib = float(sys.argv[2])
now_ts = datetime.strptime(sys.argv[3], "%Y-%m-%d %H:%M:%S")
prev_ts = datetime.strptime(sys.argv[4], "%Y-%m-%d %H:%M:%S")
delta_kib = remote_kib - prev_remote_kib
delta_seconds = max((now_ts - prev_ts).total_seconds(), 1e-6)
speed_mib_s = delta_kib / 1024.0 / delta_seconds
print(f"{delta_kib:.0f}|{speed_mib_s:.2f}")
PY
)"
      delta_kib="${speed_line%%|*}"
      speed_mib_s="${speed_line##*|}"
      if [[ "$delta_kib" == "0" && "$rsync_alive" == "yes" ]]; then
        status="warn:zero-speed"
      fi
    fi

    printf '%s remote_kib=%s local_kib=%s progress_pct=%s delta_kib=%s speed_mib_s=%s rsync_alive=%s status=%s\n' \
      "$now_ts" "$remote_kib" "$local_kib" "$progress_pct" "$delta_kib" "$speed_mib_s" "$rsync_alive" "$status" \
      >> "$LOG_PATH"

    prev_remote_kib="$remote_kib"
    prev_ts="$now_ts"
  else
    fallback_progress="$(latest_rsync_progress_line || true)"
    status="warn:probe-failed"
    if [[ "$rsync_alive" == "yes" && -n "$fallback_progress" ]]; then
      status="warn:probe-failed-rsync-active"
    fi
    printf '%s remote_probe=%s rsync_alive=%s status=%s fallback_progress=%q\n' \
      "$now_ts" "$remote_sample" "$rsync_alive" "$status" "$fallback_progress" >> "$LOG_PATH"
  fi

  if [[ "$rsync_alive" == "no" ]]; then
    printf '%s monitor_exit=rsync-process-ended pid=%s\n' "$now_ts" "$RSYNC_PID" >> "$LOG_PATH"
    exit 0
  fi

  sleep "$INTERVAL_SECONDS"
done
