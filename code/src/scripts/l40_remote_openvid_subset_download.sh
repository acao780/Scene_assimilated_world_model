#!/usr/bin/env bash
set -euo pipefail

PATH="$HOME/.conda/envs/hfd-tools/bin:$HOME/.local/bin:$PATH"

DOWNLOADER="${DOWNLOADER:-/home/yudanni/ssd/tools/hf-downloader.sh}"
DATASET_ROOT="${DATASET_ROOT:-/home/yudanni/hdd/datasets}"
LOG_ROOT="${LOG_ROOT:-/home/yudanni/hdd/logs}"
HF_HOME="${HF_HOME:-/home/yudanni/hdd/.cache/huggingface}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
DOWNLOAD_THREADS="${DOWNLOAD_THREADS:-16}"
DOWNLOAD_TOOL="${DOWNLOAD_TOOL:-aria2c}"
USE_PROXY="${USE_PROXY:-auto}"
TARGET_DIR="${TARGET_DIR:-${DATASET_ROOT}/OpenVid-1M-subset}"
EXTRACTED_DIR="${EXTRACTED_DIR:-${DATASET_ROOT}/OpenVid-1M-subset-extracted}"
ARCHIVE_PATH="${ARCHIVE_PATH:-${DATASET_ROOT}/OpenVid-1M-subset.zip}"
CREATE_AGGREGATE_ZIP="${CREATE_AGGREGATE_ZIP:-1}"
OPENVID_PART_COUNT="${OPENVID_PART_COUNT:-24}"

LOG_PATH="${LOG_PATH:-${LOG_ROOT}/openvid_subset_download.log}"
VERIFY_TSV="${VERIFY_TSV:-${LOG_ROOT}/openvid_subset_sha256.tsv}"
SUMMARY_PATH="${SUMMARY_PATH:-${LOG_ROOT}/openvid_subset_summary.json}"

timestamp() {
  date -Is
}

log() {
  printf "[%s] %s\n" "$(timestamp)" "$*" | tee -a "${LOG_PATH}"
}

setup_env() {
  local use_proxy="${USE_PROXY}"

  if [[ "${use_proxy}" == "auto" ]]; then
    if [[ "${HF_ENDPOINT}" == *"hf-mirror.com"* ]]; then
      use_proxy="0"
    else
      use_proxy="1"
    fi
  fi

  if [[ "${use_proxy}" == "1" ]]; then
    export http_proxy="http://localhost:7890"
    export https_proxy="http://localhost:7890"
    export all_proxy="http://localhost:7890"
    export ALL_PROXY="http://localhost:7890"
  else
    unset http_proxy https_proxy all_proxy ALL_PROXY HTTP_PROXY HTTPS_PROXY ALL_PROXY
    export no_proxy="${no_proxy:-localhost,127.0.0.1,hf-mirror.com}"
    export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,hf-mirror.com}"
  fi
  export HF_ENDPOINT="${HF_ENDPOINT}"
  export HF_HOME="${HF_HOME}"
  log "Network setup: endpoint=${HF_ENDPOINT} use_proxy=${use_proxy}"
}

openvid_files() {
  printf "%s\n" ".gitattributes"

  openvid_shards
}

openvid_shards() {
  local last_idx

  local idx
  last_idx=$((OPENVID_PART_COUNT - 1))
  for idx in $(seq 0 "${last_idx}"); do
    printf "OpenVid_part%s.zip\n" "${idx}"
  done
}

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf "Missing required command: %s\n" "$1" >&2
    exit 127
  fi
}

download_subset() {
  local includes=()

  mapfile -t includes < <(openvid_files)
  log "Downloading lodestones/OpenVid-1M subset into ${TARGET_DIR} via ${DOWNLOADER} tool=${DOWNLOAD_TOOL} threads=${DOWNLOAD_THREADS} endpoint=${HF_ENDPOINT}"
  "${DOWNLOADER}" lodestones/OpenVid-1M \
    --dataset \
    --local-dir "${TARGET_DIR}" \
    --tool "${DOWNLOAD_TOOL}" \
    -x "${DOWNLOAD_THREADS}" \
    --include "${includes[@]}"
}

extract_subset() {
  require_command unzip
  mkdir -p "${EXTRACTED_DIR}"

  local shard
  local before_count
  local after_count

  before_count="$(find "${EXTRACTED_DIR}" -type f \( -iname '*.mp4' -o -iname '*.webm' -o -iname '*.mkv' -o -iname '*.mov' -o -iname '*.avi' \) 2>/dev/null | wc -l | tr -d ' ')"
  log "Extracting OpenVid shards into ${EXTRACTED_DIR} (existing_videos=${before_count})"

  cd "${TARGET_DIR}"
  for shard in $(openvid_shards); do
    if [[ ! -f "${shard}" ]]; then
      log "Skipping missing selected shard ${shard}"
      continue
    fi
    log "Extracting ${shard}"
    unzip -q -n "${shard}" -d "${EXTRACTED_DIR}"
  done

  after_count="$(find "${EXTRACTED_DIR}" -type f \( -iname '*.mp4' -o -iname '*.webm' -o -iname '*.mkv' -o -iname '*.mov' -o -iname '*.avi' \) 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "${after_count}" == "0" ]]; then
    log "Extraction failed: no video files found under ${EXTRACTED_DIR}"
    return 1
  fi
  log "Extraction finished: extracted_videos=${after_count}"
}

verify_subset() {
  local count=0
  local bytes=0
  local mismatches=0
  local missing=0
  local file
  local rel
  local expected
  local actual
  local size

  log "Verifying selected OpenVid files against Git LFS SHA-256 oids"
  printf "file\texpected_sha256\tactual_sha256\tbytes\tstatus\n" > "${VERIFY_TSV}"

  cd "${TARGET_DIR}"
  for file in $(openvid_shards); do
    [[ -f "${file}" ]] || continue
    count=$((count + 1))
  done

  for rel in $(openvid_files); do
    if [[ ! -f "${rel}" ]]; then
      printf "%s\t\t\t0\tmissing\n" "${rel}" >> "${VERIFY_TSV}"
      missing=$((missing + 1))
      continue
    fi

    size="$(stat -c '%s' "${rel}")"
    bytes=$((bytes + size))

    expected="$(git lfs ls-files -l 2>/dev/null | awk -v target="${rel}" '$NF == target {print $1; exit}' || true)"
    if [[ -z "${expected}" ]]; then
      actual="$(sha256sum "${rel}" | awk '{print $1}')"
      printf "%s\t%s\t%s\t%s\tnot_lfs\n" "${rel}" "" "${actual}" "${size}" >> "${VERIFY_TSV}"
      continue
    fi

    actual="$(sha256sum "${rel}" | awk '{print $1}')"
    if [[ "${actual}" == "${expected}" ]]; then
      printf "%s\t%s\t%s\t%s\tok\n" "${rel}" "${expected}" "${actual}" "${size}" >> "${VERIFY_TSV}"
    else
      printf "%s\t%s\t%s\t%s\tmismatch\n" "${rel}" "${expected}" "${actual}" "${size}" >> "${VERIFY_TSV}"
      mismatches=$((mismatches + 1))
    fi
  done

  if [[ "${count}" -ne "${OPENVID_PART_COUNT}" || "${missing}" -ne 0 || "${mismatches}" -ne 0 ]]; then
    log "Verification failed: selected_shard_count=${count}/${OPENVID_PART_COUNT} missing=${missing} mismatches=${mismatches}"
    return 1
  fi

  log "Verification passed: selected_shard_count=${count} total_bytes=${bytes}"
}

create_aggregate_zip() {
  local basename
  local zip_inputs=()
  local rel

  if [[ "${CREATE_AGGREGATE_ZIP}" != "1" ]]; then
    log "Skipping aggregate zip because CREATE_AGGREGATE_ZIP=${CREATE_AGGREGATE_ZIP}"
    return 0
  fi

  require_command zip

  basename="$(basename "${TARGET_DIR}")"
  cd "$(dirname "${TARGET_DIR}")"
  rm -f "${ARCHIVE_PATH}.part"

  for rel in $(openvid_files); do
    if [[ -f "${basename}/${rel}" ]]; then
      zip_inputs+=("${basename}/${rel}")
    fi
  done

  log "Creating store-mode aggregate zip at ${ARCHIVE_PATH}"
  zip -0 -q "${ARCHIVE_PATH}.part" "${zip_inputs[@]}"
  mv "${ARCHIVE_PATH}.part" "${ARCHIVE_PATH}"
  sha256sum "${ARCHIVE_PATH}" > "${ARCHIVE_PATH}.sha256"
  log "Aggregate zip complete: $(du -h "${ARCHIVE_PATH}" | awk '{print $1}')"
}

write_summary() {
  local shard_count
  local payload_bytes
  local archive_bytes
  local archive_sha
  local extracted_videos
  local extracted_bytes

  shard_count="$(for file in $(openvid_shards); do [[ -f "${TARGET_DIR}/${file}" ]] && printf '%s\n' "${file}"; done | wc -l | tr -d ' ')"
  payload_bytes="$(for file in $(openvid_files); do [[ -f "${TARGET_DIR}/${file}" ]] && printf '%s\0' "${TARGET_DIR}/${file}"; done | xargs -0 stat -c '%s' 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s+0}')"
  archive_bytes="0"
  archive_sha=""
  extracted_videos="$(find "${EXTRACTED_DIR}" -type f \( -iname '*.mp4' -o -iname '*.webm' -o -iname '*.mkv' -o -iname '*.mov' -o -iname '*.avi' \) 2>/dev/null | wc -l | tr -d ' ')"
  extracted_bytes="$(find "${EXTRACTED_DIR}" -type f -print0 2>/dev/null | xargs -0 stat -c '%s' 2>/dev/null | awk '{s+=$1} END {printf "%.0f", s+0}')"
  if [[ -f "${ARCHIVE_PATH}" ]]; then
    archive_bytes="$(stat -c '%s' "${ARCHIVE_PATH}")"
    archive_sha="$(sha256sum "${ARCHIVE_PATH}" | awk '{print $1}')"
  fi

  cat > "${SUMMARY_PATH}" <<EOF
{
  "finished_at": "$(timestamp)",
  "repo": "lodestones/OpenVid-1M",
  "target_dir": "${TARGET_DIR}",
  "extracted_dir": "${EXTRACTED_DIR}",
  "archive_path": "${ARCHIVE_PATH}",
  "verify_tsv": "${VERIFY_TSV}",
  "shard_count": ${shard_count},
  "payload_bytes": ${payload_bytes},
  "extracted_video_count": ${extracted_videos:-0},
  "extracted_bytes": ${extracted_bytes:-0},
  "archive_bytes": ${archive_bytes},
  "archive_sha256": "${archive_sha}"
}
EOF
}

main() {
  mkdir -p "${TARGET_DIR}" "${EXTRACTED_DIR}" "${LOG_ROOT}" "${HF_HOME}"
  touch "${LOG_PATH}"
  setup_env
  require_command git
  require_command git-lfs
  require_command aria2c
  require_command curl
  require_command sha256sum

  log "OpenVid subset processing started"
  download_subset
  verify_subset
  extract_subset
  create_aggregate_zip
  write_summary
  log "OpenVid subset processing finished"
}

main "$@"
