#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXTERNAL_ROOT="${PROJECT_ROOT}/external"
mkdir -p "${EXTERNAL_ROOT}"

clone_or_update() {
  local url="$1"
  local destination="$2"
  if [[ -d "${destination}/.git" ]]; then
    git -C "${destination}" fetch --depth 1 origin main
    git -C "${destination}" checkout --detach FETCH_HEAD
  else
    git clone --depth 1 "${url}" "${destination}"
  fi
}

clone_or_update \
  https://github.com/vlbthambawita/Pulse2Pulse.git \
  "${EXTERNAL_ROOT}/Pulse2Pulse"
clone_or_update \
  https://github.com/AI4HealthUOL/SSSD-ECG.git \
  "${EXTERNAL_ROOT}/SSSD-ECG"

python3 -m pip install -r "${PROJECT_ROOT}/requirements_external_baselines.txt"

{
  echo "Pulse2Pulse $(git -C "${EXTERNAL_ROOT}/Pulse2Pulse" rev-parse HEAD)"
  echo "SSSD-ECG $(git -C "${EXTERNAL_ROOT}/SSSD-ECG" rev-parse HEAD)"
} > "${EXTERNAL_ROOT}/REVISIONS.txt"

echo "External baseline repositories are ready."
cat "${EXTERNAL_ROOT}/REVISIONS.txt"
