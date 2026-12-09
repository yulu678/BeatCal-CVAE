#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/download_data_server.sh
#   bash scripts/download_data_server.sh /another/project/path
#
# Optional environment variable:
#   PYTHON_BIN=/path/to/python bash scripts/download_data_server.sh

PROJECT_ROOT="${1:-/home/chenpei/af_pinn_gen_research}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${PROJECT_ROOT}/data/raw"

if [[ ! -d "${PROJECT_ROOT}" ]]; then
  echo "Project directory does not exist: ${PROJECT_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${PROJECT_ROOT}/scripts/download_data.py" ]]; then
  echo "Missing downloader: ${PROJECT_ROOT}/scripts/download_data.py" >&2
  exit 1
fi

cd "${PROJECT_ROOT}"
mkdir -p "${DATA_ROOT}" "${PROJECT_ROOT}/runs"

echo "Project root: ${PROJECT_ROOT}"
echo "Data root:    ${DATA_ROOT}"
echo "Python:       $(${PYTHON_BIN} -c 'import sys; print(sys.executable)')"

# Downloading only needs these light dependencies; PyTorch is not installed here.
"${PYTHON_BIN}" -m pip install --upgrade "wfdb>=4.1" "requests>=2.31" "tqdm>=4.66"

"${PYTHON_BIN}" -u scripts/download_data.py all --root "${DATA_ROOT}"

echo
echo "Download completed. Dataset directories:"
du -sh \
  "${DATA_ROOT}/ltafdb" \
  "${DATA_ROOT}/afdb" \
  "${DATA_ROOT}/cinc2017"

