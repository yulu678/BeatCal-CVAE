#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/preprocess_server.sh smoke
#   nohup bash scripts/preprocess_server.sh full > runs/preprocess_all.log 2>&1 &
#
# Optional:
#   PROJECT_ROOT=/path/to/project PYTHON_BIN=/path/to/python bash ...

MODE="${1:-smoke}"
PROJECT_ROOT="${PROJECT_ROOT:-/home/chenpei/af_pinn_gen_research}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${MODE}" != "smoke" && "${MODE}" != "full" ]]; then
  echo "Mode must be smoke or full, got: ${MODE}" >&2
  exit 2
fi

cd "${PROJECT_ROOT}"
mkdir -p runs data/processed data/processed_smoke
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

"${PYTHON_BIN}" -c 'import numpy, scipy, pandas, yaml, wfdb, tqdm' || {
  echo "Missing preprocessing dependencies." >&2
  echo "Install with: ${PYTHON_BIN} -m pip install numpy scipy pandas PyYAML wfdb tqdm" >&2
  exit 3
}

"${PYTHON_BIN}" scripts/check_raw_data.py --root "${PROJECT_ROOT}/data/raw"

if [[ "${MODE}" == "smoke" ]]; then
  CONFIG="${PROJECT_ROOT}/configs/preprocess_smoke.yaml"
  OUTPUT_ROOT="${PROJECT_ROOT}/data/processed_smoke"
else
  CONFIG="${PROJECT_ROOT}/configs/preprocess.yaml"
  OUTPUT_ROOT="${PROJECT_ROOT}/data/processed"
fi

run_one() {
  local dataset="$1"
  echo
  echo "===== preprocessing ${dataset} (${MODE}) ====="
  "${PYTHON_BIN}" -u -m af_pinn_gen.data.preprocess \
    --dataset "${dataset}" \
    --raw "${PROJECT_ROOT}/data/raw/${dataset}" \
    --output "${OUTPUT_ROOT}/${dataset}" \
    --config "${CONFIG}"
  "${PYTHON_BIN}" scripts/check_processed_data.py "${OUTPUT_ROOT}/${dataset}"
}

run_one ltafdb
run_one afdb
run_one cinc2017

echo
echo "All ${MODE} preprocessing steps passed. Output: ${OUTPUT_ROOT}"

