#!/bin/bash
set -euo pipefail

INI_PATH="${1:-paper_baseline/paper_baseline.ini}"

if [ -z "${Y3_CLUSTER_CPP_DIR:-}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  export Y3_CLUSTER_CPP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi

echo "Running CosmoSIS single-point test on: ${INI_PATH}"
echo "Y3_CLUSTER_CPP_DIR=${Y3_CLUSTER_CPP_DIR}"
echo "CAMB_EMULATOR_DIR=${CAMB_EMULATOR_DIR:-<unset>}"

cosmosis "${INI_PATH}" -p runtime.sampler=test
