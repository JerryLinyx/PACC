#!/usr/bin/env bash
# ==============================================================================
# End-to-End STG Synthetic Trace Pipeline for ResNet50
#
# This script runs the complete pipeline:
#   FX → Graph → STG → ET → Decoded JSON → Synthetic Trace Analysis
#
# Example model: ResNet50 (data-parallel degree = 1)
#
# Usage: Run from repository root:
#     bash stg_pipeline/run_resnet50_dp1.sh
# ==============================================================================

set -euo pipefail

#############################################
# 0. Resolve repository root directory
#############################################
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${SCRIPT_DIR}/.."
cd "${ROOT_DIR}"

echo "[INFO] Repository root: ${ROOT_DIR}"

#############################################
# 1. Define input/output paths
#############################################

# FX IR exported from PyTorch FX tracing
FX_JSON="Pytorch_FX/ResNet50_fx_ir.json"

# All intermediate & final outputs stay under this directory
EXAMPLE_DIR="stg_pipeline/examples/resnet50_dp1"
GRAPH_JSON="${EXAMPLE_DIR}/resnet50_graph.json"
STG_JSON="${EXAMPLE_DIR}/resnet50_stg.json"
ET_PATTERN="${EXAMPLE_DIR}/workload.%d.et"
ET_FILE="${EXAMPLE_DIR}/workload.0.et"
DECODED_JSON="${EXAMPLE_DIR}/workload.0.decoded.json"

MODEL_NAME="ResNet50"

mkdir -p "${EXAMPLE_DIR}"

#############################################
# 2. FX JSON → Intermediate Graph JSON
#############################################
echo
echo "==================== Step 1: FX → Graph ===================="
echo "[INFO] Input FX IR      : ${FX_JSON}"
echo "[INFO] Output Graph JSON: ${GRAPH_JSON}"

python3 stg_pipeline/fx2graph/fx_ir_to_graph.py \
  --fx-json "${FX_JSON}" \
  --out "${GRAPH_JSON}"

#############################################
# 3. Graph JSON → STG JSON
#############################################
echo
echo "==================== Step 2: Graph → STG ===================="
echo "[INFO] Output STG JSON  : ${STG_JSON}"

python3 stg_pipeline/fx2graph/graph_to_stg.py \
  --graph-json "${GRAPH_JSON}" \
  --out "${STG_JSON}" \
  --model-name "${MODEL_NAME}"

#############################################
# 4. STG JSON → ET binary trace
#############################################
echo
echo "==================== Step 3: STG → ET ======================="
echo "[INFO] ET output pattern: ${ET_PATTERN}"

python3 -m stg_pipeline.chakra_backend.stg_to_et \
  --input-stg "${STG_JSON}" \
  --output-et "${ET_PATTERN}" \
  --dp 1 \
  --tp 1 \
  --pp 1 \
  --micro-batch 1 \
  --global-batch 1

#############################################
# 5. Decode ET binary → readable JSON trace
#############################################
echo
echo "==================== Step 4: ET → Decoded JSON ==============="
echo "[INFO] Decoding ET file : ${ET_FILE}"

python3 stg_pipeline/binary2json/read_et_binary.py \
  "${ET_FILE}"

echo "[INFO] Decoded JSON located at: ${DECODED_JSON}"

#############################################
# 6. Analyze synthetic ET trace
#############################################
echo
echo "==================== Step 5: Synthetic Trace Analysis ======="

python3 stg_pipeline/analysis/analyze_synthetic.py \
  --decoded-json "${DECODED_JSON}"

#############################################
# Summary
#############################################
echo
echo "==================== Pipeline Complete ======================="
echo "[SUMMARY] Graph JSON   : ${GRAPH_JSON}"
echo "[SUMMARY] STG JSON     : ${STG_JSON}"
echo "[SUMMARY] ET file      : ${ET_FILE}"
echo "[SUMMARY] Decoded JSON : ${DECODED_JSON}"
echo "=============================================================="
