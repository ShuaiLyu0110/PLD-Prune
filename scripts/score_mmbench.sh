#!/bin/bash
# Score MMBench (English) benchmark results
#
# Usage:
#   bash scripts/score_mmbench.sh -e <experiment>
#
# Options:
#   -e  experiment name (answers filename without .jsonl)
#   -d  data root (default: ../data)
#
# Output: <data_root>/mmbench/upload/<experiment>.xlsx
# Upload to: https://mmbench.opencompass.org.cn/ for final score

set -e

EXPERIMENT=""
DATA_ROOT="../data"

while getopts "e:d:" opt; do
    case $opt in
        e) EXPERIMENT="$OPTARG" ;;
        d) DATA_ROOT="$OPTARG" ;;
        *) echo "Unknown option: -$OPTARG"; exit 1 ;;
    esac
done

if [ -z "$EXPERIMENT" ]; then
    echo "Usage: bash scripts/score_mmbench.sh -e <experiment>"
    echo "  -e  answers filename without .jsonl"
    echo "  -d  data root (default: ../data)"
    exit 1
fi

cd "$(dirname "$0")/.."

ANSWERS="${DATA_ROOT}/mmbench/answers/mmbench_dev_20230712/${EXPERIMENT}.jsonl"
UPLOAD_DIR="${DATA_ROOT}/mmbench/upload"
[ -f "$ANSWERS" ] || { echo "Error: answers not found: $ANSWERS"; exit 1; }
mkdir -p "$UPLOAD_DIR"

echo "[score_mmbench] experiment=${EXPERIMENT}"
python llava/model/scripts/convert_mmbench_for_submission.py \
    --annotation-file "${DATA_ROOT}/mmbench/mmbench_dev_20230712.tsv" \
    --result-dir      "${DATA_ROOT}/mmbench/answers/mmbench_dev_20230712" \
    --upload-dir      "$UPLOAD_DIR" \
    --experiment      "$EXPERIMENT"

echo "[score_mmbench] xlsx saved to: ${UPLOAD_DIR}/${EXPERIMENT}.xlsx"
echo "[score_mmbench] Upload to https://mmbench.opencompass.org.cn/ for scoring"
echo "[score_mmbench] Done."
