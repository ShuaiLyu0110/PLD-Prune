#!/bin/bash
# Score ScienceQA benchmark results
#
# Usage:
#   bash scripts/score_scienceqa.sh -e <experiment>
#
# Options:
#   -e  experiment name (answers filename without .jsonl)
#   -d  data root (default: ../data)
#
# Note: requires pid_splits.json and problems.json in <data_root>/scienceqa/
#   Download from: https://scienceqa.github.io/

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
    echo "Usage: bash scripts/score_scienceqa.sh -e <experiment>"
    echo "  -e  answers filename without .jsonl"
    echo "  -d  data root (default: ../data)"
    exit 1
fi

cd "$(dirname "$0")/.."

ANSWERS="${DATA_ROOT}/scienceqa/answers/${EXPERIMENT}.jsonl"
[ -f "$ANSWERS" ] || { echo "Error: answers not found: $ANSWERS"; exit 1; }

for f in pid_splits.json problems.json; do
    [ -f "${DATA_ROOT}/scienceqa/${f}" ] || {
        echo "Error: missing ${DATA_ROOT}/scienceqa/${f}"
        echo "  Download the full ScienceQA dataset from https://scienceqa.github.io/"
        exit 1
    }
done

OUT_FILE="${DATA_ROOT}/scienceqa/answers/${EXPERIMENT}_output.jsonl"
OUT_RESULT="${DATA_ROOT}/scienceqa/answers/${EXPERIMENT}_result.json"

echo "[score_scienceqa] experiment=${EXPERIMENT}"
python llava/eval/eval_science_qa.py \
    --base-dir      "${DATA_ROOT}/scienceqa" \
    --result-file   "$ANSWERS" \
    --output-file   "$OUT_FILE" \
    --output-result "$OUT_RESULT"

echo "[score_scienceqa] Result saved to: $OUT_RESULT"
echo "[score_scienceqa] Done."
