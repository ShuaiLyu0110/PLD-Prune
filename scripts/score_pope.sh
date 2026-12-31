#!/bin/bash
# Score POPE benchmark results
#
# Usage:
#   bash scripts/score_pope.sh -e <experiment>
#
# Options:
#   -e  experiment name (answers filename without .jsonl)
#   -d  data root (default: ../data)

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
    echo "Usage: bash scripts/score_pope.sh -e <experiment>"
    echo "  -e  answers filename without .jsonl"
    echo "  -d  data root (default: ../data)"
    exit 1
fi

cd "$(dirname "$0")/.."

ANSWERS="${DATA_ROOT}/pope/answers/${EXPERIMENT}.jsonl"
[ -f "$ANSWERS" ] || { echo "Error: answers not found: $ANSWERS"; exit 1; }

echo "[score_pope] experiment=${EXPERIMENT}"
python llava/eval/eval_pope.py \
    --annotation-dir "${DATA_ROOT}/pope/coco" \
    --question-file  "${DATA_ROOT}/pope/llava_pope_test.jsonl" \
    --result-file    "$ANSWERS"

echo "[score_pope] Done."
