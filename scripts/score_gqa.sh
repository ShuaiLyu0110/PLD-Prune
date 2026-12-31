#!/bin/bash
# Score GQA benchmark results
#
# Usage:
#   bash scripts/score_gqa.sh -e <experiment>
#
# Options:
#   -e  experiment name (answers filename without .jsonl)
#   -d  data root (default: /mnt/hpfs-new/ls/data)
#
# Requires: ${DATA_ROOT}/gqa/testdev_balanced_questions.json
#   Download: https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip
#             then extract testdev_balanced_questions.json

set -e

EXPERIMENT=""
DATA_ROOT="/mnt/hpfs-new/ls/data"

while getopts "e:d:" opt; do
    case $opt in
        e) EXPERIMENT="$OPTARG" ;;
        d) DATA_ROOT="$OPTARG" ;;
        *) echo "Unknown option: -$OPTARG"; exit 1 ;;
    esac
done

if [ -z "$EXPERIMENT" ]; then
    echo "Usage: bash scripts/score_gqa.sh -e <experiment>"
    echo "  -e  answers filename without .jsonl"
    echo "  -d  data root (default: /mnt/hpfs-new/ls/data)"
    exit 1
fi

cd "$(dirname "$0")/.."

ANSWERS="${DATA_ROOT}/gqa/answers/${EXPERIMENT}.jsonl"
ANNOTATION="${DATA_ROOT}/gqa/testdev_balanced_questions.json"

[ -f "$ANSWERS" ]    || { echo "Error: answers not found: $ANSWERS"; exit 1; }
[ -f "$ANNOTATION" ] || { echo "Error: annotation not found: $ANNOTATION"; echo "Download from https://downloads.cs.stanford.edu/nlp/data/gqa/questions1.2.zip"; exit 1; }

echo "[score_gqa] experiment=${EXPERIMENT}"
python llava/eval/eval_gqa.py \
    --annotation-file "$ANNOTATION" \
    --result-file     "$ANSWERS"

echo "[score_gqa] Done."
