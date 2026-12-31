#!/bin/bash
# Score MME benchmark results
#
# Usage:
#   bash scripts/score_mme.sh -e <experiment>
#
# Options:
#   -e  experiment name (answers filename without .jsonl, e.g. llava-v1.5-7b-v96_l16_t32)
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
    echo "Usage: bash scripts/score_mme.sh -e <experiment>"
    echo "  -e  answers filename without .jsonl"
    echo "  -d  data root (default: ../data)"
    exit 1
fi

cd "$(dirname "$0")/.."

ANSWERS="${DATA_ROOT}/MME/answers/${EXPERIMENT}.jsonl"
[ -f "$ANSWERS" ] || { echo "Error: answers not found: $ANSWERS"; exit 1; }

echo "[score_mme] experiment=${EXPERIMENT}"
echo "[score_mme] Step 1/2: converting jsonl -> per-category txt ..."
python "${DATA_ROOT}/MME/convert_answer_to_mme.py" --experiment "$EXPERIMENT"

echo "[score_mme] Step 2/2: scoring ..."
python "${DATA_ROOT}/MME/eval_tool/calculation.py" \
    --results_dir "${DATA_ROOT}/MME/eval_tool/answers/${EXPERIMENT}"

echo "[score_mme] Done."
