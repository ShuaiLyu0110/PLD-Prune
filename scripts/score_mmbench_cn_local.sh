#!/bin/bash
# Score MMBench-CN locally — exact match on A/B/C/D
#
# Usage:
#   bash scripts/score_mmbench_cn_local.sh -e <experiment>
#
# Options:
#   -e  experiment name (answers filename without .jsonl)
#   -d  data root (default: /mnt/hpfs-new/ls/data)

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

[ -z "$EXPERIMENT" ] && { echo "Usage: bash scripts/score_mmbench_cn_local.sh -e <experiment>"; exit 1; }

cd "$(dirname "$0")/.."

ANSWERS="${DATA_ROOT}/mmbench_cn/answers/mmbench_dev_cn_20231003/${EXPERIMENT}.jsonl"
[ -f "$ANSWERS" ] || { echo "Error: answers not found: $ANSWERS"; exit 1; }

echo "[score_mmbench_cn_local] experiment=${EXPERIMENT}"
python llava/eval/eval_mmbench.py \
    --annotation-file "${DATA_ROOT}/mmbench_cn/mmbench_dev_cn_20231003.tsv" \
    --result-file     "$ANSWERS"

echo "[score_mmbench_cn_local] Done."
