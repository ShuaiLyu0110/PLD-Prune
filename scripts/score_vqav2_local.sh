#!/bin/bash
# Score VQAv2 locally — VQA soft accuracy on val2014
#
# Usage:
#   bash scripts/score_vqav2_local.sh -e <experiment>
#
# Options:
#   -e  experiment name (answers filename without .jsonl)
#   -d  data root (default: /mnt/hpfs-new/ls/data)
#
# Requires: ${DATA_ROOT}/vqav2/v2_mscoco_val2014_annotations.json
#   Download: https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip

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

[ -z "$EXPERIMENT" ] && { echo "Usage: bash scripts/score_vqav2_local.sh -e <experiment>"; exit 1; }

cd "$(dirname "$0")/.."

ANSWERS="${DATA_ROOT}/vqav2/answers/${EXPERIMENT}.jsonl"
ANNOTATION="${DATA_ROOT}/vqav2/v2_mscoco_val2014_annotations.json"

[ -f "$ANSWERS" ] || { echo "Error: answers not found: $ANSWERS"; exit 1; }
[ -f "$ANNOTATION" ] || {
    echo "Error: annotation not found: $ANNOTATION"
    echo "Download from: https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/v2_Annotations_Val_mscoco.zip"
    exit 1
}

echo "[score_vqav2_local] experiment=${EXPERIMENT}"
python llava/eval/eval_vqav2.py \
    --annotation-file "$ANNOTATION" \
    --result-file     "$ANSWERS"

echo "[score_vqav2_local] Done."
