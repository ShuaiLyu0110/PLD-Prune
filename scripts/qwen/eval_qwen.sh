#!/bin/bash
# Qwen2.5-VL evaluation script — Saliency Pruning
#
# Usage:
#   bash scripts/qwen/eval_qwen.sh [OPTIONS]
#
# Options:
#   -g  GPU id                           (default: 0)
#   -m  model path                       (default: /path/to/Qwen2.5-VL-7B-Instruct)
#   -b  benchmark                        (default: mme)
#       mme | mmbench | mmbench_cn | mmbench_test | mmbench_cn_test | scienceqa | textvqa | pope | vqav2
#   -R  image_token_ratio after VE       (default: 1.0, i.e. no VE pruning)
#   -l  layer_list for LLM pruning       (default: '[14]')
#   -t  image_token_ratio_list per layer (default: '[0.333]')
#   -d  dataset root                     (default: ../dataset/eval)
#   -s  answers tag suffix                              (default: auto-generated from pruning settings)
#   -a  enable VE-stage spatial-anchor module           (no value; flag)
#   -r  locality radius as fraction of grid diagonal    (default: 0.8)
#   -G  global scoring mode: spatial | feat             (default: spatial)
#   -f  global-only mode: skip local scan, full budget to global  (no value; flag)
#   -x  stage1 prune layer x   (Stage 1, 1-indexed; needs -y -k -n)
#   -y  stage1 restore layer y (Stage 1; must satisfy y > x+1 and every -l entry >= y)
#   -k  stage1 anchor count K  (Stage 1)
#   -n  stage1 merged-token count n_merge (Stage 1)
#
# Letter convention shared with scripts/llava/eval_llava.sh:
#   -v / -R  : VE-stage budget   (LLaVA absolute count;     Qwen ratio — uppercase R signals ratio)
#   -t       : LLM-stage list    (LLaVA absolute K-list;    Qwen ratio-list)
#   -r       : locality radius   (LLaVA absolute pixel r;   Qwen fraction of grid diagonal)

set -e

# ---------- defaults ----------
GPU=0
MODEL_PATH="/path/to/Qwen2.5-VL-7B-Instruct"
BENCHMARK="mme"
IMAGE_TOKEN_RATIO=1.0
LAYER_LIST="[14]"
IMAGE_TOKEN_RATIO_LIST="[0.333]"
DATA_ROOT="../data"
TAG=""
USE_SPATIAL_ANCHOR=0
LOCALITY_RADIUS_RATIO=0.8
GLOBAL_SCORING="spatial"
GLOBAL_ONLY=0
USE_SIGLIP=0
SIGLIP_MODEL="google/siglip-so400m-patch14-384"
SIGLIP_WEIGHT=1.0
STAGE1_LAYER_X=""
STAGE1_LAYER_Y=""
STAGE1_K=""
STAGE1_N_MERGE=""

# ---------- parse args ----------
while getopts "g:m:b:R:l:t:d:s:ar:x:y:k:n:G:fSI:W:" opt; do
    case $opt in
        g) GPU="$OPTARG" ;;
        m) MODEL_PATH="$OPTARG" ;;
        b) BENCHMARK="$OPTARG" ;;
        R) IMAGE_TOKEN_RATIO="$OPTARG" ;;
        l) LAYER_LIST="$OPTARG" ;;
        t) IMAGE_TOKEN_RATIO_LIST="$OPTARG" ;;
        d) DATA_ROOT="$OPTARG" ;;
        s) TAG="$OPTARG" ;;
        a) USE_SPATIAL_ANCHOR=1 ;;
        r) LOCALITY_RADIUS_RATIO="$OPTARG" ;;
        G) GLOBAL_SCORING="$OPTARG" ;;
        f) GLOBAL_ONLY=1 ;;
        S) USE_SIGLIP=1 ;;
        I) SIGLIP_MODEL="$OPTARG" ;;
        W) SIGLIP_WEIGHT="$OPTARG" ;;
        x) STAGE1_LAYER_X="$OPTARG" ;;
        y) STAGE1_LAYER_Y="$OPTARG" ;;
        k) STAGE1_K="$OPTARG" ;;
        n) STAGE1_N_MERGE="$OPTARG" ;;
        *) echo "Unknown option: -$OPTARG"; exit 1 ;;
    esac
done

# ---------- auto tag ----------
if [ -z "$TAG" ]; then
    VE_TAG=$(echo "$IMAGE_TOKEN_RATIO" | tr '.' 'p')
    LLM_TAG=$(echo "$IMAGE_TOKEN_RATIO_LIST" | tr -d '[]' | tr ',' '_' | tr '.' 'p')
    TAG="ve${VE_TAG}_llm${LLM_TAG}"
    [ "$USE_SPATIAL_ANCHOR" -eq 1 ] && TAG="${TAG}_sar$(echo "$LOCALITY_RADIUS_RATIO" | tr '.' 'p')"
    [ "$GLOBAL_SCORING" != "spatial" ] && TAG="${TAG}_G${GLOBAL_SCORING}"
    [ "$GLOBAL_ONLY" -eq 1 ] && TAG="${TAG}_gonly"
    [ "$USE_SIGLIP" -eq 1 ] && TAG="${TAG}_sig${SIGLIP_WEIGHT//./p}"
    if [ -n "$STAGE1_LAYER_X" ] && [ -n "$STAGE1_LAYER_Y" ]; then
        TAG="${TAG}_s1x${STAGE1_LAYER_X}y${STAGE1_LAYER_Y}k${STAGE1_K}n${STAGE1_N_MERGE}"
    fi
fi

# ---------- spatial-anchor + stage1 flags ----------
# Use a bash array so list-shaped values reach Python intact across all benchmark branches.
SA_FLAGS=()
[ "$USE_SPATIAL_ANCHOR" -eq 1 ] && SA_FLAGS+=(--use_spatial_anchor --locality_radius_ratio "$LOCALITY_RADIUS_RATIO")
SA_FLAGS+=(--global_scoring "$GLOBAL_SCORING")
[ "$GLOBAL_ONLY" -eq 1 ] && SA_FLAGS+=(--global_only)
# Forward SigLIP flags ONLY when actually using SigLIP — the scienceqa / mmbench
# loaders don't define these args and would crash on an unrecognized argument.
if [ "$USE_SIGLIP" -eq 1 ] || [ "$GLOBAL_SCORING" = "siglip" ] || [ "$GLOBAL_SCORING" = "siglip_cov" ]; then
    SA_FLAGS+=(--siglip_model "$SIGLIP_MODEL" --siglip_weight "$SIGLIP_WEIGHT")
    [ "$USE_SIGLIP" -eq 1 ] && SA_FLAGS+=(--use_siglip_relevance)
fi
if [ -n "$STAGE1_LAYER_X" ] && [ -n "$STAGE1_LAYER_Y" ]; then
    if [ -z "$STAGE1_K" ] || [ -z "$STAGE1_N_MERGE" ]; then
        echo "Stage 1 requires all of -x, -y, -k, -n" >&2
        exit 1
    fi
    SA_FLAGS+=(--stage1_layer_x "$STAGE1_LAYER_X" \
               --stage1_layer_y "$STAGE1_LAYER_Y" \
               --stage1_K       "$STAGE1_K" \
               --stage1_n_merge "$STAGE1_N_MERGE")
fi

MODEL_NAME=$(basename "$MODEL_PATH")

# ---------- run ----------
cd "$(dirname "$0")/../.."

case "$BENCHMARK" in

    mme)
        ANSWERS="${DATA_ROOT}/MME/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=MME  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_loader --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/MME/llava_mme.jsonl" \
            --image-folder  "${DATA_ROOT}/MME/MME_Benchmark_release_version" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    mmbench)
        ANSWERS="${DATA_ROOT}/mmbench/answers/mmbench_dev_20230712/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=MMBench(en)  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_mmbench --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/mmbench/mmbench_dev_20230712.tsv" \
            --answers-file  "$ANSWERS" \
            --lang en \
            --single-pred-prompt \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    mmbench_cn)
        ANSWERS="${DATA_ROOT}/mmbench_cn/answers/mmbench_dev_cn_20231003/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=MMBench(cn)  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_mmbench --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/mmbench_cn/mmbench_dev_cn_20231003.tsv" \
            --answers-file  "$ANSWERS" \
            --lang cn \
            --single-pred-prompt \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    mmbench_test)
        QUESTION_FILE="${DATA_ROOT}/mmbench/mmbench_test_20230712.tsv"
        ANSWERS="${DATA_ROOT}/mmbench/answers/mmbench_test_20230712/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=MMBench-test(en)  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_mmbench --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "$QUESTION_FILE" \
            --answers-file  "$ANSWERS" \
            --lang en \
            --single-pred-prompt \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        UPLOAD_DIR="${DATA_ROOT}/mmbench/upload_test"
        mkdir -p "$UPLOAD_DIR"
        python llava/model/scripts/convert_mmbench_for_submission.py \
            --annotation-file "$QUESTION_FILE" \
            --result-dir      "$(dirname "$ANSWERS")" \
            --upload-dir      "$UPLOAD_DIR" \
            --experiment      "${MODEL_NAME}-${TAG}"
        echo "[eval_qwen] xlsx: ${UPLOAD_DIR}/${MODEL_NAME}-${TAG}.xlsx"
        echo "[eval_qwen] Upload to https://mmbench.opencompass.org.cn/ for official scoring"
        ;;

    mmbench_cn_test)
        QUESTION_FILE="${DATA_ROOT}/mmbench_cn/mmbench_test_cn_20231003.tsv"
        ANSWERS="${DATA_ROOT}/mmbench_cn/answers/mmbench_test_cn_20231003/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=MMBench-test(cn)  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_mmbench --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "$QUESTION_FILE" \
            --answers-file  "$ANSWERS" \
            --lang cn \
            --single-pred-prompt \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        UPLOAD_DIR="${DATA_ROOT}/mmbench_cn/upload_test"
        mkdir -p "$UPLOAD_DIR"
        python llava/model/scripts/convert_mmbench_for_submission.py \
            --annotation-file "$QUESTION_FILE" \
            --result-dir      "$(dirname "$ANSWERS")" \
            --upload-dir      "$UPLOAD_DIR" \
            --experiment      "${MODEL_NAME}-${TAG}"
        echo "[eval_qwen] xlsx: ${UPLOAD_DIR}/${MODEL_NAME}-${TAG}.xlsx"
        echo "[eval_qwen] Upload to https://mmbench.opencompass.org.cn/ for official scoring"
        ;;

    scienceqa)
        ANSWERS="${DATA_ROOT}/scienceqa/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=ScienceQA  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_science --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/scienceqa/llava_test_CQM-A.json" \
            --image-folder  "${DATA_ROOT}/scienceqa/images/test" \
            --answers-file  "$ANSWERS" \
            --single-pred-prompt \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    textvqa)
        ANSWERS="${DATA_ROOT}/textvqa/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=TextVQA  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_loader --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/textvqa/llava_textvqa_val_v051_ocr.jsonl" \
            --image-folder  "${DATA_ROOT}/textvqa/train_images" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    pope)
        ANSWERS="${DATA_ROOT}/pope/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=POPE  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_loader --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/pope/llava_pope_test.jsonl" \
            --image-folder  "${DATA_ROOT}/pope/val2014" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    vqav2)
        ANSWERS="${DATA_ROOT}/vqav2/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=VQAv2  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_loader --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/vqav2/llava_vqav2_mscoco_test-dev2015.jsonl" \
            --image-folder  "${DATA_ROOT}/vqav2/test2015" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    gqa)
        ANSWERS="${DATA_ROOT}/gqa/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_qwen] benchmark=GQA  tag=${TAG}  gpu=${GPU}"
        python -m qwen.eval.model_vqa_loader --gpu $GPU \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/gqa/llava_gqa_testdev_balanced.jsonl" \
            --image-folder  "${DATA_ROOT}/gqa/images" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --image-token-ratio $IMAGE_TOKEN_RATIO \
            --layer-list "$LAYER_LIST" \
            --image-token-ratio-list "$IMAGE_TOKEN_RATIO_LIST" \
            "${SA_FLAGS[@]}"
        ;;

    *)
        echo "Unknown benchmark: $BENCHMARK"
        echo "Supported: mme | mmbench | mmbench_cn | mmbench_test | mmbench_cn_test | scienceqa | textvqa | pope | vqav2"
        exit 1
        ;;
esac

echo "[eval_qwen] Done. Answers saved to: $ANSWERS"

# ---------- next-step scoring reminder ----------
EXPERIMENT="${MODEL_NAME}-${TAG}"
case "$BENCHMARK" in
    mme)        SCORE_SH="scripts/score_mme.sh" ;;
    mmbench)    SCORE_SH="scripts/score_mmbench.sh" ;;
    mmbench_cn) SCORE_SH="scripts/score_mmbench_cn.sh" ;;
    scienceqa)  SCORE_SH="scripts/score_scienceqa.sh" ;;
    textvqa)    SCORE_SH="scripts/score_textvqa.sh" ;;
    pope)       SCORE_SH="scripts/score_pope.sh" ;;
    *)          SCORE_SH="" ;;   # vqav2 needs external/server-side evaluation
esac
if [ -n "$SCORE_SH" ]; then
    echo ""
    echo "[eval_qwen] Next: score with"
    echo "    bash $SCORE_SH -e $EXPERIMENT"
fi
