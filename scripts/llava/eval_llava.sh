#!/bin/bash
# LLaVA evaluation script — Saliency Pruning
#
# Usage:
#   bash scripts/llava/eval_llava.sh [OPTIONS]
#
# Options:
#   -g  GPU id                         (default: 0)
#   -m  model path                     (default: /path/to/llava-v1.5-7b)
#   -b  benchmark                      (default: mme)
#       mme | mmbench | mmbench_cn | mmbench_test | mmbench_cn_test | scienceqa | textvqa | pope | vqav2 | gqa
#   -v  visual_token_num after VE      (default: 576, i.e. no VE pruning)
#   -l  layer_list for LLM pruning     (default: none, e.g. '[16]')
#   -t  image_token_list per layer     (default: none, e.g. '[160]')
#   -c  conv mode                      (default: vicuna_v1)
#   -d  dataset root                   (default: ../dataset/eval)
#   -s  answers tag suffix             (default: auto-generated from pruning settings)
#   -a  enable VE-stage spatial-anchor module          (no value; flag)
#   -r  locality kernel radius (used by -a)            (default: 16.733  ≈ sqrt(280))
#   -p  enable VE-stage Prompt-aware Conservative Visual Selection (no value; flag)
#   -o  prompt-aware core_ratio (used by -p)           (default: 0.6)
#   -x  stage1 prune layer x  (Stage 1, 1-indexed; needs -y -k -n)
#   -y  stage1 restore layer y (Stage 1; must satisfy y > x+1 and every -l entry >= y)
#   -k  stage1 anchor count K (Stage 1)
#   -n  stage1 merged-token count n_merge (Stage 1)
#   -O  stage1 restore order: zero | first              (default: zero)
#       zero  = SwiftVLM baseline (m_g^{(r-1)} + ε_i^{(p)})
#       first = scaled in-group deviation correction (m_g^{(r-1)} + (1 + s_g)·ε_i^{(p)})
#   -G  global scoring mode: spatial | feat             (default: spatial)
#   -f  global-only mode: skip local scan, use full budget for global  (no value; flag)
#   -S  enable external SigLIP question-relevance reweight on global scan  (no value; flag)
#   -I  SigLIP model id/path (used by -S)               (default: google/siglip-so400m-patch14-384)
#   -W  SigLIP relevance weight w in (1 + w*rel) (used by -S)  (default: 1.0)

set -e

# ---------- defaults ----------
GPU=0
MODEL_PATH="/path/to/llava-v1.5-7b"
BENCHMARK="mme"
VISUAL_TOKEN_NUM=576
LAYER_LIST=""
IMAGE_TOKEN_LIST=""
CONV_MODE="vicuna_v1"
DATA_ROOT="../data"
TAG=""
USE_SPATIAL_ANCHOR=0
LOCALITY_RADIUS=16.733  # matches the legacy `-D 280` setting (sqrt(280))
USE_PROMPT_AWARE=0
PROMPT_AWARE_CORE_RATIO=0.6
STAGE1_LAYER_X=""
STAGE1_LAYER_Y=""
STAGE1_K=""
STAGE1_N_MERGE=""
STAGE1_RESTORE_ORDER="zero"
GLOBAL_SCORING="spatial"
GLOBAL_ONLY=0
USE_SIGLIP=0
SIGLIP_MODEL="google/siglip-so400m-patch14-384"
SIGLIP_WEIGHT=1.0

# ---------- parse args ----------
# Allow --global_only long form as an alias for -f
_args=()
for _a in "$@"; do
    if [ "$_a" = "--global_only" ]; then
        _args+=("-f")
    else
        _args+=("$_a")
    fi
done
set -- "${_args[@]}"

while getopts "g:m:b:v:l:t:c:d:s:ar:po:x:y:k:n:O:G:fSI:W:" opt; do
    case $opt in
        g) GPU="$OPTARG" ;;
        m) MODEL_PATH="$OPTARG" ;;
        b) BENCHMARK="$OPTARG" ;;
        v) VISUAL_TOKEN_NUM="$OPTARG" ;;
        l) LAYER_LIST="$OPTARG" ;;
        t) IMAGE_TOKEN_LIST="$OPTARG" ;;
        c) CONV_MODE="$OPTARG" ;;
        d) DATA_ROOT="$OPTARG" ;;
        s) TAG="$OPTARG" ;;
        a) USE_SPATIAL_ANCHOR=1 ;;
        r) LOCALITY_RADIUS="$OPTARG" ;;
        p) USE_PROMPT_AWARE=1 ;;
        o) PROMPT_AWARE_CORE_RATIO="$OPTARG" ;;
        x) STAGE1_LAYER_X="$OPTARG" ;;
        y) STAGE1_LAYER_Y="$OPTARG" ;;
        k) STAGE1_K="$OPTARG" ;;
        n) STAGE1_N_MERGE="$OPTARG" ;;
        O) STAGE1_RESTORE_ORDER="$OPTARG" ;;
        G) GLOBAL_SCORING="$OPTARG" ;;
        f) GLOBAL_ONLY=1 ;;
        S) USE_SIGLIP=1 ;;
        I) SIGLIP_MODEL="$OPTARG" ;;
        W) SIGLIP_WEIGHT="$OPTARG" ;;
        *) echo "Unknown option: -$OPTARG"; exit 1 ;;
    esac
done

# ---------- auto tag ----------
if [ -z "$TAG" ]; then
    TAG="v${VISUAL_TOKEN_NUM}"
    [ -n "$LAYER_LIST" ] && TAG="${TAG}_l${LAYER_LIST//[^0-9,]/}"
    [ -n "$IMAGE_TOKEN_LIST" ] && TAG="${TAG}_t${IMAGE_TOKEN_LIST//[^0-9,]/}"
    [ "$GLOBAL_ONLY" -eq 1 ]        && TAG="${TAG}_go"
    [ "$USE_SIGLIP" -eq 1 ]         && TAG="${TAG}_sig${SIGLIP_WEIGHT//./p}"
    [ "$USE_SPATIAL_ANCHOR" -eq 1 ] && TAG="${TAG}_sar${LOCALITY_RADIUS//./p}"
    [ "$USE_PROMPT_AWARE" -eq 1 ] && TAG="${TAG}_paco${PROMPT_AWARE_CORE_RATIO//./p}"
    if [ -n "$STAGE1_LAYER_X" ] && [ -n "$STAGE1_LAYER_Y" ]; then
        TAG="${TAG}_s1x${STAGE1_LAYER_X}y${STAGE1_LAYER_Y}k${STAGE1_K}n${STAGE1_N_MERGE}"
        [ "$STAGE1_RESTORE_ORDER" = "first" ] && TAG="${TAG}o1"
    fi
fi

MODEL_NAME=$(basename "$MODEL_PATH")

# ---------- pruning flags ----------
# Use a bash array so list-shaped values like '[16]' reach Python intact
# (string concat with literal single quotes leaks the quotes into argv).
PRUNE_FLAGS=()
[ -n "$LAYER_LIST" ]            && PRUNE_FLAGS+=(--layer_list       "$LAYER_LIST")
[ -n "$IMAGE_TOKEN_LIST" ]      && PRUNE_FLAGS+=(--image_token_list "$IMAGE_TOKEN_LIST")
[ "$USE_SPATIAL_ANCHOR" -eq 1 ] && PRUNE_FLAGS+=(--use_spatial_anchor --locality_radius "$LOCALITY_RADIUS")
[ "$USE_PROMPT_AWARE" -eq 1 ]   && PRUNE_FLAGS+=(--use_prompt_aware --prompt_aware_core_ratio "$PROMPT_AWARE_CORE_RATIO")
PRUNE_FLAGS+=(--global_scoring "$GLOBAL_SCORING")
[ "$GLOBAL_ONLY" -eq 1 ]        && PRUNE_FLAGS+=(--global_only)
# Always forward the SigLIP model path/weight so `-I`/`-W` take effect for both
# the `-S` reweight and `-G siglip` pure-alignment mode. The scorer only loads
# when -S is set OR global_scoring=siglip (handled model-side).
PRUNE_FLAGS+=(--siglip_model "$SIGLIP_MODEL" --siglip_weight "$SIGLIP_WEIGHT")
[ "$USE_SIGLIP" -eq 1 ]         && PRUNE_FLAGS+=(--use_siglip_relevance)
if [ -n "$STAGE1_LAYER_X" ] && [ -n "$STAGE1_LAYER_Y" ]; then
    if [ -z "$STAGE1_K" ] || [ -z "$STAGE1_N_MERGE" ]; then
        echo "Stage 1 requires all of -x, -y, -k, -n" >&2
        exit 1
    fi
    PRUNE_FLAGS+=(--stage1_layer_x "$STAGE1_LAYER_X" \
                  --stage1_layer_y "$STAGE1_LAYER_Y" \
                  --stage1_K       "$STAGE1_K" \
                  --stage1_n_merge "$STAGE1_N_MERGE" \
                  --stage1_restore_order "$STAGE1_RESTORE_ORDER")
fi

# ---------- run ----------
# script lives at scripts/llava/eval_llava.sh — jump two levels up to project root
cd "$(dirname "$0")/../.."

case "$BENCHMARK" in

    mme)
        ANSWERS="${DATA_ROOT}/MME/answers/${MODEL_NAME}-${TAG}.jsonl"
        echo "[eval_llava] benchmark=MME  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_loader \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/MME/llava_mme.jsonl" \
            --image-folder  "${DATA_ROOT}/MME/MME_Benchmark_release_version" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        ;;

    mmbench)
        ANSWERS="${DATA_ROOT}/mmbench/answers/mmbench_dev_20230712/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=MMBench(en)  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_mmbench \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/mmbench/mmbench_dev_20230712.tsv" \
            --answers-file  "$ANSWERS" \
            --lang en \
            --single-pred-prompt \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        ;;

    mmbench_cn)
        ANSWERS="${DATA_ROOT}/mmbench_cn/answers/mmbench_dev_cn_20231003/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=MMBench(cn)  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_mmbench \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/mmbench_cn/mmbench_dev_cn_20231003.tsv" \
            --answers-file  "$ANSWERS" \
            --lang cn \
            --single-pred-prompt \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        ;;

    mmbench_test)
        QUESTION_FILE="${DATA_ROOT}/mmbench/mmbench_test_20230712.tsv"
        ANSWERS="${DATA_ROOT}/mmbench/answers/mmbench_test_20230712/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=MMBench-test(en)  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_mmbench \
            --model-path "$MODEL_PATH" \
            --question-file "$QUESTION_FILE" \
            --answers-file  "$ANSWERS" \
            --lang en \
            --single-pred-prompt \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        UPLOAD_DIR="${DATA_ROOT}/mmbench/upload_test"
        mkdir -p "$UPLOAD_DIR"
        python llava/model/scripts/convert_mmbench_for_submission.py \
            --annotation-file "$QUESTION_FILE" \
            --result-dir      "$(dirname "$ANSWERS")" \
            --upload-dir      "$UPLOAD_DIR" \
            --experiment      "${MODEL_NAME}-${TAG}"
        echo "[eval_llava] xlsx: ${UPLOAD_DIR}/${MODEL_NAME}-${TAG}.xlsx"
        echo "[eval_llava] Upload to https://mmbench.opencompass.org.cn/ for official scoring"
        ;;

    mmbench_cn_test)
        QUESTION_FILE="${DATA_ROOT}/mmbench_cn/mmbench_test_cn_20231003.tsv"
        ANSWERS="${DATA_ROOT}/mmbench_cn/answers/mmbench_test_cn_20231003/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=MMBench-test(cn)  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_mmbench \
            --model-path "$MODEL_PATH" \
            --question-file "$QUESTION_FILE" \
            --answers-file  "$ANSWERS" \
            --lang cn \
            --single-pred-prompt \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        UPLOAD_DIR="${DATA_ROOT}/mmbench_cn/upload_test"
        mkdir -p "$UPLOAD_DIR"
        python llava/model/scripts/convert_mmbench_for_submission.py \
            --annotation-file "$QUESTION_FILE" \
            --result-dir      "$(dirname "$ANSWERS")" \
            --upload-dir      "$UPLOAD_DIR" \
            --experiment      "${MODEL_NAME}-${TAG}"
        echo "[eval_llava] xlsx: ${UPLOAD_DIR}/${MODEL_NAME}-${TAG}.xlsx"
        echo "[eval_llava] Upload to https://mmbench.opencompass.org.cn/ for official scoring"
        ;;

    scienceqa)
        ANSWERS="${DATA_ROOT}/scienceqa/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=ScienceQA  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_science \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/scienceqa/llava_test_CQM-A.json" \
            --image-folder  "${DATA_ROOT}/scienceqa/images/test" \
            --answers-file  "$ANSWERS" \
            --single-pred-prompt \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        ;;

    textvqa)
        ANSWERS="${DATA_ROOT}/textvqa/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=TextVQA  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_loader \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/textvqa/llava_textvqa_val_v051_ocr.jsonl" \
            --image-folder  "${DATA_ROOT}/textvqa/train_images" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        ;;

    pope)
        ANSWERS="${DATA_ROOT}/pope/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=POPE  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_loader \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/pope/llava_pope_test.jsonl" \
            --image-folder  "${DATA_ROOT}/pope/val2014" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        echo "[eval_llava] Scoring POPE..."
        python llava/eval/eval_pope.py \
            --annotation-dir "${DATA_ROOT}/pope/coco" \
            --question-file  "${DATA_ROOT}/pope/llava_pope_test.jsonl" \
            --result-file    "$ANSWERS"
        ;;

    vqav2)
        ANSWERS="${DATA_ROOT}/vqav2/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=VQAv2  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_loader \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/vqav2/llava_vqav2_mscoco_test-dev2015.jsonl" \
            --image-folder  "${DATA_ROOT}/vqav2/test2015" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        ;;

    gqa)
        ANSWERS="${DATA_ROOT}/gqa/answers/${MODEL_NAME}-${TAG}.jsonl"
        mkdir -p "$(dirname $ANSWERS)"
        echo "[eval_llava] benchmark=GQA  tag=${TAG}  gpu=${GPU}"
        CUDA_VISIBLE_DEVICES=$GPU python -m llava.eval.model_vqa_loader \
            --model-path "$MODEL_PATH" \
            --question-file "${DATA_ROOT}/gqa/llava_gqa_testdev_balanced.jsonl" \
            --image-folder  "${DATA_ROOT}/gqa/images" \
            --answers-file  "$ANSWERS" \
            --temperature 0 \
            --visual_token_num $VISUAL_TOKEN_NUM \
            --conv-mode "$CONV_MODE" \
            "${PRUNE_FLAGS[@]}"
        ;;

    *)
        echo "Unknown benchmark: $BENCHMARK"
        echo "Supported: mme | mmbench | mmbench_cn | mmbench_test | mmbench_cn_test | scienceqa | textvqa | pope | vqav2 | gqa"
        exit 1
        ;;
esac

echo "[eval_llava] Done. Answers saved to: $ANSWERS"

# ---------- next-step scoring reminder ----------
EXPERIMENT="${MODEL_NAME}-${TAG}"
case "$BENCHMARK" in
    mme)        SCORE_SH="scripts/score_mme.sh" ;;
    mmbench)    SCORE_SH="scripts/score_mmbench.sh" ;;
    mmbench_cn) SCORE_SH="scripts/score_mmbench_cn.sh" ;;
    scienceqa)  SCORE_SH="scripts/score_scienceqa.sh" ;;
    textvqa)    SCORE_SH="scripts/score_textvqa.sh" ;;
    pope)       SCORE_SH="" ;;   # already scored inline above
    *)          SCORE_SH="" ;;   # vqav2/gqa need external/server-side evaluation
esac
if [ -n "$SCORE_SH" ]; then
    echo ""
    echo "[eval_llava] Next: score with"
    echo "    bash $SCORE_SH -e $EXPERIMENT"
fi
