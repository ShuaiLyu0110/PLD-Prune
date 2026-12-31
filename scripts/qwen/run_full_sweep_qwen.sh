#!/bin/bash
# ============================================================
# Full 5-benchmark sweep for Qwen2.5-VL-7B-Instruct
# 9 configs: 3 layer combos × 3 retain rates (11.1% / 22.2% / 33.3%)
#
# Usage:
#   bash scripts/qwen/run_full_sweep_qwen.sh [-g GPU] [-m MODEL_PATH]
#
# Options:
#   -g  GPU id           (default: 6)
#   -m  model path       (default: /mnt/hpfs-new/ls/Qwen2.5-VL-7B-Instruct)
#   -d  data root        (default: /mnt/hpfs-new/ls/data)
#   -o  output file      (default: experiments/full_sweep_Qwen2.5-VL-7B-Instruct_<ts>.txt)
#   -B  benchmarks       comma-separated subset
#                        (default: mme,pope,sqa,textvqa,gqa)
#
# Locally scored:  MME  POPE  SQA  TextVQA  GQA
# ============================================================

set -eo pipefail

GPU=6
MODEL_PATH="/mnt/hpfs-new/ls/Qwen2.5-VL-7B-Instruct"
DATA_ROOT="/mnt/hpfs-new/ls/data"
OUTFILE=""
BENCH_FILTER="mme,pope,sqa,textvqa,gqa"

while getopts "g:m:d:o:B:" opt; do
    case $opt in
        g) GPU="$OPTARG" ;;
        m) MODEL_PATH="$OPTARG" ;;
        d) DATA_ROOT="$OPTARG" ;;
        o) OUTFILE="$OPTARG" ;;
        B) BENCH_FILTER="$OPTARG" ;;
        *) echo "Unknown option: -$OPTARG"; exit 1 ;;
    esac
done

MODEL_NAME=$(basename "$MODEL_PATH")
SCRIPT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
TS=$(date +%Y%m%d_%H%M%S)
[ -z "$OUTFILE" ] && OUTFILE="${SCRIPT_DIR}/experiments/full_sweep_${MODEL_NAME}_${TS}.txt"
mkdir -p "$(dirname "$OUTFILE")"

want() { echo ",$BENCH_FILTER," | grep -q ",$1,"; }

log()  { printf "\033[1;32m[sweep]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[warn]\033[0m %s\n" "$*"; }

COLS=("MME" "POPE" "SQA" "TextVQA" "GQA")
TMPFILE=$(mktemp)

CFG_TOTAL=9  # 3 retain rates × 3 LLM-prune layers (14/15/16), global_scoring=feat
CFG_IDX=0
SWEEP_START=$SECONDS

fmt_hms() { printf '%02d:%02d:%02d' $(( $1/3600 )) $(( ($1%3600)/60 )) $(( $1%60 )); }

flush_table() {
    {
        printf "%-55s  %9s  %7s  %7s  %9s  %7s\n" \
            "Config" "${COLS[@]}"
        printf "%s\n" "$(printf '─%.0s' {1..105})"
        cat "$TMPFILE"
    } > "$OUTFILE"
}

# tag  layer_list  ratio_list  ve_ratio
run_one() {
    local tag="$1" layer="$2" ratio_list="$3" ve_ratio="$4"
    CFG_IDX=$((CFG_IDX + 1))
    local cfg_start=$SECONDS
    log "====== [$CFG_IDX/$CFG_TOTAL] $tag (start $(date +%H:%M:%S), elapsed $(fmt_hms $((SECONDS - SWEEP_START)))) ======"

    local mme_score="-"  pope_score="-"  sqa_score="-"
    local tvqa_score="-" gqa_score="-"

    local flags="-R '$ve_ratio' -l '$layer' -t '$ratio_list' -g $GPU -m $MODEL_PATH -d $DATA_ROOT -s $tag -G feat"

    # ── MME ───────────────────────────────────────────────
    if want mme; then
        log "  [MME] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/qwen/eval_qwen.sh" -b mme $flags 2>&1 | tee /dev/stderr || warn "MME inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_mme.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "MME scoring failed"; sc=""; }
        perc=$(echo "$sc" | sed -n '/Perception/,/Cognition/{/total score/p}' | head -1 | awk '{print $NF}')
        cog=$(echo  "$sc" | sed -n '/Cognition/,${/total score/p}'           | head -1 | awk '{print $NF}')
        if [ -n "$perc" ] && [ -n "$cog" ]; then
            mme_score=$(python3 -c "print(round($perc+$cog,1))")
        fi
    fi

    # ── POPE ──────────────────────────────────────────────
    if want pope; then
        log "  [POPE] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/qwen/eval_qwen.sh" -b pope $flags 2>&1 | tee /dev/stderr || warn "POPE inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_pope.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "POPE scoring failed"; sc=""; }
        accs=$(echo "$sc" | grep '^Accuracy:' | awk '{print $2}')
        if [ -n "$accs" ]; then
            pope_score=$(echo "$accs" | python3 -c "
import sys, statistics
vals=[float(x) for x in sys.stdin.read().split()]
print(round(statistics.mean(vals)*100,2) if vals else '-')
")
        fi
    fi

    # ── ScienceQA ─────────────────────────────────────────
    if want sqa; then
        log "  [SQA] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/qwen/eval_qwen.sh" -b scienceqa $flags 2>&1 | tee /dev/stderr || warn "SQA inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_scienceqa.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "SQA scoring failed"; sc=""; }
        # SQA score line: "Total: N, Correct: K, Accuracy: X%, IMG-Accuracy: Y%"
        # Robust two-step: split on commas, grab the field with "Accuracy:" but NOT "IMG-",
        # then peel the number. Avoids relying on \K + lookbehind which some grep
        # versions handle inconsistently across single-line multi-match.
        sqa_score=$(echo "$sc" | tr ',' '\n' | grep 'Accuracy:' | grep -v 'IMG-Accuracy' \
                    | grep -oE '[0-9]+\.[0-9]+' | tail -1) || true
        [ -z "$sqa_score" ] && sqa_score="-"
    fi

    # ── TextVQA ───────────────────────────────────────────
    if want textvqa; then
        log "  [TextVQA] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/qwen/eval_qwen.sh" -b textvqa $flags 2>&1 | tee /dev/stderr || warn "TextVQA inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_textvqa.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "TextVQA scoring failed"; sc=""; }
        tvqa_score=$(echo "$sc" | grep 'Accuracy:' | tail -1 \
                     | grep -oP '\d+\.\d+(?=%)' | head -1)
        [ -z "$tvqa_score" ] && tvqa_score="-"
    fi

    # ── GQA ───────────────────────────────────────────────
    if want gqa; then
        log "  [GQA] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/qwen/eval_qwen.sh" -b gqa $flags 2>&1 | tee /dev/stderr || warn "GQA inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_gqa.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "GQA scoring failed"; sc=""; }
        gqa_score=$(echo "$sc" | grep 'GQA accuracy:' \
                    | grep -oP '\d+\.\d+(?=%)' | head -1) || true
        [ -z "$gqa_score" ] && gqa_score="-"
    fi

    # ── write row ─────────────────────────────────────────
    printf "%-55s  %9s  %7s  %7s  %9s  %7s\n" \
        "$tag" \
        "$mme_score" "$pope_score" "$sqa_score" "$tvqa_score" "$gqa_score" \
        >> "$TMPFILE"

    flush_table
    local cfg_elapsed=$((SECONDS - cfg_start))
    local total_elapsed=$((SECONDS - SWEEP_START))
    log "  [$CFG_IDX/$CFG_TOTAL] Done in $(fmt_hms $cfg_elapsed)  |  total elapsed $(fmt_hms $total_elapsed)  →  $OUTFILE"
}

# ============================================================
# Config list
# ============================================================
log "Model: $MODEL_NAME   GPU: $GPU"
log "Benchmarks: $BENCH_FILTER"
log "Output: $OUTFILE"

# ---------- global_scoring = feat (VScan local+global, no spatial anchor) ----------
log "============ global_scoring=feat, LLM-prune layers 14/15/16 ============"

# ---------- Retain 11.1% / VE-ratio 0.168 ----------
run_one "Qwen_R0168_PA_L14_T0271_Retain11p1_feat"  '[14]'  '[0.271]'  0.168
run_one "Qwen_R0168_PA_L15_T0271_Retain11p1_feat"  '[15]'  '[0.271]'  0.168
run_one "Qwen_R0168_PA_L16_T0271_Retain11p1_feat"  '[16]'  '[0.271]'  0.168

# ---------- Retain 22.2% / VE-ratio 0.336 ----------
run_one "Qwen_R0336_PA_L14_T0271_Retain22p2_feat"  '[14]'  '[0.271]'  0.336
run_one "Qwen_R0336_PA_L15_T0271_Retain22p2_feat"  '[15]'  '[0.271]'  0.336
run_one "Qwen_R0336_PA_L16_T0271_Retain22p2_feat"  '[16]'  '[0.271]'  0.336

# ---------- Retain 33.3% / VE-ratio 0.504 ----------
run_one "Qwen_R0504_PA_L14_T0271_Retain33p3_feat"  '[14]'  '[0.271]'  0.504
run_one "Qwen_R0504_PA_L15_T0271_Retain33p3_feat"  '[15]'  '[0.271]'  0.504
run_one "Qwen_R0504_PA_L16_T0271_Retain33p3_feat"  '[16]'  '[0.271]'  0.504

# ── Final summary ───────────────────────────────────────────
echo ""
log "====== All done ======"
cat "$OUTFILE"
rm -f "$TMPFILE"
echo ""
log "Results saved to: $OUTFILE"
