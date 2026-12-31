#!/bin/bash
# ============================================================
# Full 5-benchmark sweep for LLaVA-NeXT (llava-v1.6-vicuna-7b)
# 8 configs / V480 / Avg≈320 tokens
#
# Usage:
#   bash scripts/llava/run_full_sweep_next.sh [-g GPU] [-m MODEL_PATH]
#
# Options:
#   -g  GPU id           (default: 6)
#   -m  model path       (default: /mnt/hpfs-new/ls/llava-v1.6-vicuna-7b)
#   -d  data root        (default: /mnt/hpfs-new/ls/data)
#   -o  output file      (default: experiments/full_sweep_llava-v1.6-vicuna-7b_<ts>.txt)
#   -B  benchmarks       comma-separated subset (default: mme,pope,sqa,textvqa,gqa)
#
# Locally scored:  MME  POPE  SQA  TextVQA  GQA
# ============================================================

set -e

GPU=6
MODEL_PATH="/mnt/hpfs-new/ls/llava-v1.6-vicuna-7b"
DATA_ROOT="/mnt/hpfs-new/ls/data"
OUTFILE=""
BENCH_FILTER="sqa,mme,pope,textvqa,gqa"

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

# Resume: preload completed rows from an existing output file so they are
# skipped rather than re-run (triggered automatically when -o points to an
# existing file, or when the default output file already exists).
if [ -f "$OUTFILE" ]; then
    log "Resuming from existing file: $OUTFILE"
    grep -v '^\s*$\|^Config\|^─' "$OUTFILE" >> "$TMPFILE" || true
fi

CFG_TOTAL=9  # 3 retain rates × 3 LLM-prune layers (14/15/16), global_scoring=feat
CFG_IDX=0
SWEEP_START=$SECONDS

fmt_hms() { printf '%02d:%02d:%02d' $(( $1/3600 )) $(( ($1%3600)/60 )) $(( $1%60 )); }

flush_table() {
    {
        printf "%-60s  %9s  %7s  %7s  %9s  %7s\n" \
            "Config" "${COLS[@]}"
        printf "%s\n" "$(printf '─%.0s' {1..110})"
        cat "$TMPFILE"
    } > "$OUTFILE"
}

run_one() {
    local tag="$1" layer="$2" token="$3" vis="$4"
    CFG_IDX=$((CFG_IDX + 1))

    # Skip if this tag was already loaded from a prior run
    if grep -q "^${tag}" "$TMPFILE" 2>/dev/null; then
        log "====== [$CFG_IDX/$CFG_TOTAL] SKIP $tag (already done) ======"
        return
    fi

    local cfg_start=$SECONDS
    log "====== [$CFG_IDX/$CFG_TOTAL] $tag (start $(date +%H:%M:%S), elapsed $(fmt_hms $((SECONDS - SWEEP_START)))) ======"

    local mme_score="-"  pope_score="-"  sqa_score="-"
    local tvqa_score="-" gqa_score="-"

    local flags="-l '$layer' -t '$token' -g $GPU -v $vis -m $MODEL_PATH -d $DATA_ROOT -c vicuna_v1 -s $tag -G feat"

    # ── ScienceQA ─────────────────────────────────────────
    if want sqa; then
        log "  [SQA] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/llava/eval_llava.sh" -b scienceqa $flags 2>&1 | tee /dev/stderr || warn "SQA inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_scienceqa.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "SQA scoring failed"; sc=""; }
        # SQA scorer prints "Accuracy: X%, IMG-Accuracy: Y%" on one line;
        # \K resets the match so we capture only the X, then head -1 takes Accuracy not IMG-Accuracy.
        sqa_score=$(echo "$sc" | grep -oP 'Accuracy: \K[0-9.]+(?=%)' | head -1)
        [ -z "$sqa_score" ] && sqa_score="-"
    fi

    # ── MME ───────────────────────────────────────────────
    if want mme; then
        log "  [MME] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/llava/eval_llava.sh" -b mme $flags 2>&1 | tee /dev/stderr || warn "MME inference failed"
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
        out=$(eval bash "${SCRIPT_DIR}/scripts/llava/eval_llava.sh" -b pope $flags 2>&1 | tee /dev/stderr) || { warn "POPE failed"; out=""; }
        accs=$(echo "$out" | grep '^Accuracy:' | awk '{print $2}')
        if [ -n "$accs" ]; then
            pope_score=$(echo "$accs" | python3 -c "
import sys, statistics
vals=[float(x) for x in sys.stdin.read().split()]
print(round(statistics.mean(vals)*100,2) if vals else '-')
")
        fi
    fi

    # ── TextVQA ───────────────────────────────────────────
    if want textvqa; then
        log "  [TextVQA] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/llava/eval_llava.sh" -b textvqa $flags 2>&1 | tee /dev/stderr || warn "TextVQA inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_textvqa.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "TextVQA scoring failed"; sc=""; }
        tvqa_score=$(echo "$sc" | grep 'Accuracy:' | tail -1 \
                     | grep -oP '\d+\.\d+(?=%)' | head -1)
        [ -z "$tvqa_score" ] && tvqa_score="-"
    fi

    # ── GQA ───────────────────────────────────────────────
    if want gqa; then
        log "  [GQA] inference + score"
        eval bash "${SCRIPT_DIR}/scripts/llava/eval_llava.sh" -b gqa $flags 2>&1 | tee /dev/stderr || warn "GQA inference failed"
        sc=$(bash "${SCRIPT_DIR}/scripts/score_gqa.sh" -e "${MODEL_NAME}-${tag}" -d "$DATA_ROOT" 2>&1 | tee /dev/stderr) || { warn "GQA scoring failed"; sc=""; }
        gqa_score=$(echo "$sc" | grep 'GQA accuracy:' \
                    | grep -oP '\d+\.\d+(?=%)' | head -1)
        [ -z "$gqa_score" ] && gqa_score="-"
    fi

    # ── write row ─────────────────────────────────────────
    printf "%-60s  %9s  %7s  %7s  %9s  %7s\n" \
        "$tag" \
        "$mme_score" "$pope_score" "$sqa_score" "$tvqa_score" "$gqa_score" \
        >> "$TMPFILE"

    flush_table
    local cfg_elapsed=$((SECONDS - cfg_start))
    local total_elapsed=$((SECONDS - SWEEP_START))
    log "  [$CFG_IDX/$CFG_TOTAL] Done in $(fmt_hms $cfg_elapsed)  |  total elapsed $(fmt_hms $total_elapsed)  →  $OUTFILE"
}

# ============================================================
# Config list — LLaVA-NeXT / Spatial Anchor
# ============================================================
log "Model: $MODEL_NAME   GPU: $GPU"
log "Benchmarks: $BENCH_FILTER"
log "Output: $OUTFILE"

# ---------- global_scoring = feat (VScan local+global, no spatial anchor) ----------
log "============ global_scoring=feat, LLM-prune layers 14/15/16 ============"

# ---------- Retain 160 / V240 / T90 ----------
run_one "PA_LLaVANeXT_V240_L14_T90_Retain160_feat"   '[14]'  '[90]'   240
run_one "PA_LLaVANeXT_V240_L15_T90_Retain160_feat"   '[15]'  '[90]'   240
run_one "PA_LLaVANeXT_V240_L16_T90_Retain160_feat"   '[16]'  '[90]'   240

# ---------- Retain 320 / V480 / T180 ----------
run_one "PA_LLaVANeXT_V480_L14_T180_Retain320_feat"  '[14]'  '[180]'  480
run_one "PA_LLaVANeXT_V480_L15_T180_Retain320_feat"  '[15]'  '[180]'  480
run_one "PA_LLaVANeXT_V480_L16_T180_Retain320_feat"  '[16]'  '[180]'  480

# ---------- Retain 640 / V960 / T360 ----------
run_one "PA_LLaVANeXT_V960_L14_T360_Retain640_feat"  '[14]'  '[360]'  960
run_one "PA_LLaVANeXT_V960_L15_T360_Retain640_feat"  '[15]'  '[360]'  960
run_one "PA_LLaVANeXT_V960_L16_T360_Retain640_feat"  '[16]'  '[360]'  960

# ── Final summary ───────────────────────────────────────────
echo ""
log "====== All done ======"
cat "$OUTFILE"
rm -f "$TMPFILE"
echo ""
log "Results saved to: $OUTFILE"
