#!/bin/bash
# ============================================================
# run_accuracy.sh  ->  FULL accuracy matrix from ONE pruning pass per config:
#                      C4 + PTB + WikiText2 perplexity AND zero-shot accuracy.
#
# The prune+quantize pass is the expensive part; the drivers already loop
# EVAL_DATASETS for perplexity and can run lm-eval in the same process
# (--zeroshot), so each (sparsity, scope) is pruned exactly once and every
# accuracy metric is read off that same model object.
#
#   pip install lm-eval          # once per machine (for the zeroshot leg)
#   cd src/pruning
#   MODEL=facebook/opt-6.7b SPARSITIES="0 0.10 0.25" SCOPES="row count16" \
#       bash run_accuracy.sh
#
# Knobs (defaults):
#   EVAL_DATASETS  c4,ptb,wikitext2   perplexity evaluation sets
#   ZEROSHOT       1                  also run lm-eval in the same pass
#   TASKS          boolq,piqa,arc_easy,arc_challenge,hellaswag,winogrande
#   LIMIT          0 (full)           LIMIT=100 for a smoke test
#   SCOPES         row count16        row|col|count<G>|bank<G>|group<G>|set<G>|nm<N>:<M>|unstr
#   WBITS/ABITS    8/8                the paper's W8A8 operating point
#   SEED           0                  calibration-sample seed (--seed); give each
#                                     value its own SHARD
#   MASK_DIR       (unset)            if set, independent (row) runs with s > 0 also
#                                     write their block bitmaps there (dumpmask.py),
#                                     for the real-mask padding of the window schedule
#
# Output:
#   accuracy_<shard>.csv   model,precision,sparsity,group_bytes,agg,scope,dataset,ppl
#   zeroshot_<shard>.csv   appended by zeroshot.py inside the run (same file
#                          run_zeroshot.sh writes; src/ae/table1 reads it)
#
# Resume: per (config, dataset) — a rerun evaluates only the missing datasets
# (EVAL_DATASETS is narrowed to them) and skips the zeroshot leg when all its
# task rows are already present.
#
# PTB note: get_ptb() loads the 'ptb_text_only' HF script dataset; datasets>=3
# removed script datasets. If it errors, `pip install "datasets<3"` in the env.
# ============================================================
set -u

MODEL="${MODEL:-facebook/opt-6.7b}"
DATASET="${DATASET:-c4}"            # calibration set (llama.py only accepts c4)
DATATYPE="${DATATYPE:-INT8}"
WBITS="${WBITS:-8}"
ABITS="${ABITS:-8}"
GROUP_BYTES="${GROUP_BYTES:-32}"
# calibration set size; the drivers default to 128.  Changing it changes the
# pruning, not the evaluation, so give each value its own SHARD.
NSAMPLES="${NSAMPLES:-128}"
SEED="${SEED:-0}"
MASK_DIR="${MASK_DIR:-}"
SPARSITIES="${SPARSITIES:-0 0.10 0.25}"
SCOPES="${SCOPES:-row count16}"
EVAL_DATASETS="${EVAL_DATASETS:-c4,ptb,wikitext2}"
ZEROSHOT="${ZEROSHOT:-1}"
TASKS="${TASKS:-boolq,piqa,arc_easy,arc_challenge,hellaswag,winogrande}"
LIMIT="${LIMIT:-0}"
BATCH="${BATCH:-8}"
AGG="${BLOCK_AGG:-sum}"
export BLOCK_AGG="$AGG"

if [ -z "${SHARD:-}" ]; then
    case "${MODEL,,}" in
        *deepseek*) SHARD="deepseek";;
        *qwen*)  SHARD="qwen";;
        *llama*) SHARD="llama";;
        *bloom*) SHARD="bloom";;
        *opt*)   SHARD="opt";;
        *)       SHARD="misc";;
    esac
fi
export SHARD
OUT="accuracy_${SHARD}.csv"
ZS_OUT="zeroshot_${SHARD}.csv"
PREC="${DATATYPE}-w${WBITS}a${ABITS}"
export PREC

case "$DATATYPE" in
    INT8) ELEM=1;; FP16) ELEM=2;; FP32) ELEM=4;;
    *) echo "Unknown DATATYPE=$DATATYPE"; exit 1;;
esac
export BLOCK_ELEM_BYTES="$ELEM"

SCRIPT="opt.py"
case "${MODEL,,}" in
    *deepseek*|*qwen*|*mistral*|*llama*|*olmoe*) SCRIPT="llama.py";;
    *bloom*) SCRIPT="bloom.py";;
esac

echo "MODEL=$MODEL SCRIPT=$SCRIPT PREC=$PREC agg=$AGG"
echo "sparsities: $SPARSITIES ;  scopes: $SCOPES"
echo "ppl sets:   $EVAL_DATASETS ;  zeroshot=$ZEROSHOT tasks=$TASKS limit=$LIMIT"

[ -f "$OUT" ] || \
    echo "model,precision,sparsity,group_bytes,agg,scope,dataset,ppl" > "$OUT"

# ---- resume bookkeeping ----------------------------------------------------
ppl_done () {   # $1=sparsity $2=scope $3=dataset
    awk -F, -v m="$MODEL" -v p="$PREC" -v s="$1" -v sc="$2" -v d="$3" \
        '$1==m && $2==p && $3+0==s+0 && $6==sc && $7==d {found=1} END{exit !found}' \
        "$OUT"
}
NTASK=$(echo "$TASKS" | awk -F, '{print NF}')
zs_done () {    # $1=sparsity $2=scope
    [ -f "$ZS_OUT" ] || return 1
    local n
    n=$(awk -F, -v m="$MODEL" -v p="$PREC" -v s="$1" -v sc="$2" \
        '$1==m && $2==p && $3+0==s+0 && $4==sc' "$ZS_OUT" | wc -l)
    [ "$n" -ge "$NTASK" ]
}

for S in $SPARSITIES; do
    for SC in $SCOPES; do
        # the dense reference is scope-independent: record it once, as 'row'
        if awk "BEGIN{exit !($S == 0)}" && [ "$SC" != "row" ]; then
            echo "  [SKIP] s=0 scope=$SC (dense; covered by scope=row)"
            continue
        fi
        # which perplexity sets are still missing for this config
        NEED=""
        for D in ${EVAL_DATASETS//,/ }; do
            ppl_done "$S" "$SC" "$D" || NEED="${NEED:+$NEED,}$D"
        done
        # does the zeroshot leg still need to run
        ZS_ARGS=()
        if [ "$ZEROSHOT" = "1" ] && ! zs_done "$S" "$SC"; then
            ZS_ARGS=(--zeroshot "$TASKS" --zs-limit "$LIMIT" --zs-batch "$BATCH")
        fi
        if [ -z "$NEED" ] && [ "${#ZS_ARGS[@]}" -eq 0 ]; then
            echo "  [SKIP] s=$S scope=$SC (ppl + zeroshot complete)"
            continue
        fi
        # a pass must evaluate at least one perplexity set; if only the
        # zeroshot leg is missing, re-evaluate the (cheap) first set too
        RUN_SETS="${NEED:-${EVAL_DATASETS%%,*}}"

        SCOPE_ENV="$SC"; GROUPR=16; STRIDE=1; GB="$GROUP_BYTES"; NMIB=""
        SPARG=(--sparsity "$S")
        case "$SC" in
            row|col) ;;
            count*+nm*:*)  # hybrid: count<G> blocks at S, then N:M inside the retained blocks
                    NMIB="${SC##*+nm}"; GROUPR="${SC%%+*}"; GROUPR="${GROUPR#count}"; SCOPE_ENV="count";;
            count*) SCOPE_ENV="count"; GROUPR="${SC#count}";;
            # keepdense<K>_count<G>: blockpim_alloc.py's keep-dense allocation (the K
            # most outlier-heavy decoder layers dense, the rest at S x L/(L-K)) given
            # as LAYER_SPARSITIES, count<G> inside every pruned layer; the row
            # records the budget S
            keepdense*_count*)
                    SCOPE_ENV="count"; GROUPR="${SC##*_count}"
                    SPARG=(--layer-sparsities "${LAYER_SPARSITIES:?keepdense needs LAYER_SPARSITIES}");;
            set*)   SCOPE_ENV="set"; GROUPR="${SC#set}";;
            nm*:*)  # element N:M, SparseGPT convention: N pruned of every M (nm1:2
                    # keeps one of two, nm2:4 two of four); replaces --sparsity
                    SCOPE_ENV="row"; NMS="${SC#nm}"
                    SPARG=(--prunen "${NMS%%:*}" --prunem "${NMS##*:}");;
            bank*)  SCOPE_ENV="group"; GROUPR="${SC#bank}"; STRIDE=32;;
            group*) SCOPE_ENV="group"; GROUPR="${SC#group}";;
            unstr)  SCOPE_ENV="row"; GB=0;;
            *) echo "  ERROR: unknown scope '$SC'"; exit 1;;
        esac

        # block bitmaps of independent runs, written by the same pruning pass
        MASK_ARGS=(); SAVE_BITMAP=""
        # (and of count-scope runs when MASK_SCOPES=all; their archives carry the scope tag)
        if [ -n "$MASK_DIR" ] && { [ "$SC" = "row" ] || { [ "${MASK_SCOPES:-row}" = all ] && [[ "$SC" == count* ]]; }; } \
           && awk "BEGIN{exit !($S > 0)}"; then
            mkdir -p "$MASK_DIR"
            SLUG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')
            # s001 (1 %), s0025 (2.5 %), s010 ... s025: the mask-archive naming
            STAG=$(awk -v s="$S" 'BEGIN{p=s*100; if (p==int(p)) printf "s%03d", p; else printf "s%04d", p*10}')
            SCTAG=""; [ "$SC" = row ] || SCTAG="_$SC"
            MASK_ARGS=(--save_sparse_weights "$MASK_DIR/pruned_${SLUG}_${STAG}_g${GB}${SCTAG}_seed${SEED}_int8.safetensors")
            SAVE_BITMAP=1
        fi

        echo ""
        echo ">>> $MODEL/$PREC s=$S scope=$SC seed=$SEED  ppl:[$RUN_SETS]" \
             "zeroshot:$( [ "${#ZS_ARGS[@]}" -gt 0 ] && echo yes || echo skip )"
        LOG=$(mktemp)
        SCOPE_NAME="$SC" SPARSITY_TAG="$S" \
        BLOCK_SCOPE="$SCOPE_ENV" BLOCK_GROUP_ROWS="$GROUPR" \
        BLOCK_GROUP_STRIDE="$STRIDE" EVAL_DATASETS="$RUN_SETS" \
        SAVE_BLOCK_BITMAP="$SAVE_BITMAP" NM_IN_BLOCKS="$NMIB" \
            python "$SCRIPT" "$MODEL" "$DATASET" \
            "${SPARG[@]}" --blocksize 128 --nsamples "$NSAMPLES" --seed "$SEED" \
            ${MASK_ARGS[@]+"${MASK_ARGS[@]}"} \
            --wbits "$WBITS" --abits "$ABITS" \
            --group_bytes "$GB" --datatype "$DATATYPE" \
            ${ZS_ARGS[@]+"${ZS_ARGS[@]}"} 2>&1 | tee "$LOG"

        # zeroshot-only rerun: the ppl rows are already recorded, and the
        # re-evaluated first set must not be appended a second time
        if [ -z "$NEED" ]; then
            echo "  (ppl rows already recorded; zeroshot appended by the run)"
            rm -f "$LOG"; continue
        fi
        # the eval loop prints one 'Perplexity:' per dataset, in RUN_SETS order.
        # nan/inf are real outcomes at high sparsity: record them so a diverged
        # config is distinguishable from one that never ran.
        mapfile -t PPLS < <(grep -oiP 'Perplexity:\s*\K(?:[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|-?nan|-?inf(?:inity)?)' "$LOG")
        IFS=, read -ra DS <<< "$RUN_SETS"
        if [ "${#PPLS[@]}" -gt "${#DS[@]}" ]; then
            echo "  WARN: found ${#PPLS[@]} perplexities for ${#DS[@]} sets" \
                 "-- more than asked for, so the mapping is not trustworthy;" \
                 "nothing recorded"
            rm -f "$LOG"; continue
        fi
        if [ "${#PPLS[@]}" -lt "${#DS[@]}" ]; then
            # the eval loop runs EVAL_DATASETS in order and a crash ends the
            # process, so what did print is a prefix and maps correctly.
            # Discarding it threw away good measurements along with the
            # missing one -- an OOM on the third corpus used to cost the two
            # that had already succeeded.
            echo "  WARN: expected ${#DS[@]} perplexities, found ${#PPLS[@]}" \
                 "-- recording the ${#PPLS[@]} that completed;" \
                 "${DS[*]:${#PPLS[@]}} still missing"
            DS=("${DS[@]:0:${#PPLS[@]}}")
        fi
        for i in "${!DS[@]}"; do
            echo "${MODEL},${PREC},${S},${GB},${AGG},${SC},${DS[$i]},${PPLS[$i]}" >> "$OUT"
            echo "  => ${DS[$i]}: PPL = ${PPLS[$i]}"
        done
        rm -f "$LOG"
    done
done

echo ""
echo "Done -> $OUT (ppl) ; $ZS_OUT (zeroshot)"
