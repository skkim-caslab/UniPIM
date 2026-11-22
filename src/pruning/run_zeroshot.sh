#!/bin/bash
# ============================================================
# run_zeroshot.sh  ->  zero-shot downstream accuracy of the deployed model
#
# Same prune+quantize pass as run_structured.sh, but instead of perplexity
# alone the run finishes with lm-eval-harness over the standard comparison
# set (BoolQ, PIQA, ARC-e/c, HellaSwag, WinoGrande). The model evaluated is
# the exact W8A8 object the perplexity sweeps measure: weights fake-quantized
# in the sequential pass, activation hooks active during the harness.
#
#   pip install lm-eval          # once per machine
#   cd src/pruning
#   MODEL=facebook/opt-6.7b SPARSITIES="0 0.10 0.25" SCOPES="row count16" \
#       bash run_zeroshot.sh
#
# Scopes: row | count<G> | bank<G> | col | unstr. 'unstr' prunes per weight,
# which is what the index formats store -- and they need far more of it to hold
# a perplexity, so compare it against the block scopes at a MATCHED FOOTPRINT
# (Fig. 12): at 62.5% of the FP16 model, block sits at 25% and unstructured
# near 70%. Run the two sparsities separately and read them as one operating
# point, not the same number twice.
#   LIMIT=100 ... bash run_zeroshot.sh     # smoke test first!
#
# Output: zeroshot_<shard>.csv (appended by zeroshot.py inside the script);
# resume skips (sparsity, scope) pairs whose rows are already present.
# ============================================================
set -u

MODEL="${MODEL:-facebook/opt-6.7b}"
DATASET="${DATASET:-c4}"
DATATYPE="${DATATYPE:-INT8}"
WBITS="${WBITS:-8}"
ABITS="${ABITS:-8}"
GROUP_BYTES="${GROUP_BYTES:-32}"
# calibration set size; 128 is the driver default but diverges on
# Llama-3.1-8B past s=0.20 (use 256 there).
NSAMPLES="${NSAMPLES:-128}"
SPARSITIES="${SPARSITIES:-0 0.10 0.25}"
# scope names as in run_structured.sh, plus 'unstr': per-weight pruning with
# no locality, which is what the index-format baselines store. Comparing it to
# the block scopes at EQUAL sparsity favours it; the honest comparison is at a
# matched footprint, so pair the sparsities accordingly (see the header).
SCOPES="${SCOPES:-row count16}"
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
OUT="zeroshot_${SHARD}.csv"
PREC="${DATATYPE}-w${WBITS}a${ABITS}"
export PREC

case "$DATATYPE" in
    INT8) ELEM=1;; FP16) ELEM=2;; FP32) ELEM=4;;
    *) echo "Unknown DATATYPE=$DATATYPE"; exit 1;;
esac
export BLOCK_ELEM_BYTES="$ELEM"

SCRIPT="opt.py"
case "${MODEL,,}" in
    *deepseek*|*qwen*|*mistral*|*llama*) SCRIPT="llama.py";;
    *bloom*) SCRIPT="bloom.py";;
esac

echo "MODEL=$MODEL SCRIPT=$SCRIPT PREC=$PREC tasks=$TASKS limit=$LIMIT"
echo "sparsities: $SPARSITIES ;  scopes: $SCOPES"

# resume on (sparsity, scope): done means every requested task has a row
NTASK=$(echo "$TASKS" | awk -F, '{print NF}')
is_done () {
    [ -f "$OUT" ] || return 1
    local n
    n=$(awk -F, -v m="$MODEL" -v p="$PREC" -v s="$1" -v sc="$2" \
        '$1==m && $2==p && $3+0==s+0 && $4==sc' "$OUT" | wc -l)
    [ "$n" -ge "$NTASK" ]
}

for S in $SPARSITIES; do
    for SC in $SCOPES; do
        if is_done "$S" "$SC"; then echo "  [SKIP] s=$S scope=$SC"; continue; fi
        echo ""
        echo ">>> $MODEL/$PREC  sparsity=$S  scope=$SC  zeroshot"
        SCOPE_ENV="$SC"; GROUPR=16; STRIDE=1; GB="$GROUP_BYTES"
        case "$SC" in
            row|col) ;;
            count*) SCOPE_ENV="count"; GROUPR="${SC#count}";;
            bank*)  SCOPE_ENV="group"; GROUPR="${SC#bank}"; STRIDE=32;;
            group*) SCOPE_ENV="group"; GROUPR="${SC#group}";;
            # per-weight: group_bytes=0 makes the mask element-wise, so the
            # block scope never applies and the run measures what CSR/COO store
            unstr)  SCOPE_ENV="row"; GB=0;;
            *) echo "  ERROR: unknown scope '$SC' -- stale checkout?"; exit 1;;
        esac
        SCOPE_NAME="$SC" BLOCK_SCOPE="$SCOPE_ENV" BLOCK_GROUP_ROWS="$GROUPR" \
            BLOCK_GROUP_STRIDE="$STRIDE" \
            python "$SCRIPT" "$MODEL" "$DATASET" \
            --sparsity "$S" --blocksize 128 --nsamples "$NSAMPLES" \
            --wbits "$WBITS" --abits "$ABITS" \
            --group_bytes "$GB" --datatype "$DATATYPE" \
            --zeroshot "$TASKS" --zs-limit "$LIMIT" --zs-batch "$BATCH" \
            || echo "  FAILED (see above)"
    done
done
echo "Done -> $OUT"
