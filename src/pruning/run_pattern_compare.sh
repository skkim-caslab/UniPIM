#!/bin/bash
# ============================================================
# run_pattern_compare.sh  ->  unstructured vs N:M structured vs 32B block
#
# All three at the SAME sparsity, the same W8A8 datapath, and the same
# SparseGPT solver, so the only variable is the pruning pattern:
#
#   unstructured : per-weight mask, no locality  (group_bytes=0)
#                  -> best PPL, but needs CSR/COO indices to store
#   structured   : N:M within every group of M   (--prunen N --prunem M)
#                  -> index-free, but the constraint is blind to saliency
#   block        : 32-byte blocks, 1 bitmap bit  (group_bytes=32)
#                  -> index-free AND saliency-driven
#
# N:M can only express sparsity N/M, so the grid is chosen on M=8:
#   1:8 = 12.5%,  2:8 = 25%,  3:8 = 37.5%
# and the other two patterns are run at exactly those ratios. Every point is
# therefore directly comparable -- same compression ratio, different pattern.
#
#   cd src/pruning
#   MODEL=facebook/opt-6.7b bash run_pattern_compare.sh
#   SPARSITIES="0.125 0.25" PATTERNS="unstructured block" ...   # to override
#
# Output: pattern_ppl_<shard>.csv
#         (model,datatype,wbits,abits,pattern,sparsity,nm,group_bytes,agg,ppl)
# Plot  : python ../ae/figure2/plot_pattern_compare.py (reads data/pruning/)
# ============================================================
set -u

MODEL="${MODEL:-facebook/opt-6.7b}"
DATASET="${DATASET:-c4}"
DATATYPE="${DATATYPE:-INT8}"
WBITS="${WBITS:-8}"
ABITS="${ABITS:-8}"
SPARSITIES="${SPARSITIES:-0.125 0.25 0.375}"
PATTERNS="${PATTERNS:-unstructured structured block}"
AGG="${BLOCK_AGG:-sum}"
export BLOCK_AGG="$AGG"

# N:M table -- sparsity -> "N:M" (M=8). In SparseGPT, --prunen is the number of
# weights PRUNED out of every --prunem (sparsegpt.py:259 masks the prunen
# smallest), so n = M * sparsity, NOT M * (1-sparsity).
# Sparsities absent from this table skip the 'structured' arm.
nm_for () {
    case "$1" in
        0.125) echo "1:8";;
        0.25)  echo "2:8";;
        0.375) echo "3:8";;
        0.5)   echo "4:8";;
        *)     echo "";;
    esac
}

if [ -z "${SHARD:-}" ]; then
    case "${MODEL,,}" in
        *deepseek*) SHARD="deepseek";;
        *qwen*)  SHARD="qwen";;
        *llama*) SHARD="llama";; *bloom*) SHARD="bloom";;
        *opt*)   SHARD="opt";;   *)       SHARD="misc";;
    esac
fi
OUT="pattern_ppl_${SHARD}.csv"

SCRIPT="opt.py"
case "${MODEL,,}" in
    *deepseek*|*qwen*|*mistral*|*llama*) SCRIPT="llama.py";; *bloom*) SCRIPT="bloom.py";;
esac

# nan/inf are real outcomes when the pruning goes numerically unstable;
# record them so a diverged config is distinguishable from one that
# never ran (the digits-only pattern used to drop the row silently).
get_ppl () { grep -oiP 'Perplexity:\s*\K(?:[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|-?nan|-?inf(?:inity)?)' | tail -1; }

echo "MODEL=$MODEL SCRIPT=$SCRIPT W${WBITS}A${ABITS} datatype=$DATATYPE agg=$AGG"
echo "patterns: $PATTERNS ;  sparsities: $SPARSITIES"

[ -f "$OUT" ] || echo "model,datatype,wbits,abits,pattern,sparsity,nm,group_bytes,agg,ppl" > "$OUT"

declare -A DONE
while IFS=, read -r m dt w a pat s nm gb ag ppl; do
    [ "$m" = "model" ] && continue
    DONE["${m}_${dt}_${w}_${a}_${pat}_${s}"]=1
done < "$OUT"

for S in $SPARSITIES; do
    for PAT in $PATTERNS; do
        NM=""; GB=0; EXTRA=()
        case "$PAT" in
            unstructured) GB=0;  EXTRA=(--sparsity "$S");;
            block)        GB=32; EXTRA=(--sparsity "$S" --group_bytes 32);;
            structured)
                NM=$(nm_for "$S")
                if [ -z "$NM" ]; then
                    echo "  [SKIP] structured has no N:M for sparsity=$S"; continue
                fi
                N="${NM%%:*}"; M="${NM##*:}"
                # The N:M constraint IS the ratio, so --sparsity must not be
                # passed: opt.py accepts exactly one of
                # --sparsity / --layer-sparsities / (--prunen & --prunem).
                EXTRA=(--prunen "$N" --prunem "$M");;
            *) echo "unknown pattern $PAT"; exit 1;;
        esac

        KEY="${MODEL}_${DATATYPE}_${WBITS}_${ABITS}_${PAT}_${S}"
        if [ "${DONE[$KEY]+x}" ]; then echo "  [SKIP] $PAT s=$S"; continue; fi

        echo ""
        echo ">>> $PAT  sparsity=$S ${NM:+(N:M=$NM)}  W${WBITS}A${ABITS}"
        PPL=$(python "$SCRIPT" "$MODEL" "$DATASET" \
                --blocksize 128 --datatype "$DATATYPE" \
                --wbits "$WBITS" --abits "$ABITS" \
                "${EXTRA[@]}" 2>&1 | get_ppl)
        if [ -z "$PPL" ]; then echo "  FAILED (not recorded)"; continue; fi
        echo "${MODEL},${DATATYPE},${WBITS},${ABITS},${PAT},${S},${NM},${GB},${AGG},${PPL}" >> "$OUT"
        DONE["$KEY"]=1
        echo "  => PPL = $PPL"
    done
done

echo ""
echo "Done -> $OUT"
