#!/bin/bash
# ============================================================
# run_alloc.sh  ->  fig:alloc  (uniform vs OWL vs global threshold)
#
# Turns ONE global block budget into per-layer sparsities three ways, then
# measures PPL for each. The saliency pass is model-side and budget-independent,
# so it runs once and every (method x budget) allocation is offline and free:
#
#   phase 1  blockpim_alloc.py --collect-only   -> block_saliency_<shard>.pt
#   phase 2  blockpim_alloc.py --from-saliency --method M --global-sparsity S
#            -> prints the "--layer-sparsities" spec
#   phase 3  opt.py --layer-sparsities <spec>   -> PPL
#
# The uniform arm is the same run as `--sparsity S` (all layers equal), so its
# numbers are directly comparable to run_pattern_compare.sh's block arm.
#
#   cd src/pruning
#   MODEL=facebook/opt-6.7b bash run_alloc.sh
#   SPARSITIES="0.1 0.2 0.3" METHODS="uniform global" ...   # to override
#
# Output: alloc_ppl_<shard>.csv
#         (model,datatype,wbits,abits,method,target,achieved,min_s,max_s,ndense,ppl)
#         layer_alloc_<method>_<S>.csv    per-layer sparsity, for fig:layer-sens
# Plot  : python ../ae/figure11/plot_alloc.py (reads data/pruning/)
# ============================================================
set -u

MODEL="${MODEL:-facebook/opt-6.7b}"
DATASET="${DATASET:-c4}"
DATATYPE="${DATATYPE:-INT8}"
WBITS="${WBITS:-8}"
ABITS="${ABITS:-8}"
SPARSITIES="${SPARSITIES:-0.1 0.2 0.3}"
METHODS="${METHODS:-uniform owl global}"
# ALLOC_NORM=layer divides each block score by its layer median before the
# global threshold is applied. Raw saliency w^2/[H^-1]^2_kk is not comparable
# across layers, so with norm=none one tau drains whichever layers happen to
# have small absolute scores. Only affects --method global.
NORM="${ALLOC_NORM:-none}"
AGG="${BLOCK_AGG:-sum}"
export BLOCK_AGG="$AGG"

if [ -z "${SHARD:-}" ]; then
    case "${MODEL,,}" in
        *deepseek*) SHARD="deepseek";;
        *qwen*)  SHARD="qwen";;
        *llama*) SHARD="llama";; *bloom*) SHARD="bloom";;
        *opt*)   SHARD="opt";;   *)       SHARD="misc";;
    esac
fi
OUT="alloc_ppl_${SHARD}.csv"
SAL="block_saliency_${SHARD}.pt"

SCRIPT="opt.py"
case "${MODEL,,}" in
    *deepseek*|*qwen*|*mistral*|*llama*) SCRIPT="llama.py";; *bloom*) SCRIPT="bloom.py";;
esac

# nan/inf are real outcomes when the pruning goes numerically unstable;
# record them so a diverged config is distinguishable from one that
# never ran (the digits-only pattern used to drop the row silently).
get_ppl () { grep -oiP 'Perplexity:\s*\K(?:[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|-?nan|-?inf(?:inity)?)' | tail -1; }

# ---- phase 1: one calibration pass, reused by every budget and method ------
if [ ! -f "$SAL" ]; then
    echo ">>> collecting block saliency (once) -> $SAL"
    python blockpim_alloc.py "$MODEL" --dataset "$DATASET" \
        --datatype "$DATATYPE" --group-bytes 32 \
        --collect-only --save-saliency "$SAL" || exit 1
else
    echo ">>> reusing $SAL"
fi

echo "MODEL=$MODEL W${WBITS}A${ABITS} datatype=$DATATYPE agg=$AGG"
echo "methods: $METHODS ;  budgets: $SPARSITIES ;  global-norm: $NORM"

[ -f "$OUT" ] || echo "model,datatype,wbits,abits,method,target,achieved,min_s,max_s,ndense,ppl" > "$OUT"

declare -A DONE
while IFS=, read -r m dt w a meth t ach lo hi nd ppl; do
    [ "$m" = "model" ] && continue
    DONE["${m}_${dt}_${w}_${a}_${meth}_${t}"]=1
done < "$OUT"

for S in $SPARSITIES; do
    for METH in $METHODS; do
        TAG="$METH"; KEEPD=4
        # keepdense<K> leaves the K most outlier-heavy layers dense and puts
        # the whole budget on the rest; the tag keeps K so the sweep's points
        # never collide in the results file
        case "$METH" in
            keepdense*) KEEPD="${METH#keepdense}"; METH="keepdense"
                        [ -n "$KEEPD" ] || KEEPD=4;;
        esac
        if [ "$METH" = "global" ] && [ "$NORM" != "none" ]; then
            TAG="global-${NORM}"
        fi
        KEY="${MODEL}_${DATATYPE}_${WBITS}_${ABITS}_${TAG}_${S}"
        if [ "${DONE[$KEY]+x}" ]; then echo "  [SKIP] $TAG budget=$S"; continue; fi

        echo ""
        echo ">>> allocating: method=$TAG budget=$S"
        ALLOC_CSV="layer_alloc_${SHARD}_${TAG}_${S}.csv"
        ALLOC_TXT=$(python blockpim_alloc.py --from-saliency "$SAL" \
                      --method "$METH" --global-sparsity "$S" \
                      --keep-dense "$KEEPD" --norm "$NORM" \
                      --group-bytes 32 --datatype "$DATATYPE" \
                      --out-csv "$ALLOC_CSV" 2>&1) || { echo "  ALLOC FAILED"; continue; }
        echo "$ALLOC_TXT" | sed -n '/target =/,/#dense/p'

        SPEC=$(echo "$ALLOC_TXT" | grep -A1 -- '--layer-sparsities argument:' | tail -1)
        if [ -z "$SPEC" ]; then echo "  no spec emitted"; continue; fi
        ACH=$(echo  "$ALLOC_TXT" | grep -oP 'achieved \(block-weighted\) = \K[0-9.]+')
        LOHI=$(echo "$ALLOC_TXT" | grep -oP 'per-layer sparsity in \[\K[0-9., ]+')
        LO=$(echo "$LOHI" | cut -d, -f1 | tr -d ' ')
        HI=$(echo "$LOHI" | cut -d, -f2 | tr -d ' ')
        ND=$(echo "$ALLOC_TXT" | grep -oP '#dense layers = \K[0-9]+')

        echo ">>> evaluating $TAG @ $S"
        PPL=$(python "$SCRIPT" "$MODEL" "$DATASET" \
                --blocksize 128 --group_bytes 32 --datatype "$DATATYPE" \
                --wbits "$WBITS" --abits "$ABITS" \
                --layer-sparsities "$SPEC" 2>&1 | get_ppl)
        if [ -z "$PPL" ]; then echo "  FAILED (not recorded)"; continue; fi
        echo "${MODEL},${DATATYPE},${WBITS},${ABITS},${TAG},${S},${ACH},${LO},${HI},${ND},${PPL}" >> "$OUT"
        DONE["$KEY"]=1
        echo "  => PPL = $PPL"
    done
done

echo ""
echo "Done -> $OUT  (per-layer: layer_alloc_${SHARD}_*.csv)"
