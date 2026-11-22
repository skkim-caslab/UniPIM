#!/bin/bash
# ============================================================
# run_structured.sh  ->  unstructured vs STRUCTURED bitmap block pruning
#
# Compares the two endpoints of the skew-aware retention spectrum (Eq. sar):
#   scope=row : unstructured blocks -- each output row (bank) keeps its own
#               blocks (per-row bitmap; lambda = 0)
#   scope=col : structured blocks   -- block-columns kept/dropped for ALL rows
#               together, one shared bitmap (bank-aligned; lambda -> inf,
#               |U| = n, no staging window needed)
# The PPL gap between the two quantifies the accuracy price of full bank
# alignment that UniPIM-AB's intermediate lambda avoids paying.
#
#   cd src/pruning
#   MODEL=facebook/opt-6.7b DATATYPE=INT8 bash run_structured.sh
#   SPARSITIES="0.1 0.2 0.3" SCOPES="row col" ...   # to override
#
# Output: structured_ppl.csv (model,precision,sparsity,group_bytes,agg,scope,ppl)
# ============================================================
set -u

MODEL="${MODEL:-facebook/opt-6.7b}"
DATASET="${DATASET:-c4}"
DATATYPE="${DATATYPE:-INT8}"
# WBITS/ABITS default to 16 (no quantization) because the rows already recorded
# were measured that way; run WBITS=8 ABITS=8 for the paper's W8A8 operating
# point. The precision column carries the tag so the two series never collide.
WBITS="${WBITS:-16}"
ABITS="${ABITS:-16}"
GROUP_BYTES="${GROUP_BYTES:-32}"
SPARSITIES="${SPARSITIES:-0.1 0.2 0.3 0.4 0.5}"
# SCOPES entries: row | col | bank<G> | group<G>.
#   count<G> G banks agree on how many blocks each column keeps, each picking
#            its own rows. This is what lockstep actually needs -- the cycles a
#            bank spends on a chunk are its segment popcount, not which rows
#            set it -- so it is the alignment axis the paper sweeps.
#   bank<G>  one bitmap per G rows spaced 32 apart -- one row from each of G
#            banks, since a 32-row tile occupies a single bank. Sweep only up
#            to the bank count: at G = B every bank holds the same segment, so
#            both the chunks it demands and the work it does on each of them
#            (the popcount of that segment over the tile's 32 rows) match, and
#            lockstep is exact. A larger G gives one bank several tiles with
#            the same bitmap, which it still executes in sequence -- no time is
#            saved, only accuracy is lost. These are the points the ablation
#            plots; scope=col is kept as the lambda -> inf reference.
#   group<G> the earlier definition, G *consecutive* rows. Kept so the recorded
#            rows stay reproducible; it constrains rows that share a bank
#            rather than rows that share a broadcast.
SCOPES="${SCOPES:-row col}"
AGG="${BLOCK_AGG:-sum}"
export BLOCK_AGG="$AGG"
# --- shard: one file per machine/run so parallel machines never merge-conflict.
# SHARD defaults to the model family (llama/opt/bloom); override with SHARD=<tag>.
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
OUT="structured_ppl_${SHARD}.csv"
PREC="${DATATYPE}-w${WBITS}a${ABITS}"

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

echo "MODEL=$MODEL SCRIPT=$SCRIPT PREC=$PREC agg=$AGG"
echo "32-byte block = $((32 / ELEM)) weights;  sparsities: $SPARSITIES;  scopes: $SCOPES"

[ -f "$OUT" ] || echo "model,precision,sparsity,group_bytes,agg,scope,ppl" > "$OUT"

declare -A DONE
while IFS=, read -r m p s gb a sc ppl; do
    [ "$m" = "model" ] && continue
    [ -z "${m:-}" ] && continue
    [ -n "${ppl:-}" ] && [ "$ppl" != "N/A" ] && DONE["${m}_${p}_${s}_${a}_${sc}"]=1
done < "$OUT"
echo "Resuming: ${DONE[*]+${#DONE[@]}} completed rows in $OUT"

# nan/inf are real outcomes when the pruning goes numerically unstable;
# record them so a diverged config is distinguishable from one that
# never ran (the digits-only pattern used to drop the row silently).
get_ppl () { grep -oiP 'Perplexity:\s*\K(?:[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|-?nan|-?inf(?:inity)?)' | tail -1; }

for S in $SPARSITIES; do
    for SC in $SCOPES; do
        KEY="${MODEL}_${PREC}_${S}_${AGG}_${SC}"
        if [ "${DONE[$KEY]+x}" ]; then echo "  [SKIP] s=$S scope=$SC"; continue; fi
        echo ""
        echo ">>> $MODEL/$PREC  sparsity=$S  scope=$SC  agg=$AGG"
        SCOPE_ENV="$SC"; GROUPR=16; STRIDE=1
        case "$SC" in
            row|col) ;;
            count*) SCOPE_ENV="count"; GROUPR="${SC#count}";;
            bank*)  SCOPE_ENV="group"; GROUPR="${SC#bank}"; STRIDE=32;;
            group*) SCOPE_ENV="group"; GROUPR="${SC#group}";;
            *) echo "  ERROR: unknown scope '$SC' -- stale checkout?"; exit 1;;
        esac
        PPL=$(BLOCK_SCOPE="$SCOPE_ENV" BLOCK_GROUP_ROWS="$GROUPR" \
                BLOCK_GROUP_STRIDE="$STRIDE" \
                python "$SCRIPT" "$MODEL" "$DATASET" \
                --sparsity "$S" --blocksize 128 \
                --wbits "$WBITS" --abits "$ABITS" \
                --group_bytes "$GROUP_BYTES" --datatype "$DATATYPE" 2>&1 | get_ppl)
        if [ -z "$PPL" ]; then echo "  FAILED (not recorded)"; continue; fi
        echo "${MODEL},${PREC},${S},${GROUP_BYTES},${AGG},${SC},${PPL}" >> "$OUT"
        DONE["$KEY"]=1
        echo "  => PPL = $PPL"
    done
done

echo "Done -> $OUT"
