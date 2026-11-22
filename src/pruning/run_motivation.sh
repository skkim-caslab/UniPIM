#!/bin/bash
# ============================================================
# run_motivation.sh  ->  data for fig:quant-vs-prune (Section III)
#
# One question: at a given COMPRESSION RATIO, what is the cheapest way to get
# there -- quantize harder, or quantize moderately and prune?
#
# Every configuration is (precision w, pruning pattern, sparsity s), quantized
# for real: --wbits runs SparseGPT's quantizer inside the same
# error-compensation loop that prunes, so quantization and pruning are jointly
# reconstructed rather than stacked after the fact.
#
# Stored bits per weight, relative to the FP32 dense model:
#     R = (w/32) * (1-s) * (1 + metadata)
#     block bitmap : 1 bit / 32-byte block            -> x257/256
#     2:4 (N:M)    : 2 index bits per surviving weight
#     unstructured : 1 bit/weight element bitmap (accuracy upper bound only)
# so e.g. INT8+20% block = 79.9%, INT8+50% block = 87.5% = INT4 dense exactly.
#
# The 32-byte block spans 8 (FP32) / 16 (FP16) / 32 (INT8) / 64 (INT4) weights,
# so lower precision also makes block pruning COARSER -- the interaction this
# sweep is designed to expose.
#
#   cd src/pruning
#   MODEL=facebook/opt-6.7b bash run_motivation.sh
#
# Output: motivation_<shard>.csv
#   model,precision,wbits,pattern,sparsity,group_bytes,compression,ppl
# Plot with ../ae/figure1/plot_motivation.py (reads data/pruning/motivation_*.csv)
# ============================================================
set -u

MODEL="${MODEL:-facebook/opt-6.7b}"
DATASET="${DATASET:-c4}"
GROUP_BYTES="${GROUP_BYTES:-32}"
NSAMPLES="${NSAMPLES:-128}"
AGG="${BLOCK_AGG:-sum}"; export BLOCK_AGG="$AGG"

# precisions to sweep, and the pruning sparsities (the 10-30% regime of interest)
PRECISIONS="${PRECISIONS:-FP32 FP16 INT8 INT4}"
SPARSITIES="${SPARSITIES:-0.1 0.2 0.3}"
# patterns: dense | block | unstr (element-wise, accuracy bound) | nm (2:4)
PATTERNS="${PATTERNS:-dense block unstr nm}"

SCRIPT="opt.py"
case "${MODEL,,}" in
    *llama*) SCRIPT="llama.py"; SHARD="${SHARD:-llama}";;
    *bloom*) SCRIPT="bloom.py"; SHARD="${SHARD:-bloom}";;
    *opt*)   SCRIPT="opt.py";   SHARD="${SHARD:-opt}";;
    *)       SHARD="${SHARD:-misc}";;
esac

OUT="motivation_${SHARD}.csv"
HEADER="model,precision,wbits,abits,pattern,sparsity,group_bytes,agg,ppl"
[ -f "$OUT" ] || echo "$HEADER" > "$OUT"

# nan/inf are real outcomes when the pruning goes numerically unstable;
# record them so a diverged config is distinguishable from one that
# never ran (the digits-only pattern used to drop the row silently).
get_ppl () { grep -oiP 'Perplexity:\s*\K(?:[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?|-?nan|-?inf(?:inity)?)' | tail -1; }

declare -A DONE
while IFS=, read -r m p wb pat sp gb cr ppl; do
    [ "$m" = "model" ] && continue
    [ -n "${ppl:-}" ] && [ "$ppl" != "N/A" ] && DONE["${m}_${p}_${pat}_${sp}"]=1
done < "$OUT"
echo "MODEL=$MODEL SCRIPT=$SCRIPT AGG=$AGG"
echo "Resuming: ${DONE[*]+${#DONE[@]}} rows already in $OUT"

# bits/weight and quantizer setting for each precision label
bits_of () { case "$1" in FP32) echo 32;; FP16) echo 16;; INT8) echo 8;; INT4) echo 4;; esac; }
wbits_of () { case "$1" in FP32|FP16) echo 16;; INT8) echo 8;; INT4) echo 4;; esac; }  # 16 = no quant

compression () {   # $1=bits $2=pattern $3=sparsity  -> % vs FP32 dense
    python - "$1" "$2" "$3" <<'PY'
import sys
w, pat, s = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
if pat == "dense":
    r = w / 32.0
elif pat == "block":                      # 1 bit per 32-byte block
    r = (w / 32.0) * (1 - s) * (1 + 1 / 256.0)
elif pat == "nm":                         # 2:4 -> 2 values + 2 index bits each
    r = (2 * w + 2 * 2) / (4 * 32.0)
else:                                     # unstructured: 1 bit/weight bitmap
    r = (w / 32.0) * (1 - s) + 1 / 32.0
print(f"{100 * (1 - r):.2f}")
PY
}

run_cfg () {   # $1=precision $2=pattern $3=sparsity $4..=extra prune args
    local P=$1 PAT=$2 S=$3; shift 3
    local KEY="${MODEL}_${P}_${PAT}_${S}"
    [ "${DONE[$KEY]+_}" ] && { echo "  [SKIP] $P $PAT s=$S"; return; }
    local W WB CR OUT_TXT PPL
    W=$(bits_of "$P"); WB=$(wbits_of "$P"); CR=$(compression "$W" "$PAT" "$S")
    echo ""
    echo ">>> $MODEL $P (w=${W}b, wbits=$WB) $PAT s=$S -> compression ${CR}%"
    OUT_TXT=$(python "$SCRIPT" "$MODEL" "$DATASET" --blocksize 128 \
                --datatype "$P" --wbits "$WB" --abits "$WB" \
                --nsamples "$NSAMPLES" "$@" 2>&1)
    PPL=$(echo "$OUT_TXT" | get_ppl)
    if [ -z "$PPL" ]; then
        echo "$OUT_TXT" | tail -5; echo "  => FAILED (not recorded)"; return
    fi
    echo "  => PPL = $PPL"
    echo "${MODEL},${P},${WB},${WB},${PAT},${S},${GROUP_BYTES},${AGG:-sum},${PPL}" >> "$OUT"
    DONE["$KEY"]=1
}

has () { case " $PATTERNS " in *" $1 "*) return 0;; *) return 1;; esac; }

for P in $PRECISIONS; do
    # quantization only
    has dense && run_cfg "$P" dense 0 --sparsity 0

    for S in $SPARSITIES; do
        # block pruning (deployable on the dense PIM pipeline)
        has block && run_cfg "$P" block "$S" --sparsity "$S" --group_bytes "$GROUP_BYTES"
        # element-wise unstructured: accuracy upper bound, not PIM-executable
        has unstr && run_cfg "$P" unstr "$S" --sparsity "$S"
    done

    # 2:4 structured (fixed 50% sparsity by construction)
    has nm && run_cfg "$P" nm 0.5 --prunen 2 --prunem 4
done

echo ""
echo "Done -> $OUT"
