#!/bin/bash
# ============================================================
# run_kv.sh  ->  fig:kv  (SnapKV eviction at block granularity)
#
# SnapKV [Li et al., NeurIPS'24] evicts KV per TOKEN. \arch stores the KV cache
# in the same 32-byte blocks as the weights, one bitmap bit each, so eviction is
# quantized: a block survives if any token inside it ranks within SnapKV's
# retained set. This sweeps retention x block granularity so the cost of that
# quantization can be read off directly -- G=1 IS SnapKV.
#
# G is in tokens per block. What G the hardware sees depends on how the cache is
# laid out and at what precision; the sweep covers the range so the paper can
# quote the one its layout implies.
#
#   cd src/pruning
#   MODEL=facebook/opt-6.7b bash run_kv.sh
#   RETENTIONS="1.0 0.5 0.25" GRANULARITIES="1 16" ...   # to override
#
# Output: kv_snapkv_<shard>.csv
# Table : python ../ae/table2/make_kv_table.py (reads data/pruning/kv_snapkv_<shard>.csv)
# ============================================================
set -u

MODEL="${MODEL:-facebook/opt-6.7b}"
DATASET="${DATASET:-c4}"
PROMPT_LEN="${PROMPT_LEN:-1024}"
CONT_LEN="${CONT_LEN:-256}"
OBS="${OBS:-32}"
POOL="${POOL:-7}"
RETENTIONS="${RETENTIONS:-1.0 0.75 0.5 0.35 0.25}"
GRANULARITIES="${GRANULARITIES:-1 4 16 32}"
NSAMPLES="${NSAMPLES:-32}"

echo "MODEL=$MODEL  prompt=$PROMPT_LEN cont=$CONT_LEN  obs=$OBS pool=$POOL"
echo "retentions: $RETENTIONS ;  granularities (tokens/block): $GRANULARITIES"

python -u snapkv_eval.py "$MODEL" \
    --dataset "$DATASET" \
    --prompt-len "$PROMPT_LEN" --cont-len "$CONT_LEN" \
    --obs "$OBS" --pool "$POOL" \
    --retentions $RETENTIONS \
    --granularities $GRANULARITIES \
    --nsamples "$NSAMPLES"
