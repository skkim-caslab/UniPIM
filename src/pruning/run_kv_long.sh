#!/usr/bin/env bash
# Fig. 13(b): KV-cache eviction policies per token (G = 1) and per 32-token block (G = 32) on
# LLaMA-3.1-8B, one prefill per batch (kv_long_eval.py).  Results go to kv_long/<tag>/kvlong_<tag>.csv
# under src/pruning; copy that file to data/kv_long/<tag>/ to redraw the figure.
#
#   bash run_kv_long.sh <tag> <prompt_len> <batch> <prefill_chunk> [seqs.npy]
#
# The paper's four runs (PG-19 sequences built with kv_long_eval.py --build-pg19, see the README):
#   bash run_kv_long.sh pg19_2k     1792 2 0   seqs/pg19_llama31_L2048.npy
#   KVLONG_GROUPED=1 bash run_kv_long.sh pg19_32k 32512 4 256 seqs/pg19_llama31_L32768.npy
#   POLICIES="full questsink" bash run_kv_long.sh qs_pg19_2k 1792 2 0 seqs/pg19_llama31_L2048.npy
#   POLICIES="full questsink" KVLONG_GROUPED=1 bash run_kv_long.sh qs_pg19_32k 32512 4 256 seqs/pg19_llama31_L32768.npy
#
# KVLONG_GROUPED=1 adds --grouped-decode (decode attention without repeat_kv: 2.9x faster at 32K, PPL
# within 0.01 %); the 2K runs leave it off.  questsink is Quest with the attention-sink block always read.
set -eu
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false
tag=$1; P=$2; BATCH=$3; CHUNK=$4; SEQS=${5:-}
MODEL=${MODEL:-meta-llama/Llama-3.1-8B}
POLICIES=${POLICIES:-full snapkv adakv streaming h2o tova quest}
out=kv_long/$tag
mkdir -p "$out"
src=(); [ -n "$SEQS" ] && src=(--seqs-file "$SEQS")
[ "${KVLONG_GROUPED:-0}" = 1 ] && src+=(--grouped-decode)
python -u kv_long_eval.py "$MODEL" "${src[@]}" --prompt-len "$P" --cont-len 256 --nsamples 64 --batch "$BATCH" \
    --prefill-chunk "$CHUNK" --granularities 32 1 --retentions 0.5 0.25 \
    --policies $POLICIES \
    --state-dir "$out/state" --out "$out/kvlong_$tag.csv"
