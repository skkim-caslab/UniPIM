#!/usr/bin/env bash
# Run one pruning / zero-shot job of the paper by name: the job table below fixes
# the model, calibration protocol, sparsities, scopes and zero-shot settings, and
# run_accuracy.sh does the work (one pruning pass per configuration, C4 / PTB /
# WikiText-2 perplexity and the six zero-shot tasks from the same model).
#
#   cd src/pruning
#   CUDA_VISIBLE_DEVICES=0 bash run_job.sh mopt16
#
# Results: accuracy_<SHARD>.csv and zeroshot_<SHARD>.csv in src/pruning/.  The
# directories under data/zeroshot/ are named <job>_<machine>; a dense reference
# job (denseopt, mdenseopt, grdense, ...) was always run on the same machine as
# the jobs it is compared with.  See the README for the job-name encoding.
#
# The odd* jobs need the FFN-trimmed LLaMA-3.1-8B written by make_odd_llama.py
# (ODD_MODEL, default <repo>/models/llama-3.1-8b-ffn14320).
set -euo pipefail
job=$1
cd "$(dirname "$0")/../.."
root=$PWD
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
# datasets 2.x loads PTB through the hub's ptb_text_only script
export HF_DATASETS_TRUST_REMOTE_CODE=1
export WBITS=8 ABITS=8 DATATYPE=INT8 BLOCK_AGG=sum LIMIT=0 ZEROSHOT=1
export TASKS=boolq,piqa,arc_easy,arc_challenge,hellaswag,winogrande
export EVAL_DATASETS=c4,ptb,wikitext2
unset MODEL_DTYPE ZS_FORCE_DISPATCH ZS_MAX_GIB ZS_RESERVE_GIB
unset BLOCK_COUNT_SLACK BLOCK_KEEP_DENSE BLOCK_SCOPE BLOCK_GROUP_ROWS BLOCK_GROUP_STRIDE
case "$job" in
 low8b)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_low8b_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES='0.01 0.025' SCOPES='row count16' BATCH=4 ZS_ADD_BOS=1;;
 denseopt)
  export MODEL=facebook/opt-6.7b SHARD=revp_denseopt_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES=0 SCOPES=row BATCH=4
  unset ZS_ADD_BOS;;
 lowopt)
  export MODEL=facebook/opt-6.7b SHARD=revp_lowopt_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES='0.01 0.025' SCOPES='row count16' BATCH=4
  unset ZS_ADD_BOS;;
 low3b)
  export MODEL=meta-llama/Llama-3.2-3B SHARD=revp_low3b_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES='0.01 0.025' SCOPES='row count16' BATCH=4 ZS_ADD_BOS=1;;
 dense3b)
  export MODEL=meta-llama/Llama-3.2-3B SHARD=revp_dense3b_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES=0 SCOPES=row BATCH=4 ZS_ADD_BOS=1;;
 dense8b)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_dense8b_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES=0 SCOPES=row BATCH=4 ZS_ADD_BOS=1;;
 llama32)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_llama32_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES='0.15 0.20' SCOPES=count16 BATCH=4 ZS_ADD_BOS=1;;
 llama16)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_llama16_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=16 SPARSITIES='0.10 0.25' SCOPES='row count16' BATCH=4 ZS_ADD_BOS=1;;
 llama3b)
  export MODEL=meta-llama/Llama-3.2-3B SHARD=revp_3b32_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES='0.05' SCOPES='row count16' BATCH=4 ZS_ADD_BOS=1;;
 opt015)
  export MODEL=facebook/opt-6.7b SHARD=revp_opt32_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES='0.15' SCOPES=row BATCH=4
  unset ZS_ADD_BOS;;
 dsdense)
  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B SHARD=revp_dsdense_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES=0 SCOPES=row BATCH=4
  unset ZS_ADD_BOS;;
 dsab)
  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B SHARD=revp_dsab_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES='0.15 0.20 0.01 0.025' SCOPES=count16 BATCH=4
  unset ZS_ADD_BOS;;
 dsrowlow)
  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B SHARD=revp_dsrowlow_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES='0.01 0.025' SCOPES=row BATCH=4
  unset ZS_ADD_BOS;;
 dscheck)
  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B SHARD=revp_dscheck_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES=0.10 SCOPES=count16 BATCH=4
  unset ZS_ADD_BOS;;
 optab)
  export MODEL=facebook/opt-6.7b SHARD=revp_optab_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES='0.15 0.20' SCOPES=count16 BATCH=4
  unset ZS_ADD_BOS;;
 llrow)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_llrow_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES='0.15 0.20' SCOPES=row BATCH=4 ZS_ADD_BOS=1;;
 optsabza)
  export MODEL=facebook/opt-6.7b SHARD=revp_optsabza_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=32 SPARSITIES=0.25 SCOPES='set8 row count16' BATCH=4
  unset ZS_ADD_BOS;;
 llset10)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_llset10_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES=0.10 SCOPES=set10 BATCH=4 ZS_ADD_BOS=1;;
 llset8)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_llset8_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=32 SPARSITIES=0.25 SCOPES=set8 BATCH=4 ZS_ADD_BOS=1;;
 optsdp)
  export MODEL=facebook/opt-6.7b SHARD=revp_optsdp_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=0 SPARSITIES=0.5 SCOPES=nm1:2 BATCH=4
  unset ZS_ADD_BOS;;
 llsdp)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_llsdp_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=0 SPARSITIES=0.5 SCOPES=nm1:2 BATCH=4 ZS_ADD_BOS=1;;
 ds14|ds28|ds18)
  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B SHARD=revp_${job}_n128_b4_defaultbos NSAMPLES=128 GROUP_BYTES=0 BATCH=4
  case "$job" in ds14) export SCOPES=nm1:4 SPARSITIES=0.25;; ds28) export SCOPES=nm2:8 SPARSITIES=0.25;;
                 ds18) export SCOPES=nm1:8 SPARSITIES=0.125;; esac
  unset ZS_ADD_BOS;;
 ohyb10|ohyb25)
  export MODEL=facebook/opt-6.7b SHARD=revp_${job}_n128_b4_defaultbos NSAMPLES=128 GROUP_BYTES=32 BATCH=4
  case "$job" in ohyb10) export SPARSITIES=0.10 SCOPES='count16+nm1:8 count16+nm2:8 count16+nm2:4';;
                 ohyb25) export SPARSITIES=0.25 SCOPES='count16+nm1:8';; esac
  unset ZS_ADD_BOS;;
 lhyb10|lhyb25)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_${job}_n256_b4_bos1 NSAMPLES=256 GROUP_BYTES=32 BATCH=4 ZS_ADD_BOS=1
  case "$job" in lhyb10) export SPARSITIES=0.10 SCOPES='count16+nm1:8 count16+nm2:8 count16+nm2:4';;
                 lhyb25) export SPARSITIES=0.25 SCOPES='count16+nm1:8';; esac;;
 opt24|opt48|opt14|opt28|opt18)
  export MODEL=facebook/opt-6.7b SHARD=revp_${job}_n128_b4_defaultbos
  export NSAMPLES=128 GROUP_BYTES=0 SPARSITIES=0.5 BATCH=4
  case "$job" in opt24) export SCOPES=nm2:4;; opt48) export SCOPES=nm4:8;;
   opt14) export SCOPES=nm1:4 SPARSITIES=0.25;; opt28) export SCOPES=nm2:8 SPARSITIES=0.25;; opt18) export SCOPES=nm1:8 SPARSITIES=0.125;; esac
  unset ZS_ADD_BOS;;
 ll24|ll48|ll14|ll28|ll18)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_${job}_n256_b4_bos1
  export NSAMPLES=256 GROUP_BYTES=0 SPARSITIES=0.5 BATCH=4 ZS_ADD_BOS=1
  case "$job" in ll24) export SCOPES=nm2:4;; ll48) export SCOPES=nm4:8;;
   ll14) export SCOPES=nm1:4 SPARSITIES=0.25;; ll28) export SCOPES=nm2:8 SPARSITIES=0.25;; ll18) export SCOPES=nm1:8 SPARSITIES=0.125;; esac;;
 v[12]_opt_ab)
  export SEED=${job:1:1} MODEL=facebook/opt-6.7b NSAMPLES=128 GROUP_BYTES=32 BATCH=4 EVAL_DATASETS=c4 SCOPES='row count16'
  unset ZS_ADD_BOS
  case "$SEED" in 2) export SPARSITIES='0 0.10';; 1) export SPARSITIES='0 0.20';; esac
  export SHARD=revp_${job}_n128_b4_defaultbos;;
 s[012]_opt_*|s[012]_ds_*|s[012]_l8_*)
  export SEED=${job:1:1}
  rest=${job#s?_}; mdl=${rest%%_*}; part=${rest#*_}
  case "$mdl" in
   opt) export MODEL=facebook/opt-6.7b NSAMPLES=128; bosk=defaultbos; unset ZS_ADD_BOS;;
   ds)  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B NSAMPLES=128; bosk=defaultbos; unset ZS_ADD_BOS;;
   l8)  export MODEL=meta-llama/Llama-3.1-8B NSAMPLES=256 ZS_ADD_BOS=1; bosk=bos1;;
  esac
  case "$part" in
   row)   export SPARSITIES='0 0.01 0.025 0.10 0.15 0.20 0.25' SCOPES=row MASK_DIR="$root/masks/$job";;
   dense) export SPARSITIES=0 SCOPES=row;;
   ab)    export SPARSITIES='0.01 0.025 0.10 0.15 0.20 0.25' SCOPES=count16;;
   abw|abwlo|abwhi|abw20|abw25)
          case "$part" in abw) sp='0.01 0.025 0.10 0.15 0.20 0.25';; abwlo) sp='0.01 0.025 0.10 0.15';;
                          abwhi) sp='0.20 0.25';; abw20) sp=0.20;; abw25) sp=0.25;; esac
          export SPARSITIES="$sp" SCOPES=count8 MASK_DIR="$root/masks/$job" MASK_SCOPES=all;;
   *) echo "Unknown part: $part"; exit 2;;
  esac
  export SHARD=revp_s${SEED}_${mdl}_${part}_n${NSAMPLES}_b4_${bosk} GROUP_BYTES=32 BATCH=4 EVAL_DATASETS=c4;;
 l70csr|l70psync|l70coo|l70nm24|l70nm48|l70nm14|l70nm28|l70nm18|l70sdp|l70sabza|l70dense|l70row|l70ab|l70row60|l70ab60|l70csr60|l70psync60|l70coo60|l70w8a4|l70w4a4|l70abw|l70abw60|l70sabza60)
  export MODEL=meta-llama/Llama-3.1-70B NSAMPLES=128 ZS_ADD_BOS=0 BATCH=16 LIMIT=500 EVAL_DATASETS=c4
  export ZS_RESERVE_GIB=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1
  case "$job" in
   l70csr)   export SPARSITIES=0.634 SCOPES=unstr GROUP_BYTES=0;;
   l70psync) export SPARSITIES=0.726 SCOPES=unstr GROUP_BYTES=0;;
   l70coo)   export SPARSITIES=0.787 SCOPES=unstr GROUP_BYTES=0;;
   l70nm24)  export SPARSITIES=0.5 SCOPES=nm2:4 GROUP_BYTES=0;;
   l70nm48)  export SPARSITIES=0.5 SCOPES=nm4:8 GROUP_BYTES=0;;
   l70nm14)  export SPARSITIES=0.25 SCOPES=nm1:4 GROUP_BYTES=0;;
   l70nm28)  export SPARSITIES=0.25 SCOPES=nm2:8 GROUP_BYTES=0;;
   l70nm18)  export SPARSITIES=0.125 SCOPES=nm1:8 GROUP_BYTES=0;;
   l70sdp)   export SPARSITIES=0.5 SCOPES=nm1:2 GROUP_BYTES=0;;
   l70sabza) export SPARSITIES=0.10 SCOPES=set10 GROUP_BYTES=32;;
   l70dense) export SPARSITIES=0 SCOPES=row GROUP_BYTES=32;;
   l70row)   export SPARSITIES=0.10 SCOPES=row GROUP_BYTES=32;;
   l70ab)    export SPARSITIES=0.10 SCOPES=count16 GROUP_BYTES=32;;
   l70row60)   export SPARSITIES=0.25 SCOPES=row GROUP_BYTES=32;;
   l70ab60)    export SPARSITIES=0.25 SCOPES=count16 GROUP_BYTES=32;;
   l70csr60)   export SPARSITIES=0.695 SCOPES=unstr GROUP_BYTES=0;;
   l70psync60) export SPARSITIES=0.771 SCOPES=unstr GROUP_BYTES=0;;
   l70coo60)   export SPARSITIES=0.822 SCOPES=unstr GROUP_BYTES=0;;
   l70w8a4)    export SPARSITIES=0 SCOPES=row GROUP_BYTES=32 ABITS=4;;
   l70w4a4)    export SPARSITIES=0 SCOPES=row GROUP_BYTES=32 WBITS=4 ABITS=4;;
   l70abw)     export SPARSITIES=0.10 SCOPES=count8 GROUP_BYTES=32;;
   l70abw60)   export SPARSITIES=0.25 SCOPES=count8 GROUP_BYTES=32;;
   l70sabza60) export SPARSITIES=0.25 SCOPES=set8 GROUP_BYTES=32;;
  esac
  export SHARD=revp_${job}_n128_b16_nobos_lim500;;
 mixdense|mixrow|mixab)
  export MODEL=mistralai/Mixtral-8x7B-v0.1 NSAMPLES=128 GROUP_BYTES=32 BATCH=16 LIMIT=500 PRUNE_EXCLUDE=block_sparse_moe.gate
  export ZS_RESERVE_GIB=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1
  unset ZS_ADD_BOS
  case "$job" in
   mixdense) export SPARSITIES=0 SCOPES=row;;
   mixrow)   export SPARSITIES='0.10 0.15 0.20 0.25' SCOPES=row MASK_DIR="$root/masks/$job";;
   mixab)    export SPARSITIES='0.10 0.15 0.20 0.25' SCOPES=count16;;
  esac
  export MOE_TRACE_OUT="$root/moe_routes/mixrt"
  export SHARD=revp_${job}_n128_b16_defaultbos_lim500;;
 olmrt)
  export MODEL=allenai/OLMoE-1B-7B-0924 NSAMPLES=128 GROUP_BYTES=32 BATCH=4 PRUNE_EXCLUDE=mlp.gate ZEROSHOT=0 EVAL_DATASETS=c4
  unset ZS_ADD_BOS
  export SPARSITIES='0 0.10 0.15 0.20 0.25' SCOPES='row count16' MOE_TRACE_OUT="$root/moe_routes/olmrt" SHARD=revp_olmrt_n128_c4;;
 mixrt)
  export MODEL=mistralai/Mixtral-8x7B-v0.1 NSAMPLES=128 GROUP_BYTES=32 BATCH=16 PRUNE_EXCLUDE=block_sparse_moe.gate ZEROSHOT=0 EVAL_DATASETS=c4
  export ZS_RESERVE_GIB=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1
  unset ZS_ADD_BOS
  export SPARSITIES='0 0.10 0.25' SCOPES='row count16' MOE_TRACE_OUT="$root/moe_routes/mixrt" SHARD=revp_mixrt_n128_c4;;
 olmdense|olmrow|olmab)
  export MODEL=allenai/OLMoE-1B-7B-0924 NSAMPLES=128 GROUP_BYTES=32 BATCH=4 PRUNE_EXCLUDE=mlp.gate
  unset ZS_ADD_BOS
  case "$job" in
   olmdense) export SPARSITIES=0 SCOPES=row;;
   olmrow)   export SPARSITIES='0.10 0.15 0.20 0.25' SCOPES=row MASK_DIR="$root/masks/$job";;
   olmab)    export SPARSITIES='0.10 0.15 0.20 0.25' SCOPES=count16;;
  esac
  export SHARD=revp_${job}_n128_b4_defaultbos;;
 bankq7|bankd7|bankd8|bank3b|bank70|bankq7x|bankd7x|bankd8x|bank3bx|bank70x)
  case "${job%x}" in
   bankq7) export MODEL=Qwen/Qwen2.5-7B;;
   bankd7) export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B;;
   bankd8) export MODEL=deepseek-ai/DeepSeek-R1-Distill-Llama-8B;;
   bank3b) export MODEL=meta-llama/Llama-3.2-3B;;
   bank70) export MODEL=meta-llama/Llama-3.1-70B ZS_RESERVE_GIB=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;;
  esac
  unset ZS_ADD_BOS
  export NSAMPLES=128 BATCH=4 EVAL_DATASETS=c4 ZEROSHOT=0 GROUP_BYTES=32 SPARSITIES=0.25 \
         SCOPES='row count1 count2 count4' SHARD=revp_${job}_n128_c4
  case "$job" in *x) export SCOPES='row count8 count16';; esac;;
 opt77csr|opt77psync|opt77coo|opt77sabza)
  export MODEL=facebook/opt-6.7b NSAMPLES=128 BATCH=4 EVAL_DATASETS=c4
  unset ZS_ADD_BOS
  case "$job" in
   opt77csr)   export SPARSITIES=0.616 SCOPES=unstr GROUP_BYTES=0;;
   opt77psync) export SPARSITIES=0.726 SCOPES=unstr GROUP_BYTES=0;;
   opt77coo)   export SPARSITIES=0.774 SCOPES=unstr GROUP_BYTES=0;;
   opt77sabza) export SPARSITIES=0.10  SCOPES=set10 GROUP_BYTES=32;;
  esac
  export SHARD=revp_${job}_n128_b4_defaultbos;;
 l8csr60|l8psync60|l8coo60|l8abw60)
  export MODEL=meta-llama/Llama-3.1-8B NSAMPLES=256 BATCH=4 ZS_ADD_BOS=1 EVAL_DATASETS=c4
  case "$job" in
   l8csr60)   export SPARSITIES=0.68  SCOPES=unstr GROUP_BYTES=0;;
   l8psync60) export SPARSITIES=0.771 SCOPES=unstr GROUP_BYTES=0;;
   l8coo60)   export SPARSITIES=0.812 SCOPES=unstr GROUP_BYTES=0;;
   l8abw60)   export SPARSITIES=0.25  SCOPES=count8 GROUP_BYTES=32;;
  esac
  export SHARD=revp_${job}_n256_b4_bos1;;
 optg1|optg4|optg8|optg32|dsg1|dsg4|dsg8|dsg32)
  case "$job" in
   opt*) export MODEL=facebook/opt-6.7b;;
   ds*)  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B;;
  esac
  unset ZS_ADD_BOS
  export NSAMPLES=128 BATCH=4 EVAL_DATASETS=c4 GROUP_BYTES=${job##*g} SPARSITIES='0.10 0.25' SCOPES='row count16' \
         MASK_DIR="$root/masks/$job" MASK_SCOPES=all SHARD=revp_${job}_n128_b4_defaultbos;;
 opt16w)
  export MODEL=facebook/opt-6.7b NSAMPLES=128 BATCH=4 EVAL_DATASETS=c4 GROUP_BYTES=16 \
         SPARSITIES='0.10 0.25' SCOPES=count8 SHARD=revp_${job}_n128_b4_defaultbos
  unset ZS_ADD_BOS;;
 opt16wm)
  export MODEL=facebook/opt-6.7b NSAMPLES=128 BATCH=4 EVAL_DATASETS=c4 GROUP_BYTES=16 ZEROSHOT=0 \
         SPARSITIES='0.10 0.25' SCOPES=count8 MASK_DIR="$root/masks/$job" MASK_SCOPES=all SHARD=revp_${job}_n128_c4
  unset ZS_ADD_BOS;;
 l16kd|l16w60|l16kd256)
  export MODEL=meta-llama/Llama-3.1-8B BATCH=4 ZS_ADD_BOS=1 EVAL_DATASETS=c4 GROUP_BYTES=16
  case "$job" in
   l16kd|l16kd256)  export NSAMPLES=128 SPARSITIES=0.10 SCOPES='keepdense4_count16 count8' \
                  LAYER_SPARSITIES=$(awk -F, 'NR>1{sub(/\r$/, "", $4); printf "%s%s", (NR>2 ? "," : ""), $4}' "$root/data/pruning/layer_alloc_llama_keepdense4_0.10.csv")
           export SHARD=revp_${job}_n128_b4_bos1
           if [ "$job" = l16kd256 ]; then export NSAMPLES=256 SHARD=revp_${job}_n256_b4_bos1; fi;;
   l16w60) export NSAMPLES=256 SPARSITIES=0.25 SCOPES=count8 SHARD=revp_${job}_n256_b4_bos1;;
  esac;;
 l32wkd256|l16wkd256)
  export MODEL=meta-llama/Llama-3.1-8B BATCH=4 ZS_ADD_BOS=1 EVAL_DATASETS=c4 NSAMPLES=256 SPARSITIES=0.10
  export SHARD=revp_${job}_n256_b4_bos1 SCOPES=keepdense4_count8 \
         LAYER_SPARSITIES=$(awk -F, 'NR>1{sub(/\r$/, "", $4); printf "%s%s", (NR>2 ? "," : ""), $4}' "$root/data/pruning/layer_alloc_llama_keepdense4_0.10.csv")
  case "$job" in l32wkd256) export GROUP_BYTES=32;; l16wkd256) export GROUP_BYTES=16;; esac;;
 l32kd256|l32w256)
  export MODEL=meta-llama/Llama-3.1-8B BATCH=4 ZS_ADD_BOS=1 EVAL_DATASETS=c4 GROUP_BYTES=32 NSAMPLES=256 SPARSITIES=0.10
  export SHARD=revp_${job}_n256_b4_bos1
  case "$job" in
   l32kd256) export SCOPES=keepdense4_count16 \
                    LAYER_SPARSITIES=$(awk -F, 'NR>1{sub(/\r$/, "", $4); printf "%s%s", (NR>2 ? "," : ""), $4}' "$root/data/pruning/layer_alloc_llama_keepdense4_0.10.csv");;
   l32w256)  export SCOPES=count8;;
  esac;;
 l70r16|l70a16|l70w16|l70r1660|l70a1660|l70w1660)
  export MODEL=meta-llama/Llama-3.1-70B NSAMPLES=128 ZS_ADD_BOS=0 BATCH=16 LIMIT=500 EVAL_DATASETS=c4 GROUP_BYTES=16
  export ZS_RESERVE_GIB=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1
  case "$job" in
   l70r16)   export SPARSITIES=0.10 SCOPES=row;;
   l70a16)   export SPARSITIES=0.10 SCOPES=count16;;
   l70w16)   export SPARSITIES=0.10 SCOPES=count8;;
   l70r1660) export SPARSITIES=0.25 SCOPES=row;;
   l70a1660) export SPARSITIES=0.25 SCOPES=count16;;
   l70w1660) export SPARSITIES=0.25 SCOPES=count8;;
  esac
  export SHARD=revp_${job}_n128_b16_nobos_lim500;;
 o16row|o32row|o16cnt|o32cnt)
  export MODEL=facebook/opt-6.7b NSAMPLES=128 BATCH=4 EVAL_DATASETS=c4 ZEROSHOT=0 GROUP_BYTES=${job:1:2}
  unset ZS_ADD_BOS
  case "$job" in
   *row) export SPARSITIES='0 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40' SCOPES=row;;
   *cnt) export SPARSITIES='0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40' SCOPES=count16;;
  esac
  export SHARD=revp_${job}_n128_c4;;
 opt16|ds16)
  case "$job" in
   opt16) export MODEL=facebook/opt-6.7b;;
   ds16)  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B;;
  esac
  unset ZS_ADD_BOS
  export NSAMPLES=128 BATCH=4 EVAL_DATASETS=c4 GROUP_BYTES=16 SPARSITIES='0.10 0.25' SCOPES='row count16' \
         MASK_DIR="$root/masks/$job" MASK_SCOPES=all SHARD=revp_${job}_n128_b4_defaultbos;;
 odddense|oddsum|oddmean|oddmax)
  export MODEL=${ODD_MODEL:-$root/models/llama-3.1-8b-ffn14320} NSAMPLES=256 BATCH=4 ZS_ADD_BOS=1 EVAL_DATASETS=c4 GROUP_BYTES=32
  case "$job" in
   odddense) export SPARSITIES=0 SCOPES=row;;
   *) export SPARSITIES='0.10 0.25' SCOPES='row count16' BLOCK_AGG=${job#odd} MASK_DIR="$root/masks/$job" MASK_SCOPES=all;;
  esac
  export SHARD=revp_${job}_n256_b4_bos1;;
 mdenseopt|mdsdense|mgrdense|mopt1|mopt4|mopt8|mopt16|mds1|mds4|mds8|mds16|mgr1|mgr4|mgr8|mgr16|mopt16w|ml16kd|ml16w|mopt1m|mds1m|mgr1m|mopt64|mds64|mgr64|mopt128|mds128|mgr128|pmopt64|pmds64|pmgr64|pmopt128|pmds128|pmgr128)
  case "$job" in
   *opt*) export MODEL=facebook/opt-6.7b NSAMPLES=128; unset ZS_ADD_BOS; tail=n128_b4_defaultbos;;
   *ds*)  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B NSAMPLES=128; unset ZS_ADD_BOS; tail=n128_b4_defaultbos;;
   *)     export MODEL=meta-llama/Llama-3.1-8B NSAMPLES=256 ZS_ADD_BOS=1; tail=n256_b4_bos1;;
  esac
  export BATCH=4 EVAL_DATASETS=c4 MASK_DIR="$root/masks/$job" MASK_SCOPES=all
  case "$job" in
   *dense*) export SPARSITIES=0 SCOPES=row GROUP_BYTES=32; unset MASK_DIR;;
   *128)    export GROUP_BYTES=128 SPARSITIES='0.16 0.30' SCOPES='row count16';;
   *64)     export GROUP_BYTES=64  SPARSITIES='0.10 0.25' SCOPES='row count16';;
   *1m)     export GROUP_BYTES=1  SPARSITIES='0.583 0.664' SCOPES='row count16';;
   *1)      export GROUP_BYTES=1  SPARSITIES='0.550 0.630' SCOPES='row count16';;
   *4)      export GROUP_BYTES=4  SPARSITIES='0.254 0.382' SCOPES='row count16';;
   *8)      export GROUP_BYTES=8  SPARSITIES='0.161 0.304' SCOPES='row count16';;
   *16)     export GROUP_BYTES=16 SPARSITIES='0.115 0.264' SCOPES='row count16';;
   mopt16w) export GROUP_BYTES=16 SPARSITIES='0.115 0.264' SCOPES=count8;;
   ml16w)   export GROUP_BYTES=16 SPARSITIES=0.264 SCOPES=count8;;
   ml16kd)  export GROUP_BYTES=16 SPARSITIES=0.115 SCOPES='keepdense4_count16 keepdense4_count8' \
                   LAYER_SPARSITIES=$(awk -F, 'NR>1{sub(/\r$/, "", $4); printf "%s%s", (NR>2 ? "," : ""), $4}' "$root/data/pruning/layer_alloc_llama_keepdense4_0.115.csv");;
  esac
  case "$job" in pm*) export ZEROSHOT=0;; esac
  export SHARD=revp_${job}_${tail};;
 l70m16r|l70m16a|l70m16w)
  export MODEL=meta-llama/Llama-3.1-70B NSAMPLES=128 ZS_ADD_BOS=0 BATCH=16 LIMIT=500 EVAL_DATASETS=c4 GROUP_BYTES=16
  export ZS_RESERVE_GIB=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_XET=1 SPARSITIES='0.115 0.264'
  case "$job" in l70m16r) export SCOPES=row;; l70m16a) export SCOPES=count16;; l70m16w) export SCOPES=count8;; esac
  export SHARD=revp_${job}_n128_b16_nobos_lim500;;
 grdense|gr1|gr4|gr8|gr16|gr32)
  export MODEL=meta-llama/Llama-3.1-8B NSAMPLES=256 BATCH=4 ZS_ADD_BOS=1 EVAL_DATASETS=c4
  case "$job" in
   grdense) export SPARSITIES=0 SCOPES=row GROUP_BYTES=32;;
   *) export SPARSITIES='0.10 0.25' SCOPES='row count16' GROUP_BYTES=${job#gr} MASK_DIR="$root/masks/$job" MASK_SCOPES=all;;
  esac
  export SHARD=revp_${job}_n256_b4_bos1;;
 kvl8dense|kvl848|kvl828|kvl8ab25|kvl8dense_r75|kvl848_r75|kvl828_r75)
  export MODEL=meta-llama/Llama-3.1-8B SHARD=revp_${job}_n256_b4_bos1 NSAMPLES=256 BATCH=4 ZS_ADD_BOS=1
  export ZEROSHOT=0 EVAL_DATASETS=c4 SNAPKV_OUT=$root/src/pruning/snapkv_${job}.csv
  case "$job" in *_r75) export SNAPKV_RETENTIONS=0.75;; *) export SNAPKV_RETENTIONS='1.0 0.75 0.5 0.25';; esac
  case "${job%_r75}" in kvl8dense) export GROUP_BYTES=32 SPARSITIES=0 SCOPES=row;;
                 kvl848)    export GROUP_BYTES=0 SPARSITIES=0.5 SCOPES=nm4:8;;
                 kvl828)    export GROUP_BYTES=0 SPARSITIES=0.25 SCOPES=nm2:8;;
                 kvl8ab25)  export GROUP_BYTES=32 SPARSITIES=0.25 SCOPES=count16;; esac;;
 kvoptdense|kvopt48|kvopt28|kvoptdense_r75|kvopt48_r75|kvopt28_r75)
  export MODEL=facebook/opt-6.7b SHARD=revp_${job}_n128_b4_defaultbos NSAMPLES=128 BATCH=4
  export ZEROSHOT=0 EVAL_DATASETS=c4 SNAPKV_OUT=$root/src/pruning/snapkv_${job}.csv
  case "$job" in *_r75) export SNAPKV_RETENTIONS=0.75;; esac
  case "${job%_r75}" in kvoptdense) export GROUP_BYTES=32 SPARSITIES=0 SCOPES=row;;
                 kvopt48)    export GROUP_BYTES=0 SPARSITIES=0.5 SCOPES=nm4:8;;
                 kvopt28)    export GROUP_BYTES=0 SPARSITIES=0.25 SCOPES=nm2:8;; esac
  unset ZS_ADD_BOS;;
 kvdsdense|kvds48|kvds28)
  export MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B SHARD=revp_${job}_n128_b4_defaultbos NSAMPLES=128 BATCH=4
  export ZEROSHOT=0 EVAL_DATASETS=c4 SNAPKV_OUT=$root/src/pruning/snapkv_${job}.csv SNAPKV_RETENTIONS='1.0 0.75 0.5 0.25'
  export SNAPKV_DTYPE=float32
  case "$job" in kvdsdense) export GROUP_BYTES=32 SPARSITIES=0 SCOPES=row;;
                 kvds48)    export GROUP_BYTES=0 SPARSITIES=0.5 SCOPES=nm4:8;;
                 kvds28)    export GROUP_BYTES=0 SPARSITIES=0.25 SCOPES=nm2:8;; esac
  unset ZS_ADD_BOS;;
 dmopt4bos|dmopt4bosp|dmopt4calbos|dmopt4calboszs)
  export MODEL=facebook/opt-6.7b NSAMPLES=128 BATCH=4 GROUP_BYTES=4 EVAL_DATASETS=c4,c4bos
  case "$job" in
   dmopt4bos)  export SPARSITIES='0 0.382' SCOPES='row count16' ZS_ADD_BOS=0;;
   dmopt4bosp) export SPARSITIES=0.382 SCOPES='row count16' ZEROSHOT=0; unset ZS_ADD_BOS;;
   dmopt4calbos) export SPARSITIES=0.382 SCOPES=count16 ZEROSHOT=0 CALIB_BOS=1; unset ZS_ADD_BOS;;
   dmopt4calboszs) export SPARSITIES=0.382 SCOPES=count16 EVAL_DATASETS=c4 CALIB_BOS=1; unset ZS_ADD_BOS;;
  esac
  export SHARD=revp_${job}_n128_b4;;
 lkd*_*_c*)
  k=${job#lkd}; k=${k%%_*}; gb=${job#lkd*_}; gb=${gb%%_*}; g=${job##*_c}
  case "$gb" in 32) s=0.10;; 16) s=0.115;; *) echo "Unknown block size in $job"; exit 2;; esac
  export MODEL=meta-llama/Llama-3.1-8B NSAMPLES=256 BATCH=4 ZS_ADD_BOS=1 EVAL_DATASETS=c4 GROUP_BYTES=$gb SPARSITIES=$s
  if [ "$k" = 0 ]; then export SCOPES=count$g
  else export SCOPES=keepdense${k}_count$g \
              LAYER_SPARSITIES=$(awk -F, 'NR>1{sub(/\r$/, "", $4); printf "%s%s", (NR>2 ? "," : ""), $4}' "$root/data/pruning/layer_alloc_llama_keepdense${k}_${s}.csv")
  fi
  export SHARD=revp_${job}_n256_b4_bos1;;
 *) echo "Unknown job: $job"; exit 2;;
esac

export ZEROSHOT=${ZEROSHOT:-1}
cd "$root/src/pruning"
bash run_accuracy.sh
