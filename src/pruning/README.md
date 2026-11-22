# Pruning: all-bank (AB) block pruning on SparseGPT

Hessian-based block pruning, W8A8 quantization and accuracy evaluation for the
UniPIM experiments. The code extends
[SparseGPT](https://github.com/IST-DASLab/sparsegpt) (IST Austria Distributed
Algorithms and Systems Lab, Apache License 2.0; see [`LICENSE`](LICENSE)).

What is added on top of SparseGPT:

- **Block pruning** (`--group_bytes B`, B = 1-32): weights are removed in
  B-byte blocks along the reduction dimension, scored by the summed
  diagonal-Hessian saliency (`BLOCK_AGG=sum|mean|max`), and the retained weights
  are updated by the usual OBS reconstruction.
- **Block-selection scopes** (`BLOCK_SCOPE`, or `SCOPES` in the launchers):
  `row` = independent pruning (each bank / output row keeps its own blocks),
  `count<G>` = AB pruning (equal retained-block count per input column inside
  each cohort of G banks; `count16` is UniPIM-AB, `count8` the cohort used with
  the staging window), `unstr` = unstructured, `nm<N>:<M>` = N:M, `set<G>` =
  SABZA-style set-associative blocks, `keepdense<K>_count<G>` = keep K layers dense.
- **W8A8**: INT8 weights (`--wbits 8`) and fake-quantized INT8 activations
  (`--abits 8`).
- **Evaluation**: C4 / PTB / WikiText-2 perplexity and six lm-eval zero-shot
  tasks in the same process (`zeroshot.py`), per-layer allocation
  (`blockpim_alloc.py`), KV-cache eviction (`snapkv_eval.py`,
  `kv_dynamic_eval.py`, `kv_long_eval.py`), MoE routing traces
  (`moe_decode_trace.py`, `moe_gating.py`) and block-bitmap export (`dumpmask.py`).

## Launchers

All launchers run from this directory and write their CSVs here.

| Script | Produces | Used by |
|---|---|---|
| `run_job.sh <job>` | `accuracy_<shard>.csv`, `zeroshot_<shard>.csv` for one named job of the paper | Figs. 8, 10, 12(e), 14, Table I |
| `run_accuracy.sh` | perplexity (3 corpora) + zero-shot from one pruning pass per configuration | everything above, Fig. 12(d) |
| `run_zeroshot.sh` | zero-shot only | Table I |
| `run_pattern_compare.sh` | `pattern_ppl_<shard>.csv` (unstructured / N:M / block) | Figs. 2, 9, 11(b), 12 |
| `run_motivation.sh` | `motivation_<shard>.csv` (precision sweep + block pruning) | Figs. 1, 11(b), 12 |
| `run_structured.sh` | `structured_ppl.csv` (older C4-only sweeps, `data/pruning/legacy/`) | Fig. 12 via `structured_ppl_canon.csv` |
| `run_alloc.sh` | `alloc_ppl_<shard>.csv`, `layer_alloc_<shard>_<method>_<budget>.csv` | Fig. 11(a) |
| `run_kv.sh` | `kv_snapkv_<shard>.csv` | Table II |
| `run_kv_long.sh` | `kv_long/<tag>/kvlong_<tag>.csv` | Fig. 13(b) |
| `make_odd_llama.py` | LLaMA-3.1-8B with a non-aligned FFN width (14320) | Fig. 10(f) |

Example:

```bash
cd src/pruning
MODEL=facebook/opt-6.7b SPARSITIES="0 0.10 0.25" SCOPES="row count16" SHARD=opt bash run_accuracy.sh
CUDA_VISIBLE_DEVICES=0 bash run_job.sh mopt16     # one job of the block-size study
```

Copy the resulting CSVs into `data/pruning/` (or `data/zeroshot/<job>_<machine>/`
for `run_job.sh` results) to redraw the figures with them.
