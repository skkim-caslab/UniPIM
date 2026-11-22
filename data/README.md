# Data

The measured results every figure and table script reads (about 1 MB in all).
Raw artifacts behind them -- pruned weights, block bitmaps (about 11 GB),
decode-time KV masks and MoE routes -- are not included; the top-level README
explains how to regenerate each group.

| Directory | Contents | Produced by | Read by |
|---|---|---|---|
| `pruning/` | perplexity (`accuracy_*`, `pattern_ppl_*`, `motivation_opt`, `structured_ppl_canon`, `alloc_ppl_*`), per-layer allocations (`layer_alloc_*`), zero-shot (`zeroshot_*`) and KV-eviction (`kv_snapkv_*`) results of the pruning runs; `legacy/` holds older C4-only sweeps merged into `structured_ppl_canon.csv` | `src/pruning/run_*.sh`, `src/analysis/make_structured_views.py` | Figs. 1, 2, 9, 11, 12, Tables I-II |
| `zeroshot/<job>_<machine>/` | zero-shot accuracy of one pruning job (`zeroshot_revp_<job>_n<calib>_b<batch>_<bos>[_lim500].csv`) | `src/pruning/run_job.sh <job>` | Figs. 10, 14, Table I |
| `pareto/` | measured accuracy loss joined with simulated speedup (`pareto_join.csv`) and the calibration-seed summary (`pareto_seeds_summary.csv`) | `src/analysis/join_pareto.py` | Fig. 8 |
| `granularity/` | block-size execution model on each run's own bitmaps: `scaled/<job>_scaled.json` (32 B-matched sweep, dense shapes), `matched/<job>_<machine>.json` (storage-matched runs) | `src/analysis/granularity_model.py` | Fig. 10 |
| `simulator/throughput.csv` | decode latency of one layer for 14 designs x 17 sparsities | `src/simulator/measure_throughput.py` | Figs. 8, 11-13 |
| `kv_long/<tag>/` | KV-eviction perplexity on PG-19 at 2K and 32K cached tokens | `src/pruning/run_kv_long.sh` | Fig. 13(b) |
| `moe_system/` | MoE decode throughput (OLMoE-1B-7B, Mixtral-8x7B) | MoE system model on simulator operator costs and measured routes | Fig. 14 |
| `synthesis/int8/` | Yosys / OpenSTA reports (area, arrival time, power) | `src/verilog/run_all.sh` | Table III, Fig. 12, simulator |
| `synthesis/granularity/summary.json` | area / delay of the block-size slice at 1-32 B | `src/verilog/granularity/run.sh` | Fig. 10(e) |

## Zero-shot job names

A directory name is `<job>_<machine>`. A sparse job is always compared with the
dense job run on the same machine (the scripts pair them by the suffix), because
zero-shot scores move slightly with the GPU and library versions.

| Machine | GPU |
|---|---|
| `gpu1`, `gpu2`, `gpu3`, `gpu6` | NVIDIA RTX A5000 (24 GB) |
| `gpu4` | NVIDIA GeForce RTX 5080 (16 GB) |
| `gpu5` | NVIDIA RTX PRO 6000 Blackwell (96 GB) |

Job names, as defined in `src/pruning/run_job.sh`:

- Model prefix: `opt`/`mopt` = OPT-6.7B, `ds`/`mds` = DeepSeek-R1-Distill-Qwen-7B,
  `l8`/`l32`/`lkd`/`ll`/`gr`/`mgr`/`ml` = LLaMA-3.1-8B, `l70` = LLaMA-3.1-70B,
  `olm` = OLMoE-1B-7B, `mix` = Mixtral-8x7B, `odd` = LLaMA-3.1-8B with a
  non-aligned FFN width (14320).
- `m<model><b>`: block size b pruned to the storage of 32 B blocks at 10 / 25 %
  sparsity (7.7 / 6.4 bits per weight); `1m` = 1 B; `m<model>dense` /
  `denseopt` / `dsdense` / `grdense` / `l70dense` = dense W8A8 reference.
- `optg<b>`, `dsg<b>`, `gr<b>`: block size b at 10 / 25 % sparsity.
- `ab` = AB pruning (count16), `abw` / `w` = AB pruning in cohorts of 8 behind
  the staging window (count8), `row` = independent pruning, `kd` = four layers
  kept dense, `m16{r,a,w}` = 16 B blocks (row, AB, AB+W).
- `csr` / `psync` / `coo` = unstructured pruning at the sparsity where SpaceA /
  pSyncPIM / SparsePIM reach the 32 B block footprint (suffix `60`: the 25 %
  footprint, 6.4 bits per weight; otherwise 7.7); `sabza` = SABZA set pattern,
  `sdp` = 1:2, `nm24` / `24` = 2:4, `w8a4` / `w4a4` = reduced precision.
- Shard suffix: `n<calibration samples>`, `b<zero-shot batch>`, `bos1` /
  `nobos` / `defaultbos` (BOS handling of lm-eval requests), `lim500` = first
  500 documents per task.

`zeroshot/diagnostics/mopt4_bos/` holds the OPT-6.7B 4-byte AB point re-pruned
with BOS-led calibration windows (`CALIB_BOS=1`), which Fig. 10 uses in place of
the standard-calibration run (see `src/ae/figure10/plot_granularity.py`).
