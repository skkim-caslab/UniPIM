# PIM Simulator (LLMCompass-based)

Command-level latency model of one decoder layer on an NPU + all-bank PIM system,
built on [LLMCompass](https://github.com/PrincetonUniversity/LLMCompass)
(Princeton University, BSD 3-Clause; see [`LICENSE`](LICENSE)). The PIM device
model, the sparse formats and the all-bank execution modes are additions for
UniPIM; the NPU, systolic-array and memory models follow LLMCompass.

| File | Role |
|---|---|
| `simulate.py` | One simulation: `python simulate.py <seq_len> <tile.json> <dim> <heads> --datatype int8 --sparsity S [--npu_only] [--sigma]` |
| `measure_throughput.py` | The decode-latency sweep behind Figs. 8, 11-13 (`data/simulator/throughput.csv`) |
| `measure_moe_operators.py` | Per-operator MoE costs (OLMoE / Mixtral) used for Fig. 14 |
| `software_model/sw_matmul.py` | PIM GEMV model: formats (dense, CSR, COO, pSyncPIM, SIGMA, UniPIM bitmap blocks), all-bank lockstep / AB / staging-window modes |
| `hardware_model/` | NPU, PIM and interconnect parameters |
| `systolic_array_model/look_up_table*.csv` | Cached ScaleSim results (ScaleSim is only invoked on a cache miss) |
| `power/npu.out` | Measured NPU active / idle power used by the energy model (Fig. 12) |

## Designs

| Tag | Format / mode | Environment set by `measure_throughput.py` |
|---|---|---|
| `npu` | dense weights on the NPU | `--npu_only` |
| `densepim` | dense all-bank PIM | `pim_config=dense` |
| `sigma` | SIGMA (bitmap sparse engine on the NPU) | `--sigma --npu_only` |
| `spacea`, `sparsepim`, `psyncpim` | CSR / COO / pSyncPIM on PIM | `pim_config=csr/coo/psyncpim` |
| `blockpim_nonab` | UniPIM blocks, bank-serial (no all-bank) | `PIM_AB_MODE=nonab` |
| `blockpim` | UniPIM blocks, independent pruning, all-bank lockstep (W = 1) | `PIM_AB_MODE=naive` |
| `archab_w2/_w4/_w8` | independent pruning behind a W-entry staging window | `PIM_AB_MODE=window PIM_AB_WINDOW=W` |
| `archab` | UniPIM-AB, 32-byte blocks (AB pruning) | `PIM_AB_MODE=align` |
| `archab16`, `archab16_w8` | paired 16-byte blocks | `PIM_BLOCK_BYTES=16` |

Per-operation PIM compute time is the STA arrival time of each synthesized slice,
read from `data/synthesis/int8/{dense,csr,coo,dense_stackpim_32,dense_stackpim_16}.out`
(`PIM_ALLOW_NO_VERILOG=1` runs traffic-only).

## Running

```bash
cd src/simulator
# the full sweep of data/simulator/throughput.csv (14 designs x 17 sparsities)
CONFIGS="npu densepim sigma spacea sparsepim psyncpim blockpim_nonab blockpim archab_w2 archab_w4 archab_w8 archab archab16 archab16_w8" \
SPARSITIES="0 0.01 0.025 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7" \
OUTFILE=throughput.csv python -u measure_throughput.py
```

The sweep is CPU-only and takes about 6 minutes on a laptop CPU when the ScaleSim
look-up tables hit. `OUTFILE` is resumed if it already exists, so start from a
fresh file. Each run writes scratch files (`logs/`, `configs/*.cfg`,
`Tiles/test_tile/*_tp.json`, `systolic_array_model/temp/`), which are git-ignored.
