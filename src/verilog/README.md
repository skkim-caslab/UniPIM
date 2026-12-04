# UniPIM Hardware (RTL + synthesis)

RTL of the UniPIM datapath and control, the baseline PIM engines, and the
Yosys / OpenSTA flow that produces the area, delay and leakage numbers of
Table III and the per-operation timing used by the simulator.

| Directory | Top module(s) | Role |
|---|---|---|
| `dense/` | `dense_spmv_8bank` | DensePIM: eight-bank dense INT8 MAC array (baseline) |
| `csr/`, `coo/` | CSR / COO engines | index-based sparse PIM baselines (SpaceA, SparsePIM) |
| `dense_stackpim/` | `dense_stackpim_spmv_8bank`, `bitmap_ffo` | UniPIM array: bitmap segment + find-first-one (FFO) driven 32-byte block datapath |
| `dense_stackpim16/` | `dense_stackpim16_spmv_8bank`, `bitmap_ffo16` | paired 16-byte-block variant |
| `unipim/` | `unipim_window(_ctrl)`, `unipim_dma`, `unipim_kvtable`, `unipim_compactor` | staging window, DMA path, KV-cache live-count table, row compactor |
| `granularity/` | `stream_pe_gran` | execution slice parameterized by block size (1-32 B), Fig. 10(e) |

Shared files: `config/constraints_940MHz.sdc` (clock constraint) and
`libs/asap7.lib` (ASAP7 7 nm predictive library, SRAM-Vt TT corner).

## Tools

The scripts call `yosys` and `sta` (OpenSTA) from `PATH`; set `YOSYS=` and
`STA=` to use other binaries. `run_all.sh` takes a second Yosys, `YOSYS09=`
(default: `YOSYS`), for the reports that were produced with Yosys 0.9.
Versions behind the released reports:

| Flow | Reports | Yosys | OpenSTA |
|---|---|---|---|
| `run_all.sh` | `dense`, `csr`, `coo`, `dense_stackpim_32` | 0.53+101 (`YOSYS`) | 2.7.0 |
| `run_all.sh` | `dense_stackpim_16`, `bitmap_ffo`, `unipim_*` | 0.9 (`YOSYS09`) | 2.7.0 |
| `granularity/run.sh` (Fig. 10e) | `data/synthesis/granularity/` | 0.9 | 2.0.17 (+ Icarus Verilog 11) |

Ubuntu 22.04's apt provides Yosys 0.9; Yosys 0.53 has to be built from source
(`git clone -b yosys-0.53 https://github.com/YosysHQ/yosys`, then `make && make
install`). `ae/Dockerfile` builds both, with OpenSTA 2.7.0. With Yosys 0.9 for
every module, the dense / CSR / COO arrays map to about 10% larger areas than
the released reports.

## Running

```bash
bash run_all.sh          # writes data/synthesis/int8/*.out
# or: YOSYS=/path/to/yosys-0.53 YOSYS09=/path/to/yosys-0.9 STA=/path/to/sta bash run_all.sh
python3 ../ae/table3/make_hw_table.py
```

Runtime: a few minutes. The block-size study is a separate flow
(Yosys 0.9, OpenSTA 2.0.17, Icarus Verilog 11):

```bash
LIB=$PWD/libs/asap7.lib OUT=$PWD/../../data/synthesis/granularity_new bash granularity/run.sh
```

It writes one report pair per block size and `summary.json`, the file
`src/ae/figure10/plot_granularity.py` reads from `data/synthesis/granularity/`.

Notes on the reports:

- No module is timing-closed at 940 MHz: the flow maps for area without drive
  sizing, so the reported *data arrival time* is the module's critical-path
  delay, which is what Table III and the simulator use. The SDC is read with
  the library's picosecond unit, so the reported slack and dynamic power are
  not meaningful; area, leakage and arrival time are.
- There is no memory compiler in this flow, so state (window entries, KV-table
  rows) synthesizes to flip-flops. Table III reports logic area with the state
  capacity in its own column; `make_hw_table.py` prints the flop-built cost as
  an upper bound.
