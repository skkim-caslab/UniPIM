# UniPIM Artifact Evaluation (HPCA 2027)

This directory reproduces the representative results of the paper on a CPU:

| Result | What is regenerated | Paper claim checked |
|---|---|---|
| **Table III** | Yosys / OpenSTA synthesis of the UniPIM modules and the DensePIM array (ASAP7) | +6.2% logic area over DensePIM; every added module shorter than the datapath's critical path |
| **Fig. 11(b)** | decode-latency sweep of 14 designs x 17 sparsities (LLMCompass-based simulator) | throughput vs. sparsity |
| **Fig. 12(a)** | decode throughput at matched C4 perplexity budgets 16-30 | UniPIM-AB 2.2-2.7x NPU, up to 29% over DensePIM, up to 2.1x SparsePIM |
| **Fig. 12(b, c)** | energy model on the simulated latency and the synthesis reports | 81-84% lower energy than the NPU, 7-23% lower than DensePIM |

The synthesis reports feed the simulator's per-operation PIM timing, and both feed
the figures, so the whole chain is rerun from the RTL. No GPU and no model
download are needed: the simulator works on the layer shapes of OPT-6.7B, and the
perplexity curves that set each design's operating point are in `data/pruning/`.

## Requirements

- x86-64 Linux with Docker, 4+ cores, 8 GB RAM, about 4 GB free disk
- Everything else is in the Docker image (1.5 GB): the synthesis tools behind the
  released reports, Yosys 0.53+101 (`0b19f628e`, built from source), Yosys 0.9
  (Ubuntu package) and OpenSTA 2.7.0 (`ffabd65`, built from source), plus
  Python 3.10, CPU PyTorch 2.5.1, ScaleSim 2.0.2, NumPy, pandas and Matplotlib

## 1. Setup (about 20-40 min, mostly compiling Yosys and OpenSTA)

```bash
git clone https://github.com/skkim-caslab/UniPIM.git
cd UniPIM
docker build -t hpca2027_unipim_ae -f ae/Dockerfile ae
docker run -it --rm -v $(pwd):/workspace/UniPIM hpca2027_unipim_ae
```

Inside the container the repository is at `/workspace/UniPIM` (`$UNIPIM_HOME`).
Lower the build parallelism on small machines with `--build-arg JOBS=4`.

## 2. Run (about 15 min on a desktop CPU, 15-30 min on a laptop)

```bash
bash ae/run_all.sh
```

The script never modifies the repository. It works on two copies under `ae/out/`:
`work/`, where the synthesis reports and the simulator sweep are deleted and
regenerated, and `released/`, which keeps the released data for comparison.

| Step | Command | Time | Output |
|---|---|---|---|
| 0. prepare | `bash ae/run_all.sh prepare` | < 1 min | `ae/out/{work,released}/`, `ae/out/logs/environment.txt` |
| 1. synthesis | `bash ae/run_all.sh synthesis` | ~7 min | `ae/out/work/data/synthesis/int8/*.out` (17 reports) |
| 2. simulation | `bash ae/run_all.sh simulation` | ~6 min | `ae/out/work/data/simulator/throughput.csv` (206 points) |
| 3. figures | `bash ae/run_all.sh figures` | ~1 min | `ae/out/figures/{reproduced,released}/` |
| 4. compare | `bash ae/run_all.sh compare` | seconds | `ae/out/summary.md` |

Steps can be rerun individually; step 2 needs step 1, and step 3 needs steps 1-2.

## 3. Expected results

`ae/out/summary.md` (also printed by step 4) reports four groups of checks and
ends with `ALL CHECKS PASSED` when all of them hold:

1. **Synthesis reports**: chip area and critical-path delay of all 17 reports
   match the released ones (tolerance 2%).
2. **Simulator sweep**: every (design, sparsity) latency matches the released
   sweep (tolerance 2%; identical in our runs).
3. **Figure values**: the numbers behind Fig. 12(a-c) and the area overhead and
   delay of every Table III row match those drawn from the released data.
4. **Paper claims**, recomputed from the regenerated data:

| Claim | Expected |
|---|---|
| UniPIM-AB (32 B) throughput over NPU, PPL budgets 16-30 | 2.21-2.68x |
| UniPIM-AB (32 B) over DensePIM | up to 29% |
| UniPIM-AB (32 B) over SparsePIM | up to 2.07x |
| UniPIM-AB (16 B) throughput over NPU | 2.32-2.79x |
| Energy at PPL budget 20 vs DensePIM / NPU | 15.9% / 82.5% |
| Energy saved vs NPU | 80.6-84.0% |
| Energy saved vs DensePIM | 6.9-23.3% |
| Table III logic area overhead | +6.2% |
| Table III longest added-module delay vs. DensePIM datapath | 1,415 ps < 1,584 ps |

The figures are written as PNG and PDF:

| File in `ae/out/figures/reproduced/` | Paper |
|---|---|
| `fig11b_throughput_vs_sparsity` (+ `fig11b_legend`) | Fig. 11(b) |
| `fig12a_throughput_at_ppl_budget` (+ `fig12a_legend`) | Fig. 12(a) |
| `fig12b_energy_savings_vs_npu` (+ `fig12bc_legend`) | Fig. 12(b) |
| `fig12c_energy_normalized_to_densepim` | Fig. 12(c) |
| `table3_hw.tex` | Table III |

The same files drawn from the released data are in `ae/out/figures/released/`
for a side-by-side check. Fonts fall back to DejaVu Serif when Times New Roman
is not installed.

## 4. Customization

- **Sparsity grid and designs**: `SIM_CONFIGS` / `SIM_SPARSITIES` in
  `ae/scripts/common.sh` (design tags are listed in `src/simulator/README.md`).
- **Perplexity budgets and energy constants**:
  `python3 src/ae/figure12/plot_energy.py --budgets 16,20,30 --e-bit 2.5e-12`
  (see `--help`), run inside `ae/out/work/`.

## 5. Running without Docker

Install Yosys 0.53, Yosys 0.9 and OpenSTA 2.7.0, and point the scripts at them
(`YOSYS=` for 0.53, `YOSYS09=` for 0.9, `STA=`), then

```bash
pip install numpy pandas matplotlib scalesim==2.0.2 torch
bash ae/run_all.sh
```

The released DensePIM / CSR / COO / 32 B array reports were synthesized with
Yosys 0.53 and the 16 B array and UniPIM control-module reports with Yosys 0.9;
`src/verilog/run_all.sh` uses `YOSYS` and `YOSYS09` for them.

## Notes

- The simulator is deterministic: latency does not depend on the host, only the
  run time does. ScaleSim results are cached in
  `src/simulator/systolic_array_model/look_up_table*.csv`; ScaleSim runs only on
  a cache miss.
- `rm -rf ae/out` removes everything the AE produced.
