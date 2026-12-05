# UniPIM Artifact Evaluation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24816963.svg)](https://doi.org/10.5281/zenodo.24816963)

This directory contains the artifact-evaluation scripts of **UniPIM** (HPCA 2027).
They regenerate Table III, Fig. 11(b) and Fig. 12(a–c) on a CPU, from RTL
synthesis through decode-latency simulation, and check the results against the
released data in `data/` and the claims of the paper.

The archived artifact is available on Zenodo at
[https://doi.org/10.5281/zenodo.24816963](https://doi.org/10.5281/zenodo.24816963)
(version `hpca27_ae`, matching the `hpca27_ae` tag of this repository).

## Getting Started

### Requirements

- Docker (recommended; the image contains every tool below)
- Or natively: Python 3.9+ with `numpy pandas matplotlib scalesim==2.0.2 torch`,
  Yosys 0.53 and OpenSTA 2.7.0
- x86-64 Linux, 8 GB of RAM and about 4 GB of free disk space; no GPU is needed

### Setup

Clone the repository, then build the image and start the container from the
repository root. All later steps run inside the container, where `$UNIPIM_HOME`
is `/workspace/UniPIM`.

```bash
git clone https://github.com/skkim-caslab/UniPIM.git && cd UniPIM
docker build -t hpca2027_unipim_ae -f ae/Dockerfile ae
docker run -it --rm -v $(pwd):/workspace/UniPIM hpca2027_unipim_ae
```

Runtime: about 20–40 minutes for the image build, which compiles Yosys 0.53 and
OpenSTA 2.7.0 from source (add `--build-arg JOBS=4` on machines with little memory).

To run natively instead: set `YOSYS=` and `STA=` to the tool binaries and
`export UNIPIM_HOME=$(pwd)`.

## Running the Artifact

One script runs every step:

```bash
cd $UNIPIM_HOME && bash ae/run_all.sh
```

Runtime: about 15 minutes on a desktop CPU.

The repository itself is left untouched. The script copies it to `ae/out/work/`,
deletes the released synthesis reports and simulator results there and
regenerates them, while `ae/out/released/` keeps the released data for
comparison. Each step can also be run on its own with `bash ae/run_all.sh <step>`:

| Step | Description | Output | Runtime |
|---|---|---|---|
| `prepare` | Copies the repository and records the tool versions | `ae/out/{work,released}/` | < 1 min |
| `synthesis` | Synthesizes the UniPIM modules and the baseline PIM arrays with Yosys and OpenSTA (ASAP7, 940 MHz) | `ae/out/work/data/synthesis/int8/` | ~7 min |
| `simulation` | Simulates OPT-6.7B decoding for 14 designs × 17 sparsity levels using the regenerated PIM timing | `ae/out/work/data/simulator/throughput.csv` | ~6 min |
| `figures` | Draws the figures and the table from both the regenerated and the released data | `ae/out/figures/` | ~1 min |
| `compare` | Compares the two and recomputes the claims of the paper | `ae/out/summary.md` | seconds |

## Reproduced Figures and Tables

Figures are saved as PNG and PDF, with their legends in separate files. The same
files drawn from the released data are in `ae/out/figures/released/`.

| Figure / Table | Output in `ae/out/figures/reproduced/` | Data |
|---|---|---|
| Fig. 11(b) (Throughput vs. sparsity) | `fig11b_throughput_vs_sparsity` | `data/simulator/`, `data/pruning/` |
| Fig. 12(a) (Throughput at PPL budget) | `fig12a_throughput_at_ppl_budget` | `data/simulator/`, `data/pruning/` |
| Fig. 12(b) (Energy vs. NPU) | `fig12b_energy_savings_vs_npu` | `data/simulator/`, `data/synthesis/int8/` |
| Fig. 12(c) (Energy vs. DensePIM) | `fig12c_energy_normalized_to_densepim` | `data/simulator/`, `data/synthesis/int8/` |
| Table III (Hardware cost) | `table3_hw.tex` | `data/synthesis/int8/` |

## Expected Results

`ae/out/summary.md` ends with `ALL CHECKS PASSED` when the synthesis area and
delay and the simulated latency match the released data within 2%, the values
behind Fig. 12 and Table III match those drawn from the released data, and the
regenerated data reproduce the claims below (C4 perplexity budgets 16–30):

| Claim | Paper | Expected |
|---|---|---|
| UniPIM-AB (32 B) throughput over the NPU | 2.2–2.7× | 2.21–2.68× |
| UniPIM-AB (32 B) throughput over DensePIM | up to 29% | up to 29.5% |
| UniPIM-AB (32 B) throughput over SparsePIM | up to 2.1× | up to 2.07× |
| UniPIM-AB (16 B) throughput over the NPU | 2.3–2.8× | 2.33–2.80× |
| Energy saved vs. the NPU | 81–84% | 80.6–84.0% |
| Energy saved vs. DensePIM | 7–23% | 6.9–23.3% |
| Energy saved at PPL budget 20, vs. DensePIM / NPU | 16% / ~82% | 15.9% / 82.5% |
| Logic-area overhead over DensePIM (Table III) | 6.2% | 6.2% |
| Longest added-module delay (Table III) | below the DensePIM datapath | 1,560 ps vs. 1,584 ps |

## Customization

- **Designs and sparsity levels**: `SIM_CONFIGS` and `SIM_SPARSITIES` in
  `ae/scripts/common.sh` (design tags are listed in
  [`src/simulator/README.md`](../src/simulator/README.md)).
- **Perplexity budgets and energy constants**: the options of
  `src/ae/figure12/plot_energy.py` (e.g. `--budgets 16,20,30 --e-bit 2.5e-12`;
  see `--help`), run inside `ae/out/work/`.

## Notes

- The simulator is deterministic, so the simulated latency does not depend on the
  host machine; only the runtime does.
- The released synthesis reports were produced with Yosys 0.53 and OpenSTA 2.7.0,
  the versions in the Docker image.
- `rm -rf ae/out` removes everything the artifact evaluation produced.
