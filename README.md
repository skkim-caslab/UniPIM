# UniPIM: Hardware-Aligned Sparse LLM Inference for All-Bank Processing-in-Memory

[![Paper](https://img.shields.io/badge/HPCA-2027-blue)](https://caslab-yonsei.github.io/publications/hpca27-skim/)
<!-- Add once the DOI is assigned:
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FHPCA.2027.XXXXX-blue)](https://doi.org/10.1109/HPCA.2027.XXXXX)
-->

This repository contains the official implementation and artifact of **UniPIM**,
to appear at the **IEEE International Symposium on High-Performance Computer Architecture (HPCA 2027)**.

> **UniPIM: Hardware-Aligned Sparse LLM Inference for All-Bank Processing-in-Memory**<br>
> Seulki Kim<sup>1</sup>, Yewon Jang<sup>2</sup>, Yunhyeong Jeon<sup>1</sup>, Kyeonghyeon Ryu<sup>1</sup>, Daehoon Kim<sup>2</sup><br>
> <sup>1</sup>DGIST, <sup>2</sup>Yonsei University<br>
> *IEEE International Symposium on High-Performance Computer Architecture (HPCA)*, 2027 (to appear)<br>
> [[Project Page]](https://caslab-yonsei.github.io/publications/hpca27-skim/) <!-- [[IEEE Xplore]](https://ieeexplore.ieee.org/document/XXXXXXXX) [[DOI]](https://doi.org/10.1109/HPCA.2027.XXXXX) -->

## Abstract

Large language model (LLM) decoding is constrained by memory bandwidth. Commercial
bank-level processing-in-memory (PIM) addresses this bottleneck by placing a
multiply–accumulate (MAC) unit beside each DRAM bank, but sparse execution
remains inefficient. Fixed-function MACs cannot skip zeros, index metadata can
exceed the storage saved by pruning, and all-bank execution can omit an input
broadcast only when no bank requires it. These constraints can prevent pruning
from reducing storage or execution time.

UniPIM combines a bitmap-based block layout with coordinated execution across
banks. Block size controls the trade-off between pruning accuracy and execution
cost: we evaluate paired 16-byte blocks and native-width 32-byte blocks on a
32-byte datapath. The same representation supports static weights and the
evolving KV cache. All-bank (AB) pruning equalizes per-column work during
compression, enabling synchronized execution without additional scheduling
hardware. A small staging window accommodates independent pruning when the count
constraint degrades accuracy.

On OPT-6.7B, the 32-byte design achieves up to 62% compression relative to FP16,
freeing up to 23% of dense weight storage for KV capacity. RTL synthesis and
command-accurate simulation show that, over C4 perplexity budgets of 16–30,
decode throughput improves by up to 29% over quantized dense PIM at 7–23% lower
energy, reaching 2.2–2.7× NPU throughput at 81–84% lower energy. Relative to
prior index-based sparse PIM designs, UniPIM requires up to 51% less weight
storage and achieves up to 2.1× the throughput of SparsePIM, with 6.2% area
overhead.

## Repository Structure

```text
UniPIM/
├── src/
│   ├── pruning/             # AB / block pruning, W8A8, perplexity + zero-shot + KV evaluation (SparseGPT-based)
│   ├── simulator/           # LLMCompass-based NPU + all-bank PIM simulator (see src/simulator/README.md)
│   ├── verilog/             # UniPIM RTL, baseline PIM engines, Yosys/OpenSTA scripts (see src/verilog/README.md)
│   ├── analysis/            # CPU post-processing that turns raw runs into the summaries in data/
│   └── ae/                  # Scripts that reproduce the figures and tables of the paper
│       ├── figure1/ figure2/ figure8/ ... figure14/
│       ├── table1/ table2/ table3/
│       ├── style.py, paths.py, leakage_model.py   # shared by the scripts
│       └── make_all.py      # runs every script
├── data/                    # results the figure/table scripts read (see data/README.md)
│   ├── pruning/             #   perplexity, zero-shot and KV results of the pruning runs
│   ├── zeroshot/            #   zero-shot results, one directory per job
│   ├── pareto/              #   accuracy loss x simulated speedup (Fig. 8)
│   ├── granularity/         #   block-size execution model on the pruned bitmaps (Fig. 10)
│   ├── simulator/           #   decode-latency sweep (throughput.csv)
│   ├── kv_long/             #   long-context KV eviction (Fig. 13b)
│   ├── moe_system/          #   MoE decode throughput (Fig. 14)
│   └── synthesis/           #   synthesis reports (Table III, energy, simulator timing)
├── docs/figures/            # Reference outputs of the AE scripts
├── Dockerfile               # environment for the simulator, figure scripts and the block-size synthesis flow
├── requirements.txt
└── CITATION.cff
```

Figures 3–7 of the paper are design diagrams and have no script.

---

## 1. Environment Setup

### Requirements

- Python 3.9+
- Figures and tables: NumPy, pandas, Matplotlib
- Simulator: PyTorch (CPU is enough) and `scalesim==2.0.2`
- Pruning and accuracy evaluation (GPU): PyTorch with CUDA, Transformers 4.55–4.57,
  Datasets, Accelerate, `lm_eval==0.4.12`, safetensors
- Synthesis: [Yosys](https://github.com/YosysHQ/yosys) and
  [OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA) on `PATH` (or set
  `YOSYS=` / `STA=`); the ASAP7 library is included in `src/verilog/libs/`.
  The released reports in `data/synthesis/int8/` were produced with Yosys 0.53
  and the OpenSTA build of the same period; the block-size flow
  (`src/verilog/granularity/`) used Yosys 0.9, OpenSTA 2.0.17 and Icarus Verilog 11.
  Other versions run the same scripts but can map to slightly different areas.

```bash
pip install -r requirements.txt
export UNIPIM_HOME=$(pwd)
```

The figure scripts use Times New Roman when it is installed and fall back to
DejaVu Serif otherwise, so text metrics can differ slightly from the reference
PNGs on machines without it.

### Docker

The Docker image (Ubuntu 22.04) provides the Python packages for the simulator
and the figure scripts, Icarus Verilog, Yosys 0.9 from apt and the build
dependencies of OpenSTA. OpenSTA itself is not packaged for Ubuntu; build it
from source inside the container (see the
[OpenSTA README](https://github.com/The-OpenROAD-Project/OpenSTA)) and put `sta` on `PATH`:

```bash
docker build -t hpca2027_unipim_ae .
docker run -it --rm -v $(pwd):/workspace/UniPIM hpca2027_unipim_ae
```

Inside the container `$UNIPIM_HOME` is `/workspace/UniPIM`. Ubuntu's apt only
ships Yosys 0.9; to match the released int8 reports, build Yosys 0.53 from
source (`git clone -b yosys-0.53 https://github.com/YosysHQ/yosys && cd yosys &&
make -j && make install`, see the Yosys README for its build dependencies) and
run with `YOSYS=/usr/local/bin/yosys`.

---

## 2. Reproducing Figures and Tables

Every figure and table can be redrawn from `data/` alone, on any machine, in
under a minute:

```bash
cd $UNIPIM_HOME/src/ae
python3 make_all.py                # everything
python3 make_all.py figure12       # one figure
```

Each script writes `<name>.png` and `<name>.pdf` (tables: `tab_*.tex`, also
printed to stdout) into its own directory and can be run on its own:

| Paper | Command (from `src/ae/`) | Output | Inputs (`data/`) |
|---|---|---|---|
| Fig. 1 | `python3 figure1/plot_motivation.py` | `figure1/motiv_combined` | `pruning/motivation_opt.csv` |
| Fig. 2 | `python3 figure2/plot_pattern_compare.py` | `figure2/pattern_compare` | `pruning/pattern_ppl_*.csv`, `pruning/structured_ppl_canon.csv` |
| Fig. 8 | `python3 figure8/plot_pareto.py` | `figure8/pareto` | `pareto/` |
| Fig. 9 | `python3 figure9/plot_ppl_compression.py` | `figure9/compression` | `pruning/` |
| Fig. 10 | `python3 figure10/plot_granularity.py` | `figure10/granularity` | `zeroshot/`, `granularity/`, `synthesis/granularity/` |
| Fig. 11 (a) | `python3 figure11/plot_alloc.py` | `figure11/alloc_ppl` | `pruning/alloc_ppl_*.csv`, `pruning/layer_alloc_opt_*.csv` |
| Fig. 11 (b), Fig. 12 (a) | `python3 figure11/plot_throughput.py` | `figure11/throughput_a`, `figure11/sweep_legend`, `figure12/throughput_b`, `figure12/throughput_legend` | `simulator/throughput.csv`, `pruning/` |
| Fig. 12 (b, c) | `python3 figure12/plot_energy.py` | `figure12/energy_a`, `figure12/energy_b`, `figure12/energy_legend` | `simulator/`, `synthesis/int8/`, `pruning/` |
| Fig. 12 (d, e) | `python3 figure12/plot_ablation.py` | `figure12/ablation_d`, `figure12/ablation_e`, `figure12/ablation_legend` | `pruning/accuracy_*.csv`, `pruning/structured_ppl_canon.csv` |
| Fig. 13 | `python3 figure13/plot_execkv.py` | `figure13/exec_kv` | `simulator/throughput.csv`, `kv_long/` |
| Fig. 14 | `python3 figure14/plot_moe_system.py` | `figure14/moe_system` | `moe_system/`, `zeroshot/` |
| Table I | `python3 table1/make_zeroshot_table.py` | `table1/tab_zeroshot.tex` | `zeroshot/`, `pruning/zeroshot_*.csv` (pinned with SHA-256 in `table1/zeroshot_sources.json`) |
| Table II | `python3 table2/make_kv_table.py` | `table2/tab_kv.tex` | `pruning/kv_snapkv_*.csv` |
| Table III | `python3 table3/make_hw_table.py` | `table3/tab_hw.tex` | `synthesis/int8/*.out` |

The scripts also print the numbers quoted in the text (admissible sparsity and
speedup at each perplexity budget, energy savings, compression at each budget,
and so on).

---

## 3. Hardware Synthesis (Table III)

Synthesize the UniPIM modules and the baseline engines with Yosys and analyze
them with OpenSTA (ASAP7, 940 MHz constraint). The reports land in
`data/synthesis/int8/`, which Table III, the energy model of Fig. 12 and the
simulator's per-operation timing read.

> **Expected runtime:** a few minutes.

```bash
cd $UNIPIM_HOME/src/verilog
bash run_all.sh                          # yosys / sta from PATH
# YOSYS=/opt/yosys-0.53/bin/yosys STA=/opt/opensta/bin/sta bash run_all.sh
cd ../ae/table3 && python3 make_hw_table.py
```

The released reports were produced with Yosys 0.53 and the matching OpenSTA;
with Yosys 0.9 the dense array maps to a larger area (about +10 %), so use 0.53
to reproduce Table III exactly.

The block-size slice of Fig. 10(e) has its own flow (`src/verilog/granularity/run.sh`,
Yosys 0.9 + OpenSTA 2.0.17 + Icarus Verilog); see [`src/verilog/README.md`](src/verilog/README.md).

---

## 4. Simulation (Figs. 8, 11–14)

`data/simulator/throughput.csv` is the decode latency of one OPT-6.7B-shaped
decoder layer (1K-token context, batch 1, INT8) for 14 designs at 17
sparsities, on the simulator in `src/simulator/`.

> **Expected runtime:** about 6 minutes on a laptop CPU.

```bash
cd $UNIPIM_HOME/src/simulator
CONFIGS="npu densepim sigma spacea sparsepim psyncpim blockpim_nonab blockpim archab_w2 archab_w4 archab_w8 archab archab16 archab16_w8" \
SPARSITIES="0 0.01 0.025 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7" \
OUTFILE=../../data/simulator/throughput_new.csv python3 -u measure_throughput.py
```

Point the figure scripts at a new sweep with `--csv` (e.g.
`python3 figure11/plot_throughput.py --csv ../../data/simulator/throughput_new.csv`)
or replace `data/simulator/throughput.csv`. The simulator reads the synthesis
reports of Section 3 for the per-operation PIM timing.

---

## 5. Pruning and Accuracy Evaluation (GPU)

The accuracy results in `data/pruning/` and `data/zeroshot/` come from pruning
each model with the code in `src/pruning/` and evaluating it in the same process
(C4 / PTB / WikiText-2 perplexity, six zero-shot tasks with lm-eval). They need
GPUs and Hugging Face access to the gated LLaMA models (`huggingface-cli login`).
Calibration uses 128 C4 sequences (256 for LLaMA-3.1-8B / 3.2-3B) unless a job
says otherwise. All commands run from `src/pruning/` and write their CSVs there;
copy them into `data/` to redraw the figures with them.

| Data | Command | Models | GPU memory | Runtime |
|---|---|---|---|---|
| `data/zeroshot/<job>_<machine>/` (Figs. 10, 14, Table I) | `bash run_job.sh <job>` (job table in the script, naming in [`data/README.md`](data/README.md)) | OPT-6.7B, DeepSeek-R1-Distill-Qwen-7B, LLaMA-3.1-8B / 3.2-3B / 3.1-70B, OLMoE-1B-7B, Mixtral-8x7B | 16–24 GB for 7–8B models; 96 GB GPU + large host memory for LLaMA-3.1-70B and Mixtral | ~1 h per configuration for 7–8B models on an RTX A5000; ~1.7 h per configuration for 70B on a 96 GB GPU |
| `pruning/accuracy_*.csv`, `pruning/zeroshot_*.csv` | `MODEL=... SHARD=... SPARSITIES=... SCOPES=... bash run_accuracy.sh` | as above, plus BLOOM-7B1, Qwen2.5-7B, DeepSeek-R1-Distill-Llama-8B | as above | ~1 h per configuration (7–8B) |
| `pruning/pattern_ppl_*.csv` (Figs. 2, 9) | `MODEL=... bash run_pattern_compare.sh` | OPT-6.7B, LLaMA-3.1-8B, BLOOM-7B1 | 24 GB | ~1 h per configuration |
| `pruning/motivation_opt.csv` (Fig. 1) | `MODEL=facebook/opt-6.7b bash run_motivation.sh` | OPT-6.7B | 24 GB | ~1 h per configuration |
| `pruning/alloc_ppl_*.csv`, `layer_alloc_*` (Fig. 11a) | `MODEL=... bash run_alloc.sh` | OPT-6.7B, LLaMA-3.1-8B, BLOOM-7B1 | 24 GB | ~1 h per configuration |
| `pruning/kv_snapkv_*.csv` (Table II) | `MODEL=... bash run_kv.sh` | OPT-6.7B, LLaMA-3.1-8B, BLOOM-7B1 (FP16, unpruned) | 24 GB | not recorded (one FP16 model, 32 sequences) |
| `kv_long/` (Fig. 13b) | `bash run_kv_long.sh <tag> ...` (commands in the script) | LLaMA-3.1-8B on PG-19 (`emozilla/pg19-test`) | 24 GB at 2K, 96 GB at 32K | 0.6–2.5 h (2K), 2–3.5 h (32K) |
| `pruning/structured_ppl_canon.csv` | `python3 ../analysis/make_structured_views.py` (CPU) | – | – | seconds |

Notes:

- `run_job.sh <job>` reproduces the configuration of one directory under
  `data/zeroshot/`; a sparse job is compared with the dense job run on the same
  GPU, so run the dense reference (e.g. `mdenseopt`) on the same machine.
- Jobs whose results feed the block-size model (`m*`, `gr*`, `optg*`, `dsg*`)
  also write their block bitmaps (`MASK_DIR`, 65 MB per model at 32 B up to
  2 GB at 1 B). `python3 ../analysis/granularity_model.py <masks>/*.blockmask.npz --bitmap scaled --json <out>.json`
  turns them into the `data/granularity/` files (CPU, minutes).
- `data/pareto/pareto_join.csv` is produced by `src/analysis/join_pareto.py` from
  the per-point accuracy losses and the simulator sweep. The calibration-seed
  summary (`pareto_seeds_summary.csv`) and the MoE system results in
  `data/moe_system/` additionally depend on per-seed block bitmaps, decode-time
  MoE routes (`MOE_TRACE_OUT` in `llama.py`) and per-operator simulator costs
  (`src/simulator/measure_moe_operators.py`); they are provided as released
  results.
- Zero-shot scores vary slightly with GPU type and library versions; the
  recorded runs used PyTorch 2.7–2.11, Transformers 4.55–4.57 and lm-eval 0.4.12.

---

## Expected Results

Reference outputs of the AE scripts are in [`docs/figures/`](docs/figures).

| Figure 1 | Figure 2 |
|:---:|:---:|
| ![Figure 1](docs/figures/figure1_motivation.png) | ![Figure 2](docs/figures/figure2_pattern_compare.png) |
| **Figure 8** | **Figure 9** |
| ![Figure 8](docs/figures/figure8_pareto.png) | ![Figure 9](docs/figures/figure9_compression.png) |
| **Figure 10** | **Figure 13** |
| ![Figure 10](docs/figures/figure10_granularity.png) | ![Figure 13](docs/figures/figure13_window_kv.png) |
| **Figure 11 (a)** | **Figure 11 (b)** |
| ![Figure 11a](docs/figures/figure11a_alloc.png) | ![Figure 11b](docs/figures/figure11b_throughput.png) |
| **Figure 14** | |
| ![Figure 14](docs/figures/figure14_moe.png) | |

| Figure 12 (a) | Figure 12 (b) | Figure 12 (c) | Figure 12 (d) | Figure 12 (e) |
|:---:|:---:|:---:|:---:|:---:|
| ![12a](docs/figures/figure12a_throughput.png) | ![12b](docs/figures/figure12b_energy_savings.png) | ![12c](docs/figures/figure12c_energy_breakdown.png) | ![12d](docs/figures/figure12d_normalized_ppl.png) | ![12e](docs/figures/figure12e_bank_balancing.png) |

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{kim2027unipim,
  author    = {Kim, Seulki and Jang, Yewon and Jeon, Yunhyeong and Ryu, Kyeonghyeon and Kim, Daehoon},
  title     = {{UniPIM}: Hardware-Aligned Sparse {LLM} Inference for All-Bank Processing-in-Memory},
  booktitle = {IEEE International Symposium on High-Performance Computer Architecture (HPCA)},
  year      = {2027}
}
```

## Acknowledgements

The simulator is built on [LLMCompass](https://github.com/PrincetonUniversity/LLMCompass)
(Princeton University, BSD 3-Clause License, [`src/simulator/LICENSE`](src/simulator/LICENSE))
and [ScaleSim](https://github.com/scalesim-project/scale-sim-v2). The pruning code
extends [SparseGPT](https://github.com/IST-DASLab/sparsegpt) (IST Austria,
Apache License 2.0, [`src/pruning/LICENSE`](src/pruning/LICENSE)), and accuracy is
evaluated with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
Hardware evaluation uses [Yosys](https://github.com/YosysHQ/yosys),
[OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA) and the
[ASAP7](https://github.com/The-OpenROAD-Project/asap7) PDK.
