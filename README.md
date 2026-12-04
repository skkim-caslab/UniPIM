# UniPIM: Hardware-Aligned Sparse LLM Inference for All-Bank Processing-in-Memory

[![Paper](https://img.shields.io/badge/HPCA-2027-blue)](https://caslab-yonsei.github.io/publications/hpca27-skim/)
<!-- Add once the DOI is assigned:
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FHPCA.2027.XXXXX-blue)](https://doi.org/10.1109/HPCA.2027.XXXXX)
-->

This repository contains the pruning code, simulator, RTL and figure scripts of **UniPIM** (HPCA 2027, to appear).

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
│   ├── pruning/       # AB / block pruning, W8A8, accuracy and KV evaluation (SparseGPT-based)
│   ├── simulator/     # LLMCompass-based NPU + all-bank PIM simulator
│   ├── verilog/       # UniPIM RTL, baseline PIM engines, Yosys/OpenSTA scripts
│   ├── analysis/      # CPU post-processing of raw runs into data/
│   └── ae/            # Figure and table scripts; make_all.py runs them all
├── data/
│   ├── pruning/       # Perplexity, zero-shot and KV results
│   ├── zeroshot/      # Zero-shot results, one directory per job
│   ├── pareto/        # Accuracy loss x simulated speedup
│   ├── granularity/   # Block-size execution model
│   ├── simulator/     # Decode-latency sweep
│   ├── kv_long/       # Long-context KV eviction
│   ├── moe_system/    # MoE decode throughput
│   └── synthesis/     # Synthesis reports
├── ae/                # Artifact evaluation: Docker image, run_all.sh, appendix
├── Dockerfile         # Simulator, figure scripts and synthesis tools
├── requirements.txt
└── CITATION.cff
```

Details: [`data/README.md`](data/README.md), [`src/pruning/README.md`](src/pruning/README.md), [`src/simulator/README.md`](src/simulator/README.md), [`src/verilog/README.md`](src/verilog/README.md).

## Getting Started

### Requirements

- Python 3.9+ and the packages in [`requirements.txt`](requirements.txt)
- Figures and tables: NumPy, pandas, Matplotlib (Times New Roman if installed, otherwise DejaVu Serif)
- Simulator: PyTorch (CPU is enough) and `scalesim==2.0.2`
- Pruning and accuracy (GPU): PyTorch with CUDA, Transformers 4.55–4.57, Datasets, Accelerate, `lm_eval==0.4.12`, safetensors
- Synthesis: Yosys and OpenSTA on `PATH` (or set `YOSYS=` / `STA=`); the ASAP7 library is in `src/verilog/libs/`
- Tool versions behind the released reports: Yosys 0.53 (array reports) and Yosys 0.9 (16-byte array and UniPIM control modules) with OpenSTA 2.7.0 (`data/synthesis/int8/`, see [`src/verilog/README.md`](src/verilog/README.md)); Yosys 0.9, OpenSTA 2.0.17 and Icarus Verilog 11 (block-size flow, `src/verilog/granularity/`)

### Setup

```bash
pip install -r requirements.txt && export UNIPIM_HOME=$(pwd)
# or use the Docker image (UNIPIM_HOME is /workspace/UniPIM inside the container)
docker build -t hpca2027_unipim_ae .
docker run -it --rm -v $(pwd):/workspace/UniPIM hpca2027_unipim_ae
```

The Docker image (Ubuntu 22.04) provides the Python packages for the simulator and figure scripts,
Icarus Verilog, Yosys 0.9 and the OpenSTA build dependencies. OpenSTA is not packaged for Ubuntu;
build it from source inside the container (see the [OpenSTA README](https://github.com/The-OpenROAD-Project/OpenSTA))
and put `sta` on `PATH`.
To match the released int8 reports, build Yosys 0.53 from source
(`git clone -b yosys-0.53 https://github.com/YosysHQ/yosys && cd yosys && make -j && make install`)
and run with `YOSYS=/usr/local/bin/yosys YOSYS09=/usr/bin/yosys`.

For artifact evaluation, [`ae/`](ae/README.md) provides a Docker image with all of these tools
built in and one script that regenerates Table III, Fig. 11(b) and Fig. 12(a-c) from the RTL and
the simulator and checks them against the released results.

## Reproducing the Paper Figures and Tables

The figures and tables are redrawn from the result data in `data/`; each script writes its output
(`<name>.png` / `<name>.pdf`, or `tab_*.tex` for tables) next to itself. Figs. 3–7 are design
diagrams and have no script.

| Figure / Table | Script | Data |
|---|---|---|
| Fig. 1 | `src/ae/figure1/plot_motivation.py` | `data/pruning/` |
| Fig. 2 | `src/ae/figure2/plot_pattern_compare.py` | `data/pruning/` |
| Fig. 8 | `src/ae/figure8/plot_pareto.py` | `data/pareto/` |
| Fig. 9 | `src/ae/figure9/plot_ppl_compression.py` | `data/pruning/` |
| Fig. 10 | `src/ae/figure10/plot_granularity.py` | `data/zeroshot/`, `data/granularity/`, `data/synthesis/` |
| Fig. 11(a) | `src/ae/figure11/plot_alloc.py` | `data/pruning/` |
| Fig. 11(b), Fig. 12(a) | `src/ae/figure11/plot_throughput.py` | `data/simulator/`, `data/pruning/` |
| Fig. 12(b, c) | `src/ae/figure12/plot_energy.py` | `data/simulator/`, `data/synthesis/`, `data/pruning/` |
| Fig. 12(d, e) | `src/ae/figure12/plot_ablation.py` | `data/pruning/` |
| Fig. 13 | `src/ae/figure13/plot_execkv.py` | `data/simulator/`, `data/kv_long/` |
| Fig. 14 | `src/ae/figure14/plot_moe_system.py` | `data/moe_system/`, `data/zeroshot/` |
| Table I | `src/ae/table1/make_zeroshot_table.py` | `data/zeroshot/`, `data/pruning/` |
| Table II | `src/ae/table2/make_kv_table.py` | `data/pruning/` |
| Table III | `src/ae/table3/make_hw_table.py` | `data/synthesis/int8/` |

`figure11/plot_throughput.py` also writes Fig. 12(a) into `figure12/`. The Table I inputs are
pinned by SHA-256 in `src/ae/table1/zeroshot_sources.json`.

```bash
cd $UNIPIM_HOME/src/ae
python3 make_all.py            # or one entry, e.g. python3 make_all.py figure12
```

## Regenerating the Data (optional)

### Hardware Synthesis

Synthesizes the UniPIM modules and the baseline engines with Yosys and analyzes them with OpenSTA
(ASAP7, 940 MHz constraint). The reports in `data/synthesis/int8/` are read by Table III, the
energy model of Fig. 12 and the simulator's per-operation timing. The released reports come from
Yosys 0.53 (dense, CSR, COO and 32-byte UniPIM arrays) and Yosys 0.9 (16-byte array and UniPIM
control modules); `run_all.sh` uses `YOSYS` and `YOSYS09` for them.

```bash
cd $UNIPIM_HOME/src/verilog
bash run_all.sh                # or: YOSYS=/path/to/yosys-0.53 YOSYS09=/path/to/yosys-0.9 STA=/path/to/sta bash run_all.sh
```

Runtime: a few minutes. The block-size slice of Fig. 10(e) has its own flow
(`src/verilog/granularity/run.sh`); see [`src/verilog/README.md`](src/verilog/README.md).

### Simulation

Produces `data/simulator/throughput.csv`: the decode latency of one OPT-6.7B-shaped decoder layer
(1K-token context, batch 1, INT8) for 14 designs at 17 sparsities. It reads the synthesis reports
for per-operation PIM timing.

```bash
cd $UNIPIM_HOME/src/simulator
CONFIGS="npu densepim sigma spacea sparsepim psyncpim blockpim_nonab blockpim archab_w2 archab_w4 archab_w8 archab archab16 archab16_w8" \
SPARSITIES="0 0.01 0.025 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7" \
OUTFILE=../../data/simulator/throughput_new.csv python3 -u measure_throughput.py
```

Runtime: about 6 minutes on a laptop CPU. Point a figure script at the new sweep with `--csv`
(e.g. `python3 figure11/plot_throughput.py --csv ../../data/simulator/throughput_new.csv`) or
replace `data/simulator/throughput.csv`.

### Pruning and Accuracy Evaluation

Each model is pruned with `src/pruning/` and evaluated in the same process (C4 / PTB / WikiText-2
perplexity, six lm-eval zero-shot tasks). Calibration uses 128 C4 sequences (256 for
LLaMA-3.1-8B / 3.2-3B) unless a job says otherwise. Run from `src/pruning/` after
`huggingface-cli login` (gated LLaMA models); the CSVs are written there, so copy them into
`data/` to redraw the figures.

| Data | Command | Models |
|---|---|---|
| `data/zeroshot/<job>_<machine>/` (Figs. 10, 14, Table I) | `bash run_job.sh <job>` | OPT-6.7B, DeepSeek-R1-Distill-Qwen-7B, LLaMA-3.1-8B / 3.2-3B / 3.1-70B, OLMoE-1B-7B, Mixtral-8x7B |
| `pruning/accuracy_*.csv`, `zeroshot_*.csv` | `MODEL=... SHARD=... SPARSITIES=... SCOPES=... bash run_accuracy.sh` | as above, plus BLOOM-7B1, Qwen2.5-7B, DeepSeek-R1-Distill-Llama-8B |
| `pruning/pattern_ppl_*.csv` (Figs. 2, 9) | `MODEL=... bash run_pattern_compare.sh` | OPT-6.7B, LLaMA-3.1-8B, BLOOM-7B1 |
| `pruning/motivation_opt.csv` (Fig. 1) | `MODEL=facebook/opt-6.7b bash run_motivation.sh` | OPT-6.7B |
| `pruning/alloc_ppl_*.csv`, `layer_alloc_*` (Fig. 11(a)) | `MODEL=... bash run_alloc.sh` | OPT-6.7B, LLaMA-3.1-8B, BLOOM-7B1 |
| `pruning/kv_snapkv_*.csv` (Table II) | `MODEL=... bash run_kv.sh` | OPT-6.7B, LLaMA-3.1-8B, BLOOM-7B1 (FP16, unpruned) |
| `kv_long/` (Fig. 13(b)) | `bash run_kv_long.sh <tag> ...` | LLaMA-3.1-8B on PG-19 (`emozilla/pg19-test`) |
| `pruning/structured_ppl_canon.csv` | `python3 ../analysis/make_structured_views.py` | CPU only |

```bash
cd $UNIPIM_HOME/src/pruning
CUDA_VISIBLE_DEVICES=0 bash run_job.sh mopt16
```

- GPU memory: 16–24 GB for 7–8B models; a 96 GB GPU and large host memory for LLaMA-3.1-70B and Mixtral; `run_kv_long.sh` needs 24 GB at 2K and 96 GB at 32K.
- Runtime: about 1 h per configuration for 7–8B models on an RTX A5000 and 1.7 h for 70B on a 96 GB GPU; `run_kv_long.sh` 0.6–2.5 h (2K) and 2–3.5 h (32K); `run_kv.sh` not recorded; `make_structured_views.py` seconds.
- Jobs and machine names are listed in `run_job.sh` and [`data/README.md`](data/README.md). A sparse job is compared with the dense job run on the same GPU, so run the dense reference (e.g. `mdenseopt`) on the same machine.
- Block-size jobs (`m*`, `gr*`, `optg*`, `dsg*`) also write block bitmaps (`MASK_DIR`, 65 MB per model at 32 B up to 2 GB at 1 B); `python3 ../analysis/granularity_model.py <masks>/*.blockmask.npz --bitmap scaled --json <out>.json` turns them into `data/granularity/` (CPU, minutes).
- `data/pareto/pareto_join.csv` is produced by `src/analysis/join_pareto.py`. The calibration-seed summary (`pareto_seeds_summary.csv`) and `data/moe_system/` also depend on per-seed bitmaps, MoE routes (`MOE_TRACE_OUT` in `llama.py`) and per-operator costs (`src/simulator/measure_moe_operators.py`); they are provided as released results.
- The recorded runs used PyTorch 2.7–2.11, Transformers 4.55–4.57 and lm-eval 0.4.12; zero-shot scores vary slightly with GPU type and library versions.

## Citation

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
