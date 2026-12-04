#!/bin/bash
# Synthesize every module whose report the paper uses (ASAP7, 940 MHz SDC) and
# write the reports to data/synthesis/int8/:
#   dense.out, csr.out, coo.out              DensePIM / CSR / COO engines (simulator timing)
#   dense_stackpim_32.out                    eight-bank UniPIM array (Table III, simulator)
#   dense_stackpim_16.out                    paired 16-byte variant (simulator, archab16)
#   bitmap_ffo.out, unipim_*.out             UniPIM control modules (Table III)
#   unipim_window_W*.out, unipim_kvtable_R*  depth sweeps (Table III, flop-built state)
# Uses yosys / sta (OpenSTA) from PATH; override with YOSYS=/path/to/yosys STA=/path/to/sta.
# The released reports came from two Yosys versions, and each is rerun with its own:
#   YOSYS    Yosys 0.53   dense, csr, coo, dense_stackpim_32
#   YOSYS09  Yosys 0.9    dense_stackpim_16, bitmap_ffo, unipim_* (defaults to YOSYS)
# OpenSTA 2.7.0 reproduces their areas and arrival times (see README.md).
set -e
cd "$(dirname "$0")"
export YOSYS=${YOSYS:-yosys} STA=${STA:-sta}
YOSYS09=${YOSYS09:-$YOSYS}
command -v "$YOSYS" >/dev/null || { echo "yosys not found (set YOSYS=)"; exit 1; }
command -v "$YOSYS09" >/dev/null || { echo "yosys 0.9 not found (set YOSYS09=)"; exit 1; }
command -v "$STA" >/dev/null || { echo "OpenSTA not found (set STA=)"; exit 1; }
mkdir -p ../../data/synthesis/int8

for d in dense csr coo; do
    echo "===== $d ====="
    (cd "$d" && "$YOSYS" -q -s "synth_$d.ys" && "$STA" -exit sta.tcl)
done
bash dense_stackpim/run_synth_sta.sh            # dense_stackpim_32
YOSYS=$YOSYS09 bash unipim/run.sh               # bitmap_ffo + UniPIM control modules
YOSYS=$YOSYS09 bash unipim/sweep.sh             # window / KV-table depth sweeps
YOSYS=$YOSYS09 bash dense_stackpim16/run16.sh dense_stackpim_16
echo "reports in data/synthesis/int8/; next: python3 ../ae/table3/make_hw_table.py"
