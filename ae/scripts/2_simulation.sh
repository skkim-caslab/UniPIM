#!/bin/bash
# Step 2: decode-latency sweep of one OPT-6.7B decoder layer (1K-token context,
# batch 1, INT8) for 14 designs at 17 sparsities, using the per-operation PIM
# timing of the reports from step 1.
# Output: ae/out/work/data/simulator/throughput.csv (206 rows)
set -euo pipefail
source "$(dirname "$0")/common.sh"
need_work

for r in dense csr coo dense_stackpim_32 dense_stackpim_16; do
    [ -f "$WORK/data/synthesis/int8/$r.out" ] || {
        echo "missing $r.out; run step 1 first: bash ae/run_all.sh synthesis"; exit 1; }
done

csv="$WORK/data/simulator/throughput.csv"
rm -f "$csv"                       # measure_throughput.py resumes an existing file
say "simulation: $(echo $SIM_CONFIGS | wc -w) designs x $(echo $SIM_SPARSITIES | wc -w) sparsities"
start=$(date +%s)
(cd "$WORK/src/simulator" && \
    CONFIGS="$SIM_CONFIGS" SPARSITIES="$SIM_SPARSITIES" OUTFILE="$csv" \
    $PYTHON -u measure_throughput.py) > "$LOGS/simulation.log" 2>&1 || {
    echo "simulation failed; see $LOGS/simulation.log"; tail -20 "$LOGS/simulation.log"; exit 1; }

rows=$(( $(wc -l < "$csv") - 1 ))
say "simulation done in $(( $(date +%s) - start )) s: $rows rows in $csv"
