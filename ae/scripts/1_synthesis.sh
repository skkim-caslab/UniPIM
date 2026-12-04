#!/bin/bash
# Step 1: synthesize the UniPIM modules and the baseline PIM engines
# (Yosys + OpenSTA, ASAP7, 940 MHz constraint).
# Output: ae/out/work/data/synthesis/int8/*.out (17 reports), used by
# Table III, the energy model of Fig. 12 and the simulator's PIM timing.
set -euo pipefail
source "$(dirname "$0")/common.sh"
need_work

command -v "$YOSYS" >/dev/null || { echo "yosys not found (set YOSYS=)"; exit 1; }
command -v "$YOSYS09" >/dev/null || { echo "yosys 0.9 not found (set YOSYS09=)"; exit 1; }
command -v "$STA"   >/dev/null || { echo "OpenSTA not found (set STA=)"; exit 1; }

say "synthesis: $("$YOSYS" -V) / $("$YOSYS09" -V)"
start=$(date +%s)
(cd "$WORK/src/verilog" && bash run_all.sh) > "$LOGS/synthesis.log" 2>&1 || {
    echo "synthesis failed; see $LOGS/synthesis.log"; tail -20 "$LOGS/synthesis.log"; exit 1; }

n=$(ls "$WORK"/data/synthesis/int8/*.out 2>/dev/null | wc -l)
expected=$(ls "$RELEASED"/data/synthesis/int8/*.out | wc -l)
say "synthesis done in $(( $(date +%s) - start )) s: $n of $expected reports"
[ "$n" -ge "$expected" ] || { echo "missing synthesis reports"; exit 1; }
