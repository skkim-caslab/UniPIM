#!/bin/bash
# Step 0: make two copies of the repository under ae/out/.
#   released/  keeps the released data and redraws the paper's figures from it
#   work/      has the synthesis reports and the simulator sweep removed, so the
#              later steps regenerate them from the RTL and the simulator
# The repository itself is never modified.
set -euo pipefail
source "$(dirname "$0")/common.sh"

mkdir -p "$OUT" "$LOGS"
for dst in "$RELEASED" "$WORK"; do
    say "copying the repository to $dst"
    rm -rf "$dst"
    rsync -a --exclude /.git --exclude /ae "$ROOT/" "$dst/"
done

# Remove what the AE regenerates, so a failed step cannot fall back on released data
rm -f "$WORK"/data/synthesis/int8/*.out
rm -f "$WORK"/data/simulator/throughput.csv
rm -rf "$WORK"/src/simulator/logs "$WORK"/src/simulator/systolic_array_model/temp/*

{
    echo "date        : $(stamp)"
    echo "host        : $(uname -srm)"
    echo "cpu         : $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ //')"
    echo "cores       : $(nproc)"
    echo "python      : $($PYTHON --version 2>&1)"
    echo "yosys       : $("$YOSYS" -V 2>/dev/null || echo 'not found')"
    echo "yosys09     : $("$YOSYS09" -V 2>/dev/null || echo 'not found')"
    echo "opensta     : $(echo 'puts "[sta::version] ([sta::git_sha1])"; exit' | "$STA" -no_init -no_splash 2>/dev/null | tail -1 || echo 'not found')"
    $PYTHON - <<'EOF' 2>/dev/null || true
import importlib
for m in ("numpy", "pandas", "matplotlib", "torch", "scalesim"):
    try:
        v = getattr(importlib.import_module(m), "__version__", "installed")
    except Exception:
        v = "not found"
    print(f"{m:<12}: {v}")
EOF
} | tee "$LOGS/environment.txt"
say "prepare done"
