#!/bin/bash
# Per-module synthesis + STA for the four UniPIM control modules.
#
# Each module is synthesized as its own top so that area, critical-path
# delay, and power are reported per module -- that is what Table III
# (area over the dense baseline, delay, leakage) needs.
# bitmap_ffo comes from the dense_stackpim run and is included here too so
# every row of both tables lands in one place.
#
#   bash run.sh          # all modules
#   bash run.sh unipim_dma
set -e
cd "$(dirname "$0")"
YOSYS=${YOSYS:-yosys}; STA=${STA:-sta}   # tools on PATH unless overridden
OUT=../../../data/synthesis/int8
mkdir -p "$OUT"

MODS=${@:-"bitmap_ffo unipim_window unipim_window_ctrl unipim_dma \
           unipim_kvtable unipim_compactor"}

for m in $MODS; do
    echo "===== $m ====="
    # bitmap_ffo is combinational: its constraint launches the inputs from the
    # clock so that the input-to-output path is timed
    if [ "$m" = "bitmap_ffo" ]; then SRC=../dense_stackpim/dense_stackpim.v
        SDC=../config/constraints_940MHz_inputs.sdc
    else SRC=unipim.v; SDC=../config/constraints_940MHz.sdc; fi

    cat > .synth_$m.ys <<YS
read_verilog -sv $SRC
hierarchy -check -top $m
proc
opt
fsm
opt
memory
techmap
opt
dfflibmap -liberty ../libs/asap7.lib
abc -liberty ../libs/asap7.lib
opt
write_verilog -noattr synthesized_$m.v
tee -o $OUT/$m.out stat -liberty ../libs/asap7.lib
YS

    cat > .sta_$m.tcl <<TCL
read_liberty ../libs/asap7.lib
read_verilog synthesized_$m.v
link_design $m
read_sdc $SDC
report_checks -path_delay max >> $OUT/$m.out
report_power >> $OUT/$m.out
TCL

    "$YOSYS" -s .synth_$m.ys
    "$STA" -exit .sta_$m.tcl
    rm -f .synth_$m.ys .sta_$m.tcl
done

echo
echo "===== summary ====="
for m in $MODS; do
    a=$(grep "Chip area for module" $OUT/$m.out | tail -1 | awk '{print $NF}')
    echo "$m  area=${a} um^2"
done
echo "now run:  python3 ../../ae/table3/make_hw_table.py"
