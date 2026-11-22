#!/bin/bash
# Synthesis + STA of the eight-bank UniPIM array (dense_stackpim_spmv_8bank) at
# each ELEMENTS value; writes data/synthesis/int8/dense_stackpim_<G>.out.
#   bash run_synth_sta.sh            # G = 32 (the array Table III and the simulator use)
#   GRANULARITIES="32 64" bash run_synth_sta.sh
set -e
cd "$(dirname "$0")"
YOSYS=${YOSYS:-yosys}; STA=${STA:-sta}   # tools on PATH unless overridden
OUT=../../../data/synthesis/int8
mkdir -p "$OUT"
GRANULARITIES=(${GRANULARITIES:-32})

run_task() {
    G=$1
    echo "Started synthesis and STA for ELEMENTS = ${G}"
    cat <<YS > synth_dense_stackpim_${G}.ys
read_verilog -sv dense_stackpim.v
hierarchy -check -top dense_stackpim_spmv_8bank -chparam ELEMENTS ${G}
proc; opt; fsm; opt; memory; techmap; opt;
dfflibmap -liberty ../libs/asap7.lib
abc -liberty ../libs/asap7.lib
opt
write_verilog -noattr synthesized_dense_stackpim_${G}.v
tee -o ${OUT}/dense_stackpim_${G}.out stat -liberty ../libs/asap7.lib
YS
    "$YOSYS" -q synth_dense_stackpim_${G}.ys > synth_${G}.log 2>&1
    cat <<TCL > sta_${G}.tcl
read_liberty ../libs/asap7.lib
read_verilog synthesized_dense_stackpim_${G}.v
link_design dense_stackpim_spmv_8bank
read_sdc ../config/constraints_940MHz.sdc
report_checks -path_delay max >> ${OUT}/dense_stackpim_${G}.out
report_power >> ${OUT}/dense_stackpim_${G}.out
TCL
    "$STA" -exit sta_${G}.tcl >> ${OUT}/dense_stackpim_${G}.out 2>&1
    rm synth_dense_stackpim_${G}.ys sta_${G}.tcl synth_${G}.log synthesized_dense_stackpim_${G}.v
    echo "Completed ELEMENTS = ${G}"
}

for G in "${GRANULARITIES[@]}"; do
    run_task "$G" &
done
wait
