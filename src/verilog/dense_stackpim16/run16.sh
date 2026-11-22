#!/bin/bash
# Synthesis + STA for the 16 B design point.  Same flow and
# constraints as the 32 B modules, so every number is a like-for-like delta:
#
#   dense_stackpim_16   the 8-bank array over 16 B blocks (pe16 + two-hit FFO)
#   bitmap_ffo16        the two-hit FFO alone, for the FFO+ctrl row
#   unipim_*_B64        control modules re-parameterized for 64 blocks per
#                       row (58 in the real format; power of two, as the 32 B
#                       flow used 32 for 30) and one more index bit
#
#   bash run16.sh            # everything
#   bash run16.sh bitmap_ffo16
set -e
cd "$(dirname "$0")"
YOSYS=${YOSYS:-yosys}; STA=${STA:-sta}   # tools on PATH unless overridden
OUT=../../../data/synthesis/int8
mkdir -p "$OUT"
LIB=../libs/asap7.lib
SDC=../config/constraints_940MHz.sdc

# TAGSUF=_r2 bash run16.sh dense_ref ...   re-synthesizes into <tag>_r2.out, so the
# run-to-run spread of the flattened tops can be measured instead of assumed
synth_sta () {   # synth_sta <tag> <src> <top> [chparam args...]
    local tag=$1${TAGSUF:-} src=$2 top=$3; shift 3
    local chp=""; [ $# -gt 0 ] && chp="chparam $* $top"
    cat > .s_$tag.ys <<YS
read_verilog -sv $src
$chp
hierarchy -check -top $top
proc; opt; fsm; opt; memory; techmap; opt
dfflibmap -liberty $LIB
abc -liberty $LIB
opt
write_verilog -noattr synthesized_$tag.v
tee -o $OUT/$tag.out stat -liberty $LIB
YS
    cat > .t_$tag.tcl <<TCL
read_liberty $LIB
read_verilog synthesized_$tag.v
link_design $top
read_sdc $SDC
report_checks -path_delay max >> $OUT/$tag.out
report_power >> $OUT/$tag.out
TCL
    echo "===== $tag ($top) ====="
    "$YOSYS" -q -s .s_$tag.ys > synth_$tag.log 2>&1
    "$STA" -exit .t_$tag.tcl >> $OUT/$tag.out 2>&1
    rm -f .s_$tag.ys .t_$tag.tcl synthesized_$tag.v
    printf "  area %s um^2   arrival %s ps   total %s W\n" \
        "$(grep 'Chip area for' $OUT/$tag.out | tail -1 | awk '{print $NF}')" \
        "$(grep -m1 'data arrival time' $OUT/$tag.out | awk '{print $1}')" \
        "$(grep '^Total' $OUT/$tag.out | tail -1 | awk '{print $5}')"
}

want=${@:-all}
has () { [ "$want" = all ] || [[ " $want " == *" $1 "* ]]; }

# cheap targets first, so a problem in the big top does not hide them
has bitmap_ffo16      && synth_sta bitmap_ffo16      dense_stackpim16.v bitmap_ffo16
has unipim_dma_B64    && synth_sta unipim_dma_B64    ../unipim/unipim.v unipim_dma \
                            -set BLOCKS_PER_ROW 64 -set IDX_WIDTH 6
has unipim_kvtable_B64 && synth_sta unipim_kvtable_B64 ../unipim/unipim.v unipim_kvtable \
                            -set BLOCKS_PER_ROW 64 -set CNT_WIDTH 7
has unipim_compactor_B64 && synth_sta unipim_compactor_B64 ../unipim/unipim.v unipim_compactor \
                            -set BLOCKS_PER_ROW 64 -set IDX_WIDTH 6
has unipim_window_ctrl_I13 && synth_sta unipim_window_ctrl_I13 ../unipim/unipim.v unipim_window_ctrl \
                            -set IDX_WIDTH 13
has dense_stackpim_16 && synth_sta dense_stackpim_16 dense_stackpim16.v dense_stackpim16_spmv_8bank
# like-for-like references, re-synthesized in this flow (the canonical
# 32 B reports may come from another OpenSTA build)
has bitmap_ffo32p        && synth_sta bitmap_ffo32p        dense_stackpim16.v bitmap_ffo32p
has bitmap_ffo_ref       && synth_sta bitmap_ffo_ref       ../dense_stackpim/dense_stackpim.v bitmap_ffo
has dense_stackpim_32_ref && synth_sta dense_stackpim_32_ref ../dense_stackpim/dense_stackpim.v dense_stackpim_spmv_8bank
has dense_ref             && synth_sta dense_ref             ../dense/dense.v                   dense_spmv_8bank
# whole-unit comparison: both PEs with an output register file and input stage
# (dense_stackpim_rf.v reads the FFOs from the two files before it)
RF_SRC="../dense_stackpim/dense_stackpim.v dense_stackpim16.v dense_stackpim_rf.v"
has dense_stackpim_32rf   && synth_sta dense_stackpim_32rf   "$RF_SRC" dense_stackpim_32rf_8bank
has dense_stackpim_16rf   && synth_sta dense_stackpim_16rf   "$RF_SRC" dense_stackpim_16rf_8bank
has dense_full            && synth_sta dense_full            "$RF_SRC" dense_full_8bank
echo "done -> $OUT/{dense_stackpim_16,bitmap_ffo16,unipim_*_B64,unipim_window_ctrl_I13}.out"
