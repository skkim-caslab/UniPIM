#!/bin/bash
# Storage-vs-control split for the two modules whose area is dominated by
# state. Sweeping the depth separates the part that scales with capacity
# (flip-flops standing in for a compiled RAM this flow cannot instantiate)
# from the fixed control and read-port logic.
#
#   window   W = 2, 4, 8   (W x 32 B of broadcast operands, 8 read ports)
#   kvtable  NROW = 32, 64, 128  (live count + append tail per DRAM row)
set -e
cd "$(dirname "$0")"
YOSYS=${YOSYS:-yosys}; STA=${STA:-sta}   # tools on PATH unless overridden
OUT=../../../data/synthesis/int8

run () {   # run <tag> <top> <chparam args...>
    local tag=$1 top=$2; shift 2
    cat > .s.ys <<YS
read_verilog -sv unipim.v
chparam $@ $top
hierarchy -check -top $top
proc; opt; fsm; opt; memory; techmap; opt
dfflibmap -liberty ../libs/asap7.lib
abc -liberty ../libs/asap7.lib
opt
tee -o $OUT/$tag.out stat -liberty ../libs/asap7.lib
YS
    "$YOSYS" -s .s.ys > /dev/null
    rm -f .s.ys
    printf "%-24s %10s um^2\n" "$tag" \
        "$(grep "Chip area for module" $OUT/$tag.out | tail -1 | awk '{print $NF}')"
}

for w in 2 4 8; do
    p=1; [ $w -ge 4 ] && p=2; [ $w -ge 8 ] && p=3
    run "unipim_window_W$w" unipim_window -set WIN_DEPTH $w -set PTR_WIDTH $p
done
for r in 32 64 128; do
    b=5; [ $r -ge 64 ] && b=6; [ $r -ge 128 ] && b=7
    run "unipim_kvtable_R$r" unipim_kvtable -set NROW $r -set ROW_WIDTH $b
done
