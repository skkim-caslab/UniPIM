#!/usr/bin/env bash
# Area and timing of stream_pe_gran at every block size, in the flows of the
# 16 B study (src/verilog/dense_stackpim16/verified/run.sh and the delay-mapped
# re-run in data/synthesis/int8_sdcfix/verified_slice_remap): Yosys 0.9 + ASAP7,
# OpenSTA 2.0.17.
#   area   : abc -liberty (area-oriented), 940 MHz SDC (the 16 B study's)
#   delay  : abc -liberty -constr -D 2857 with the buffer/upsize script, 350 MHz SDC
# Neither is timing closure: an unpipelined slice reports its arrival time.
#   LIB=/abs/asap7.lib OUT=/new/report/dir [SIZES="32 16 8 4 2 1"] [JOBS=6] bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
YOSYS=${YOSYS:-yosys}; STA=${STA:-sta}   # tools on PATH unless overridden
: "${LIB:?Set LIB to an absolute ASAP7 liberty path}"
: "${OUT:?Set OUT to a new report directory}"
SIZES=${SIZES:-"32 16 8 4 2 1"}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
sha256sum stream_pe_gran.v check.py "$LIB" > "$OUT/inputs.sha256"
{ "$YOSYS" -V; "$STA" -version 2>&1; iverilog -V 2>&1 | head -1; } > "$OUT/tool_versions.txt" || true
python3 check.py --output "$OUT/tests" > "$OUT/tests.log" 2>&1
grep -c '^PASS' "$OUT/tests.log"
PORTS='seg_valid seg_mask* seg_word* seg_part* seg_last block_valid weights* drain_addr*'
for f in 940:1063.829787 350:2857.142857; do
 cat > "$OUT/c${f%%:*}.sdc" <<SDC
create_clock -name clk -period ${f##*:} [get_ports clk]
set data_inputs [get_ports {$PORTS}]
set_input_transition 10 \$data_inputs
set_input_delay -clock clk 0 \$data_inputs
set_false_path -from [get_ports rst_n]
set_output_delay -clock clk 0 [all_outputs]
set_load 1 [all_outputs]
SDC
done
printf 'set_driving_cell BUFx2_ASAP7_75t_SRAM\nset_load 1.0\n' > "$OUT/abc.constr"
echo 'strash; ifraig; scorr; dc2; dretime; strash; &get -n; &dch -f; &nf {D}; &put; buffer -c; upsize {D}; dnsize {D}; topo; stime -c; buffer -c; upsize {D}; dnsize {D}' > "$OUT/abc.script"
one() {
 b=$1 flow=$2
 tag=b${b}_$flow
 if [ "$flow" = area ]; then ABC="abc -liberty $LIB"; SDC=$OUT/c940.sdc
 else ABC="abc -liberty $LIB -constr $OUT/abc.constr -D 2857 -script $OUT/abc.script"; SDC=$OUT/c350.sdc; fi
 cat > "$OUT/$tag.ys" <<YS
read_verilog $(pwd)/stream_pe_gran.v
chparam -set BLOCK_BYTES $b stream_pe_gran
hierarchy -check -top stream_pe_gran
proc; opt; fsm; opt; memory; techmap; opt
dfflibmap -liberty $LIB
$ABC
opt
check
# Yosys 0.9 retains unused public temporaries such as pre/nn/kj. Their
# concatenated constant assignments are legal Verilog but OpenSTA 2.0.17
# cannot parse them. Remove only unused nets before exporting the netlist.
clean -purge
write_verilog -noattr $OUT/$tag.v
stat -liberty $LIB
YS
 "$YOSYS" -s "$OUT/$tag.ys" > "$OUT/$tag.synthesis.log" 2>&1
 cat > "$OUT/$tag.tcl" <<TCL
read_liberty $LIB
read_verilog $OUT/$tag.v
link_design stream_pe_gran
read_sdc $SDC
report_checks -path_delay max -path_group clk
TCL
 "$STA" -exit "$OUT/$tag.tcl" > "$OUT/$tag.sta.log" 2>&1
 if grep -Eq '^Error:' "$OUT/$tag.sta.log"; then echo "$tag: STA error"; return 1; fi
 echo "$tag $(grep 'Chip area' "$OUT/$tag.synthesis.log" | tail -1) $(grep 'data arrival time' "$OUT/$tag.sta.log" | head -1)"
}
export -f one; export LIB OUT YOSYS STA
for b in $SIZES; do for flow in area delay; do echo "$b $flow"; done; done \
 | xargs -P "${JOBS:-6}" -n 2 bash -c 'one "$0" "$1"'
python3 summarize.py "$OUT" > "$OUT/summary.json"
cat "$OUT/summary.json"
