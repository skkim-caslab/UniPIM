#!/bin/bash
# Step 3: draw Fig. 11(b), Fig. 12(a-c) and Table III twice: from the data
# regenerated in steps 1-2 (reproduced/) and from the released data (released/).
# Output: ae/out/figures/{reproduced,released}/
set -euo pipefail
source "$(dirname "$0")/common.sh"
need_work

# source file in src/ae/  ->  name in ae/out/figures/
MAP="figure11/throughput_a:fig11b_throughput_vs_sparsity
figure11/sweep_legend:fig11b_legend
figure12/throughput_b:fig12a_throughput_at_ppl_budget
figure12/throughput_legend:fig12a_legend
figure12/energy_a:fig12b_energy_savings_vs_npu
figure12/energy_b:fig12c_energy_normalized_to_densepim
figure12/energy_legend:fig12bc_legend"

run_tree() {   # <tree> <label>
    local tree=$1 label=$2 dst="$OUT/figures/$2"
    say "figures ($label)"
    (cd "$tree/src/ae" && $PYTHON make_all.py $FIG_SCRIPTS) > "$LOGS/figures_$label.log" 2>&1 || {
        echo "figure scripts failed; see $LOGS/figures_$label.log"; tail -20 "$LOGS/figures_$label.log"; exit 1; }
    rm -rf "$dst" && mkdir -p "$dst"
    while IFS=: read -r src name; do
        for ext in png pdf; do
            cp "$tree/src/ae/$src.$ext" "$dst/$name.$ext"
        done
    done <<< "$MAP"
    cp "$tree/src/ae/table3/tab_hw.tex" "$dst/table3_hw.tex"
}

run_tree "$WORK" reproduced
run_tree "$RELEASED" released
say "figures done: $OUT/figures/"
