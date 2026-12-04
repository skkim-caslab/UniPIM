#!/bin/bash
# UniPIM artifact evaluation: regenerate Table III, Fig. 11(b) and Fig. 12(a-c)
# from the RTL and the simulator, then compare with the released results.
#
#   bash ae/run_all.sh                   # all steps (about 15-30 min on a laptop CPU)
#   bash ae/run_all.sh synthesis         # one or more steps:
#                                        #   prepare synthesis simulation figures compare
#
# Results: ae/out/summary.md, ae/out/figures/, ae/out/logs/
set -euo pipefail
source "$(dirname "$0")/scripts/common.sh"

STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(prepare synthesis simulation figures compare)

for s in "${STEPS[@]}"; do
    case "$s" in
        prepare)    bash "$AE/scripts/0_prepare.sh" ;;
        synthesis)  bash "$AE/scripts/1_synthesis.sh" ;;
        simulation) bash "$AE/scripts/2_simulation.sh" ;;
        figures)    bash "$AE/scripts/3_figures.sh" ;;
        compare)    $PYTHON "$AE/scripts/4_compare.py" ;;
        *) echo "unknown step '$s' (prepare synthesis simulation figures compare)"; exit 1 ;;
    esac
done
