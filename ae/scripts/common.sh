# Paths shared by the AE scripts (sourced, not executed).
#
#   ROOT      repository root (UNIPIM_HOME)
#   OUT       ae/out, or AE_OUT if set
#   WORK      copy of the repository in which the data is regenerated
#   RELEASED  copy of the repository with the released data, for comparison
#   LOGS      logs of every step

AE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$(cd "$AE/.." && pwd)"
OUT="${AE_OUT:-$AE/out}"
WORK="$OUT/work"
RELEASED="$OUT/released"
LOGS="$OUT/logs"

# Yosys 0.53 for the array reports, Yosys 0.9 for the 16 B array and the UniPIM
# control modules (the versions behind the released reports; see src/verilog/README.md)
YOSYS="${YOSYS:-yosys}"
YOSYS09="${YOSYS09:-$YOSYS}"
STA="${STA:-sta}"
PYTHON="${PYTHON:-python3}"
export YOSYS YOSYS09 STA MPLBACKEND="${MPLBACKEND:-Agg}"

# Designs and sparsities of data/simulator/throughput.csv (14 designs x 17 sparsities)
SIM_CONFIGS="npu densepim sigma spacea sparsepim psyncpim blockpim_nonab blockpim archab_w2 archab_w4 archab_w8 archab archab16 archab16_w8"
SIM_SPARSITIES="0 0.01 0.025 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7"

# Figure and table scripts of the representative results
FIG_SCRIPTS="figure11/plot_throughput figure12/plot_energy table3/make_hw_table"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
say()   { echo "[$(stamp)] $*"; }
need_work() {
    [ -d "$WORK/src" ] || { echo "missing $WORK; run: bash ae/run_all.sh prepare"; exit 1; }
}
