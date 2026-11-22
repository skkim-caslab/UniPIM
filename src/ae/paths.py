"""Repository paths shared by the figure and table scripts.

Every script in src/ae/<figure or table>/ adds src/ae to sys.path and imports
the directories it reads from here, so the scripts run from any working
directory.
"""
import os

AE = os.path.dirname(os.path.abspath(__file__))           # src/ae
ROOT = os.path.abspath(os.path.join(AE, "..", ".."))      # repository root
DATA = os.path.join(ROOT, "data")

PRUNING = os.path.join(DATA, "pruning")          # perplexity / accuracy / zero-shot CSVs of the pruning runs
ZEROSHOT = os.path.join(DATA, "zeroshot")        # one directory per zero-shot job: <job>_<machine>/
PARETO = os.path.join(DATA, "pareto")            # joined accuracy x simulated-speedup points (Fig. 8)
GRANULARITY = os.path.join(DATA, "granularity")  # block-size execution model on the pruned bitmaps (Fig. 10)
SYNTHESIS = os.path.join(DATA, "synthesis")      # Yosys / OpenSTA reports
SIMULATOR = os.path.join(DATA, "simulator")      # decode-latency sweep of the PIM simulator
KV_LONG = os.path.join(DATA, "kv_long")          # long-context KV-cache eviction runs (Fig. 13b)
MOE_SYSTEM = os.path.join(DATA, "moe_system")    # MoE system model (Fig. 14)
NPU_POWER = os.path.join(ROOT, "src", "simulator", "power", "npu.out")


def fig_dir(name):
    """Output directory of another figure, e.g. fig_dir("figure12")."""
    return os.path.join(AE, name)
