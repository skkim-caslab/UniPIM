"""Leakage of UniPIM's added modules -- Table III and the energy model's static term.

Logic leakage is the ASAP7 synthesis's (data/synthesis/int8/<module>.out, OpenSTA
report_power).  Architectural state is costed as SRAM rather than as the
flip-flops this flow synthesizes it into: the flop-built
window leaks 1010 nW, most of it the 2,144 flops and the per-bank read
multiplexers an SRAM array replaces.

SRAM bit cell: ASAP7's SRAM-Vt devices leak less than 0.1 nA/um (Clark,
Vashishtha, Harris et al., "Design Flows and Collateral for the ASAP7 7nm FinFET
Predictive Process Design Kit"); a fin is 2 x 32 + 6.5 = 70.5 nm wide (fin
height 32 nm, thickness 6.5 nm); a 111 6T cell holding data has three off fins
with VDD across them -- one pull-down, one pull-up, and the access transistor on
the side of the stored 0 against its precharged bit line.  That bounds the cell
at 3 x 0.1 nA/um x 0.0705 um x 0.7 V = 14.8 pW per bit; array periphery
(decoders, sense amplifiers) is not included.

Control logic: the window's control-only build (unipim_window_ctrl).  The KV
table has no control-only build; its logic is scaled from the full build by the
logic share of its area (the depth sweep's intercept over the full table), an
approximation.  The FFO row is the eight-bank array's increase over DensePIM
(dense_stackpim_32 - dense), the same basis as its area.
"""
import os
import re

from paths import SYNTHESIS

OUT = os.path.join(SYNTHESIS, "int8")

IOFF_SRAM_A_PER_UM = 0.1e-9     # upper bound for ASAP7 SRAM-Vt
FIN_WEFF_UM = 2 * 0.032 + 0.0065
VDD = 0.7
OFF_FINS_PER_BIT = 3
SRAM_BIT_W = IOFF_SRAM_A_PER_UM * FIN_WEFF_UM * OFF_FINS_PER_BIT * VDD

WINDOW_BITS = 8 * 32 * 8        # W = 8 entries of one 32 B word
KV_ROWS, KV_ROW_BITS = 64, 12   # live count + append tail per DRAM row
KV_BITS = KV_ROWS * KV_ROW_BITS
KV_SWEEP = [("unipim_kvtable_R32", 32), ("unipim_kvtable_R64", 64), ("unipim_kvtable_R128", 128)]


def _read(mod):
    with open(os.path.join(OUT, f"{mod}.out")) as f:
        return f.read()


def total_leak_w(mod):
    """Leakage from report_power's Total line, W."""
    m = re.findall(r"^Total\s+\S+\s+\S+\s+(\S+)\s+\S+\s", _read(mod), re.M)
    return float(m[-1])


def group_leak_w(mod):
    """Leakage summed over the group rows, which keeps the sequential part's own digits."""
    rows = re.findall(r"^(?:Sequential|Combinational|Clock|Macro|Pad)\s+\S+\s+\S+\s+(\S+)", _read(mod), re.M)
    return sum(float(v) for v in rows)


def _area(mod, name):
    hits = re.findall(r"Chip area for module '\\?([\w$\\=]+)':\s*([\d.]+)", _read(mod))
    return next(float(v) for n, v in hits if n.endswith(name))


def kv_logic_share():
    """Logic share of the KV table's area: the depth sweep's intercept over the full build."""
    pts = [(r, _area(tag, "unipim_kvtable")) for tag, r in KV_SWEEP]
    n = len(pts)
    mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    return (my - slope * mx) / _area("unipim_kvtable", "unipim_kvtable")


def module_leak_w():
    """Leakage per Table III row (W), state as SRAM."""
    return {
        "ffo": group_leak_w("dense_stackpim_32") - group_leak_w("dense"),
        "window": total_leak_w("unipim_window_ctrl") + WINDOW_BITS * SRAM_BIT_W,
        "dma": total_leak_w("unipim_dma"),
        "kv": total_leak_w("unipim_kvtable") * kv_logic_share() + KV_BITS * SRAM_BIT_W,
        "compactor": total_leak_w("unipim_compactor"),
    }


def periphery_leak_w():
    """The shared periphery the datapath report (dense_stackpim_32) does not contain."""
    m = module_leak_w()
    return m["window"] + m["dma"] + m["kv"] + m["compactor"]


if __name__ == "__main__":
    print(f"SRAM bit cell bound: {SRAM_BIT_W * 1e12:.2f} pW/bit; KV logic share {kv_logic_share():.3f}")
    m = module_leak_w()
    for k, v in m.items():
        print(f"  {k:<10} {v * 1e9:8.1f} nW")
    dense = total_leak_w("dense")
    print(f"  DensePIM {dense * 1e9:.0f} nW, UniPIM {(dense + sum(m.values())) * 1e9:.0f} nW")
