"""Figure 12(b, c) -- decode energy at a matched perplexity budget (OPT-6.7B)

Energy is the axis on which compression pays even where lockstep denies it the
time, so this figure exists to separate the two. Decode energy on a PIM system
is dominated by moving weight bytes out of the DRAM array, not by the MAC
logic, so the model is:

    E = E_bit * bits_read  +  P_dyn * t_useful  +  (P_leak + P_idle) * t_elapsed

  bits_read   what the format actually stores and therefore streams:
              (1-s) * metadata_overhead of the dense weight bits. Compressed
              blocks that were pruned are not stored, so they are never read --
              this term falls with sparsity even under naive lockstep, where
              the bank simply idles through those broadcast positions.
  t_useful    time the datapath actually switches: (1-s) * dense time, since a
              bank clocked through a broadcast position it pruned has no data
              to multiply.
  t_elapsed   simulated decode latency (throughput.csv). Leakage and the host
              accelerator idling beside the PIM run for all of it, and under
              naive lockstep that time does not fall with sparsity -- so the
              static term is where a design that wastes time wastes energy.

The datapath term is counted activity x per-operation energy by default
(--datapath activity): the synthesis reports' dynamic power was checked against
a 1.06 ps clock and is not comparable across modules.  --datapath sta uses the
report power instead.  Block formats stream 31 column reads per 30-block row
(the bitmap column).

P_dyn and P_leak come from the ASAP7 synthesis in src/verilog (OpenSTA
report_power, asap7.lib TT, the 940 MHz SDC), but the reports describe ONE
eight-bank RTL module at the synthesis clock, and the simulated system is
sixteen banks at 350 MHz. Two scalings are therefore applied before the numbers
can meet system-level power: instance count (x BANKS_SIM/BANKS_RTL) and, for
the dynamic term only, frequency (x F_SIM/F_SYNTH, since switching power is
proportional to f). Leakage takes the instance scaling alone. Without them the
per-module watts are not comparable to the NPU's measured wall power at all:
the dense datapath reads as 3.62 W where the system figure is 2.70 W.

The NPU reference streams the dense model over its own memory system and burns
its measured 7.2 W active power for the simulated decode. Absolute reductions
scale with E_BIT; the ordering among designs does not.

Input : data/simulator/throughput.csv, data/synthesis/int8/*.out,
        src/simulator/power/npu.out, and the PPL curves
        figure11/plot_throughput.py reads
Output: energy_a (saved vs the NPU) and energy_b (term breakdown)
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figure11"))
from style import (label_color, apply_style, COLORS, DATA, top_legend,
                        CLIP_LABEL_FONTSIZE, clipped_bar,
                        EVAL_W, EVAL_H, save_eval_panel, save_column_fig)
from plot_throughput import (DESIGNS, ORDER, load_ppl_curves,
                                  admissible_sparsity)

apply_style(base=17)
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import SIMULATOR, SYNTHESIS, NPU_POWER  # noqa: E402
LAT = os.path.join(SIMULATOR, "throughput.csv")
VDIR = os.path.join(SYNTHESIS, "int8")

# throughput-matched module counts, identical to plot_hw_overhead: a CSR module
# carries 12 MACs per bank against 6 baseline, COO 7 against 3.
SCALE = {"csr": 12 / 6.0, "coo": 7 / 3.0}

# RTL module vs simulated system (src/verilog/*/​*.v, config/constraints_940MHz.sdc,
# src/simulator/hardware_model/hw_modules.py)
BANKS_RTL, BANKS_SIM = 8, 16
F_SYNTH, F_SIM = 940e6, 350e6

# Per-bit DRAM access energy for near-bank PIM. Reported values span roughly
# 1.2-3.9 pJ/bit depending on the stack and what is counted; the default is the
# middle of that range and is exposed as --e-bit because the absolute reduction
# scales with it while the ordering does not.
E_BIT_DEFAULT = 2.5e-12

# GEMV weight bits per decode step, from the shape the sweep simulates
# (measure_throughput.py: DIM=4096, and the transformer block's six
# projections -- Q/K/V/W0 at DIM^2 and the two FFN layers at 4*DIM^2 each).
DIM = 4096
DENSE_WEIGHT_BITS = (4 * DIM * DIM + 2 * 4 * DIM * DIM) * 8
# KV bits read per decode step, the same on every design (the KV cache is not
# pruned): K and V of 2049 tokens -- simulate.py prices the step after a 1024-token
# prompt and 1024 output tokens -- INT8, all 32 heads
KV_TOKENS = 2049
KV_BITS = 2 * DIM * KV_TOKENS * 8

# stored bits per dense weight bit, metadata included (INT8, 12-bit index)
STORAGE = {
    "densepim":  lambda s: 1.0,
    "spacea":    lambda s: (1 - s) * (8 + 12) / 8.0,
    # a COO coordinate is ceil(log2 K) + ceil(log2 N) = 12 + 14 b on the
    # evaluated FFN layers, the widths Sec. III quotes
    "sparsepim": lambda s: (1 - s) * (8 + 12 + 14) / 8.0,
    # pSyncPIM stores plain COO (its Sec. V-C rejects bitmap and CSR/CSC),
    # but partitions the matrix into submatrices whose row and column
    # dimensions fit one 1 KB HBM2 memory row -- 1024 INT8 positions -- so
    # BOTH coordinates are submatrix-local and 10 bits wide instead of the
    # 12+14 bits a global coordinate needs. Two indices, not one: the sparse
    # vector queue carries (row, col, value) triples.
    "psyncpim":  lambda s: (1 - s) * (8 + 10 + 10) / 8.0,
    # block formats: a 1 KB row holds 30 payload blocks, one 32 B bitmap column
    # and the output-staging column; streaming a row reads the bitmap column with
    # the payload (31 column reads per 30 blocks), the staging column is written,
    # not streamed -- the same 31/30 the simulator charges (sw_matmul
    # BLOCK_ROW_READ_OVERHEAD). Capacity is the whole row, 8192/7680.
    "blockpim":  lambda s: (1 - s) * (31 / 30.0),
    "blockpim_nonab": lambda s: (1 - s) * (31 / 30.0),
    "archab_w2": lambda s: (1 - s) * (31 / 30.0),
    "archab_w4": lambda s: (1 - s) * (31 / 30.0),
    "archab":    lambda s: (1 - s) * (31 / 30.0),
}

# design -> (synthesis module, module scale)
MODULE = {
    "densepim":  ("dense", 1.0),
    "spacea":    ("csr", SCALE["csr"]),
    "sparsepim": ("coo", SCALE["coo"]),
    "psyncpim":  ("coo", SCALE["coo"]),
    "blockpim":  ("dense_stackpim_32", 1.0),
    "blockpim_nonab": ("dense_stackpim_32", 1.0),
    "archab_w2": ("dense_stackpim_32", 1.0),
    "archab_w4": ("dense_stackpim_32", 1.0),
    "archab":    ("dense_stackpim_32", 1.0),
}


# The UniPIM array's shared periphery (Table III): its leakage runs for the
# whole decode like the datapath's, so the static term carries it -- the window and KV table
# with their state as SRAM bit cells, the DMA path and the compactor (leakage_model.py), one
# set per eight-bank array like the datapath report.
from leakage_model import periphery_leak_w  # noqa: E402


def parse_synth(name):
    c = open(os.path.join(VDIR, f"{name}.out")).read()
    p = re.search(r"Total\s+[\d.eE+\-]+\s+[\d.eE+\-]+\s+([\d.eE+\-]+)\s+([\d.eE+\-]+)", c)
    return float(p.group(2)), float(p.group(1))      # (total, leakage) in W


def parse_npu():
    c = open(NPU_POWER).read()
    d = re.search(r"geekbench power mediano\s+([\d.]+)\s+watt", c)
    s = re.search(r"idle power mediano\s+([\d.]+)\s+watt", c)
    return float(d.group(1)), float(s.group(1))


def useful_fraction(design, sparsity):
    """Share of a dense decode's work this design actually performs."""
    return 1.0 if design == "densepim" else 1.0 - sparsity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=LAT)
    ap.add_argument("--model", default="facebook/opt-6.7b")
    ap.add_argument("--breakdown-budget", type=float, default=20.0,
                    help="budget the (c) stacked breakdown is drawn at")
    ap.add_argument("--budgets", default="16,18,20,25,30")
    ap.add_argument("--e-bit", type=float, default=E_BIT_DEFAULT,
                    help="DRAM access energy per bit (J); default 2.5e-12")
    ap.add_argument("--datapath", choices=["sta", "activity"], default="activity",
                    help="datapath term: 'sta' = synthesis-report power x useful time (the "
                         "reports were checked against a 1.06 ps clock and "
                         "are not comparable across modules), 'activity' = counted operations x "
                         "per-operation energy")
    ap.add_argument("--e-slot", type=float, default=1.5e-12, help="J per 32-lane INT8 dot-product slot (activity)")
    ap.add_argument("--e-word", type=float, default=5.0e-12, help="J per 32 B word delivered to one bank (activity)")
    ap.add_argument("--e-seg", type=float, default=0.6e-12, help="J per 32-bit bitmap segment read (activity)")
    ap.add_argument("--e-gather", type=float, default=5.0e-12, help="J per 32-element index decode + gather, CSR/COO (activity)")
    args = ap.parse_args()
    if not os.path.exists(args.csv):
        sys.exit(f"[energy] {args.csv} not found -- run measure_throughput.py")

    lat = pd.read_csv(args.csv)
    lat["latency"] = pd.to_numeric(lat["latency"], errors="coerce")
    lat["sparsity"] = pd.to_numeric(lat["sparsity"], errors="coerce")
    lat = lat.dropna(subset=["latency", "sparsity"])
    curves = load_ppl_curves(args.model)
    npu_dyn, npu_sta = parse_npu()

    npu_lat = float(lat[lat["config"] == "npu"]["latency"].iloc[0])
    # the NPU streams the dense model over its own memory system and burns its
    # measured wall power for the whole decode
    npu_e = args.e_bit * (DENSE_WEIGHT_BITS + KV_BITS) + npu_dyn * npu_lat
    dense_t = float(lat[lat["config"] == "densepim"]["latency"].iloc[0])

    TERMS = {}

    def energy_of(design, sparsity):
        g = lat[lat["config"] == design].sort_values("sparsity")
        if g.empty:
            return None
        t = (float(g["latency"].iloc[0]) if len(g) == 1 else
             float(np.interp(sparsity, g["sparsity"], g["latency"])))
        mod, mscale = MODULE[design]
        p_tot, p_leak = parse_synth(mod)
        if mod == "dense_stackpim_32":
            p_leak += periphery_leak_w()
        inst = mscale * BANKS_SIM / BANKS_RTL
        p_dyn = (p_tot - p_leak) * inst * (F_SIM / F_SYNTH)
        p_leak = p_leak * inst
        e_dram = args.e_bit * (DENSE_WEIGHT_BITS * STORAGE[design](sparsity) + KV_BITS)
        if args.datapath == "activity":
            # counted operations per decode step: one slot per retained
            # 32 B block (32 INT8 MACs + accumulate); one 32 B word delivered per
            # bank per 32 blocks of its tile; one bitmap segment per delivery for
            # the block designs; index formats gather once per 32 retained elements
            dense_blocks = DENSE_WEIGHT_BITS / 8 / 32
            slots = dense_blocks * useful_fraction(design, sparsity)
            if design in ("spacea", "sparsepim", "psyncpim"):
                e_logic = args.e_slot * slots + args.e_gather * slots
            else:
                deliveries = dense_blocks / 32
                segs = 0.0 if design == "densepim" else deliveries
                e_logic = args.e_slot * slots + args.e_word * deliveries + args.e_seg * segs
        else:
            e_logic = p_dyn * dense_t * useful_fraction(design, sparsity)
        e_static = (p_leak + npu_sta) * t
        TERMS[design] = (e_dram, e_logic, e_static)
        return e_dram + e_logic + e_static

    budgets = [float(b) for b in args.budgets.split(",")]
    bars = [c for c in ORDER if c not in ("npu", "sigma")]

    def sweep(ref):
        out = {}
        for c in bars:
            pat = DESIGNS[c][3]
            vals = []
            for b in budgets:
                sp = 0.0 if pat == "dense" else admissible_sparsity(curves[pat], b)
                e = energy_of(c, sp if sp is not None else 0.0)
                vals.append(100.0 * (1.0 - e / ref) if e is not None else 0.0)
            out[c] = vals
        return out

    dense_e = energy_of("densepim", 0.0)
    rows = sweep(npu_e)
    rows_pim = sweep(dense_e)

    # emitted as two standalone panels so the paper can place them beside the
    # matched-perplexity throughput panel in one wide figure
    figA, axA = plt.subplots(figsize=(EVAL_W, EVAL_H))
    figB, axB = plt.subplots(figsize=(EVAL_W, EVAL_H))
    width = 0.8 / len(bars)
    YLIM = {"a": (0, 108), "b": (-155, 45)}

    def draw(ax, values, ylo, yhi):
        """Draw a bar per budget, clipping any bar past the y-limits and
        printing its true value in white inside the bar."""
        for k, (xi, v) in enumerate(zip(x, values)):
            h = min(max(v, ylo), yhi)          # clip to the visible range
            ax.bar(xi, h, width * 0.92, color=colour, edgecolor="black",
                   linewidth=0.6, label=label if k == 0 else None, zorder=3)
            if v > yhi or v < ylo:
                cap = yhi if v > yhi else ylo
                va = "top" if v > yhi else "bottom"
                # beside the bar, in its own colour: the neighbouring bar is
                # on the other side of zero there, so the space is free
                ax.text(xi + width * 0.95,
                        cap - (yhi - ylo) * 0.02 * (1 if v > yhi else -1),
                        f"{v:.0f}", ha="left", va=va, rotation=90,
                        fontsize=CLIP_LABEL_FONTSIZE - 3, color=colour,
                        fontweight="bold", zorder=5)

    for i, c in enumerate(bars):
        label, colour = DESIGNS[c][0], DESIGNS[c][1]
        x = np.arange(len(budgets)) + (i - (len(bars) - 1) / 2) * width
        draw(axA, rows[c], *YLIM["a"])
        draw(axB, rows_pim[c], *YLIM["b"])

    # the subcaption in the paper names each panel, so no in-axes title here
    for ax, ylim in ((axA, YLIM["a"]), (axB, YLIM["b"])):
        ax.axhline(0.0, color="black", linewidth=1.0, zorder=2)
        ax.set_xticks(np.arange(len(budgets)))
        ax.set_xticklabels([f"{b:g}" for b in budgets])
        ax.set_xlabel("Perplexity budget", fontsize=12)
        ax.set_ylabel("Energy saved (%)", fontsize=12)
        ax.tick_params(labelsize=10)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(*ylim)

    # panel (b) of the paper is now the term breakdown below; the vs-DensePIM
    # view it replaces is still computed, and its numbers still print, because
    # the text quotes them -- it simply is not emitted as a figure any more
    save_eval_panel(figA, "energy_a")
    plt.close(figA)
    plt.close(figB)

    # ---- (c) where the energy goes -------------------------------------
    # The saved-percentage panels answer "how much", not "why". Stacking the
    # three terms at one budget shows that the window family differs in the
    # static term alone -- it reads the same bytes and switches the same MACs,
    # and only the time the array stays powered changes -- while non-all-bank
    # execution is static-dominated outright.
    figC, axC = plt.subplots(figsize=(EVAL_W, EVAL_H))
    bref = float(args.breakdown_budget)
    terms = {}
    for c in bars:
        pat = DESIGNS[c][3]
        sp = 0.0 if pat == "dense" else admissible_sparsity(curves[pat], bref)
        energy_of(c, sp if sp is not None else 0.0)
        terms[c] = TERMS[c]
    unit = sum(terms["densepim"])
    SEG = (("DRAM read", "#4B5563", ""),
           ("Datapath", COLORS["block"], ""),
           ("Static", "#C9CDD4", "///"))
    # the axis covers the tallest stack: nothing is clipped, so the one
    # static-dominated design is read off the same scale as the rest
    CYLIM = max(sum(v) for v in terms.values()) / unit * 1.06
    xs = np.arange(len(bars))
    for j, (name, col, hat) in enumerate(SEG):
        base = [min(sum(terms[c][:j]) / unit, CYLIM) for c in bars]
        # clip the stack, not each segment, so a clipped bar keeps its mix
        top = [min(b + terms[c][j] / unit, CYLIM) for b, c in zip(base, bars)]
        axC.bar(xs, [t - b for t, b in zip(top, base)], 0.62, bottom=base,
                color=col, edgecolor="black", linewidth=0.6, hatch=hat,
                label=name, zorder=3)
    for xi, c in zip(xs, bars):
        tot = sum(terms[c]) / unit
        if tot > CYLIM:
            axC.text(xi + 0.36, CYLIM * 0.97, f"{tot:.1f}", ha="left", va="top",
                     rotation=90, fontsize=CLIP_LABEL_FONTSIZE - 3,
                     color="black", fontweight="bold", zorder=5)
    axC.axhline(1.0, color="black", linestyle="--", linewidth=1.1, zorder=4)
    axC.set_xticks(xs)
    # the legend above the figure already carries the full design names, so
    # this panel uses the shortest label that still identifies each bar
    SHORT = {"densepim": "Dense", "spacea": "SpaceA", "sparsepim": "SparsePIM",
             "psyncpim": "pSyncPIM", "blockpim_nonab": "UniPIM",
             "blockpim": "w/o AB prun.", "archab_w2": "$W{=}2$",
             "archab": "UniPIM-AB"}
    axC.set_xticklabels([SHORT.get(c, DESIGNS[c][0]) for c in bars],
                        rotation=35, ha="right", fontsize=8.5)
    axC.set_ylabel("Norm. energy", fontsize=12)
    axC.tick_params(axis="x", pad=1)
    axC.set_ylim(0, CYLIM)
    axC.tick_params(axis="y", labelsize=10)
    axC.grid(axis="y", linestyle=":", alpha=0.5)
    axC.set_axisbelow(True)
    # The term key is emitted on its own (energy_legend) rather than placed
    # above these axes: carried inside, it eats the top of the panel and leaves
    # this plot box shorter than the two beside it in the row.
    handlesC, labelsC = axC.get_legend_handles_labels()
    save_eval_panel(figC, "energy_b")
    plt.close(figC)

    figCL = plt.figure(figsize=(EVAL_W, 0.8))
    figCL.legend(handlesC, labelsC, loc="center", ncol=2, frameon=False,
                 bbox_to_anchor=(0.55, 0.5), fontsize=10.9,  # legends print at 6.0 pt across the paper
                 handlelength=1.4, columnspacing=1.6, handletextpad=0.5)
    for ext in ("png", "pdf"):          # full canvas: one scale for every key of the row
        figCL.savefig(os.path.join(HERE, f"energy_legend.{ext}"), dpi=300)
    plt.close(figCL)

    print(f"\nenergy split at budget {bref:g}, normalized to DensePIM")
    print(f"{'design':<18}{'DRAM':>8}{'Datapath':>10}{'Static':>8}{'total':>8}")
    for c in bars:
        d, l, st = [v / unit for v in terms[c]]
        print(f"{DESIGNS[c][0][:17]:<18}{d:>8.2f}{l:>10.2f}{st:>8.2f}"
              f"{d+l+st:>8.2f}")

    print(f"E_bit = {args.e_bit*1e12:.2f} pJ/bit, dense weights "
          f"{DENSE_WEIGHT_BITS/8/1e6:.1f} MB per decode step")
    print(f"NPU reference: {npu_dyn:.1f} W + {npu_sta:.1f} W idle over "
          f"{npu_lat*1e3:.3f} ms -> {npu_e*1e3:.3f} mJ")
    for name, tbl in (("vs NPU", rows), ("vs DensePIM", rows_pim)):
        print(f"\n{name}")
        print(f"{'budget':>7}" + "".join(f"{DESIGNS[c][0][:12]:>14}" for c in tbl))
        for j, b in enumerate(budgets):
            print(f"{b:>7.0f}" + "".join(f"{tbl[c][j]:>13.1f}%" for c in tbl))
    print("Saved: energy_a/_b .png/.pdf")


if __name__ == "__main__":
    main()
