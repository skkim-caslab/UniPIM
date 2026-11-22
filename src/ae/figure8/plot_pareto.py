"""Figure 8 -- zero-shot accuracy loss against decode speedup over DensePIM, one
panel per model (OPT-6.7B, DeepSeek-R1-Distill-Qwen-7B, LLaMA-3.1-8B).

Every point is a measured accuracy joined to a simulated latency; nothing is
interpolated between points.  The four UniPIM configurations separate the gain
of AB pruning from that of the staging window: independent pruning without a
window (all-bank lockstep) and behind an eight-entry window (W = 8, corrected by
the padding measured on the model's own masks); AB pruning (count16); and AB+W,
eight-bank cohorts behind a two-entry window (count8).  Points without measured
padding, 16 B blocks and sparsities off the 1/2.5/10/15/20/25 % grid are not
drawn.  Where two or more calibration seeds exist, their mean and spread are
drawn instead of the single run.

Input : data/pareto/pareto_join.csv, data/pareto/pareto_seeds_summary.csv
Output: pareto.png / .pdf
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import apply_style, COLORS, COL_BASE, COL_W, save_column_fig  # noqa: E402
from paths import PARETO  # noqa: E402

apply_style(base=COL_BASE)
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(PARETO, "pareto_join.csv")
# Draw joint means only for complete accuracy/speedup pairs from two or more
# calibration seeds. Missing timing is not a zero-variance timing observation.
SEEDS = os.path.join(PARETO, "pareto_seeds_summary.csv")
FAMILY = {"llama16": "meta-llama/Llama-3.1-8B", "llama32": "meta-llama/Llama-3.1-8B",
          "dense8b": "meta-llama/Llama-3.1-8B"}
ORDER = [("facebook/opt-6.7b", "OPT-6.7B"), ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-7B"),
         ("meta-llama/Llama-3.1-8B", "LLaMA-3.1-8B")]
C_AB, C_IND, C_ABW, C_NOWIN = "#C76B08", "#25689E", "#C76B08", "#9CA3AF"
GRID = (0.01, 0.025, 0.10, 0.15, 0.20, 0.25)   # every panel and series is measured at these block sparsities


def usable_joint_summary(row):
    """Do not mix accuracy means with reused or missing seed-specific timings."""
    try:
        n = int(row["n"])
        return (n >= 2 and int(row["n_speedup"]) == n and not row["flags"]
                and bool(row["protocol_id"]) and int(row["protocol_groups"]) == 1
                and all(math.isfinite(float(row[k])) for k in
                        ("loss_mean", "loss_sd", "speedup_mean", "speedup_sd"))
                and float(row["loss_sd"]) >= 0 and float(row["speedup_sd"]) >= 0)
    except (KeyError, ValueError, TypeError):
        return False


def near(a, b, xspan, k=1.0):
    return abs(a["x"] - b["x"]) < 0.07 * k * xspan and abs(a["y"] - b["y"]) < 0.035 * k


def main():
    rows = list(csv.DictReader(open(CSV)))
    rows = [r for r in rows if any(abs(float(r["sparsity"]) - g) < 1e-9 for g in GRID)]
    for r in rows:
        r["model"] = FAMILY.get(r["model"], r["model"])
        r["x"] = float(r["loss_pp"]); r["y"] = float(r["speedup_vs_densepim"])
        r["gb"] = int(float(r["group_bytes"])); r["s"] = float(r["sparsity"])
        r["xerr"] = r["yerr"] = 0.0
    if os.path.exists(SEEDS):
        seeds = {(q["model"], q["scope"], round(float(q["sparsity"]), 4)): q for q in csv.DictReader(open(SEEDS))}
        # row_nowin and count8 exist only as seed summaries (no seed-0 join row)
        for (m, scope, s), q in seeds.items():
            if scope in ("row_nowin", "count8") and usable_joint_summary(q):
                rows.append(dict(model=m, scope=scope, group_bytes="32", flags="", gb=32, s=s,
                                 x=float(q["loss_mean"]), y=float(q["speedup_mean"]), xerr=0.0, yerr=0.0))
        for r in rows:
            q = seeds.get((r["model"], r["scope"], round(r["s"], 4)))
            if q and usable_joint_summary(q) and r["gb"] == 32:
                r["x"], r["y"] = float(q["loss_mean"]), float(q["speedup_mean"])
                r["xerr"], r["yerr"] = float(q["loss_sd"] or 0), float(q["speedup_sd"] or 0)
    # Retain all four measured series and their joint seed uncertainties.
    # Emphasize independent+window and AB; cohort AB uses open diamonds only.
    # all four run in all-bank mode; they differ in AB pruning (equal per-column counts) and the window
    SERIES = [("Independent", C_NOWIN, "v", ":",
               lambda r: r["scope"] == "row_nowin"),
              ("Independent, $W{=}8$", C_IND, "s", "-",
               lambda r: r["scope"] == "row" and r["gb"] == 32 and "missing" not in r["flags"]),
              ("AB", C_AB, "o", "-",
               lambda r: r["scope"] == "count16" and r["gb"] == 32),
              ("AB, $G{=}8$, $W{=}2$", C_ABW, "D", "--",
               lambda r: r["scope"] == "count8")]
    LABELLED = ("o", "s")      # annotate only 10% and 25% on the two primary series
    fig, axes = plt.subplots(1, 3, figsize=(COL_W, 250.072525 / 72))
    tick = matplotlib.rcParams["xtick.labelsize"]
    for ax, (m, short) in zip(axes, ORDER):
        pts = [r for r in rows if r["model"] == m]
        shown = []
        for label, color, marker, ls, keep in SERIES:
            sel = sorted([r for r in pts if keep(r)], key=lambda r: r["x"])
            if not sel:
                continue
            shown += sel
            # Connect every measured configuration; do not filter dominated points.
            ax.plot([r["x"] for r in sel], [r["y"] for r in sel], linestyle=ls, color=color,
                    lw=1.2 if marker in ("v", "D") else 2.2, zorder=2)
            # row_nowin repeats the row points' losses: their bars are drawn once, on the row series
            bars = [r for r in sel if (r["xerr"] > 0 or r["yerr"] > 0) and r["scope"] != "row_nowin"]
            if bars:
                ax.errorbar([r["x"] for r in bars], [r["y"] for r in bars],
                            xerr=[r["xerr"] for r in bars], yerr=[r["yerr"] for r in bars],
                            fmt="none", ecolor=color, elinewidth=0.7, capsize=1.4, capthick=0.7, alpha=0.65, zorder=2.5)
            ax.scatter([r["x"] for r in sel], [r["y"] for r in sel],
                       s=16 if marker == "v" else (44 if marker == "D" else 29), marker=marker,
                       facecolors="none" if marker == "D" else color,
                       edgecolors=color, linewidths=1.0, zorder=4 if marker == "D" else 3)
            # Only the two reference sparsities are annotated; all measurements remain.
            if marker in LABELLED:
                for r in sel:
                    if any(abs(r["s"] - v) < 1e-9 for v in (0.10, 0.25)):
                        ax.annotate(f"{r['s'] * 100:g}%", (r["x"], r["y"]),
                                    xytext=(-3, 8) if marker == "o" else ((-3, -13) if r["s"] == 0.25 else (3, -13)),
                                    textcoords="offset points", ha="right" if marker == "o" or r["s"] == 0.25 else "left",
                                    fontsize=tick * 0.90, color=color)
        ax.axhline(1.0, color="#9CA3AF", lw=0.9, ls=":", zorder=1)
        xmax = max([r["x"] for r in shown] + [6.0])
        # Keep the full loss s.d. visible even when a low-loss point crosses zero.
        xmin = min([-0.4] + [r["x"] - r["xerr"] - 0.1 for r in shown])
        ax.set_xlim(xmin, xmax * 1.1 + 0.8)
        ymax = max([r["y"] for r in shown] + [1.1])
        ax.set_ylim(0.94, 1.34)
        # the dotted zero line is DensePIM (the axis is speedup over it); its tag collided with
        # the sparsity labels once four series were drawn
        ax.set_title(short, fontsize=tick, pad=5)
        step = 4 if xmax <= 18 else 8      # labelled ticks: at most five per panel
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
        ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(step / 4))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))   # one-decimal ticks keep the axis label on the canvas
        # speedup over DensePIM shown as a percentage gain: 1.2x -> 20, DensePIM = 0
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{(v - 1) * 100:.0f}"))
        ax.tick_params(axis="y", labelleft=ax is axes[0])
        ax.grid(False)
    axes[0].set_ylabel("Speedup (%)")
    fig.text(0.53, 0.025, "Accuracy loss (pp)", ha="center", va="bottom")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=mk, ls=ls, lw=2.0, ms=5,
                markerfacecolor="none" if mk == "D" else c, markeredgecolor=c, markeredgewidth=1.0)
         for _, c, mk, ls, _ in SERIES]
    fig.legend(h, [lab for lab, *_ in SERIES], loc="upper center", ncol=2, frameon=False,   # one row is wider than the column
               bbox_to_anchor=(0.53, 1.01), handletextpad=0.4, columnspacing=1.3, handlelength=1.8,
               labelspacing=0.25, fontsize=tick * 6.5 / 7.2)  # legends print at 6.0 pt across the paper
    fig.subplots_adjust(top=0.70, bottom=0.23, wspace=0.14)
    save_column_fig(fig, "pareto", out_dir=HERE, height=250.072525 / 72, normalize=False)
    print("Saved: pareto.pdf/.png")


if __name__ == "__main__":
    main()
