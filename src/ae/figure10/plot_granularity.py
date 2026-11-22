"""Figure 10 -- what the block size buys and costs.

OPT-6.7B, DeepSeek-7B and LLaMA-3.1-8B at 1, 4, 8, 16 and 32 B blocks (INT8: 1 B is one
weight) at equal storage: each block size pruned independently (row) and under AB pruning
(count16) until its footprint matches the 32 B rows' at 10 % / 25 % (7.7 / 6.4 bits per
weight; 1 B 58.3 / 66.4 %, 4 B 25.4 / 38.2 %, 8 B 16.1 / 30.4 %, 16 B 11.5 / 26.4 %;
jobs m*).  One point uses BOS-led calibration: see OVERRIDE.
(a)-(c) mean zero-shot loss against the dense W8A8 model run on the same machine;
(d) speedup over DensePIM from granularity_model.py on each storage-matched run's own bitmaps
    (K = 32/b blocks per 32 B beat, one segment accepted per cycle, row switches
    hidden as in Fig. 8), and the dense model (all-ones bitmaps, its shapes);
(e) cost relative to 32 B: execution-slice area (stream_pe_gran, delay-mapped
    synthesis) and the pruning each block size needs for 32 B's 10 % footprint
    (7.7 b/w; its sparsity over 10 %).
(f) block-scoring aggregation (sum / mean / max) on a LLaMA-3.1-8B variant with a
    non-aligned FFN width (14320).
Only measured points are drawn.

Inputs: data/zeroshot/<job>_<machine>/zeroshot_*.csv
        data/granularity/scaled/*_scaled.json, data/granularity/matched/*.json
        data/synthesis/granularity/summary.json
Output: granularity.png / .pdf
"""
import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import apply_style, COLORS, COL_BASE, COL_W, save_column_fig  # noqa: E402

apply_style(base=COL_BASE)
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import ZEROSHOT, GRANULARITY, SYNTHESIS  # noqa: E402
DONE = ZEROSHOT
GRAN = os.path.join(GRANULARITY, "scaled")
SYN = os.path.join(SYNTHESIS, "granularity", "summary.json")
SIZES = [1, 4, 8, 16, 32]
MATCH = os.path.join(GRANULARITY, "matched")
DIAG = os.path.join(ZEROSHOT, "diagnostics")
# Storage-matched: each block size is pruned until its physical footprint (the scaled-bitmap
# row rule of (e)) equals the 32 B rows' at 10 % and 25 % -- 7.7 and 6.4 bits per weight.
LEVELS = {1: (0.583, 0.664), 4: (0.254, 0.382), 8: (0.161, 0.304), 16: (0.115, 0.264), 32: (0.10, 0.25)}
METRIC = {"boolq": "acc", "piqa": "acc", "winogrande": "acc", "arc_easy": "acc_norm",
          "arc_challenge": "acc_norm", "hellaswag": "acc_norm"}
C_AB, C_IND = COLORS["block"], COLORS["compute"]
# (label, scope, footprint level: 0 = 7.7, 1 = 6.4 bits per weight, colour, marker, line)
SERIES = [("AB ($-4\%$)", "count16", 0, C_AB, "o", "-"), ("AB ($-20\%$)", "count16", 1, C_AB, "s", "-"),
          ("Ind. ($-4\%$)", "row", 0, C_IND, "o", "--"), ("Ind. ($-20\%$)", "row", 1, C_IND, "s", "--")]


def zs(path, s, scope):
    got = {r["task"]: 100.0 * float(r[METRIC[r["task"]]]) for r in csv.DictReader(open(path))
           if abs(float(r["sparsity"]) - s) < 1e-9 and r["scope"] == scope}
    return sum(got.values()) / len(got) if set(got) == set(METRIC) else None


# per model and block size: (job, dense job of the same machine); 1-16 B are the storage-matched runs
# (m*, m*dense), 32 B the original 10 / 25 % sweep it is matched to
MODELS = [("OPT-6.7B", {1: ("mopt1m", "mdenseopt"), 4: ("mopt4", "mdenseopt"), 8: ("mopt8", "mdenseopt"),
                        16: ("mopt16", "mdenseopt"), 32: ("optg32", "denseopt")}),
          ("DeepSeek-7B", {1: ("mds1m", "mdsdense"), 4: ("mds4", "mdsdense"), 8: ("mds8", "mdsdense"),
                           16: ("mds16", "mdsdense"), 32: ("dsg32", "dsdense")}),
          ("LLaMA-3.1-8B", {1: ("mgr1m", "mgrdense"), 4: ("mgr4", "mgrdense"), 8: ("mgr8", "mgrdense"),
                            16: ("mgr16", "mgrdense"), 32: ("gr32", "grdense")})]

# OPT 4 B at 38.2 % count16 fails only on inputs that start with BOS, which every zero-shot request does and no
# calibration window of the standard protocol does (diagnostics/mopt4_bos: without BOS it equals row,
# 52.4 vs 52.5; with BOS-led calibration windows the BOS sensitivity is gone).  That point is the same cell
# re-pruned with BOS-led calibration windows (CALIB_BOS=1) on the machine that ran the cell and its dense
# reference (mdenseopt_gpu4); with the standard calibration it lost 16.9 points.
OVERRIDE = {("OPT-6.7B", 4, "count16", 1):
            os.path.join(DIAG, "mopt4_bos", "dmopt4calboszs_gpu4", "zeroshot_revp_dmopt4calboszs_n128_b4.csv")}


def one(pattern):
    hits = sorted(glob.glob(pattern))
    assert len(hits) <= 1, hits
    return hits[0] if hits else None


def losses(short, jobs):
    out = {}
    for b, (job, dense_job) in jobs.items():
        run = one(os.path.join(DONE, f"{job}_*", "zeroshot_*.csv"))
        if not run:
            continue
        host = os.path.basename(os.path.dirname(run))[len(job) + 1:]
        dense = one(os.path.join(DONE, f"{dense_job}_{host}", "zeroshot_*.csv"))
        d = zs(dense, 0.0, "row") if dense else None
        for _, scope, lvl, *_ in SERIES:
            a = zs(OVERRIDE.get((short, b, scope, lvl), run), LEVELS[b][lvl], scope)
            if a is not None and d is not None:
                out[(b, scope, lvl)] = d - a
    return out


def aggregation():
    """Block-score aggregation on the odd-dimension LLaMA (FFN 14320): loss of
    sum / mean / max against the dense run of the same host."""
    out = {}
    for agg in ("sum", "mean", "max"):
        runs = glob.glob(os.path.join(DONE, f"odd{agg}_*", "zeroshot_*.csv"))
        if not runs:
            continue
        host = os.path.basename(os.path.dirname(runs[0]))[len(f"odd{agg}_"):]
        dense = glob.glob(os.path.join(DONE, f"odddense_{host}", "zeroshot_*.csv"))
        d = zs(dense[0], 0.0, "row")
        out[agg] = [d - zs(runs[0], LEVELS[32][lvl], scope) for _, scope, lvl, *_ in SERIES]
    return out


def level_of(name, b):
    """0 / 1 from a bitmap archive name's sparsity tag (_s0583_, _s010_, ...)."""
    import re
    s = float("0." + re.search(r"_s0(\d+)_", name).group(1))
    return min((abs(s - v), i) for i, v in enumerate(LEVELS[b]))[1]


def model_sp(jobs):
    """{(b, scope, level): speedup}: granularity_model on each run's own bitmaps -- matched/<job>_<machine>.json
    for the storage-matched jobs, granularity/<job>_scaled.json for 32 B."""
    out = {}
    for b, (job, _) in jobs.items():
        p = one(os.path.join(MATCH, f"{job}_*.json")) or one(os.path.join(GRAN, f"{job}_scaled.json"))
        if not p:
            continue
        for name, r in json.load(open(p))["results"].items():
            scope = "count16" if "_count16_" in name else "row"
            out[(b, scope, level_of(name, b))] = r["speedup"]
    return out


def speed_all():
    """the speedup panel shows all three models: mean line, min-max bar, drawn only where every model has
    its bitmaps for that block size"""
    per = [model_sp(jobs) for _, jobs in MODELS]
    keys = set.intersection(*(set(p) for p in per))
    return {k: [p[k] for p in per] for k in keys}


def model():
    sp, rows, dense = {}, {}, {}
    for b in SIZES:
        p = os.path.join(GRAN, f"gr{b}_scaled.json")
        if not os.path.exists(p):
            continue
        for name, r in json.load(open(p))["results"].items():
            scope = "count16" if "_count16_" in name else "row"
            s = 0.10 if "_s010_" in name else 0.25
            sp[(b, scope, s)] = r["speedup"]
            rows[(b, scope, s)] = r["footprint_vs_dense"]
    p = os.path.join(GRAN, "dense_scaled.json")
    if os.path.exists(p):
        for name, r in json.load(open(p))["results"].items():
            dense[int(r["block_bytes"])] = r["speedup"]
    return sp, rows, dense


def main():
    sp, rows, dense = model()
    syn = json.load(open(SYN))["rows"]["delay"]
    agg = aggregation()
    # two rows of plot boxes, each the paper's 45.25 pt (normalize_axes_height
    # would squeeze both rows into one box height, so the layout is set in inches)
    from style import AXES_H_PT, LINEWIDTH_PT
    axh = AXES_H_PT * COL_W / LINEWIDTH_PT
    top_in, gap_in, bot_in = 1.30, 0.95, 1.05            # legend + titles; row-1 ticks; row-2 ticks + labels
    H = top_in + 2 * axh + gap_in + bot_in
    fig, axs = plt.subplots(2, 3, figsize=(COL_W, H))
    tick = matplotlib.rcParams["xtick.labelsize"]
    x = {b: i for i, b in enumerate(SIZES)}

    def series(ax, data, transform=lambda v: v):
        for label, scope, s, colour, marker, ls in SERIES:
            pts = [(x[b], transform(data[(b, scope, s)])) for b in SIZES if (b, scope, s) in data]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=colour, lw=1.4, zorder=2)
                ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=34, marker=marker, color=colour,
                           edgecolors="black", linewidths=0.5, zorder=3)

    def size_axis(ax):
        ax.set_xticks(range(len(SIZES)))
        ax.set_xticklabels([str(b) for b in SIZES])

    # (a)-(c) accuracy loss per model
    top = 0
    for ax, (short, jobs) in zip(axs[0], MODELS):
        data = losses(short, jobs)
        series(ax, data)
        top = max([top] + list(data.values()))
        ax.set_title(short, fontsize=tick, pad=4)
        size_axis(ax)
    for ax in axs[0]:
        ax.set_ylim(-1, top * 1.08 + 1)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))
    axs[0][0].set_ylabel("Accuracy loss (%)")

    # (d) speedup over DensePIM: mean of the three models, bars = min-max range
    axB = axs[1][0]
    allsp = speed_all()
    for label, scope, s, colour, marker, ls in SERIES:
        pts = [(x[b], allsp[(b, scope, s)]) for b in SIZES if (b, scope, s) in allsp]
        if not pts:
            continue
        mean = [(sum(v) / len(v) - 1) * 100 for _, v in pts]
        lo = [max(0.0, m - (min(v) - 1) * 100) for m, (_, v) in zip(mean, pts)]
        hi = [max(0.0, (max(v) - 1) * 100 - m) for m, (_, v) in zip(mean, pts)]
        xs = [p[0] for p in pts]
        axB.plot(xs, mean, ls, color=colour, lw=1.4, zorder=2)
        axB.errorbar(xs, mean, yerr=[lo, hi], fmt="none", ecolor=colour, elinewidth=0.9, capsize=2.0, zorder=2.5)
        axB.scatter(xs, mean, s=34, marker=marker, color=colour, edgecolors="black", linewidths=0.5, zorder=3)
    dpts = [(x[b], (dense[b] - 1) * 100) for b in SIZES if b in dense]
    if dpts:
        axB.plot([p[0] for p in dpts], [p[1] for p in dpts], ":", color="#111827", lw=1.4, zorder=2)
        axB.scatter([p[0] for p in dpts], [p[1] for p in dpts], s=34, marker="D", color="white",
                    edgecolors="#111827", linewidths=1.0, zorder=3)
    axB.axhline(0.0, color="#9CA3AF", lw=0.9, ls=":", zorder=1)
    axB.set_ylabel("Speedup (%)")
    axB.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(20))
    axB.set_ylim(-5, 70)                                   # storage-matched 4 B AB reaches +62 %
    size_axis(axB)

    # (e) cost relative to 32 B, log scale
    axC = axs[1][1]
    area = [(x[b], syn[str(b)]["area_vs_32B"]) for b in SIZES if str(b) in syn]
    axC.plot([p[0] for p in area], [p[1] for p in area], "-", color="#7C3AED", lw=1.4, zorder=2)
    axC.scatter([p[0] for p in area], [p[1] for p in area], s=34, marker="^", color="#7C3AED",
                edgecolors="black", linewidths=0.5, zorder=3)
    # pruning needed for equal storage: each block size's sparsity at the 7.7 b/w
    # footprint over 32 B's 10 % -- the metadata cost of small blocks in the terms of (a)-(d)
    st = [(x[b], LEVELS[b][0] / LEVELS[32][0]) for b in SIZES]
    axC.plot([p[0] for p in st], [p[1] for p in st], "--", color="#059669", lw=1.4, zorder=2)
    axC.scatter([p[0] for p in st], [p[1] for p in st], s=34, marker="v", color="#059669",
                edgecolors="black", linewidths=0.5, zorder=3)
    axC.set_yscale("log", base=2)
    axC.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 4, 8]))
    axC.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axC.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axC.set_ylim(0.8, 16)
    axC.set_ylabel(r"Cost vs 32 B ($\times$)")
    size_axis(axC)

    # (f) block-score aggregation on the odd-dimension model
    axD = axs[1][2]
    import numpy as np
    xs = np.arange(len(SERIES)); w = 0.27
    for i, (name, col) in enumerate((("sum", C_AB), ("mean", "#A5B4D6"), ("max", "#B45309"))):
        if name in agg:
            axD.bar(xs + (i - 1) * w, agg[name], w * 0.92, color=col, edgecolor="black", linewidth=0.5, zorder=3)
    axD.set_xticks(xs)
    axD.set_xticklabels(["AB\n10%", "AB\n25%", "Ind.\n10%", "Ind.\n25%"], fontsize=tick * 0.85)   # SERIES order
    axD.set_ylabel("Accuracy loss (%)")
    axD.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10))

    tags = "abcdef"
    for k, ax in enumerate([*axs[0], *axs[1]]):
        right = k == 4                                    # (e)'s curves start high at the left
        ax.text(0.96 if right else 0.04, 0.96, f"({tags[k]})", transform=ax.transAxes,
                ha="right" if right else "left", va="top", fontsize=tick, fontweight="bold")
        ax.grid(False)
    axs[0][1].set_xlabel("Block size (B)")
    axB.set_xlabel("Block size (B)"); axC.set_xlabel("Block size (B)")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=c, marker=mk, ls=ls, lw=1.4, ms=6, markeredgecolor="black", markeredgewidth=0.5)
         for _, _, _, c, mk, ls in SERIES]
    h += [Line2D([], [], color="#111827", marker="D", ls=":", lw=1.4, ms=6, markerfacecolor="white"),
          Line2D([], [], color="#7C3AED", marker="^", ls="-", lw=1.4, ms=6, markeredgecolor="black", markeredgewidth=0.5),
          Line2D([], [], color="#059669", marker="v", ls="--", lw=1.4, ms=6, markeredgecolor="black", markeredgewidth=0.5),
          Patch(facecolor=C_AB, edgecolor="black", linewidth=0.5), Patch(facecolor="#A5B4D6", edgecolor="black", linewidth=0.5),
          Patch(facecolor="#B45309", edgecolor="black", linewidth=0.5)]
    labels = [s[0] for s in SERIES] + ["Dense model", "Area", "Pruning", "Sum", "Mean", "Max"]
    fig.legend(h, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.53, 1.0),
               handletextpad=0.4, columnspacing=1.0, handlelength=1.8, fontsize=tick * 6.0 / 7.2)  # legends print at 6.0 pt across the paper
    fig.subplots_adjust(top=1 - top_in / H, bottom=bot_in / H, wspace=0.42, hspace=gap_in / axh)
    save_column_fig(fig, "granularity", out_dir=HERE, normalize=False)
    print("Saved: granularity.pdf/.png")
    for short, jobs in MODELS:
        print(short, {f"{b}B": {k[1][:3] + ("7.7" if k[2] == 0 else "6.4"): round(v, 2)
                                for k, v in losses(short, jobs).items() if k[0] == b} for b in SIZES})
    print("speedup", {f"{k[0]}B {k[1][:3]}{'7.7' if k[2] == 0 else '6.4'}": [round(x, 3) for x in v]
                      for k, v in sorted(speed_all().items())})
    print("BOS-led calibration points:", sorted(OVERRIDE))
    print("aggregation", {k: [round(v, 2) for v in vs] for k, vs in agg.items()})


if __name__ == "__main__":
    main()
