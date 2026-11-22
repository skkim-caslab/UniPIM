"""Figure 14 -- MoE decoding on the PIM device: OLMoE-1B-7B and Mixtral-8x7B.

(a) decode throughput normalized to DensePIM at the same batch, at batch 1, 4 and 16, for
    UniPIM-AB at 10 % and 25 % block sparsity inside the experts and attention, from the
    expert-major replay of measured routes with operator-level costs (moe_system.py).
(b) mean zero-shot drop from the dense W8A8 model of the same machine against decode speedup over
    DensePIM at batch 1, for AB pruning and for independent pruning behind the W = 8
    window (its padding measured on the experts' own bitmaps); circles OLMoE, triangles
    Mixtral.  A point is drawn only when its accuracy run, its timing and (independent)
    its measured padding all exist.

Routes: each model uses its pruned W8A8 models' own routes (moe_system.py --routes pruned,
*_pruned.csv) when that file exists, else the FP16 model's routes; the choice is printed.

Input : data/moe_system/moe_system[_mixtral][_pruned].csv
        data/zeroshot/{olm,mix}{dense,row,ab}_*/zeroshot_*.csv
Output: moe_system.png / .pdf
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import apply_style, COLORS, COL_BASE, COL_W, save_column_fig, panel_captions  # noqa: E402

apply_style(base=COL_BASE)
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import MOE_SYSTEM, ZEROSHOT  # noqa: E402
SYS = MOE_SYSTEM
DONE = ZEROSHOT
METRIC = {"boolq": "acc", "piqa": "acc", "winogrande": "acc", "arc_easy": "acc_norm", "arc_challenge": "acc_norm", "hellaswag": "acc_norm"}
# model -> (label, system csv stem, HF id, job prefix, marker)
MODELS = [("OLMoE", "moe_system", "allenai/OLMoE-1B-7B-0924", "olm", "o"),
          ("Mixtral", "moe_system_mixtral", "mistralai/Mixtral-8x7B-v0.1", "mix", "^")]
BARS = [("archab", 0.10, "UniPIM-AB 10%", "#8E9BBA"), ("archab", 0.25, "UniPIM-AB 25%", COLORS["block"])]
C_AB, C_IND = "#C76B08", "#25689E"


def zs_mean(model, job, s, scope):
    paths = glob.glob(os.path.join(DONE, f"{job}_*", "zeroshot_*.csv"))
    if not paths:
        return None
    got = {}
    for r in csv.DictReader(open(paths[0])):
        if r["model"] == model and abs(float(r["sparsity"]) - s) < 1e-9 and r["scope"] == scope:
            got[r["task"]] = 100.0 * float(r[METRIC[r["task"]]])
    return sum(got.values()) / len(got) if set(got) == set(METRIC) else None


def load_rows(stem):
    for suffix, routes in (("_pruned", "pruned W8A8"), ("", "FP16")):
        p = os.path.join(SYS, stem + suffix + ".csv")
        if os.path.exists(p):
            rows = list(csv.DictReader(open(p)))
            for r in rows:
                r["s"] = float(r["sparsity"]); r["B"] = int(r["bs"])
            return rows, routes
    return None, None


def main():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(COL_W, 3.9), gridspec_kw=dict(width_ratios=[1.3, 1.0]))
    tick = matplotlib.rcParams["xtick.labelsize"]
    batches = [1, 4, 16]
    width = 0.8 / len(BARS)

    # ---- (a) throughput over same-batch DensePIM, per model and batch ----------
    xt, xl, groups, x0 = [], [], [], 0.0
    data = {}
    for label, stem, hf, prefix, marker in MODELS:
        rows, routes = load_rows(stem)
        data[label] = rows
        if rows is None:
            print(f"[moe] {label}: no system rows yet -- left out")
            continue
        print(f"[moe] {label}: {routes} routes")
        xs = []
        for j, b in enumerate(batches):
            x = x0 + j
            for i, (cfg, s, blabel, colour) in enumerate(BARS):
                r = next((r for r in rows if r["config"] == cfg and abs(r["s"] - s) < 1e-9 and r["B"] == b), None)
                if r is None:
                    continue
                axA.bar(x + (i - (len(BARS) - 1) / 2) * width, float(r["speedup_vs_densepim"]), width * 0.92,
                        color=colour, edgecolor="black", linewidth=0.6, zorder=3)
            xt.append(x); xl.append(str(b)); xs.append(x)
        groups.append((np.mean(xs), label))
        x0 += len(batches) + 0.6
    axA.axhline(1.0, color="#9CA3AF", lw=0.9, ls=":", zorder=1)
    axA.set_xticks(xt)
    axA.set_xticklabels(xl)
    present = [m for m in MODELS if data.get(m[0]) is not None]
    if len(present) > 1:          # name each model's group of batches
        for xm, label in groups:
            axA.text(xm, -0.2, label, transform=axA.get_xaxis_transform(), ha="center", va="top", fontsize=tick)
    axA.set_xlabel("Batch size", labelpad=16 if len(present) > 1 else 4)
    axA.set_ylabel("Norm. Throughput")
    axA.set_ylim(0.8, 1.3)
    axA.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))   # three ticks, as the other panels
    axA.grid(axis="y", linestyle=":", alpha=0.5)
    axA.set_axisbelow(True)

    # ---- (b) accuracy loss against batch-1 speedup over DensePIM ----------------
    drawn = 0
    for label, stem, hf, prefix, marker in MODELS:
        rows = data.get(label)
        dense = zs_mean(hf, prefix + "dense", 0.0, "row")
        if rows is None or dense is None:
            continue
        for slabel, colour, ls, job, scope, cfg in (("AB", C_AB, "-", prefix + "ab", "count16", "archab"),
                                                    ("Ind", C_IND, "--", prefix + "row", "row", "archab_w8")):
            pts = []
            for s in (0.10, 0.15, 0.20, 0.25):
                acc = zs_mean(hf, job, s, scope)
                r = next((r for r in rows if r["config"] == cfg and abs(r["s"] - s) < 1e-9 and r["B"] == 1), None)
                if acc is None or r is None or "padding-unmeasured" in r["flags"]:
                    continue
                pts.append((dense - acc, float(r["speedup_vs_densepim"]), s))
            if not pts:
                continue
            drawn += 1
            pts.sort()
            front, best = [], -1.0
            for p in pts:
                if p[1] > best:
                    front.append(p); best = p[1]
            axB.plot([p[0] for p in front], [p[1] for p in front], ls, color=colour, lw=1.4, zorder=2)
            for p in pts:
                dom = p not in front
                axB.scatter([p[0]], [p[1]], s=46, marker=marker, facecolors="white" if dom else colour,
                            edgecolors=colour if dom else "black", linewidths=1.2 if dom else 0.5, zorder=3)
            print(f"[moe] {label} {slabel}: " + ", ".join(f"s={p[2]:.2f} loss {p[0]:.1f} x{p[1]:.3f}" for p in pts))
    if not drawn:
        axB.text(0.5, 0.5, "accuracy runs\nin progress", transform=axB.transAxes, ha="center", va="center",
                 fontsize=tick, color="#B91C1C")
    axB.axhline(1.0, color="#9CA3AF", lw=0.9, ls=":", zorder=1)
    axB.text(0.98, 0.997, "DensePIM", transform=axB.get_yaxis_transform(), ha="right", va="top",
             fontsize=tick * 0.62, color="#6B7280")
    axB.set_xlabel("Accuracy loss (pp)")
    axB.set_ylabel("Speedup (%)")
    axB.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    axB.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{(v - 1) * 100:.0f}"))
    axB.set_ylim(0.95, 1.32)
    axB.grid(False)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles_a = [Patch(facecolor=c, edgecolor="black", linewidth=0.6) for _, _, _, c in BARS]
    handles_b = [Line2D([], [], color=C_AB, ls="-", lw=1.4),
                 Line2D([], [], color=C_IND, ls="--", lw=1.4)]
    labels_b = ["AB", "Independent, $W{=}8$"]
    # at 6 pt each panel's key is one row above it, and (b)'s model markers sit in
    # its empty upper left, so the key band is one row high
    if len(present) > 1:
        axB.add_artist(axB.legend([Line2D([], [], color="#4B5563", marker=m, ls="", ms=6) for _, _, _, _, m in present],
                                  [m[0] for m in present], loc="upper left", frameon=False, fontsize=15.0,
                                  handlelength=0.8, handletextpad=0.3, labelspacing=0.15, borderaxespad=0.3))
    plt.tight_layout(rect=[0, 0.10, 1, 0.755])   # captions below, as Figs 1, 2 and 13; room for the 6 pt keys
    legend_style = dict(loc="lower center", bbox_to_anchor=(0.5, 1.03),
                        ncol=1, frameon=False, fontsize=16.7,  # legends print at 6.0 pt across the paper
                        handlelength=1.5, handletextpad=0.4, borderaxespad=0)
    axA.legend(handles_a, [b[2] for b in BARS], **dict(legend_style, ncol=2, columnspacing=1.0,
                                                       bbox_to_anchor=(0.42, 1.03), handlelength=1.2))
    axB.legend(handles_b, labels_b, **dict(legend_style, ncol=2, columnspacing=0.8,
                                           bbox_to_anchor=(0.50, 1.03), handlelength=1.2))
    panel_captions(fig, ((axA, "(a) Batch size\u2013throughput"), (axB, "(b) Accuracy\u2013throughput")), gap_pt=8, fontsize=24)
    save_column_fig(fig, "moe_system", out_dir=HERE)
    print("Saved: moe_system.pdf/.png", "(panel b: %d series)" % drawn)


if __name__ == "__main__":
    main()
