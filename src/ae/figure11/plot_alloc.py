"""Figure 11(a) -- per-layer sparsity allocation at 30 % global block sparsity
(OPT-6.7B, W8A8) and the C4 perplexity each allocation reaches.

Policies spend the same number of blocks and differ only in how they spread
them across decoder layers:
  uniform     : every layer at the global sparsity.
  owl         : Outlier Weighed Layerwise sparsity [Yin et al., ICML'24].
  keepdense K : the K most sensitive layers stay dense, the rest absorb the
                budget.

Input : data/pruning/alloc_ppl_<shard>.csv
          model,datatype,wbits,abits,method,target,achieved,min_s,max_s,ndense,ppl
        data/pruning/layer_alloc_<shard>_<method>_<budget>.csv
          layer_idx,layer_type,n_blocks,sparsity
Output: alloc_ppl.png / .pdf
"""
import argparse
import glob
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import (apply_style, COLORS, top_legend, CLIP_LABEL_FONTSIZE,
                        clipped_bar, COL_BASE, sub_width, save_sub_fig)

apply_style(base=COL_BASE)
ALLOC_FRAC = 0.54         # alloc_ppl sits in a {subfigure}{0.54\linewidth};
                          # its two axes are the allocation and its perplexity
SUB_H = 2.75              # authored height shared by both Fig. 11 panels
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PRUNING as SPARSEGPT  # noqa: E402

STYLE = {
    "uniform": dict(color=COLORS["dense"],   marker="o", ls="--", label="Uniform"),
    "owl":     dict(color=COLORS["compute"], marker="s", ls="-.", label="OWL"),
    "global":  dict(color=COLORS["coo"],     marker="D", ls="-",
                    label="Global threshold"),
    "global-layer": dict(color=COLORS["block"], marker="v", ls="-",
                         label="Global threshold (norm.)"),
    "keepdense4": dict(color=COLORS["block"], marker="D", ls="-",
                       label="Keep 4 dense"),
    "keepdense8": dict(color="#9DB4CE", marker="D", ls="-",
                       label="Keep 8 dense"),
}
ORDER = ["uniform", "owl", "global", "global-layer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--model", default="facebook/opt-6.7b")
    ap.add_argument("--shard", default="opt")
    ap.add_argument("--profile-budget", default="0.3")
    args = ap.parse_args()

    paths = [args.csv] if args.csv else \
        sorted(glob.glob(os.path.join(SPARSEGPT, "alloc_ppl_*.csv"))) + \
        sorted(glob.glob(os.path.join(HERE, "alloc_ppl_*.csv")))
    frames = [pd.read_csv(p) for p in paths if p and os.path.exists(p)]
    if not frames:
        sys.exit("[alloc] no alloc_ppl_*.csv found -- run run_alloc.sh first.")
    df = pd.concat(frames, ignore_index=True)
    df = df[df["model"] == args.model].copy()
    df["ppl"] = pd.to_numeric(df["ppl"], errors="coerce")
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df = df.dropna(subset=["ppl", "target"])

    B = args.profile_budget

    # one file, two axes: the per-layer allocation each policy chose and the
    # perplexity it reaches, side by side so the assignment reads as the cause
    # of the bar beside it. The legend lives inside the allocation axis and
    # keys both.
    figB2, (axPr, axB2) = plt.subplots(
        1, 2, figsize=(sub_width(ALLOC_FRAC), SUB_H),
        gridspec_kw=dict(width_ratios=[1.30, 1.0]))
    # keep 8 is carried so the panel shows the exemption has an optimum
    BARS = [("uniform", "Uniform"), ("owl", "OWL"),
            ("keepdense4", "Keep 4"), ("keepdense8", "Keep 8")]

    # left: the allocation, drawn as steps because it is discrete per layer
    for m, lbl in BARS:
        p = os.path.join(SPARSEGPT, f"layer_alloc_{args.shard}_{m}_{B}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p).sort_values("layer_idx")
        axPr.plot(d["layer_idx"], d["sparsity"] * 100, ls=STYLE[m]["ls"],
                  color=STYLE[m]["color"], linewidth=2.0, label=lbl,
                  drawstyle="steps-mid", zorder=3)
    axPr.axhline(float(B) * 100, color="black", linestyle=":", linewidth=1.1,
                 zorder=2)
    axPr.set_xlabel("Layer")
    axPr.set_ylabel("Sparsity (%)")
    axPr.set_xlim(-0.5, 31.5)
    # headroom below the curves so the in-axis key clears the keep-dense
    # pulses that dive to zero on the left
    axPr.set_ylim(-16, 46)
    axPr.set_yticks([0, 20, 40])
    axPr.set_xticks([0, 15, 30])
    axPr.grid(True, linestyle=":", alpha=0.5)
    axPr.set_axisbelow(True)
    axPr.legend(frameon=False, fontsize=15.0, loc="lower right", ncol=1,  # keys inside a plot print at 5.4 pt, a little under the 6.0 pt of keys outside
                handlelength=1.4, labelspacing=0.2, borderaxespad=0.1,
                handletextpad=0.4)

    # right: what each allocation costs
    tgt = float(B)
    vals, labels, colours = [], [], []
    for m, lbl in BARS:
        g = df[(df["method"] == m) & (abs(df["target"] - tgt) < 1e-9)]
        if g.empty:
            continue
        vals.append(float(g["ppl"].iloc[0])); labels.append(lbl)
        colours.append(STYLE[m]["color"])
    if vals:
        x = range(len(vals))
        axB2.bar(x, vals, 0.68, color=colours, edgecolor="black",
                 linewidth=0.6, zorder=3)
        axB2.set_xticks(list(x))
        # four word-length categories across a quarter-column panel do not fit
        # horizontally at the shared type size, so they are rotated as in
        # Fig. 1
        axB2.set_xticklabels(labels, rotation=40, ha="right", fontsize=14)
        axB2.set_ylabel("Perplexity")
        axB2.set_ylim(0, max(vals) * 1.20)
        axB2.grid(axis="y", linestyle=":", alpha=0.5)
        axB2.set_axisbelow(True)
    figB2.tight_layout()
    save_sub_fig(figB2, "alloc_ppl", ALLOC_FRAC, level=True)

    hdr = f"{'budget':>8}" + "".join(f"{STYLE[m]['label']:>20}" for m in ORDER)
    print(hdr)
    for t in sorted(df["target"].unique()):
        row = f"{t*100:>7.0f}%"
        for m in ORDER:
            g = df[(df["method"] == m) & (df["target"] == t)]
            row += f"{g['ppl'].iloc[0]:>20,.2f}" if not g.empty else f"{'--':>20}"
        print(row)
    print("Saved: alloc_ppl.png/.pdf")


if __name__ == "__main__":
    main()
