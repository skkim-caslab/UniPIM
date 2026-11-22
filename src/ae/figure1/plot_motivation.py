"""Figure 1 -- quantization limits and the pruning lever on PIM (OPT-6.7B).

(a) Perplexity of each weight/activation precision.  Weights tolerate 4 bits,
    activations do not (W8A4 and W4A4 diverge), and W4A8 needs a
    mixed-precision multiplier that a fixed-function PIM MAC does not have, so
    a PIM datapath stays at W8A8 (50 % compression relative to FP16).
(b) From W8A8, further compression can only come from removing weights:
    32-byte block pruning trades perplexity for compression gradually.
(c) Input-broadcast demand under independent pruning: in a one-block-per-bank
    model a chunk is skipped only if all B banks prune it, so the broadcast
    fraction is 1 - s^B.

Input : data/pruning/motivation_opt.csv
        (model,precision,wbits,abits,pattern,sparsity,group_bytes,agg,ppl)
Output: motiv_combined.png / .pdf
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import (label_color, apply_style, COLORS, top_legend,
                        CLIP_LABEL_FONTSIZE, clipped_bar,
                        COL_W, COL_BASE, save_column_fig, panel_captions)

apply_style(base=COL_BASE)
ANNOT = 15                      # values printed on clipped bars / markers
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PRUNING  # noqa: E402

# fraction of input chunks some bank needs, panel (c)
SPARSITY = np.linspace(0.0, 0.40, 200)
BANKS = [2, 4, 8]                       # B=16 lies under B=8 and is dropped

BITMAP = 1 + 1 / 256.0          # 1 bit per 32-byte block


def compression(wbits, sparsity, pattern):
    """Stored bits per weight relative to the FP16 dense model, as a percent."""
    r = (wbits / 16.0) * (1 - sparsity) * (BITMAP if pattern == "block" else 1.0)
    return 100 * (1 - r)


def load(path):
    if path and os.path.exists(path):
        return pd.read_csv(path)
    cands = sorted(glob.glob(os.path.join(PRUNING, "motivation_*.csv"))) + \
            sorted(glob.glob(os.path.join(HERE, "motivation_*.csv")))
    frames = [pd.read_csv(p) for p in cands]
    if not frames:
        sys.exit("[motivation] no motivation_*.csv found")
    return pd.concat(frames, ignore_index=True)


def draw_ab(axA, axB, df, base):
    """Panels (a) and (b), shared by the standalone figure and the combined one."""
    # ---- (a) precision feasibility -----------------------------------------
    # linear axis capped at CAP_A: the collapsed configurations are drawn as
    # clipped bars with their true value printed above the cap.
    CAP_A = 20.0
    combos = [(16, 16), (8, 8), (4, 8), (8, 4), (4, 4)]
    labels, vals, colors = [], [], []
    for w, a in combos:
        row = df[(df.wbits == w) & (df.abits == a) & (df.pattern == "dense")]
        if row.empty:
            continue
        labels.append(f"W{w}A{a}")
        vals.append(float(row["ppl"].iloc[0]))
        if a <= 4:                       # activation collapse
            colors.append(COLORS["coo"])
        elif w != a:                     # needs a mixed-precision MAC
            colors.append(COLORS["compute"])
        else:                            # PIM-executable
            colors.append(COLORS["block"])

    xs = range(len(labels))
    for i, (v, c) in enumerate(zip(vals, colors)):
        h = min(v, CAP_A)
        axA.bar(i, h, 0.66, color=c, edgecolor="#333333", linewidth=0.5, zorder=3)
        if v > CAP_A:                    # clipped: print the true value, black
            exp = int(f"{v:.0e}".split("e")[1])
            mant = v / 10 ** exp
            axA.text(i, CAP_A * 0.9, f"{mant:.1f}$\\times$10$^{exp}$",
                     ha="center", va="top", rotation=90,
                     fontsize=ANNOT, color="white",
                     fontweight="bold", zorder=4)
    axA.axhline(base, color="#888888", linestyle=(0, (4, 2.5)), linewidth=1.1, zorder=2)
    axA.set_ylim(0, CAP_A)
    axA.set_xticks(list(xs))
    # five 5-6 character configs across one panel: horizontal at the tick font
    # would collide, so they are rotated as in hw_overhead (fig3)
    axA.set_xticklabels(labels, rotation=28, ha="right", fontsize=15)
    axA.set_ylabel("Perplexity")
    axA.grid(axis="y", zorder=0)
    axA.set_axisbelow(True)
    # the panel captions are drawn separately (panel_captions), so the axis
    # name of (b) can sit against its own axis; (a)'s categories need none

    # ---- (b) the remaining lever -------------------------------------------
    # linear axis; our block curve is never shown past PPL 100 (that regime is
    # out of scope), while the reference precisions may exceed the cap and are
    # drawn clipped with their value printed at the top edge.
    CAP_B = 45.0
    blk = df[(df.pattern == "block") & (df.ppl <= 100.0)].sort_values("sparsity")
    xs_b = [compression(8, 0.0, "dense")] + \
           [compression(8, s, "block") for s in blk["sparsity"]]
    ys_b = [float(df[(df.wbits == 8) & (df.abits == 8) &
                     (df.pattern == "dense")]["ppl"].iloc[0])] + \
           list(blk["ppl"])
    axB.plot(xs_b, ys_b, "-o", color=COLORS["block"], markersize=4,
             markeredgecolor="#333333", markeredgewidth=0.5, linewidth=2.2,
             label="W8A8 + pruning", zorder=3)
    # quantization-only reference points
    axB.scatter([0], [base], marker="s", s=40, color=COLORS["dense"],
                edgecolor="#333333", zorder=4, label="W16A16")
    axB.scatter([xs_b[0]], [ys_b[0]], marker="D", s=40, color=COLORS["dense"],
                edgecolor="#333333", zorder=4, label="W8A8")
    # the precisions quantization cannot reach: W4A8 (mixed-precision MAC) at
    # its true value, W8A4 / W4A4 clipped at the top edge with a black label.
    for (w, a), mk in (((4, 8), "^"), ((8, 4), "X"), ((4, 4), "P")):
        r = df[(df.wbits == w) & (df.abits == a) & (df.pattern == "dense")]
        if r.empty:
            continue
        v = float(r["ppl"].iloc[0])
        x = compression(w, 0.0, "dense")
        if v <= CAP_B:
            axB.scatter([x], [v], marker=mk, s=40, color=COLORS["compute"],
                        edgecolor="#333333", zorder=4,
                        label=f"W{w}A{a}")
        else:                            # collapsed: marker at cap, black value
            exp = int(f"{v:.0e}".split("e")[1])
            mant = v / 10 ** exp
            axB.scatter([x], [CAP_B], marker=mk, s=40, color=COLORS["coo"],
                        edgecolor="#333333", zorder=4, clip_on=False,
                        label=f"W{w}A{a}")
            # below the marker: the band above the cap is where the value
            # collided with the curve and the axis top
            axB.text(x, CAP_B * 0.94, f"{mant:.1f}$\\times$10$^{exp}$",
                     ha="center", va="top", rotation=0,
                     fontsize=ANNOT - 1, color="black",
                      zorder=5)
    axB.axvline(xs_b[0], color="#888888", linestyle=(0, (4, 2.5)), linewidth=1.1, zorder=2)
    axB.set_xlim(-2, 84)
    axB.set_ylim(0, CAP_B * 1.16)
    axB.set_yticks([0, 25, 50])
    axB.set_xlabel("Compression ratio (%)")
    axB.set_ylabel("Perplexity")
    axB.grid(True)
    axB.set_axisbelow(True)

    return combos, blk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--model", default="facebook/opt-6.7b")
    args = ap.parse_args()

    df = load(args.csv)
    df = df[df["model"] == args.model].copy()
    df["ppl"] = pd.to_numeric(df["ppl"], errors="coerce")
    df = df.dropna(subset=["ppl"])
    base = float(df[(df.wbits == 16) & (df.abits == 16)]["ppl"].iloc[0])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(COL_W, 3.7),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})

    combos, blk = draw_ab(axA, axB, df, base)

    # legend belongs to (b) only: place it inside, 3 rows x 2 cols, in the
    # empty upper-left where no data sits
    handles, labels_b = axB.get_legend_handles_labels()
    axB.legend(handles, labels_b, loc="upper left", ncol=1, frameon=False,
               fontsize=13, handlelength=1.1, columnspacing=0.8,
               labelspacing=0.2, handletextpad=0.4)
    plt.tight_layout(rect=[0, 0.13, 1, 1])      # reserve the caption band
    panel_captions(fig, ((axA, "(a) Quantization"),
                         (axB, "(b) Pruning at W8A8")))
    plt.close(fig)            # (a) and (b) are redrawn in the combined figure below

    print(f"{'config':<22}{'compression':>12}{'PPL':>12}")
    for w, a in combos:
        r = df[(df.wbits == w) & (df.abits == a) & (df.pattern == "dense")]
        if not r.empty:
            print(f"{'W'+str(w)+'A'+str(a):<22}{compression(w,0,'dense'):>11.1f}%"
                  f"{float(r['ppl'].iloc[0]):>12,.2f}")
    for _, r in blk.iterrows():
        lbl = f"W8A8 + {int(r['sparsity']*100)}% block"
        print(f"{lbl:<22}{compression(8, r['sparsity'], 'block'):>11.1f}%"
              f"{r['ppl']:>12,.2f}")
    combined(df, base)


def combined(df, base):
    """quant_limit (a, b) and the broadcast-demand model of Fig. 1(c) (c) in one
    column figure: three narrower panels, keys above them."""
    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(COL_W, 3.9),
                                        gridspec_kw={"width_ratios": [1.0, 1.0, 1.0]})
    draw_ab(axA, axB, df, base)
    axA.set_xticklabels(axA.get_xticklabels(), rotation=40, ha="right", fontsize=12)
    for t in axA.texts:
        t.set_fontsize(11)
    for t in axB.texts:
        t.set_fontsize(10)
    axB.set_xticks([0, 25, 50, 75])
    # (c) broadcast demand under independent pruning (plot_union's model)
    axC.plot(SPARSITY * 100, 1 - SPARSITY, linestyle="--", color="#111827", linewidth=2.0,
             label="Per bank", zorder=5)
    shades = {2: "#B7C6DE", 4: "#7F97BE", 8: COLORS["block"]}
    for B in BANKS:
        axC.plot(SPARSITY * 100, 1 - SPARSITY ** B, color=shades[B], linewidth=2.2, zorder=3,
                 label=f"$B{{=}}{B}$")
    axC.axhline(1.0, color="black", linewidth=0.9, zorder=2)
    axC.set_xlim(0, 40); axC.set_ylim(0.58, 1.06); axC.set_yticks([0.6, 0.8, 1.0])
    axC.set_xlabel("Weight sparsity (%)")
    axC.set_ylabel("Input chunks", labelpad=2)
    axC.grid(True, linestyle=":", alpha=0.5); axC.set_axisbelow(True)
    # keys above their panels
    hb, lb = axB.get_legend_handles_labels()
    hc, lc = axC.get_legend_handles_labels()
    plt.tight_layout(rect=[0, 0.13, 1, 0.80], w_pad=0.6)
    # at 6 pt, (b)'s six keys go in three columns (two rows, like (c)'s) and lean left over (a)'s
    # empty top, so the key band keeps its height and clears (c)'s key
    for ax, h, l, nc, dx in ((axB, hb, lb, 3, -0.035), (axC, hc, lc, 2, 0.0)):
        p = ax.get_position()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5 * (p.x0 + p.x1) + dx, p.y1 + 0.01), ncol=nc,
                   frameon=False, fontsize=16.7, handlelength=1.3, columnspacing=0.6,  # legends print at 6.0 pt across the paper
                   labelspacing=0.15, handletextpad=0.3)
    panel_captions(fig, ((axA, "(a) Quantization"), (axB, "(b) Pruning at W8A8"),
                         (axC, "(c) Broadcast demand")))
    save_column_fig(fig, "motiv_combined")
    print("Saved: motiv_combined.png/.pdf")


if __name__ == "__main__":
    main()
