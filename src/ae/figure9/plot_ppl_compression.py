"""Figure 9 -- compression achievable at a fixed perplexity budget (OPT-6.7B)

The inverse of Fig. 2, and the form a serving system actually
poses the question in: name the perplexity you will accept, and ask how small
each format can make the model. A format answers with two things multiplied
together -- how far its pruning pattern can go before the budget is spent, and
what its metadata costs per surviving weight -- and the index formats lose on
the second even where they win on the first.

Stored bits per weight of the FP16 dense model, at the sparsity each format is
allowed (W8A8; a 12-bit column index, and a 14-bit row index for COO):

  W8A8 dense        8                       the quantization limit, 50%
  CSR               (1-s) * (8 + 12)
  COO               (1-s) * (8 + 12 + 14)
  N:M structured    (1-s) * 8 + 1           M-bit survivor mask per group of M
  block (per-row)   (1-s) * 8 + 1/32        one bit per 32-weight block
  block (shared)    (1-s) * 8               one bitmap for every row

The accuracy curves are the measured W8A8 sweeps plot_throughput loads, one per
pruning pattern; a format is only ever credited with the pattern it can store.

Input : data/pruning/{pattern_ppl,motivation,structured_ppl}_*.csv (read through
        figure11/plot_throughput.py)
Output: compression.png / .pdf
"""
import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figure11"))
from style import (apply_style, COLORS, top_legend, CLIP_LABEL_FONTSIZE,
                        clipped_bar, COL_W, COL_BASE, save_column_fig)
from plot_throughput import load_ppl_curves, admissible_sparsity

apply_style(base=COL_BASE)
HERE = os.path.dirname(os.path.abspath(__file__))
FP16_BITS = 16.0
# bars below this are clipped: the axis then spans the range the formats
# actually compete in instead of the range one outlier reaches. It is also the
# bottom of the axis, so a clipped bar runs off the panel rather than stopping
# at a height that could be mistaken for its value.
YFLOOR = -16.0

# label, colour, accuracy curve, bits per FP16 weight at sparsity s
FORMATS = [
    ("SpaceA",           COLORS["csr"],   "unstructured",
     lambda s: (1 - s) * (8 + 12)),
    ("SparsePIM",        COLORS["coo"],   "unstructured",
     lambda s: (1 - s) * (8 + 12 + 14)),
    # pSyncPIM is COO too, but its 1 KB submatrices make both coordinates
    # 10-bit submatrix-local rather than 12+14-bit global (its Sec. V-B)
    ("pSyncPIM",         COLORS["psync"], "unstructured",
     lambda s: (1 - s) * (8 + 10 + 10)),
    # the two stricter retention scopes the design is chosen over, ordered by
    # how much structure they impose: col keeps or drops a column for every
    # row of the layer at once, so the bitmap disappears entirely; bank16
    # shares one bitmap across the 16 banks, dividing it by the cohort. The
    # design (AB pruning, count16 on OPT-6.7B) constrains only the counts and
    # keeps the full per-bank bitmap.
    ("UniPIM-AB (col)", COLORS["bitmap"], "shared",
     lambda s: (1 - s) * 8),
    ("UniPIM-AB (shared)", "#9DB4CE", "bank16",
     lambda s: (1 - s) * 8 + 1 / (32.0 * 16.0)),
    ("UniPIM-AB", COLORS["block"], "block",
     lambda s: (1 - s) * 8 + 1 / 32.0),
]

# Physical rows: a 1 KB row holds 30 blocks,
# their 256-bit bitmap and a 240-bit output-staging field, so the footprint a
# block format occupies is 8192/7680 of its payload rather than payload plus
# one bit per block. Without a per-bank bitmap (col) a row holds 31 blocks
# (31 x 256 + 240 = 8176 bits), 8192/7936; the shared bitmap adds its 1/16
# share per bank on top of that.
PHYSICAL = {
    "UniPIM-AB":          lambda s: (1 - s) * 8 * (8192.0 / 7680.0),
    "UniPIM-AB (col)":    lambda s: (1 - s) * 8 * (8192.0 / 7936.0),
    "UniPIM-AB (shared)": lambda s: (1 - s) * 8 * (8192.0 / 7936.0) + 1 / (32.0 * 16.0),
}


MARKERS = {"SpaceA": "^", "SparsePIM": "P", "pSyncPIM": "X", "UniPIM-AB (col)": "v",
           "UniPIM-AB (shared)": "s", "UniPIM-AB": "D"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/opt-6.7b")
    # (a) samples the tight budgets; the loose ones are read off (b), where
    # every measured point appears
    ap.add_argument("--budgets", default="14,16,18")
    ap.add_argument("--rows", choices=["physical", "logical"], default="physical",
                    help="block-format footprint: the 1 KB rows actually occupied (default) or payload + 1 bit per block")
    args = ap.parse_args()
    global FORMATS
    if args.rows == "physical":
        FORMATS = [(l, c, pat, PHYSICAL.get(l, bits)) for (l, c, pat, bits) in FORMATS]

    curves = load_ppl_curves(args.model)
    budgets = [float(b) for b in args.budgets.split(",")]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(COL_W, 3.9),
                                   gridspec_kw=dict(width_ratios=[1.0, 1.1]))

    # ---- (a) compression at a perplexity budget ---------------------------
    width = 0.8 / len(FORMATS)
    table = {}
    for i, (label, colour, pat, bits) in enumerate(FORMATS):
        if pat not in curves:
            continue
        comp, spar = [], []
        for b in budgets:
            s = admissible_sparsity(curves[pat], b)
            if s is None:
                comp.append(0.0)
                spar.append(float("nan"))
                continue
            comp.append(100.0 * (1.0 - bits(s) / FP16_BITS))
            spar.append(s)
        table[label] = (spar, comp)
        print(f"[compression] {label:<20} " + "  ".join(f"b{b:g}: s={sp:.3f} -> {c:5.1f} %" for b, sp, c in zip(budgets, spar, comp)))
        x = np.arange(len(budgets)) + (i - (len(FORMATS) - 1) / 2) * width
        # a format that ends up larger than the FP16 model runs far off the
        # bottom; letting it set the scale flattens the range every other
        # format competes in, so it is clipped and its value printed instead
        drawn = [max(c, YFLOOR) for c in comp]
        axA.bar(x, drawn, width * 0.92, color=colour, edgecolor="black",
                linewidth=0.6, label=label, zorder=3)
        for xi, c in zip(x, comp):
            if c < YFLOOR:
                axA.text(xi, YFLOOR * 0.5, f"{c:.0f}", ha="center", va="center",
                         rotation=90, fontsize=CLIP_LABEL_FONTSIZE, color="white",
                         fontweight="bold", zorder=4)

    # what precision alone already delivers; anything below this line is a
    # format that has spent accuracy and gained nothing over plain W8A8
    axA.axhline(50.0, color="black", linestyle="--", linewidth=1.4, zorder=2)
    axA.axhline(0.0, color="black", linewidth=1.0, zorder=2)
    axA.set_xticks(np.arange(len(budgets)))
    axA.set_xticklabels([f"{b:g}" for b in budgets])
    axA.set_xlabel("C4 perplexity budget")
    axA.set_ylabel("Compression (%)")
    axA.set_ylim(YFLOOR, 68)
    axA.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(25))
    axA.grid(axis="y", linestyle=":", alpha=0.5)
    axA.set_axisbelow(True)

    # ---- (b) perplexity at a footprint ------------------------------------
    # the same trade read the other way: every measured sparsity of every
    # format, placed at the storage it implies. A format wins where its curve
    # runs lowest at a given x.
    for label, colour, pat, bits in FORMATS:
        if pat not in curves:
            continue
        s_grid, ppl = curves[pat]
        comp = np.array([100.0 * (1.0 - bits(s) / FP16_BITS) for s in s_grid])
        o = np.argsort(comp)
        axB.plot(comp[o], np.asarray(ppl)[o], color=colour, linewidth=2.0,
                 marker=MARKERS.get(label, "o"), markersize=6,
                 markeredgecolor="black", markeredgewidth=0.5, zorder=3)
    axB.axvline(50.0, color="black", linestyle="--", linewidth=1.4, zorder=2)
    axB.set_xlim(15, 67)
    axB.set_ylim(12, 32)
    axB.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    axB.set_xlabel("Compression (%)")
    axB.set_ylabel("Perplexity")
    axB.grid(True, linestyle=":", alpha=0.5)
    axB.set_axisbelow(True)
    # panel tags inside the axes (no extra height): the caption names the panels
    axA.text(0.015, 0.975, "(a)", transform=axA.transAxes, ha="left", va="top", fontsize=15, fontweight="bold")
    axB.text(0.015, 0.975, "(b)", transform=axB.transAxes, ha="left", va="top", fontsize=15, fontweight="bold")

    from matplotlib.lines import Line2D
    handles = {label: Line2D([], [], color=colour, linewidth=2.0, marker=MARKERS.get(label, "o"),
                             markersize=7, markeredgecolor="black", markeredgewidth=0.5)
               for label, colour, pat, bits in FORMATS if pat in curves}
    names = list(handles)
    # row-major over two rows: index formats on the first, the block variants on the second
    order = [n for pair in zip(names[:3], names[3:]) for n in pair] if len(names) == 6 else names
    fig.legend([handles[n] for n in order], order, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, frameon=False, fontsize=16.7, handlelength=1.6,  # legends print at 6.0 pt across the paper
               columnspacing=1.2, handletextpad=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.845])     # room for the two-row legend above
    save_column_fig(fig, "compression")

    print("sparsity each format must reach -> compression it then achieves")
    print(f"{'budget':>7}" + "".join(f"{n[:16]:>19}" for n in table))
    for j, b in enumerate(budgets):
        row = f"{b:>7.0f}"
        for n in table:
            sp, cp = table[n]
            row += (f"{sp[j]*100:>8.0f}% ->{cp[j]:>7.1f}%"
                    if sp[j] == sp[j] else f"{'--':>19}")
        print(row)
    print("Saved: compression.png/.pdf")


if __name__ == "__main__":
    main()
