"""Figure 2 -- storage of each format (a) and perplexity against compression (b).

Pruning pattern at matched STORAGE, not matched sparsity.

Comparing patterns at equal sparsity flatters the ones that need metadata: an
unstructured mask at 25% sparsity stores a 12-bit column index per surviving
INT8 weight, so it occupies more than twice what the same sparsity costs in
block form. The fair axis is therefore the effective compression ratio -- what
the format actually occupies in DRAM, metadata included -- and each pattern has
to prune as much as it needs to get there.

Bits stored per weight of the original INT8 tensor, at sparsity s:

  block (32B + bitmap)  (1-s)*8*8192/7680  physical 1 KB rows: 30 blocks + 256-bit
                                           bitmap + 240-bit staging field (default);
                        (1-s)*8 + 1/32     with --rows logical (bitmap bits only)
  N:M structured        (1-s)*8 + META_NM  per-group survivor mask
  unstructured CSR      (1-s)*(8 + IDX)    column index per surviving weight

META_NM defaults to 1.0 bit/weight (an M-bit mask per group of M, the form a
decoder can consume directly). The combinatorial minimum for 2:8 is
ceil(log2 C(8,2))/8 = 0.625, selectable with --nm-meta min; it needs a
combinatorial decoder no PIM datapath has, so it is a lower bound, not a
design.

Input : data/pruning/pattern_ppl_<shard>.csv, data/pruning/structured_ppl_canon.csv
Output: pattern_compare.png / .pdf
"""
import argparse
import glob
import math
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import (apply_style, COLORS, top_legend, CLIP_LABEL_FONTSIZE,
                        clipped_bar, COL_W, COL_BASE, save_column_fig,
                        panel_captions)

apply_style(base=COL_BASE)
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PRUNING as SPARSEGPT  # noqa: E402

FP16_BITS = 16.0          # the dense baseline every ratio is quoted against
# the footprint at which the formats are compared: 25 % block sparsity, which
# occupies 60.0 % compression in physical rows (62.5 % with --rows logical)
MATCH = 60.0
CAP = 70.0                # linear y ceiling; comparison points above it are
                          # drawn clipped at the cap with their value printed.
OURS = {"block", "shared"}  # our method: points past the cap are DROPPED
                            # (not clipped) -- that regime is out of scope

# Panel (a) is restricted to the regime UniPIM actually targets. Beyond ~30%
# every block-granular curve has already diverged, so plotting the tail only
# compresses the region that decides the design into the bottom tenth of the
# axis. Points above CAP_A are clipped with their value printed rather than
# dropped: the shared-bitmap cliff at 15% is the reason the staging window
# exists and must stay visible.
XMAX_A = 30.0
CAP_A = 45.0
YMIN_A = 11.0             # PPL floor is the dense W8A8 model (~13.3)


def draw_series(ax, xs, ys, st, label, cap=None):
    """Plot one pattern; clip >cap points at the cap with a value label."""
    import numpy as np
    cap = CAP if cap is None else cap
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    yc = np.minimum(ys, cap)
    ax.plot(xs, yc, marker=st["marker"], ls=st["ls"], color=st["color"],
            label=label, markersize=3, linewidth=2.0,
            markeredgecolor="black", markeredgewidth=0.6, zorder=3)
    for x, y in zip(xs, ys):
        if y > cap:
            ax.annotate(f"{y:,.0f}", (x, cap), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=8,
                        color=st["color"])

STYLE = {
    "unstructured": dict(color=COLORS["coo"],   marker="o", ls="--",
                         label="Unstructured"),
    "block":        dict(color=COLORS["block"], marker="D", ls="-",
                         label="UniPIM (per-row)"),
    "shared":       dict(color=COLORS["bitmap"], marker="v", ls="-",
                         label="UniPIM (col)"),
}
# Panel (b) compares the two patterns that differ in storage: block pruning
# against the index formats. The shared bitmap is not a third point on this
# axis -- it stores the same bits as the per-row bitmap to within 1/32 of a
# bit per weight, so it lands on top of the block series in x while differing
# only in accuracy, and the regime where it wins is bounded by a cliff that
# belongs with the alignment ablation rather than here.
ORDER = ["unstructured", "block"]


# One model per family, chosen to span the scale range rather than to match
# the evaluated configuration: an index width is ceil(log2 dim), so models of
# similar size land on the same width and only a large span separates them.
# Given by the representative FFN layer (hidden -> intermediate).
PANEL_MODELS = [
    ("OPT-1.3B",    2048,  8192, "-"),
    ("LLaMA-3.1-8B", 4096, 14336, "--"),
    ("BLOOM-176B",  14336, 57344, (0, (4, 1.5, 1, 1.5))),
]


def metadata_panel(ax):
    """Storage each sparse format occupies relative to the dense INT8 model.

    Formats are named by what they store, not by the architecture that stores
    them: SpaceA uses CSR, SparsePIM and pSyncPIM use COO. A CSR non-zero
    carries a ceil(log2 K)-bit column index; COO adds a ceil(log2 N)-bit row
    index. The three models span 1.3B to 176B parameters, and even over that
    range the break-even sparsity moves by only a few points -- an index is
    ceil(log2) of a dimension, so a 100x growth in parameters buys three more
    bits. UniPIM's bitmap is one bit per 32 weights at any dimension.
    """
    import math
    import numpy as np
    from matplotlib.lines import Line2D
    sp = np.linspace(0.0, 0.99, 300)
    marks = []

    # each format is a band over the three model scales and the
    # break-even ranges sit on the dense line
    for fmt, colour, extra, below in (("CSR", COLORS["csr"], lambda c, r: c, False),
                                      ("COO", COLORS["coo"], lambda c, r: c + r, True)):
        curves, cross = [], []
        for name, K, N, ls in PANEL_MODELS:
            c, r = math.ceil(math.log2(K)), math.ceil(math.log2(N))
            bits = 8 + extra(c, r)
            curves.append((1 - sp) * bits / 8.0)
            cross.append(100 * (1 - 8.0 / bits))
        lo, hi = np.min(curves, axis=0), np.max(curves, axis=0)
        ax.fill_between(sp * 100, lo, hi, color=colour, alpha=0.3, lw=0, zorder=2)
        for curve, (_, _, _, ls) in zip(curves, PANEL_MODELS):   # one line per model scale
            ax.plot(sp * 100, curve, color=colour, linestyle=ls, linewidth=1.8, zorder=3)
        ax.plot([min(cross), max(cross)], [1, 1], color=colour, lw=6, solid_capstyle="butt", zorder=4)
        ytxt = 1.62 if below else 1.14          # COO's label sits higher, clear of CSR's
        if below:
            ax.plot([np.mean(cross)] * 2, [1.06, ytxt - 0.04], color=colour, lw=0.9, zorder=4)
        ax.text(np.mean(cross), ytxt, f"{min(cross):.0f}\u2013{max(cross):.0f}%", ha="center", va="bottom",
                fontsize=12, color=colour, fontweight="bold", zorder=6)
    blk = bits_per_weight("block", sp, 8, 0, 0) / 8.0
    ax.plot(sp * 100, blk, linestyle="-", color=COLORS["block"], linewidth=2.4, zorder=5)
    be = 100 * (1 - 7680.0 / 8192.0)
    ax.plot([be], [1.0], marker="o", ms=6, color=COLORS["block"], markeredgecolor="black", zorder=6)
    ax.text(be + 1.5, 1.14, f"{be:.0f}%", ha="left", va="bottom", fontsize=13, color=COLORS["block"],
            fontweight="bold", zorder=6)

    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.3, zorder=2)
    ax.text(98, 0.94, "INT8", ha="right", va="top", fontsize=12, color="black")

    ax.set_xlim(0, 99)
    ax.set_ylim(0, 5.3)          # headroom for the 6 pt model key above the COO band
    ax.set_yticks([0, 2, 4])
    ax.set_xlabel("Weight sparsity (%)")   # caption drawn by panel_captions
    ax.set_ylabel("Norm. Storage")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)

    # colour is the format, line style is the model: two legends, one for each
    # a figure legend anchored to this axis, so the saved crop always includes it (an extra
    # axis artist is not part of the tight bounding box); 6.0 pt like every key
    ax.figure.legend(
        handles=[Line2D([], [], color=c, lw=2.4, label=l) for l, c in
                 (("CSR", COLORS["csr"]), ("COO", COLORS["coo"]),
                  ("UniPIM", COLORS["block"]))],
        fontsize=16.7, ncol=3, frameon=False, loc="lower center",
        bbox_to_anchor=(0.5, 1.02), bbox_transform=ax.transAxes, handlelength=1.6, columnspacing=0.9)
    ax.legend(handles=[Line2D([], [], color="#4B5563", lw=1.6, linestyle=ls,
                              label=n) for n, _, _, ls in PANEL_MODELS],
              fontsize=15.0, frameon=False, loc="upper right",  # keys inside a plot print at 5.4 pt, a little under the 6.0 pt of keys outside
              handlelength=1.4, labelspacing=0.25, borderpad=0.2, handletextpad=0.4)


ROWS = "physical"   # set from --rows in main()


def bits_per_weight(pattern, s, wbits, idx_bits, nm_meta):
    """Stored bits per weight of the original tensor, metadata included.
    Block formats occupy whole 1 KB rows: 30 blocks, their bitmap and
    the output-staging field, 8192/7680 of the payload; without a per-row
    bitmap a row holds 31 blocks (8192/7936). --rows logical counts the
    payload plus one bit per block instead."""
    if pattern == "block":
        return (1 - s) * wbits * (8192.0 / 7680.0) if ROWS == "physical" else (1 - s) * wbits + 1.0 / 32.0
    if pattern == "shared":
        # one bitmap for ALL rows of the layer: metadata per weight ~ 1/(32*R)
        return (1 - s) * wbits * (8192.0 / 7936.0) if ROWS == "physical" else (1 - s) * wbits
    if pattern == "structured":
        return (1 - s) * wbits + nm_meta
    return (1 - s) * (wbits + idx_bits)          # unstructured CSR/COO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--model", default="facebook/opt-6.7b")
    ap.add_argument("--model2", default="meta-llama/Llama-3.1-8B",
                    help="second model for panel (b); '' plots one model")
    ap.add_argument("--idx-bits", type=float, default=12.0,
                    help="CSR column index width, ceil(log2 dim); 12 for 4096")
    ap.add_argument("--nm-meta", choices=["mask", "min"], default="mask",
                    help="N:M metadata model: M-bit mask, or combinatorial min")
    ap.add_argument("--max-sparsity", type=float, default=0.8,
                    help="drop points above this (outside the target regime)")
    ap.add_argument("--rows", choices=["physical", "logical"], default="physical",
                    help="block storage: whole 1 KB rows (default) or payload + one bit per block")
    args = ap.parse_args()
    global ROWS, MATCH
    ROWS = args.rows
    if ROWS == "logical":
        MATCH = 62.5

    paths = [args.csv] if args.csv else \
        sorted(glob.glob(os.path.join(SPARSEGPT, "pattern_ppl_*.csv"))) + \
        sorted(glob.glob(os.path.join(HERE, "pattern_ppl_*.csv")))
    frames = [pd.read_csv(p) for p in paths if p and os.path.exists(p)]
    if not frames:
        sys.exit("[pattern] no pattern_ppl_*.csv found")
    df = pd.concat(frames, ignore_index=True)
    models = [m for m in (args.model, args.model2) if m]
    df = df[df["model"].isin(models)].copy()
    df["ppl"] = pd.to_numeric(df["ppl"], errors="coerce")
    df["sparsity"] = pd.to_numeric(df["sparsity"], errors="coerce")
    df = df.dropna(subset=["ppl", "sparsity"])
    df = df[df["sparsity"] <= args.max_sparsity]

    def nm_meta_of(row):
        if args.nm_meta == "mask":
            return 1.0
        nm = str(row.get("nm", "") or "")
        if ":" not in nm:
            return 1.0
        n, m = (int(x) for x in nm.split(":"))
        return math.ceil(math.log2(math.comb(m, n))) / m

    # shared-bitmap block points come from structured_ppl_<shard>.csv:
    # scope=col rows at the W8A8 tag (scope=row duplicates the block series).
    sp_paths = sorted(glob.glob(os.path.join(SPARSEGPT, "structured_ppl_*.csv")))
    sp_frames = [pd.read_csv(q) for q in sp_paths if os.path.exists(q)]
    if sp_frames:
        sp = pd.concat(sp_frames, ignore_index=True)
        sp = sp[(sp["model"].isin(models)) &
                (sp["precision"].astype(str).str.contains("w8a8")) &
                (sp["scope"].isin(["col", "row"]))]
        if not sp.empty:
            # scope=col is one bitmap for the whole layer; scope=row is the
            # per-row bitmap, i.e. the same measurement pattern_ppl records
            # as "block", on a finer sparsity grid
            extra = pd.DataFrame({
                "model": sp["model"],
                "pattern": sp["scope"].map({"col": "shared", "row": "block"}),
                "sparsity": pd.to_numeric(sp["sparsity"]),
                "wbits": 8, "abits": 8, "nm": "",
                "ppl": pd.to_numeric(sp["ppl"])})
            df = pd.concat([df, extra], ignore_index=True)
            df = df.drop_duplicates(subset=["model", "pattern", "sparsity"],
                                    keep="last")
            df = df[df["sparsity"] <= args.max_sparsity]

    df["bpw"] = [bits_per_weight(r.pattern, r.sparsity, int(r.wbits),
                                 args.idx_bits, nm_meta_of(r))
                 for r in df.itertuples()]
    df["compression"] = 100.0 * (1.0 - df["bpw"] / FP16_BITS)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(COL_W, 3.8))

    # ---- (a) why: metadata share of compressed storage vs precision --------
    metadata_panel(axA)

    # ---- (b) the honest axis: PPL vs effective compression ------------------
    # colour is the pattern, line style is the model, as in panel (a)
    # four series told apart by colour -- hue for the format
    # (green unstructured, blue UniPIM), dark for OPT and light for LLaMA, hollow markers on the
    # second model -- on a log perplexity axis so the 10-30 region is not squeezed and no point is
    # clipped; the W8A8 and UniPIM-25% footprint lines are labelled
    import numpy as np
    SERIES_COL = {("unstructured", 0): "#2F5D46", ("unstructured", 1): "#86C29A",
                  ("block", 0): "#2E3A66", ("block", 1): "#8FA8DC"}
    short = {"facebook/opt-6.7b": "OPT", "meta-llama/Llama-3.1-8B": "LLaMA"}
    handles, labels = [], []
    ymin, ymax = float("inf"), 0.0
    for p in ORDER:
        for mi, m in enumerate(models):
            g = df[(df["pattern"] == p) & (df["model"] == m)].sort_values("compression")
            g = g[(g["compression"] >= 0) & (g["compression"] <= 64)]
            if g.empty:
                continue
            col = SERIES_COL[(p, mi)]
            ln, = axB.plot(g["compression"], g["ppl"], ls="--" if p == "unstructured" else "-",
                           marker=STYLE[p]["marker"], color=col, lw=2.0, ms=5.5,
                           markerfacecolor=col if mi == 0 else "white", markeredgecolor=col if mi else "black",
                           markeredgewidth=1.2 if mi else 0.6, zorder=3)
            handles.append(ln)
            labels.append(f"{'Unstructured' if p == 'unstructured' else 'UniPIM'} ({short.get(m, m)})")
            ymin, ymax = min(ymin, g["ppl"].min()), max(ymax, g["ppl"].max())
    axB.set_yscale("log")
    axB.axvline(50.0, color="black", linestyle=":", linewidth=1.2, zorder=2)
    axB.text(49.0, 0.97, "W8A8", ha="right", va="top", rotation=90, fontsize=12, color="#374151",
             transform=axB.get_xaxis_transform())
    axB.axvline(MATCH, color="#4B5563", linestyle="--", linewidth=1.2, zorder=2)
    axB.text(MATCH + 0.8, 0.03, "UniPIM 25%", ha="left", va="bottom", rotation=90, fontsize=11, color="#374151",
             transform=axB.get_xaxis_transform())
    axB.set_xlim(0, 65)
    axB.set_ylim(ymin * 0.88, ymax * 1.15)
    ticks = [t for t in (10, 20, 50) if ymin * 0.88 <= t <= ymax * 1.15]
    axB.set_yticks(ticks)
    import matplotlib.ticker as mticker
    axB.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axB.yaxis.set_minor_formatter(mticker.NullFormatter())
    axB.set_xlabel("Compression ratio (%)")
    axB.set_ylabel("Perplexity")
    axB.grid(True, linestyle=":", alpha=0.5)
    axB.set_axisbelow(True)
    order = [labels.index(l) for l in labels]
    # at 6 pt the two-column key no longer fits above (b); the upper left of the plot is empty
    axB.legend(handles, labels, fontsize=15.0, ncol=1, frameon=False, loc="upper left",
               handlelength=1.3, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.3)
    plt.tight_layout(rect=[0, 0.12, 1, 0.88])   # reserve the caption band, and the band above for (a)'s format key
    panel_captions(fig, ((axA, "(a) INT8 Storage"),
                         (axB, "(b) Perplexity")), gap_pt=16)
    save_column_fig(fig, "pattern_compare")

    print(f"idx_bits={args.idx_bits}  nm_meta={args.nm_meta}")
    print(f"{'pattern':<16}{'sparsity':>10}{'bits/wt':>10}"
          f"{'compression':>13}{'PPL':>12}")
    for p in ORDER:
        for r in df[df["pattern"] == p].sort_values("sparsity").itertuples():
            print(f"{p:<16}{r.sparsity*100:>9.1f}%{r.bpw:>10.2f}"
                  f"{r.compression:>12.1f}%{r.ppl:>12,.2f}")
    print("Saved: pattern_compare.png/.pdf")


if __name__ == "__main__":
    main()
