"""Figure 13 -- staging-window latency (a) and KV block-selection cost (b).

(a) The staging window, normalized to dense all-bank PIM: W=1 includes bitmap
    traffic above the dense reference. Larger windows reduce modeled latency;
    AB pruning is drawn separately for comparison.
(b) PPL increase of 32-token block selection over per-token selection for six KV
    policies on LLaMA-3.1-8B (PG-19, 2K and 32K cached tokens, 25 % retention).

Input : data/simulator/throughput.csv (a), data/kv_long/*/kvlong_*.csv (b)
Output: exec_kv.png / .pdf
"""
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import (apply_style, COLORS, top_legend, COL_W, COL_BASE,
                        save_column_fig, panel_captions)

apply_style(base=COL_BASE)
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import SIMULATOR, KV_LONG  # noqa: E402
AB = os.path.join(SIMULATOR, "throughput.csv")

# one series per staging-window size, shaded light to dark as W grows
# Panel (a) is the model that cannot afford bank balancing and therefore
# prunes each bank independently: the window is what buys back the lockstep
# the compressor did not build in. The dotted reference is what balancing
# reaches for free, so the gap is what the SRAM has to close.
AB_STYLE = [
    ("blockpim",  dict(color="#9DB4CE", marker="s", label="$W{=}1$")),
    ("archab_w2", dict(color="#7C93B5", marker="o", label="$W{=}2$")),
    ("archab_w4", dict(color=COLORS["bitmap"], marker="^", label="$W{=}4$")),
    ("archab_w8", dict(color=COLORS["block"], marker="D", label="$W{=}8$")),
]
AB_SMAX = 0.30                  # the sparsity range block pruning reaches

KV_STYLE = [
    (1,  COLORS["dense"],   "o", "--", "SnapKV (per-token)"),
    (4,  COLORS["csr"],     "^", "-",  "Block, $G{=}4$"),
    (16, COLORS["compute"], "s", "-",  "Block, $G{=}16$"),
    (32, COLORS["block"],   "D", "-",  "Block, $G{=}32$"),
]

# panel (b) cross-model view: penalty of the coarsest block over per-token
KV_MODELS = [
    ("facebook/opt-6.7b",        "OPT-6.7B",     COLORS["block"],   "D", "-"),
    ("meta-llama/Llama-3.1-8B",  "LLaMA-3.1-8B", COLORS["compute"], "s", "-"),
    ("bigscience/bloom-7b1",     "BLOOM-7B1",    COLORS["coo"],     "^", "-"),
]
KV_BLOCK_G = 32                 # the 32-token block the hardware evicts on
KV_CAP = 10.0                   # y-axis cap; the useful range lives well below it



def panel_exec(ax):
    """Padding is what a window below $W^{*}$ still costs, so the recovery is a
    sweep in W rather than an on/off comparison."""
    if not os.path.exists(AB):
        return None
    df = pd.read_csv(AB)
    df["latency"] = pd.to_numeric(df["latency"], errors="coerce")
    df["sparsity"] = pd.to_numeric(df["sparsity"], errors="coerce")
    df = df.dropna(subset=["latency", "sparsity"])
    ref = df[df["config"] == "densepim"]["latency"]
    if ref.empty:
        return None
    ref = float(ref.iloc[0])
    df = df[df["sparsity"] <= AB_SMAX + 1e-9]

    # Show the modeled AB reference explicitly; proximity to W=8 does not
    # make the two series interchangeable.
    bal = df[df["config"] == "archab"].sort_values("sparsity")
    for c, st in AB_STYLE:
        g = df[df["config"] == c].sort_values("sparsity")
        if g.empty:
            continue
        ax.plot(g["sparsity"] * 100, g["latency"] / ref, marker=st["marker"],
                ls="-", color=st["color"], label=st["label"], markersize=7,
                linewidth=2.2, markeredgecolor="black", markeredgewidth=0.6,
                zorder=3)
    ax.plot(bal["sparsity"] * 100, bal["latency"] / ref, color="#C00000",
            linewidth=1.6, linestyle="--", label="AB", zorder=5)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.3,
               label="DensePIM", zorder=2)
    ax.set_ylim(0.65, 1.07)  # includes the W=1 bitmap-traffic overhead
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
    ax.set_xlabel("Weight sparsity (%)")   # caption drawn by panel_captions
    ax.set_ylabel("Norm. Latency")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    return ax.get_legend_handles_labels()


def _valid_pertoken(sub):
    """A per-token (G=1) curve must worsen as retention falls; a measurement
    that does the reverse is broken (the LLaMA RoPE/GQA bug), and is dropped
    rather than plotted. Small non-monotonic wiggles are tolerated."""
    g1 = sub[sub["granularity"] == 1].sort_values("retention", ascending=False)
    y = g1["ppl"].to_numpy(float)
    return len(y) >= 2 and all(b >= a - 0.05 * a for a, b in zip(y, y[1:]))


KVL = KV_LONG
# (b) Table II keeps SnapKV per model; this panel shows the eviction policies:
# LLaMA-3.1-8B on PG-19 at 2K and 32K cached tokens, 25 % retention, PPL of the 32-token block form over the
# per-token form of the same policy.  Quest is plotted with its sink block always read (questsink): without it
# the block bound skips the BOS block (+30.2 / +49.5 points at 2K / 32K).
KV_POLICIES = [("snapkv", "SnapKV"), ("adakv", "Ada-KV"), ("streaming", "Stream."), ("h2o", "H2O"),
               ("tova", "TOVA"), ("questsink", "Quest")]
KV_CTX = [("pg19_2k", "qs_pg19_2k", "2K", "#A5B4D6"), ("pg19_32k", "qs_pg19_32k", "32K", COLORS["block"])]
KV_RET = "0.2500"


def _kvlong(tag):
    p = os.path.join(KVL, tag, f"kvlong_{tag}.csv")
    if not os.path.exists(p):
        return {}
    return {(r["policy"], r["retention"], r["G"]): float(r["ppl"]) for r in csv.DictReader(open(p))}


def kv_costs():
    """{(ctx label, policy): 100 (PPL_block / PPL_token - 1)} at KV_RET, measured points only."""
    out = {}
    for main_tag, qs_tag, label, _ in KV_CTX:
        d = {**_kvlong(main_tag), **_kvlong(qs_tag)}
        for pol, _ in KV_POLICIES:
            b, t = d.get((pol, KV_RET, "32")), d.get((pol, KV_RET, "1"))
            if b and t:
                out[(label, pol)] = 100.0 * (b / t - 1.0)
    return out


def panel_kv(ax):
    """Block-selection cost per KV policy at 2K and 32K cached tokens (bars), 25 % retention."""
    cost = kv_costs()
    if not cost:
        return None
    w = 0.38
    xs = np.arange(len(KV_POLICIES))
    for i, (_, _, label, colour) in enumerate(KV_CTX):
        vals = [cost.get((label, pol)) for pol, _ in KV_POLICIES]
        pts = [(x + (i - 0.5) * w, v) for x, v in zip(xs, vals) if v is not None]
        ax.bar([p[0] for p in pts], [p[1] for p in pts], w * 0.92, color=colour, edgecolor="black",
               linewidth=0.6, label=label, zorder=3)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.3, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([name for _, name in KV_POLICIES], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_ylabel(r"$\Delta$PPL (%)")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    return ax.get_legend_handles_labels()


def build(height, name):
    """Draw both panels on a column-wide canvas of the given height.

    The width is fixed at the column, so the type prints at the size the rest
    of the paper uses; the height is the only lever left on how large the plot
    boxes read, and two variants are emitted for the layout to choose from.
    """
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(COL_W, height))
    hlA = panel_exec(axA)
    hlB = panel_kv(axB)
    # both keys live inside their panels, each in the corner its curves leave
    # empty: (a) descends left-to-right so the lower left is clear, (b) decays
    # to zero at high retention so the upper right is clear
    if hlA:
        axA.legend(hlA[0], hlA[1], loc="lower left", ncol=2, frameon=False,
                   fontsize=15.0, handlelength=1.2, columnspacing=0.7,
                   handletextpad=0.4, labelspacing=0.25, borderaxespad=0.15)
    if hlB:
        # (b) carries model names rather than one-symbol keys, so single
        # column, stacked into the free corner
        axB.legend(hlB[0], hlB[1], loc="upper right", ncol=1, frameon=False,
                   fontsize=15.0, handlelength=1.0, columnspacing=0.5,
                   handletextpad=0.4, labelspacing=0.25, borderaxespad=0.15)
    plt.tight_layout(rect=[0, 0.09, 1, 0.99])   # captions below
    panel_captions(fig, ((axA, "(a) Staging window"),
                         (axB, "(b) Block-selection cost")),
                   gap_pt=8, fontsize=24)
    for k, v in sorted(kv_costs().items()):
        print("kv cost", k, round(v, 2))
    save_column_fig(fig, name)
    plt.close(fig)
    print(f"Saved: {name}.png/.pdf")


def main():
    build(COL_W * 3.6 / 10.4, "exec_kv")


if __name__ == "__main__":
    main()
