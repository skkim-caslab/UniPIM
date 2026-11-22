"""Figure 11(b) and Figure 12(a) -- throughput against sparsity and at a
matched perplexity budget (OPT-6.7B).

Comparing sparse designs at a matched SPARSITY rewards whichever format
carries the least metadata, and comparing at a matched compression ratio still
ignores that the formats reach a given ratio at very different accuracy. The
only comparison a serving system can act on is: fix the perplexity you are
willing to accept, let each design prune as far as that allows, and measure.

  (a) raw sweep -- latency vs sparsity for every design
  (b) at each perplexity budget, each design's own admissible sparsity is
      interpolated from its measured accuracy curve, its latency is
      interpolated at that sparsity, and the result is shown as speedup over
      the NPU baseline.

Accuracy curves, per pruning pattern the design's format can actually store:
  index formats (SIGMA/SpaceA/SparsePIM/pSyncPIM)  unstructured
  block formats (UniPIM/UniPIM-AB)                 32-byte block
  dense (NPU/DensePIM)                             no pruning

Input : data/simulator/throughput.csv, data/pruning/pattern_ppl_*.csv,
        data/pruning/motivation_*.csv, data/pruning/structured_ppl_canon.csv,
        data/pruning/accuracy_e16_o16{row,cnt}.csv
Output: throughput_a, sweep_legend (Fig. 11b, here) and
        throughput_b, throughput_legend (Fig. 12a, in ../figure12/) .png/.pdf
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
from style import (apply_style, COLORS, top_legend, CLIP_LABEL_FONTSIZE,
                        clipped_bar, COL_BASE, sub_width, save_sub_fig,
                        EVAL_W, EVAL_H, save_eval_panel)

apply_style(base=17)
SWEEP_FRAC = 0.44         # throughput_a sits in a {subfigure}{0.44\linewidth}
SWEEP_H = 2.75            # authored height shared with alloc_ppl
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PRUNING as SPARSEGPT, SIMULATOR, fig_dir  # noqa: E402
DATA = os.path.join(SIMULATOR, "throughput.csv")
FIG12 = fig_dir("figure12")    # panel (a) of Fig. 12 and its key are written there

# design -> (label, colour, marker, accuracy curve it must obey)
DESIGNS = {
    "npu":       ("NPU",         COLORS["NPU"],        "x", "dense"),
    "densepim":  ("DensePIM",    COLORS["dense"],      "o", "dense"),
    "sigma":     ("SIGMA",       COLORS["csr"],        "^", "unstructured"),
    "spacea":    ("SpaceA",      COLORS["elembitmap"], "v", "unstructured"),
    "sparsepim": ("SparsePIM",   COLORS["coo"],        "P", "unstructured"),
    "psyncpim":  ("pSyncPIM",    COLORS["compute"],    "X", "unstructured"),
    # the weight path is count-aligned, so no window appears here: the window
    # belongs to variable-rate serving (Fig. 13). What this figure
    # separates is alignment -- unaligned all-bank lockstep against aligned.
    "blockpim":  ("UniPIM-AB (w/o AB pruning)", "#9DB4CE", "s", "independent"),
    "archab_w2": ("UniPIM-AB ($W{=}2$)", COLORS["bitmap"], "o", "block"),
    "archab":    ("UniPIM-AB (32 B)",    COLORS["block"],  "D", "block"),
    "blockpim_nonab": ("UniPIM", COLORS["StackPIM"], "v", "independent"),
    # paired 16-byte blocks, Fig. 12(a) only -- its latency is
    # the simulator's archab16 (in data/simulator/throughput.csv) and its
    # accuracy curve the 16 B sweep of the same OPT model (o16row / o16cnt)
    "archab16":  ("UniPIM-AB (16 B)",    COLORS["block"],  "D", "block16"),
}
HATCH = {"archab16": "////"}
# throughput.csv carries archab16 itself (same run, PIM timing loaded)
CSV16 = DATA
# the 16 B curve: both scopes from one session per scope, C4, W8A8
E16_CURVES = {"row": "accuracy_e16_o16row.csv", "count16": "accuracy_e16_o16cnt.csv"}
ORDER = ["npu", "densepim", "sigma", "spacea", "sparsepim", "psyncpim",
         "blockpim_nonab", "blockpim", "archab"]
# panel (a): each design is solid while its pruning pattern still meets this
# C4 perplexity budget and dashed past it, so the curves are comparable over
# the whole sweep without implying every point is an operating point.
PPL_MAX = 20.0


# The block accuracy curve has to reflect the retention policy the design
# ships. \arch balances the banks where that is free and prunes independently
# where it is not, and which of the two a model gets is decided by measurement,
# not assumed. So compare the two at the sparsities both were measured at and
# follow the winner; a model with too few balanced points falls back to the
# independent sweep, which is the conservative direction.
BLOCK_SCOPE_MIN_POINTS = 2


def _block_scope(rows, balanced, model=""):
    """Pick between scope=row and scope=count16 for one model's block curve."""
    if len(balanced) < BLOCK_SCOPE_MIN_POINTS:
        return rows, "row"
    key = lambda d: {round(float(x), 6): float(y)
                     for x, y in zip(d["sparsity"], d["ppl"])}
    r, b = key(rows), key(balanced)
    shared = sorted(set(r) & set(b))
    if len(shared) < BLOCK_SCOPE_MIN_POINTS:
        return rows, "row"
    ratio = float(np.mean([b[x] / r[x] for x in shared]))
    if ratio < 1.0:
        print(f"[ppl] {model or 'model'}: bank-balanced block curve "
              f"({ratio:.3f} of independent over {len(shared)} points)")
        return balanced, "count16"
    return rows, "row"


def load_ppl_curves(model):
    """{pattern: (sparsity[], ppl[])} from the measured W8A8 sweeps."""
    frames = [pd.read_csv(p) for p in
              sorted(glob.glob(os.path.join(SPARSEGPT, "pattern_ppl_*.csv")))]
    if not frames:
        sys.exit("[throughput] no pattern_ppl_*.csv -- accuracy curves missing")
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["model"] == model) & (df["wbits"] == 8) & (df["abits"] == 8)]
    # anchor every curve at sparsity 0 with the measured W8A8 dense perplexity:
    # without it the mildest measured point (block at 10%) becomes the floor and
    # any budget below it reads as "no sparsity admissible" rather than "a little".
    dense_ppl = None
    for q in sorted(glob.glob(os.path.join(SPARSEGPT, "motivation_*.csv"))):
        d = pd.read_csv(q)
        d = d[(d["model"] == model) & (d["pattern"] == "dense") &
              (d["wbits"] == 8) & (d["abits"] == 8)]
        if not d.empty:
            dense_ppl = float(d["ppl"].iloc[0])
            break

    curves = {}
    for pat in ("unstructured", "structured", "block", "independent"):
        g = df[df["pattern"] == pat].sort_values("sparsity")
        if not g.empty:
            sp = g["sparsity"].to_numpy(float)
            pp = g["ppl"].to_numpy(float)
            if dense_ppl is not None and sp[0] > 1e-9:
                sp = np.concatenate([[0.0], sp])
                pp = np.concatenate([[dense_ppl], pp])
            curves[pat] = (sp, pp)
    def merge(pat, xs, ys):
        """Fold (xs, ys) into curves[pat], sorted and de-duplicated by x."""
        if pat in curves:
            xs = np.concatenate([curves[pat][0], xs])
            ys = np.concatenate([curves[pat][1], ys])
        elif dense_ppl is not None:
            xs = np.concatenate([[0.0], xs])
            ys = np.concatenate([[dense_ppl], ys])
        # A sparsity can be measured by more than one sweep, and for the block
        # curve those sweeps carry different retention policies: pattern_ppl
        # holds independent pruning while the structured file may hold the
        # bank-balanced one. Sort stably and keep the LAST value at each x, so
        # the most recently merged source wins and the curve stays one policy
        # rather than an arbitrary mix decided by the sort.
        o = np.argsort(xs, kind="stable")
        xs, ys = xs[o], ys[o]
        keep = np.concatenate([np.diff(xs) > 1e-9, [True]])
        curves[pat] = (xs[keep], ys[keep])

    # the motivation sweep adds block points (its own grid)
    for q in sorted(glob.glob(os.path.join(SPARSEGPT, "motivation_*.csv"))):
        m = pd.read_csv(q)
        m = m[(m["model"] == model) & (m["pattern"] == "block")]
        # only the W8A8 operating point belongs on this curve; run_motivation
        # also sweeps FP32/FP16 (wbits=16), which would silently contaminate it
        for col, want in (("wbits", 8), ("abits", 8)):
            if col in m.columns:
                m = m[pd.to_numeric(m[col], errors="coerce") == want]
        if not m.empty:
            for pat in ("block", "independent"):
                merge(pat, m["sparsity"].to_numpy(float),
                      m["ppl"].to_numpy(float))

    # the structured sweep carries block (scope=row) and shared (scope=col) at
    # W8A8 -- the fine-grained grid lives here, one sweep for both variants
    for q in sorted(glob.glob(os.path.join(SPARSEGPT, "structured_ppl_*.csv"))):
        sp = pd.read_csv(q)
        sp = sp[(sp["model"] == model) &
                (sp["precision"].astype(str).str.contains("w8a8"))]
        if "group_bytes" in sp.columns:       # 32-byte curves only; 16 B is block16
            sp = sp[pd.to_numeric(sp["group_bytes"], errors="coerce").fillna(32) == 32]
        # "independent" is always scope=row: it is the accuracy the unbalanced
        # designs reach, and they cannot borrow the balanced curve that
        # _block_scope may hand to "block".
        block, _ = _block_scope(sp[sp["scope"] == "row"],
                                sp[sp["scope"] == "count16"], model)
        for g, pat in ((block, "block"),
                       (sp[sp["scope"] == "row"], "independent"),
                       (sp[sp["scope"] == "col"], "shared"),
                       (sp[sp["scope"] == "bank16"], "bank16")):
            if not g.empty:
                merge(pat, pd.to_numeric(g["sparsity"]).to_numpy(float),
                      pd.to_numeric(g["ppl"]).to_numpy(float))

    # 16 B block curve: the better of row and count16 by the same rule,
    # anchored at its own session's dense point (the row job measures s = 0)
    parts = {}
    for scope, name in E16_CURVES.items():
        q = os.path.join(SPARSEGPT, name)
        if os.path.exists(q):
            e = pd.read_csv(q)
            e = e[(e["model"] == model) & (e["dataset"] == "c4") &
                  (e["precision"].astype(str).str.contains("w8a8")) &
                  (pd.to_numeric(e["group_bytes"]) == 16) & (e["scope"] == scope)]
            parts[scope] = e.sort_values("sparsity")
    if "row" in parts and not parts["row"].empty:
        row16 = parts["row"]
        dense16 = row16[pd.to_numeric(row16["sparsity"]) == 0]
        pruned = row16[pd.to_numeric(row16["sparsity"]) > 0]
        g, _ = _block_scope(pruned, parts.get("count16", pruned.iloc[:0]), model + " (16 B)")
        sp16 = pd.to_numeric(g["sparsity"]).to_numpy(float)
        pp16 = pd.to_numeric(g["ppl"]).to_numpy(float)
        if not dense16.empty:
            sp16 = np.concatenate([[0.0], sp16])
            pp16 = np.concatenate([[float(dense16["ppl"].iloc[0])], pp16])
        curves["block16"] = (sp16, pp16)
    return curves


def admissible_sparsity(curve, budget):
    """Largest sparsity whose interpolated perplexity stays within budget."""
    s, y = curve
    if budget < y[0]:
        return None                      # even the mildest point misses it
    if budget >= y[-1]:
        return float(s[-1])
    return float(np.interp(budget, y, s))   # y is monotone over the measured range


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DATA)
    ap.add_argument("--model", default="facebook/opt-6.7b")
    ap.add_argument("--budgets", default="16,18,20,25,30")
    args = ap.parse_args()
    if not os.path.exists(args.csv):
        sys.exit(f"[throughput] {args.csv} not found -- run "
                 "measure_throughput.py on the simulator machine first.")

    lat = pd.read_csv(args.csv)
    lat["latency"] = pd.to_numeric(lat["latency"], errors="coerce")
    lat["sparsity"] = pd.to_numeric(lat["sparsity"], errors="coerce")
    lat = lat.dropna(subset=["latency", "sparsity"])
    curves = load_ppl_curves(args.model)
    bars_extra = []
    if os.path.exists(CSV16) and "block16" in curves:
        l16 = pd.read_csv(CSV16)
        l16 = l16[l16["config"] == "archab16"].copy()
        l16["latency"] = pd.to_numeric(l16["latency"], errors="coerce")
        l16["sparsity"] = pd.to_numeric(l16["sparsity"], errors="coerce")
        lat = pd.concat([lat[lat["config"] != "archab16"], l16.dropna(subset=["latency", "sparsity"])],
                        ignore_index=True)
        bars_extra = ["archab16"]

    npu = lat[lat["config"] == "npu"]["latency"]
    if npu.empty:
        sys.exit("[throughput] no npu reference row")
    npu = float(npu.iloc[0])

    # ---- (a) raw sweep ------------------------------------------------------
    # This panel is placed beside alloc_ppl in Fig. 11, so it is authored at
    # the width it prints at and carries the shared type size; figB and the
    # wide legend below belong to Fig. 12 and keep their own scale.
    apply_style(base=COL_BASE)
    figA, axA = plt.subplots(figsize=(sub_width(SWEEP_FRAC), SWEEP_H))
    rows_top = []
    for c in ORDER:
        g = lat[lat["config"] == c].sort_values("sparsity")
        if g.empty:
            continue
        label, colour, mk, pat = DESIGNS[c]
        rows_top.append(float((npu / g["latency"]).max()))
        if len(g) == 1:                       # dense designs: a flat reference
            axA.axhline(npu / float(g["latency"].iloc[0]), color=colour,
                        linewidth=1.6, zorder=2)
            continue
        x, y = g["sparsity"].to_numpy() * 100, (npu / g["latency"]).to_numpy()
        smax = admissible_sparsity(curves[pat], PPL_MAX) if pat in curves else 1.0
        cut = (smax if smax is not None else 1.0) * 100
        kw = dict(marker=mk, color=colour, markersize=0, linewidth=1.9,
                  markeredgecolor="black", markeredgewidth=0, zorder=3)
        keep = x <= cut + 1e-9
        if keep.any():
            xs, ys = x[keep], y[keep]
            if not keep.all():                # meet the budget exactly
                xs = np.append(xs, cut)
                ys = np.append(ys, np.interp(cut, x, y))
            axA.plot(xs, ys, ls="-", label=label, **kw)
        if not keep.all():                    # past the budget: same curve, dashed
            i = int(keep.sum())
            xs = np.insert(x[i:], 0, cut)
            ys = np.insert(y[i:], 0, np.interp(cut, x, y))
            axA.plot(xs, ys, ls=(0, (4, 2)),
                     label=None if keep.any() else label, **kw)
            # the budget itself: where each design would actually be run
            axA.plot([cut], [np.interp(cut, x, y)], marker="o", color=colour,
                     markersize=5, markeredgecolor="black",
                     markeredgewidth=0.6, linestyle="none", zorder=5)
    # one budget, two sparsities. Each guide takes the colour of the family it
    # belongs to -- the block designs on the left, the index formats on the
    # right -- so it is clear which curves each one is the operating point of.
    guides = [("block", DESIGNS["archab"][1]),
              ("unstructured", DESIGNS["spacea"][1])]
    for j, (pat, colour) in enumerate(guides):
        sc = admissible_sparsity(curves[pat], PPL_MAX) if pat in curves else None
        if sc is None:
            continue
        axA.axvline(sc * 100, color=colour, linestyle=":", linewidth=1.0,
                    zorder=1)
        if j == 0:
            axA.annotate(f"PPL$\\,{{=}}\\,${PPL_MAX:g}", xy=(sc * 100, 0.98),
                     xycoords=("data", "axes fraction"),
                     ha="left" if j == 0 else "right", va="top", fontsize=14,
                     color=colour, xytext=(3 if j == 0 else -3, 0),
                     textcoords="offset points")
    axA.set_xlabel("Weight sparsity (%)")
    axA.set_xlim([0,70])
    axA.set_xticks([0,20,40,60])
    axA.set_ylabel("Speedup")
    # the aligned curve now runs to 2.75 at the far end of the sweep, so the
    # axis is set from the data rather than left to a tick list that the top
    # of the curve had grown past
    ytop = np.ceil(max(rows_top) * 2.0) / 2.0
    axA.set_ylim(0, ytop)
    axA.set_yticks(np.arange(0, ytop + 1e-9, 2.0))   # three or so ticks, as the other panels
    axA.grid(True, linestyle=":", alpha=0.5)
    axA.set_axisbelow(True)

    # ---- (b) at a matched perplexity budget --------------------------------
    apply_style(base=17)          # back to the Fig. 12 scale
    figB, axB = plt.subplots(figsize=(EVAL_W, EVAL_H))
    budgets = [float(b) for b in args.budgets.split(",")]
    rows, width = {}, 0.8 / max(1, len([c for c in ORDER if c != "npu"]) + len(bars_extra))
    bars = [c for c in ORDER if c != "npu"] + bars_extra
    for i, c in enumerate(bars):
        label, colour, _, pat = DESIGNS[c]
        g = lat[lat["config"] == c].sort_values("sparsity")
        if g.empty:
            continue
        vals = []
        for b in budgets:
            if pat == "dense":
                s = 0.0
            else:
                s = admissible_sparsity(curves[pat], b) if pat in curves else None
            if s is None:
                vals.append(0.0)
                continue
            l = (float(g["latency"].iloc[0]) if len(g) == 1 else
                 float(np.interp(s, g["sparsity"], g["latency"])))
            vals.append(npu / l)
        rows[c] = vals
        x = np.arange(len(budgets)) + (i - (len(bars) - 1) / 2) * width
        axB.bar(x, vals, width * 0.92, color=colour, edgecolor="black",
                linewidth=0.6, label=label, zorder=3, hatch=HATCH.get(c))
    axB.axhline(1.0, color="black", linestyle="--", linewidth=1.2, zorder=2)
    axB.set_xticks(np.arange(len(budgets)))
    axB.set_xticklabels([f"{b:g}" for b in budgets])
    axB.set_xlabel("Perplexity budget", fontsize=12)
    axB.set_ylabel("Speedup", fontsize=12)
    axB.tick_params(labelsize=10)
    axB.grid(axis="y", linestyle=":", alpha=0.5)
    axB.set_axisbelow(True)
    

    handles, labels = axB.get_legend_handles_labels()
    # panel (a) of Fig. 11 has no 16 B curve, so its key leaves it out
    # the long label on two lines keeps the key over panel (b)
    sweep_keys = [(h, l.replace("UniPIM-AB (w/o AB pruning)", "UniPIM-AB\n(w/o AB pruning)"))
                  for h, l in zip(handles, labels) if l != DESIGNS["archab16"][0]]

    # The key is emitted on its own (sweep_legend) rather than placed inside
    # panel (a): carried inside, it sits above (a)'s axes and pushes them below
    # the axes of the panel beside it, so the two panels of Fig. 11 no longer
    # line up. On its own line in the paper both panels start at the same height.
    figA.tight_layout()
    save_sub_fig(figA, "throughput_a", SWEEP_FRAC, level=True)
    plt.close(figA)

    apply_style(base=COL_BASE)
    # the key belongs to panel (b) alone, so it sits right-aligned above that
    # panel rather than spanning the row; two columns keep it within the
    # panel's width, at four rows
    # flush right within its canvas as well: the canvas prints right-aligned
    # over panel (b), so any centering inside it drifts the key back toward
    # the middle of the row
    figSL = plt.figure(figsize=(sub_width(0.56), 1.05))
    figSL.legend([h for h, _ in sweep_keys], [l for _, l in sweep_keys], loc="center right", bbox_to_anchor=(1.0, 0.5),
                 ncol=2, frameon=False,
                 fontsize=16.7, handlelength=1.2, columnspacing=0.7,  # legends print at 6.0 pt across the paper
                 handletextpad=0.4, labelspacing=0.12)   # four rows at 6 pt, kept short
    save_sub_fig(figSL, "sweep_legend", 0.56)
    plt.close(figSL)
    apply_style(base=17)

    save_eval_panel(figB, "throughput_b", out_dir=FIG12)
    plt.close(figB)

    # Eight design series will not fit above a quarter-width panel, so the key
    # is emitted on its own and spans the top of the figure in the paper.
    figL = plt.figure(figsize=(5.1, 0.8))       # prints over panels (a)(b), 0.39 of the page
    figL.legend(handles, labels, loc="center", ncol=3, frameon=False,
                fontsize=11.0, handlelength=1.4, columnspacing=1.6,  # legends print at 6.0 pt across the paper
                handletextpad=0.5)
    for ext in ("png", "pdf"):
        figL.savefig(os.path.join(FIG12, f"throughput_legend.{ext}"), dpi=300)   # full canvas: one scale for every key
    plt.close(figL)


    print("admissible sparsity at each perplexity budget")
    print(f"{'budget':>8}" + "".join(f"{p:>16}" for p in ("unstructured", "block", "block16")))
    for b in budgets:
        row = f"{b:>8.0f}"
        for p in ("unstructured", "block", "block16"):
            s = admissible_sparsity(curves[p], b) if p in curves else None
            row += f"{s*100:>15.1f}%" if s is not None else f"{'--':>16}"
        print(row)
    print("\nspeedup over NPU")
    print(f"{'budget':>8}" + "".join(f"{DESIGNS[c][0][:13]:>15}" for c in rows))
    for j, b in enumerate(budgets):
        print(f"{b:>8.0f}" + "".join(f"{rows[c][j]:>14.2f}x" for c in rows))
    print("Saved: throughput_a/_b/_legend .png/.pdf")


if __name__ == "__main__":
    main()
