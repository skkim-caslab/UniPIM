"""Figure 12(d, e) -- pruning sensitivity at W8A8.

(d) ablation_d: normalized perplexity against block sparsity per model, on the
    held-out corpus that binds first at 1.5x dense perplexity.
(e) ablation_e: relative C4 perplexity change of AB pruning against independent
    pruning at 25 % sparsity, versus the count-balanced bank cohort size G.
    Count balancing does not force banks to retain identical block indices.

Input : data/pruning/accuracy_*.csv, data/pruning/structured_ppl_canon.csv,
        data/pruning/pattern_ppl_*.csv, data/pruning/legacy/structured_ppl_*.csv
Output: ablation_d, ablation_e, ablation_legend .png/.pdf
"""
import glob
import os
import sys

import pandas as pd
import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from style import (apply_style, COLORS, top_legend, PANEL_TITLE_FONTSIZE,
                        COL_BASE, sub_width, save_sub_fig)

apply_style(base=COL_BASE)
HERE = os.path.dirname(os.path.abspath(__file__))
from paths import PRUNING as SPARSEGPT  # noqa: E402

# A tile of 32 output rows lives in one bank, so the rows that different banks
# execute against the same broadcast sit 32 apart: scope=bank<G> aligns one row
# from each of G banks (the configurations an all-bank array can actually be
# built in), while the older scope=group<G> aligns G *consecutive* rows, which
# constrains rows that share a bank instead. Prefer bank<G> where it exists.
BANK_SCOPE = "count"      # falls back to bank<G>, then group<G>


def group_of(scope, family=BANK_SCOPE):
    if scope == "row":
        return 1
    if scope == "col":
        return float("inf")
    if scope.startswith(family):
        return int(scope[len(family):])
    return None


# one line per model, so a family that costs one model nothing and another
# something is visible as a spread rather than a single curve
SHARE_MODELS = [("facebook/opt-6.7b", "OPT-6.7B", COLORS["block"], "-"),
                ("meta-llama/Llama-3.1-8B", "LLaMA-3.1-8B", COLORS["compute"],
                 (0, (4, 1.5))),
                ("bigscience/bloom-7b1", "BLOOM-7B1", "#059669",
                 (0, (4, 1.5, 1, 1.5)))]


# Panel (e) plots each model's count<G> points against its own row (independent
# pruning) point, so the curve and its base must come from one run: rows of
# the same configuration from different runs differ by up to 1.9 % (3B: 70.55
# in an earlier run, 71.91 in the bank run; OPT count8 24.38 vs 24.98), as
# much as the effect the panel shows.  The canonical table splices curves by
# precedence, so it is not used here.  Each count<G> point is read against the
# row of its own file (one run): accuracy_bank<m>.csv holds row and G = 1/2/4,
# accuracy_bank<m>x.csv row and G = 8/16 on the same host and code.  The two
# rows matched to six decimals on 3B and DeepSeek-7B, but Qwen's differ by
# 0.15 % on one machine, so even same-machine runs are paired, not pooled.
SESSION_RUNS = {
    "facebook/opt-6.7b": ["structured_ppl_opt.csv"],
    "bigscience/bloom-7b1": ["structured_ppl_bloom.csv"],
    "meta-llama/Llama-3.1-8B": ["structured_ppl_llama.csv"],
    "meta-llama/Llama-3.2-3B": ["accuracy_bank3b.csv", "accuracy_bank3bx.csv"],
    "meta-llama/Llama-3.1-70B": ["accuracy_bank70.csv", "accuracy_bank70x.csv"],
    "Qwen/Qwen2.5-7B": ["accuracy_bankq7.csv", "accuracy_bankq7x.csv"],
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": ["accuracy_bankd7.csv", "accuracy_bankd7x.csv"],
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": ["accuracy_bankd8.csv", "accuracy_bankd8x.csv"],
}


def session_runs(precision, sparsity):
    """{model: DataFrame(scope, ppl, base)} from SESSION_RUNS, base = the row
    PPL of the point's own file; a model none of whose files exist is left out
    (not filled from another run)."""
    out = {}
    for m, names in SESSION_RUNS.items():
        parts = []
        for n in names:
            p = os.path.join(SPARSEGPT, n)
            if not os.path.exists(p):
                p = os.path.join(SPARSEGPT, "legacy", n)
            if not os.path.exists(p):
                print(f"[ablation] {m}: {n} not collected yet")
                continue
            f = pd.read_csv(p)
            f = f[(f["model"] == m) & (f["precision"] == precision)
                  & (abs(pd.to_numeric(f["sparsity"]) - sparsity) < 1e-6)
                  & (pd.to_numeric(f["group_bytes"]) == 32) & (f["agg"] == "sum")]
            if "dataset" in f:
                f = f[f["dataset"] == "c4"]       # structured_ppl_* are C4 only
            f = f.assign(src=n, ppl=pd.to_numeric(f["ppl"]))
            f = f[(f["scope"] == "row") | f["scope"].str.match(r"count\d+$")]
            row = f[f["scope"] == "row"]["ppl"]
            if len(row) != 1:
                print(f"[ablation] {m}: {n} has {len(row)} row points; its count<G> are not drawn")
                continue
            parts.append(f.assign(base=float(row.iloc[0])))
        if not parts:
            continue
        d = pd.concat(parts, ignore_index=True)
        rows = d[d["scope"] == "row"]
        if len(rows) > 1:
            print(f"[ablation] {m}: row in the paired runs {list(zip(rows['src'], rows['ppl']))} "
                  f"(spread {100 * (rows['ppl'].max() / rows['ppl'].min() - 1):.2f} %)")
        dup = d[d["scope"] != "row"]["scope"]
        if dup.duplicated().any():
            raise SystemExit(f"[ablation] {m}: {sorted(set(dup[dup.duplicated()]))} in two files")
        miss = [f"count{g}" for g in (1, 2, 4, 8, 16) if f"count{g}" not in set(d["scope"])]
        if miss:
            print(f"[ablation] {m}: {miss} not measured yet; not drawn")
        out[m] = d.drop_duplicates("scope")[["model", "scope", "ppl", "base"]]
    return out


def panel_sharing(ax, precision="INT8-w8a8", sparsity=0.25, all_models=True):
    frames = [pd.read_csv(p) for p in
              sorted(glob.glob(os.path.join(SPARSEGPT, "structured_ppl_*.csv")))]
    if not frames:
        return False
    allf = pd.concat(frames, ignore_index=True)
    allf = allf[(allf["precision"] == precision) &
                (abs(pd.to_numeric(allf["sparsity"]) - sparsity) < 1e-6)].copy()
    if allf.empty:
        return False
    for family in (BANK_SCOPE, "bank", "group"):
        if allf["scope"].str.startswith(family).any():
            break
    if family != BANK_SCOPE:
        print(f"[ablation] no scope={BANK_SCOPE}<G> rows; using {family}<G>")
    allf["ppl"] = pd.to_numeric(allf["ppl"])
    import numpy as np

    # scope=row is UniPIM as built: blocks are ranked once against a global
    # budget, so rows end up with different block counts. The balanced family
    # fixes a count per column, which it cannot reproduce even at G=1, so row
    # is the reference line the family is read against rather than a point in
    # it. scope=col balances the whole layer, past the bank count and so not a
    # configuration the array can be built in, and is dropped for the same
    # reason the sweep stops at the bank count.
    SHARE_MODELS_ALL = MODELS if all_models else SHARE_MODELS
    session = session_runs(precision, sparsity)
    series, gmax = [], 1
    for key, name, colour, ls in SHARE_MODELS_ALL:
        d = session.get(key)
        if d is None or d.empty:
            continue
        g = d[~d["scope"].isin(("row", "col"))].copy()
        g["G"] = g["scope"].map(lambda x: group_of(x, family))
        g = g.dropna(subset=["G"]).sort_values("G")
        if g.empty:
            continue
        series.append((name, colour, ls, list(g["G"]), list(zip(g["ppl"], g["base"]))))
        gmax = max(gmax, max(g["G"]))
    if not series:
        return False

    # Bars are the change against independent pruning, the alternative the
    # balanced family is chosen over. Zero rather than a ratio of one is the
    # baseline, because perplexity is a cost: a bar above the line is what
    # balancing costs and one below is what it saves, which a ratio around 1.0
    # reads the wrong way round. The reference needs no category of its own --
    # it is the axis, and the label names it.
    cats = [str(int(g)) for g in sorted(
        {g for _, _, _, gs, _ in series for g in gs})]
    drawn = []
    lines = len(series) > 3          # all eight models: solid lines told apart by colour; three: the original bars
    width = 0.8 / len(series)
    for i, (name, colour, ls, gs, pp) in enumerate(series):
        by_g = dict(zip(gs, pp))                 # G -> (ppl, row of the same run)
        xs, vals = [], []
        for j, c in enumerate(cats):
            v, base = by_g.get(float(c), (None, None))
            if v and base:                       # only measured G values are drawn
                xs.append(j); vals.append(100.0 * (v / base - 1.0))
        if lines:
            ax.plot(xs, vals, linestyle="-", color=colour, linewidth=1.8, marker="o", markersize=3.5,
                    markeredgecolor="black", markeredgewidth=0.4, label=name, zorder=3)
        else:
            x = np.array(xs) + (i - (len(series) - 1) / 2) * width
            ax.bar(x, vals, width * 0.9, color=colour, edgecolor="black",
                   linewidth=0.6, label=name, zorder=3)
        drawn.extend(vals)
    ax.axhline(0.0, color="black", linewidth=1.1, zorder=4)
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats)
    ax.set_xlim(-0.6, len(cats) - 0.4)
    # BLOOM's -25% fills the lower half, so the key lives in a single row
    # along the top, above the tallest positive bar
    lo, hi = min(drawn + [0.0]), max(drawn + [0.0])
    if lines:
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    else:
        ax.set_ylim(-30, 22)      # the key now sits above the box, so no headroom is reserved for it
        ax.set_yticks([-20, 0, 20])
    legend = ax.get_legend_handles_labels() if len(series) > 1 else None
    ax.set_xlabel("Balanced banks ($G$)" if family == BANK_SCOPE
                  else "Grouped rows ($G$)")
    ax.set_ylabel(r"$\Delta$PPL (%)", labelpad=1)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    return legend


# Shards overlap: several runs measured the same (model, scope, dataset,
# sparsity) and the rows differ by the cross-session spread.  They can also
# differ by CALIBRATION SIZE -- accuracy_llama.csv carries 128-sample
# Llama-3.1-8B rows and accuracy_cal256curve.csv 256-sample ones, which must not
# be mixed for that model.  Resolve by an explicit order rather than letting
# whichever file globs last win.
SHARD_PRECEDENCE = ("cal256curve", "cov8b", "cov70b", "cov3b", "covbloom",
                    "covopt", "qwen", "deepseek", "llamakd", "bud")


def _shard_rank(path):
    name = os.path.basename(path)
    for i, tag in enumerate(SHARD_PRECEDENCE):
        if tag in name:
            return i
    return len(SHARD_PRECEDENCE)


def _accuracy_frame():
    """Every accuracy_*.csv row, which is where the per-corpus curves live.

    structured_ppl_*.csv predates the dataset column and is C4-only, so the
    held-out panel cannot be built from it.
    """
    frames = []
    for q in sorted(glob.glob(os.path.join(SPARSEGPT, "accuracy_*.csv")),
                    key=_shard_rank):
        if any(t in os.path.basename(q) for t in
               ("smoke", "rep2", "rep3", "slack", "dupcheck", "opverify")):
            continue
        try:
            frames.append(pd.read_csv(q))
        except Exception:                                    # noqa: BLE001
            continue
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d = d[d["precision"] == "INT8-w8a8"]
    # 16-byte-block shards (accuracy_lev_gb16, accuracy_lev16_*) share this
    # namespace and this schema; a 16 B row would pass as a 32 B point
    # wherever the canonical shards lack that cell.  Keep 32 B only (rows
    # without the column predate it and are 32 B).
    if "group_bytes" in d.columns:
        gb = pd.to_numeric(d["group_bytes"], errors="coerce")
        d = d[gb.isna() | (gb == 32)]
    d["ppl"] = pd.to_numeric(d["ppl"], errors="coerce")      # nan rows drop out
    d["sparsity"] = pd.to_numeric(d["sparsity"], errors="coerce")
    d = d.dropna(subset=["ppl", "sparsity"])
    # frames were concatenated in precedence order, so the first row for a
    # config is the one to keep; duplicates would otherwise put two y values
    # at one x and corrupt the threshold interpolation
    before = len(d)
    d = d.drop_duplicates(subset=["model", "scope", "dataset", "sparsity"],
                          keep="first")
    if before != len(d):
        print(f"[ablation] dropped {before - len(d)} duplicate config rows "
              f"from overlapping shards")
    return d


# the LLaMA scales share one dash and step through one hue, light to dark, so
# the family reads as a single series whose tolerance moves with size; the
# 2025 reasoning distills get their own dash so they do not read as a scale
# point of the family they are distilled from
MODELS = [("facebook/opt-6.7b", "OPT-6.7B", COLORS["block"], "-"),
          ("meta-llama/Llama-3.2-3B", "LLaMA-3.2-3B", "#F0B429", "--"),
          ("meta-llama/Llama-3.1-8B", "LLaMA-3.1-8B", COLORS["compute"], "--"),
          ("meta-llama/Llama-3.1-70B", "LLaMA-3.1-70B", "#8C4A04", "--"),
          ("bigscience/bloom-7b1", "BLOOM-7B1", "#059669", (0, (4, 1.5, 1, 1.5))),
          ("Qwen/Qwen2.5-7B", "Qwen2.5-7B", "#7C3AED", (0, (1, 1))),
          ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", "DeepSeek-7B", "#DB2777",
           (0, (3, 1, 1, 1))),
          ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "DeepSeek-8B", "#0E7490",
           (0, (3, 1, 1, 1)))]
REL_BUDGET = 1.5          # the matched relative budget the text compares at


# Every model is drawn on both held-out corpora -- WikiText-2 solid, PTB dashed,
# both thin -- so colour alone identifies the model (panel (e) is solid too, and
# the shared key above both panels shows colours).  Each curve joins the
# measured points only.
HELD_OUT = (("wikitext2", "WikiText-2", "-"), ("ptb", "PTB", (0, (3, 2))))


def panel_held_out(ax, precision="INT8-w8a8"):
    import numpy as np
    from matplotlib.lines import Line2D
    acc = _accuracy_frame()
    ax.axhline(REL_BUDGET, color="black", linestyle=":", linewidth=1.3, zorder=2)
    for model, label, colour, _ in MODELS:
        for corpus, name, ls in HELD_OUT:
            g = acc[(acc["model"] == model) & (acc["scope"] == "row") &
                    (acc["dataset"] == corpus)].sort_values("sparsity")
            x = np.asarray(g["sparsity"], float); y = np.asarray(g["ppl"], float)
            if len(x) < 2 or abs(x[0]) > 1e-9:
                print(f"[ablation] {label}: no {name} ladder"); continue
            ax.plot(x * 100, y / y[0], linestyle=ls, color=colour, linewidth=1.5, zorder=3)
    ax.set_xlim(0, 30)
    ax.set_ylim(1.0, 3.2)
    ax.set_xlabel("Block sparsity (%)")
    ax.set_ylabel("Norm. PPL")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend([Line2D([], [], color="#374151", lw=1.5, ls=ls) for _, _, ls in HELD_OUT],
              [name for _, name, _ in HELD_OUT], loc="upper left", frameon=False, fontsize=9, handlelength=1.3,
              handletextpad=0.3, borderpad=0.15, borderaxespad=0.2, labelspacing=0.15)
    ax._keep_legend = True          # save_eval_row keeps this key inside the panel
    return None


# Both panels print side by side, so they share one canvas layout: the legend
# row above the box (three rows for the eight models, one for the three), and
# the same margins in inches, so the boxes and subcaptions line up.
PANEL_TOP_IN, PANEL_BOTTOM_IN, PANEL_H = 0.66, 0.86, 3.4


def save_eval_row():
    """Panels (d) and (e) of the merged Fig. 12 row: the
    Fig. 12 canvas and font scale, keys gathered into one legend file that
    prints over both panels."""
    from style import EVAL_W, EVAL_H, save_eval_panel
    apply_style(base=17)
    keys = {}
    for name, draw in (("ablation_d", panel_held_out), ("ablation_e", panel_sharing)):
        fig, ax = plt.subplots(figsize=(EVAL_W, EVAL_H))
        out = draw(ax)
        if ax.get_legend() and not getattr(ax, "_keep_legend", False):
            ax.get_legend().remove()
        # the panel functions size their text for the column scale; bring it to
        # the Fig. 12 row's (axis labels 12, ticks 10, annotations 9)
        ax.xaxis.label.set_size(12); ax.yaxis.label.set_size(12)
        ax.tick_params(labelsize=10)
        for t in ax.texts:
            t.set_fontsize(9)
        if getattr(ax, "_keep_legend", False):
            for t in ax.get_legend().get_texts():
                t.set_fontsize(9.8)  # in-plot key: 5.4 pt (outside keys 6.0 pt)
        if out and out[0]:
            for h, l in zip(*out):
                keys.setdefault(l, h)
        save_eval_panel(fig, name)
        plt.close(fig)
        print(f"Saved: {name}.png/.pdf")
    figL = plt.figure(figsize=(5.1, 0.8))
    # legends print at 6.0 pt across the paper
    figL.legend(list(keys.values()), list(keys), loc="center", ncol=3, frameon=False, fontsize=11.0,
                handlelength=1.6, columnspacing=1.2, handletextpad=0.4, labelspacing=0.2)
    for ext in ("png", "pdf"):          # full canvas, not cropped: every key prints at one scale
        figL.savefig(os.path.join(HERE, f"ablation_legend.{ext}"), dpi=300)
    plt.close(figL)
    apply_style(base=COL_BASE)


def main():
    save_eval_row()


if __name__ == "__main__":
    main()
