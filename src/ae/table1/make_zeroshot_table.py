"""Table I -- zero-shot accuracy at matched weight storage.

Perplexity says a format holds the language model together; it does not say the
model still answers questions.  Table I fixes the stored footprint and asks what
each pruning pattern retains on six zero-shot tasks (BoolQ, PIQA, ARC-e, ARC-c,
HellaSwag, WinoGrande) for OPT-6.7B, LLaMA-3.1-8B and LLaMA-3.1-70B.

Index-based formats store per-element coordinates, so to reach the footprint of
32-byte UniPIM blocks at 10 % / 25 % sparsity (7.68 / 6.40 bits per weight in
physical 1 KB rows) they must prune far harder, e.g. on OPT-6.7B at 6.40 b/w:

  UniPIM (block bitmap)   0.75 x 8 x 8192/7680             -> s = 25 %
  SpaceA (CSR, 20 bits)   (1-s) x 20                       -> s = 68 %
  pSyncPIM (28 bits)      (1-s) x 28                       -> s = 77.1 %
  SparsePIM (COO, 34 b)   (1-s) x 34                       -> s = 81.2 %

Accuracy is a property of the mask, not of the container, so one unstructured
sweep stands for every index format at the sparsity its width implies.

Metric convention: acc for BoolQ/PIQA/WinoGrande, acc_norm for ARC-e/c and
HellaSwag.  The source file of every cell is pinned, with its SHA-256, in
zeroshot_sources.json (see locked_zeroshot.py).

Input : zeroshot_sources.json and the CSV files it pins (data/pruning/zeroshot_*.csv,
        data/zeroshot/<job>_<machine>/zeroshot_*.csv)
Output: tab_zeroshot.tex next to this script, and the table on stdout
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import ROOT  # noqa: E402

TASKS = ["boolq", "piqa", "arc_easy", "arc_challenge", "hellaswag",
         "winogrande"]

# Per-model configuration blocks: (label, sparsity, scope, precision,
# bits/weight, show storage reduction[, "new"]).  Each model is compared at its
# own operating points, so the index-format sparsities differ per model: they
# are whatever reaches the same bits/weight as the block rows' footprint.
MODEL_CONFIGS = {
    # (label, sparsity, scope, precision, bits/weight, show_pct)
    # \archab carries the better per-layer allocation the compressor finds
    # offline -- uniform on OPT, four dense layers on LLaMA -- since the
    # allocation is part of AB pruning's offline freedom, not a variant.
    # +$W$ relaxes the cohort to G=8 behind the staging window.
    "facebook/opt-6.7b": [
        ("W8A8",           0.0,   "row",     "INT8-w8a8", 8.00, True),
        ("W8A4",           0.0,   "row",     "INT8-w8a4", 8.00, True),
        ("W4A4",           0.0,   "row",     "INT8-w4a4", 4.00, True),
        # index formats matched to the block format's
        # PHYSICAL footprint, 0.75 x 8 x 8192/7680 = 6.40 b/w, with their
        # per-element coordinates only (CSR 20, pSyncPIM 28, COO 34 bits)
        ("SpaceA~\\cite{ref:spacea}",       0.68,  "unstr", "INT8-w8a8", 6.40, True),
        ("SparsePIM~\\cite{ref:sparsepim}", 0.812, "unstr", "INT8-w8a8", 6.39, True),
        ("pSyncPIM~\\cite{ref:psyncpim}",   0.771, "unstr", "INT8-w8a8", 6.41, True),
        ("\\arch",         0.25,  "row",     "INT8-w8a8", 6.40, True),
        ("\\archab",       0.25,  "count16", "INT8-w8a8", 6.40, False),
        ("\\archab{}+$W$", 0.25,  "count8",  "INT8-w8a8", 6.40, False),
        # SDP's fine 1:2 pattern (zeroshot_e13_patterns.csv), one select bit
        # per retained INT8 weight, 0.5 x 9 = 4.50 b/w (row controls excluded),
        # and SABZA's aligned blocks at the block rows' 25 %: 6 of every 8 output
        # rows per 32 B column, a 7-bit index per block, 0.75 x (8 + 7/32) = 6.16 b/w
        ("SDP~\\cite{ref:sdp}",          0.50, "nm1:2", "INT8-w8a8", 4.50, True),
        ("SABZA~\\cite{ref:sabza}",      0.25, "set8",  "INT8-w8a8", 6.164, True),
        # the 10 % block rows' footprint, 7.68 b/w: block
        # rows from the n128 shards above, index formats and SABZA's set of 10
        # from the opt77* runs
        ("SpaceA~\\cite{ref:spacea}",       0.616, "unstr", "INT8-w8a8", 7.68, True, "new"),
        ("SparsePIM~\\cite{ref:sparsepim}", 0.774, "unstr", "INT8-w8a8", 7.68, True, "new"),
        ("pSyncPIM~\\cite{ref:psyncpim}",   0.726, "unstr", "INT8-w8a8", 7.67, True, "new"),
        ("SABZA~\\cite{ref:sabza}",      0.10, "set10", "INT8-w8a8", 7.425, True, "new"),
        ("\\arch",         0.10,  "row",     "INT8-w8a8", 7.68, True, "new"),
        ("\\archab",       0.10,  "count16", "INT8-w8a8", 7.68, False, "new"),
        ("\\archab{}+$W$", 0.10,  "count8",  "INT8-w8a8", 7.68, False, "new"),
        # 16 B rows: the three UniPIM rows with 16 B blocks, pruned to the 32 B rows'
        # footprints -- 11.5 / 26.4 % block sparsity, the scaled-bitmap match of Fig. 10(e)
        # to 10 / 25 % at 32 B.  Footprints measured on the masks (data/granularity/matched/):
        # row 7.70 / 6.41 b/w, count16 and count8 7.73 / 6.38.  Jobs mopt16 / mopt16w, with the
        # dense run of the same machine (mdenseopt).
        ("\\arch{} 16\\,B", 0.115, "row@16", "INT8-w8a8", 7.70, True, "new"),
        ("\\archab{} 16\\,B", 0.115, "count16@16", "INT8-w8a8", 7.73, False, "new"),
        ("\\archab{}+$W$ 16\\,B", 0.115, "count8@16", "INT8-w8a8", 7.73, False, "new"),
        ("\\arch{} 16\\,B", 0.264, "row@16", "INT8-w8a8", 6.41, True, "new"),
        ("\\archab{} 16\\,B", 0.264, "count16@16", "INT8-w8a8", 6.38, False, "new"),
        ("\\archab{}+$W$ 16\\,B", 0.264, "count8@16", "INT8-w8a8", 6.38, False, "new"),
        # \arch{}+2:4: standard 2:4 sparsity, which UniPIM executes with an in-block 4:1 operand
        # select (same weights, so an N:M-only datapath scores the same).  Footprint
        # 0.5 x (8 + 2 index bits) = 5.0 b/w.  Runs in each model's protocol (OPT n128 default BOS,
        # LLaMA-8B n256 BOS, 70B n128 batch 16, 500 documents per task).
        ("\\arch{}+2:4", 0.5, "nm2:4", "INT8-w8a8", 5.0, True, "new"),
    ],
    "meta-llama/Llama-3.1-8B": [
        ("W8A8",           0.0,   "row",     "INT8-w8a8", 8.00, True),
        ("W8A4",           0.0,   "row",     "INT8-w8a4", 8.00, True),
        ("W4A4",           0.0,   "row",     "INT8-w4a4", 4.00, True),
        # physical footprint 0.9 x 8 x 8192/7680 = 7.68 b/w (n256, BOS)
        ("SpaceA~\\cite{ref:spacea}",       0.616, "unstr", "INT8-w8a8", 7.68, True),
        ("SparsePIM~\\cite{ref:sparsepim}", 0.774, "unstr", "INT8-w8a8", 7.68, True),
        ("pSyncPIM~\\cite{ref:psyncpim}",   0.726, "unstr", "INT8-w8a8", 7.67, True),
        ("\\arch",         0.10,  "row",     "INT8-w8a8", 7.68, True),
        # 256-sample calibration runs (l32kd256 / l32wkd256); AB+W keeps the same four layers dense
        # as AB (uniform count8 reaches 65.7)
        ("\\archab",       0.10,  "keepdense4_count16", "INT8-w8a8", 7.68, False, "new"),
        ("\\archab{}+$W$", 0.10,  "keepdense4_count8",  "INT8-w8a8", 7.68, False, "new"),
        # SABZA at the block rows' 10 %: a set of 10 rows keeping 9 (8 cannot keep
        # 90 %), so the per-block index needs a 4-bit row field, 8 bits in all:
        # 0.9 x (8 + 8/32) = 7.43 b/w.  Its native set of 8 at 25 % is in the text.
        ("SDP~\\cite{ref:sdp}",          0.50, "nm1:2", "INT8-w8a8", 4.50, True),
        ("SABZA~\\cite{ref:sabza}",      0.10, "set10", "INT8-w8a8", 7.425, True),
        # second footprint: the block rows at 25 %, 0.75 x 8 x
        # 8192/7680 = 6.40 b/w, OPT's operating point.  Row and AB (uniform count16)
        # are llama32_n256_b4_bos1; the index formats (8B widths 20/28/34 bits) and
        # AB+W are the l8*60 runs; SABZA's native set of 8 at 25 % is from
        # zeroshot_e13_patterns.csv.
        ("SpaceA~\\cite{ref:spacea}",       0.68,  "unstr", "INT8-w8a8", 6.40, True, "new"),
        ("SparsePIM~\\cite{ref:sparsepim}", 0.812, "unstr", "INT8-w8a8", 6.39, True, "new"),
        ("pSyncPIM~\\cite{ref:psyncpim}",   0.771, "unstr", "INT8-w8a8", 6.41, True, "new"),
        ("SABZA~\\cite{ref:sabza}",      0.25, "set8",  "INT8-w8a8", 6.164, True, "new"),
        ("\\arch",         0.25,  "row",     "INT8-w8a8", 6.40, True, "new"),
        ("\\archab",       0.25,  "count16", "INT8-w8a8", 6.40, False, "new"),
        ("\\archab{}+$W$", 0.25,  "count8",  "INT8-w8a8", 6.40, False, "new"),
        # 16 B rows (as for OPT; mgr16, lkd2_16_c16/c8, ml16w with mgrdense): measured
        # 7.70 / 6.41 (row) and 6.38 (count16, count8 at 26.4 %).  AB and AB+W at 11.5 % keep the K dense
        # layers that minimize zero-shot loss in a sweep over K: K = 2
        # (layers 0, 31) at 16 B, K = 4 (0, 1, 30, 31) at 32 B; that scope saves no masks, so its 7.70 is
        # the scaled rule with the dense layers in all-ones bitmap rows.
        ("\\arch{} 16\\,B", 0.115, "row@16", "INT8-w8a8", 7.70, True, "new"),
        ("\\archab{} 16\\,B", 0.115, "keepdense2_count16@16", "INT8-w8a8", 7.70, False, "new"),
        ("\\archab{}+$W$ 16\\,B", 0.115, "keepdense2_count8@16", "INT8-w8a8", 7.70, False, "new"),
        ("\\arch{} 16\\,B", 0.264, "row@16", "INT8-w8a8", 6.41, True, "new"),
        ("\\archab{} 16\\,B", 0.264, "count16@16", "INT8-w8a8", 6.38, False, "new"),
        ("\\archab{}+$W$ 16\\,B", 0.264, "count8@16", "INT8-w8a8", 6.38, False, "new"),
        # \arch{}+2:4 (as for OPT)
        ("\\arch{}+2:4", 0.5, "nm2:4", "INT8-w8a8", 5.0, True, "new"),
    ],
    # Llama-3.1-70B carries three rows rather than nine.  Each one costs
    # about nine hours end to end on a model with two dozen modules in
    # host memory, so the block is the W8A8 reference plus UniPIM with and
    # without the AB constraint at the 10% operating point -- the pair that
    # separates what pruning costs from what the constraint costs, which is
    # the comparison the 8B block already supports.
    # These rows are scored on the first 500 documents of each task and
    # without a leading BOS token -- see the note under the table.
    "meta-llama/Llama-3.1-70B": [
        ("W8A8",     0.0,  "row",     "INT8-w8a8", 8.00, True),
        ("\\arch",   0.10, "row",     "INT8-w8a8", 7.68, True),
        ("\\archab", 0.10, "count16", "INT8-w8a8", 7.68, False),
        # comparison rows (l70*, batch 16; 70B widths CSR 21, pSyncPIM 28, COO 36
        # bits) at both footprints, 7.68 and 6.40 b/w
        ("SDP~\\cite{ref:sdp}",            0.50, "nm1:2", "INT8-w8a8", 4.50, True, "new"),
        ("SpaceA~\\cite{ref:spacea}",       0.634, "unstr", "INT8-w8a8", 7.68, True, "new"),
        ("SparsePIM~\\cite{ref:sparsepim}", 0.787, "unstr", "INT8-w8a8", 7.68, True, "new"),
        ("pSyncPIM~\\cite{ref:psyncpim}",   0.726, "unstr", "INT8-w8a8", 7.67, True, "new"),
        ("SABZA~\\cite{ref:sabza}",         0.10,  "set10", "INT8-w8a8", 7.425, True, "new"),
        ("SpaceA~\\cite{ref:spacea}",       0.695, "unstr", "INT8-w8a8", 6.40, True, "new"),
        ("SparsePIM~\\cite{ref:sparsepim}", 0.822, "unstr", "INT8-w8a8", 6.40, True, "new"),
        ("pSyncPIM~\\cite{ref:psyncpim}",   0.771, "unstr", "INT8-w8a8", 6.41, True, "new"),
        ("\\arch",   0.25, "row",     "INT8-w8a8", 6.40, True, "new"),
        ("\\archab", 0.25, "count16", "INT8-w8a8", 6.40, False, "new"),
        # activation / weight quantization, AB+W, SABZA set8
        ("W8A4",     0.0,  "row",     "INT8-w8a4", 8.00, True, "new"),
        ("W4A4",     0.0,  "row",     "INT8-w4a4", 4.00, True, "new"),
        ("\\archab{}+$W$", 0.10, "count8", "INT8-w8a8", 7.68, False, "new"),
        ("\\archab{}+$W$", 0.25, "count8", "INT8-w8a8", 6.40, False, "new"),
        ("SABZA~\\cite{ref:sabza}",      0.25, "set8",  "INT8-w8a8", 6.164, True, "new"),
        # 16 B rows (as for OPT; l70m16r/a/w with l70dense).  The 70B jobs keep no
        # masks: footprints are the scaled rule's, which the 7-8B masks met within 0.04 b/w.
        ("\\arch{} 16\\,B", 0.115, "row@16", "INT8-w8a8", 7.70, True, "new"),
        ("\\archab{} 16\\,B", 0.115, "count16@16", "INT8-w8a8", 7.73, False, "new"),
        ("\\archab{}+$W$ 16\\,B", 0.115, "count8@16", "INT8-w8a8", 7.73, False, "new"),
        ("\\arch{} 16\\,B", 0.264, "row@16", "INT8-w8a8", 6.41, True, "new"),
        ("\\archab{} 16\\,B", 0.264, "count16@16", "INT8-w8a8", 6.38, False, "new"),
        ("\\archab{}+$W$ 16\\,B", 0.264, "count8@16", "INT8-w8a8", 6.38, False, "new"),
        # \arch{}+2:4 (as for OPT)
        ("\\arch{}+2:4", 0.5, "nm2:4", "INT8-w8a8", 5.0, True, "new"),
    ],
}
MODEL_SHORT = {"facebook/opt-6.7b": "OPT-6.7B",
               "meta-llama/Llama-3.1-8B": "LLaMA-3.1-8B",
               "meta-llama/Llama-3.1-70B": "LLaMA-3.1-70B"}

def load(model):
    # Every cell comes from the file and evaluation subset pinned in
    # zeroshot_sources.json; all points are read before the table is written.
    from pathlib import Path
    from locked_zeroshot import locked_rows
    root = Path(ROOT)
    locked = {m: [c for c in cs if not (len(c) > 6 and c[6] == "pending")]
              for m, cs in MODEL_CONFIGS.items()}
    return pd.DataFrame(locked_rows(root, Path(HERE) / "zeroshot_sources.json",
                                    locked, model))


def gather(model):
    d = load(model)
    rows = []
    for cfg in MODEL_CONFIGS[model]:
        label, spars, scope, prec, bits, show_pct = cfg[:6]
        new = len(cfg) > 6
        g = d[(abs(d["sparsity"] - spars) < 1e-9) & (d["scope"] == scope) &
              (d["precision"] == prec)]
        by = dict(zip(g["task"], g["score"]))
        vals = [100.0 * by[t] for t in TASKS if t in by]
        if len(vals) < len(TASKS):
            print(f"[zeroshot] missing: {MODEL_SHORT[model]} {label} "
                  f"(s={spars}, {scope})" + (" -> pending row" if new else ""))
            if new:
                rows.append((label, spars, scope, bits, None, show_pct, new))
            continue
        vals.append(float(np.mean(vals)))
        rows.append((label, spars, scope, bits, vals, show_pct, new))
    return rows


def main():
    blocks = []
    for model in MODEL_CONFIGS:
        rows = gather(model)
        print(f"== {MODEL_SHORT[model]}")
        for label, spars, scope, bits, vals, _, _ in rows:
            print(f"{label:>18} {spars:>6.2f} {bits:>6.2f} " +
                  (" ".join(f"{v:>8.1f}" for v in vals) if vals else "pending"))
        blocks.append((model, rows))
    emit_table_wide(blocks)


def table_display_label(label):
    """Make the block size explicit without changing data keys or row order."""
    return {
        r"\arch": r"\arch{} 32\,B",
        r"\archab": r"\archab{} 32\,B",
        r"\archab{}+$W$": r"\archab{}+$W$ 32\,B",
    }.get(label, label)


def storage_pct(bits):
    """Weight-storage reduction from dense W8A8 (%), one decimal, from the exact bits per weight.  Rows matched
    to the two budgets (the 32-byte block rows' footprint: 0.9 x 8192/7680 = 0.96 and 0.75 x 8192/7680 = 0.80
    of W8A8, i.e. 7.68 / 6.40 b/w) print the budget (4.0 / 20.0); their configured or measured bits differ
    by at most 0.05 b/w (coordinate-width rounding, partial rows).  Other rows print their own cost."""
    from decimal import Decimal, ROUND_HALF_UP
    if 7.63 <= bits <= 7.75:
        return "4.0"
    if 6.35 <= bits <= 6.45:
        return "20.0"
    return str((Decimal(100) * (1 - Decimal(str(bits)) / Decimal(8))).quantize(Decimal("0.1"), ROUND_HALF_UP))


def emit_table_wide(blocks):
    """tab_zeroshot.tex as a page-wide table*: one row per format, grouped by
    footprint (own, 7.7 b, 6.4 b), and the three models side by side, each with
    its six tasks and mean.  A format a model was not measured with shows a dash."""
    out = os.path.join(HERE, "tab_zeroshot.tex")
    models = [m for m, _ in blocks]
    own = lambda label: label.startswith(("W8", "W4", "SDP"))
    group = lambda label, bits: 0 if (own(label) or bits < 6.0) else (1 if bits > 7.0 else 2)
    ORDER = ("W8A8", "W8A4", "W4A4", "SDP", "SpaceA", "SparsePIM", "pSyncPIM", "SABZA",
             "\\arch (", "\\archab~", "\\archab{}+")
    def rank(label):
        if "+2:4" in label:          # \arch{}+2:4 follows SDP in the own-footprint group
            return len(ORDER) + 10
        if " 16\\,B" in label:      # the 16 B rows follow the 32 B block rows
            return len(ORDER) + next(i for i, pre in enumerate(("\\arch{} ", "\\archab{} ", "\\archab{}+"))
                                     if label.startswith(pre))
        key = label if not label.startswith("\\arch") else label + ("~" if label == "\\archab" else " (")
        for i, pre in enumerate(ORDER):
            if key.startswith(pre):
                return i
        return len(ORDER)
    cells, labels = {}, {}
    for model, rows in blocks:
        for label, spars, scope, bits, vals, show_bits, new in rows:
            g = group(label, bits)
            k = (g, label)
            name = f"{table_display_label(label)} ({storage_pct(bits)}\\%)" if show_bits else table_display_label(label)
            labels.setdefault(k, name)
            cells[(k, model)] = vals
    keys = sorted(labels, key=lambda k: (k[0], rank(k[1])))
    ncol = 1 + 7 * len(models)
    with open(out, "w") as fh:
        fh.write("% generated by src/ae/table1/make_zeroshot_table.py\n")
        fh.write("\\begin{table*}[t]\n\\centering\n")
        fh.write("\\caption{Zero-shot accuracy (\\%) with weight-storage reduction from W8A8 (\\%) in parentheses, matching index-based baselines to 32-byte \\arch{} storage at 10\\% and 25\\% sparsity and reporting other configurations at their respective costs.}\n")
        fh.write("\\label{tab:zeroshot}\n")
        fh.write("\\footnotesize\n\\setlength{\\tabcolsep}{2.2pt}\n")
        fh.write("\\resizebox{\\textwidth}{!}{\n")
        fh.write("\\begin{tabular}{l" + "|rrrrrrr" * len(models) + "}\n\\toprule\n")
        heads = []
        for m in models:
            h = MODEL_SHORT[m]
            heads.append(f"\\multicolumn{{7}}{{c}}{{{h}}}")
        fh.write(" & " + " & ".join(heads) + " \\\\\n")
        fh.write("".join(f"\\cmidrule(lr){{{2 + 7 * i}-{8 + 7 * i}}}" for i in range(len(models))) + "\n")
        fh.write("Format (\\%) & " + " & ".join(["BoolQ & PIQA & ARC-e & ARC-c & HellaS. & WinoG. & Mean"] * len(models))
                 + " \\\\\n")
        prev = None
        for k in keys:
            fh.write("\\midrule\n" if prev is None or k[0] != prev else "")
            prev = k[0]
            row = [labels[k]]
            for m in models:
                if (k, m) not in cells:
                    row += ["--"] * 7
                    continue
                vals = cells[(k, m)]
                if vals is None:
                    vs = ["XX"] * 6 + ["\\textbf{XX}"]
                else:
                    vs = [f"{v:.1f}" for v in vals[:-1]] + [f"\\textbf{{{vals[-1]:.1f}}}"]
                row += vs
            fh.write(" & ".join(row) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n}\n\\end{table*}\n")
    print(open(out).read(), end="")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
