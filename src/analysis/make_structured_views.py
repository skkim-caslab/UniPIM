"""Build the canonical C4 perplexity table the figure scripts read.

Measurements arrive in two schemas. The older sweeps wrote
`structured_ppl_<shard>.csv` (C4 only); `run_accuracy.sh` writes
`accuracy_<shard>.csv`, which carries a `dataset` column the figure scripts
cannot parse. Worse, the two overlap: the same (model, scope, sparsity) was
measured in several sessions, and the plot scripts used to glob every
`structured_ppl_*.csv` and concatenate, so which value a figure drew was
decided by filename order.

That is not a cosmetic problem. A coarse ladder biases the tolerated-sparsity
threshold downward — measured three times, always the same direction, up to
20% relative — so silently mixing a 3-point
ladder into a 0.05-step curve corrupts the headline number.

This resolves the overlap once, by explicit precedence, into a single
`structured_ppl_canon.csv`. First source listed wins a given
(model, precision, scope, sparsity, group_bytes, agg); later sources only
fill gaps. Every superseded input belongs in `legacy/`, so the figures see
exactly one value per cell.

  python make_structured_views.py            # write, then report provenance
  python make_structured_views.py --dry-run  # report only
"""
import argparse
import csv
import math
import os
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
SPARSEGPT = os.path.normpath(os.path.join(HERE, "..", "..", "data", "pruning"))
OUT = os.path.join(SPARSEGPT, "structured_ppl_canon.csv")
FIELDS = ["model", "precision", "sparsity", "group_bytes", "agg", "scope", "ppl"]
PRECISION = "INT8-w8a8"          # the paper's operating point

# Highest precedence first. The coverage fill is preferred everywhere
# it reaches: one session per model, 0.05 steps, dense point included.
SOURCES = [
    # --- coverage fill: row/count16/count8, s=0-0.50 -----------------
    ("accuracy_covopt.csv",      "accuracy"),
    ("accuracy_covbloom.csv",    "accuracy"),
    ("accuracy_cov3b.csv",       "accuracy"),
    ("accuracy_cov70b.csv",      "accuracy"),
    ("accuracy_deepseek.csv",    "accuracy"),
    ("accuracy_qwen.csv",        "accuracy"),
    # --- older sweeps, kept for the cells the fill does not cover -----------
    ("structured_ppl_llama.csv",   "structured"),  # 8B curves + G surface
    ("structured_ppl_llama70a.csv", "structured"), # 70B row 0-0.15
    ("structured_ppl_llama70b.csv", "structured"), # 70B row 0.20-0.30
    # 8B's only W8A8 dense measurement; the fill never swept this model, so it
    # contributes the s=0 point to curves structured_ppl_llama.csv owns
    ("accuracy_cov8b.csv",       "accuracy"),
    ("structured_ppl_opt.csv",     "structured"),  # OPT count1/2/4
    ("structured_ppl_bloom.csv",   "structured"),  # BLOOM count1/2/4
    ("structured_ppl_optcol.csv",  "structured"),  # col — no replacement
    ("structured_ppl_optbank.csv", "structured"),  # bank16 — no replacement
    # Fig. 12(e) for every model: count1/2/4 at s=0.25, n128,
    # C4 only (jobs bank*).  Their
    # row point is a same-session check; the fill's row curve keeps precedence.
    ("accuracy_bankq7.csv",      "accuracy"),
    ("accuracy_bankd7.csv",      "accuracy"),
    ("accuracy_bankd8.csv",      "accuracy"),
    ("accuracy_bank3b.csv",      "accuracy"),
    ("accuracy_bank70.csv",      "accuracy"),
]

# Deliberately excluded, with the reason, so a later reader does not "fix"
# the omission by adding them back:
EXCLUDED = OrderedDict([
    ("accuracy_opt.csv",
     "3-point ladder {0,0.10,0.25}; superseded by accuracy_covopt.csv, and "
     "mixing it back in is exactly the coarse-ladder bias"),
    ("accuracy_lev_gb16.csv", "group_bytes=16 lever study, not the 32 B format"),
    ("accuracy_lev_gb32.csv", "lever-study session; curves come from the fill"),
    ("accuracy_lev_cal256.csv", "nsamples=256 lever study"),
    ("accuracy_lev_cal512.csv", "nsamples=512 lever study"),
    ("accuracy_llamakd.csv",
     "allocation scopes (keepdense*/owl) for the allocation table, not a "
     "retention-scope curve"),
    ("accuracy_kdcheck.csv", "verification rerun"),
    ("accuracy_llama8bcheck.csv", "verification rerun"),
    ("accuracy_dupcheck.csv", "verification rerun"),
    ("accuracy_dupcheck2.csv", "verification rerun"),
    ("accuracy_dupcheck3.csv", "verification rerun"),
    ("accuracy_opverify_dsq.csv", "verification rerun"),
    ("accuracy_opverify_dsl.csv", "verification rerun"),
    ("accuracy_opverify_q25.csv", "verification rerun"),
])


# Precedence is resolved per (model, scope) — a whole curve — not per cell.
# Taking the gaps of one session's ladder from another is how a curve ends up
# with a kink no measurement produced, and how an off-ladder point (OPT had
# row/count16 at s=0.125 from an older sweep) lands between two points of a
# newer 0.05-step run.
#
# One exception, because the paper quotes both halves: Llama-3.1-70B count16
# is genuinely spliced — s=0.05-0.20 from the coverage fill, s=0.25-0.30 from
# the earlier sweep. Caveat: the +50%
# crossing falls in the seam, so the threshold moves by about 0.005 and 70B
# thresholds must not be quoted to three decimals.
MERGE_OK = {
    ("meta-llama/Llama-3.1-70B", "count16"),
    # one run split across two shards by sparsity range, not two sessions
    ("meta-llama/Llama-3.1-70B", "row"),
    # structured_ppl_llama.csv holds every 8B curve from s=0.05 up;
    # accuracy_cov8b.csv supplies the s=0 dense point it lacks
    ("meta-llama/Llama-3.1-8B", "row"),
}


def key_of(r):
    return (r["model"], r["precision"], f'{float(r["sparsity"]):.6f}',
            r["scope"], r.get("group_bytes", ""), r.get("agg", ""))


def load(path, kind):
    """Rows of one source: C4 only, W8A8 only, finite perplexities only.

    A few legacy rows carry the bare `INT8` precision tag rather than
    `INT8-w8a8`. Those were stand-ins measured before the W8A8 point existed
    — on Llama-3.1-8B the stand-in read 9.538 against a true 9.678, +1.5% —
    and the figure scripts already filter them out, so they are dropped here
    rather than silently competing for a cell.
    """
    out, dropped, offprec = [], 0, 0
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if kind == "accuracy" and r.get("dataset") != "c4":
                continue
            if r.get("precision") != PRECISION:
                offprec += 1
                continue
            try:
                p = float(r["ppl"])
            except (TypeError, ValueError):
                dropped += 1
                continue
            if not math.isfinite(p):
                dropped += 1
                continue
            out.append({k: r.get(k, "") for k in FIELDS})
    return out, dropped, offprec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    table, provenance, nonfinite = OrderedDict(), Counter(), Counter()
    offspec = Counter()
    claimed, spliced = {}, set()
    missing = []
    for name, kind in SOURCES:
        # retired inputs live in legacy/ so the figure scripts' glob over
        # structured_ppl_*.csv sees the canonical table and nothing else
        path = os.path.join(SPARSEGPT, name)
        if not os.path.exists(path):
            path = os.path.join(SPARSEGPT, "legacy", name)
        if not os.path.exists(path):
            missing.append(name)
            continue
        rows, dropped, offprec = load(path, kind)
        nonfinite[name] = dropped
        offspec[name] = offprec
        for r in rows:
            curve = (r["model"], r["scope"])
            if curve in claimed and claimed[curve] != name \
                    and curve not in MERGE_OK:
                continue            # a higher-precedence source owns this curve
            k = key_of(r)
            if k in table:
                continue
            table[k] = r
            claimed.setdefault(curve, name)
            provenance[name] += 1
            if claimed[curve] != name:
                spliced.add(curve)

    print(f"[canon] {len(table)} unique (model, precision, scope, sparsity) cells")
    for name, _ in SOURCES:
        if name in provenance:
            notes = []
            if nonfinite[name]:
                notes.append(f"{nonfinite[name]} non-finite")
            if offspec[name]:
                notes.append(f"{offspec[name]} off-precision")
            extra = f"  [{', '.join(notes)} dropped]" if notes else ""
            print(f"  {provenance[name]:>4} cells  {name}{extra}")
    for name in missing:
        print(f"     -- missing   {name}")
    for m, sc in sorted(spliced):
        print(f"[canon] spliced across sessions (allowed): {m} {sc}")
    if any(nonfinite.values()):
        print("[canon] non-finite perplexities are dropped, not plotted as 0; "
              "they are holes in the curve and need explaining at the source")

    if args.dry_run:
        return
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(table.values(),
                        key=lambda r: (r["model"], r["scope"],
                                       float(r["sparsity"]))):
            w.writerow(r)
    print(f"[canon] wrote {os.path.relpath(OUT, HERE)}")


if __name__ == "__main__":
    main()
