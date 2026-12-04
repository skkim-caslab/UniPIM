"""Step 4: compare the regenerated results with the released ones and check
the paper's headline claims on the regenerated numbers.

    python3 ae/scripts/4_compare.py            # writes ae/out/summary.md

Compared
  1. synthesis reports   chip area and critical-path arrival of every report
                         in data/synthesis/int8/
  2. simulator sweep     decode latency of every (design, sparsity) point of
                         data/simulator/throughput.csv
  3. figure numbers      the values the figure scripts print for Fig. 12(a)
                         (speedup over the NPU), Fig. 12(b) (energy saved vs
                         the NPU), Fig. 12(c) context (energy saved vs DensePIM)
                         and Table III (area overhead and delay)
  4. paper claims        ranges stated in the abstract, recomputed from the
                         regenerated numbers

Exit status: 0 when every check passes, 1 otherwise.
"""
import csv
import glob
import os
import re
import sys

AE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.environ.get("AE_OUT", os.path.join(AE, "out"))
WORK = os.path.join(OUT, "work")
RELEASED = os.path.join(OUT, "released")
LOGS = os.path.join(OUT, "logs")

# tolerances (relative for raw data, absolute for the printed figure values)
TOL_SYNTH = 0.02      # 2 % on area / delay
TOL_LAT = 0.02        # 2 % on simulated latency
TOL_SPEEDUP = 0.05    # 0.05x on speedup over the NPU
TOL_PP = 1.0          # 1 percentage point on energy savings and area overhead

lines = []            # markdown summary
failed = []


def out(s=""):
    print(s)
    lines.append(s)


def check(name, ok, detail):
    out(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    if not ok:
        failed.append(name)


# --------------------------------------------------------------------------
# 1. synthesis reports
# --------------------------------------------------------------------------
def synth_metrics(path):
    t = open(path).read()
    top = re.findall(r"Chip area for top module '\\?[\w$\\]+':\s*([\d.]+)", t)
    mods = re.findall(r"Chip area for module '\\?[\w$\\]+':\s*([\d.]+)", t)
    area = float(top[-1]) if top else (max(map(float, mods)) if mods else None)
    arr = re.findall(r"^\s+([\d.]+)\s+data arrival time", t, re.M)
    return {"area": area, "delay": float(arr[0]) if arr else None}


def rel(a, b):
    if a is None or b is None:
        return None
    return abs(a - b) / abs(b) if b else abs(a - b)


def compare_synthesis():
    out("## 1. Synthesis reports (`data/synthesis/int8/`)")
    out()
    out("| report | area (um^2) released / reproduced | delay (ps) released / reproduced |")
    out("|---|---|---|")
    worst = {"area": (0.0, ""), "delay": (0.0, "")}
    missing, absent = [], []
    for ref in sorted(glob.glob(os.path.join(RELEASED, "data/synthesis/int8/*.out"))):
        name = os.path.basename(ref)
        new = os.path.join(WORK, "data/synthesis/int8", name)
        if not os.path.exists(new):
            missing.append(name)
            continue
        a, b = synth_metrics(ref), synth_metrics(new)
        cells = []
        for k in ("area", "delay"):
            if a[k] is not None and b[k] is None:
                absent.append(f"{name} {k}")
            d = rel(b[k], a[k])
            if d is not None and d > worst[k][0]:
                worst[k] = (d, name)
            cells.append(" / ".join("--" if v is None else f"{v:,.1f}" for v in (a[k], b[k])))
        out(f"| {name} | " + " | ".join(cells) + " |")
    out()
    out("| check | result | detail |")
    out("|---|---|---|")
    check("synthesis reports present", not missing and not absent,
          "all reports and metrics regenerated" if not (missing or absent)
          else "missing: " + ", ".join(missing + absent))
    for k, label in (("area", "chip area"), ("delay", "critical-path delay")):
        d, n = worst[k]
        check(f"synthesis {label} matches", d <= TOL_SYNTH,
              f"max relative difference {100*d:.2f}%" + (f" ({n})" if n else "")
              + f", tolerance {100*TOL_SYNTH:.0f}%")
    out()


# --------------------------------------------------------------------------
# 2. simulator sweep
# --------------------------------------------------------------------------
def load_lat(path):
    return {(r["config"], round(float(r["sparsity"]), 4)): float(r["latency"])
            for r in csv.DictReader(open(path))}


def compare_simulation():
    out("## 2. Simulator sweep (`data/simulator/throughput.csv`)")
    out()
    ref_p = os.path.join(RELEASED, "data/simulator/throughput.csv")
    new_p = os.path.join(WORK, "data/simulator/throughput.csv")
    out("| check | result | detail |")
    out("|---|---|---|")
    if not os.path.exists(new_p):
        check("simulator sweep present", False, f"{new_p} not found")
        out()
        return
    ref, new = load_lat(ref_p), load_lat(new_p)
    miss = sorted(set(ref) - set(new))
    check("simulator sweep complete", not miss,
          f"{len(new)} of {len(ref)} points" + (f"; missing e.g. {miss[:3]}" if miss else ""))
    per = {}
    for k in set(ref) & set(new):
        per[k[0]] = max(per.get(k[0], 0.0), rel(new[k], ref[k]))
    worst = max(per.values()) if per else 1.0
    check("simulated latency matches", worst <= TOL_LAT,
          f"max relative difference {100*worst:.3f}% over {len(per)} designs (tolerance {100*TOL_LAT:.0f}%)")
    out()
    out("| design | max relative latency difference |")
    out("|---|---|")
    for c in sorted(per):
        out(f"| {c} | {100*per[c]:.3f}% |")
    out()


# --------------------------------------------------------------------------
# 3. numbers printed by the figure scripts
# --------------------------------------------------------------------------
def parse_table(text, title):
    """{column: {budget: value}} of a budget-indexed table printed under title."""
    rows = text.splitlines()
    for i, l in enumerate(rows):
        if l.strip() == title:
            cols = re.split(r"\s{2,}", rows[i + 1].strip())[1:]
            tab = {c: {} for c in cols}
            for l2 in rows[i + 2:]:
                if not l2.strip() or not re.match(r"^\s*\d", l2):
                    break
                vals = l2.split()
                b = float(vals[0])
                for c, v in zip(cols, vals[1:]):
                    tab[c][b] = float(v.rstrip("x%"))
            return tab
    return {}


def parse_hw(text):
    """Table III: total overhead (%), DensePIM delay (ps) and
    {row: (area um^2, overhead %, delay ps)}."""
    m = re.search(r"textbf\{\+([\d.]+)\\%\}", text)
    base = re.search(r"^DensePIM & [\d,]+ & [\d.]+\\% & \S+ & (\d+)", text, re.M)
    rows = {}
    for lbl, area, pct, dly in re.findall(
            r"^\s{2}(\S.*?)\s+area=\s*([\d,]+) um\^2 \(\+([\d.]+)\\%\)\s+state=\s*\S+B"
            r"\s+delay=\s*(\S+)ps", text, re.M):
        num = lambda v: None if v.startswith("--") else float(v.replace(",", ""))
        rows[lbl] = (num(area), float(pct), num(dly))
    return ((float(m.group(1)) if m else None),
            (float(base.group(1)) if base else None), rows)


def max_diff(a, b):
    d = [abs(a[c][k] - b[c][k]) for c in a if c in b for k in a[c] if k in b[c]]
    return max(d) if d else None


def col(tab, prefix):
    for c in tab:
        if c.startswith(prefix):
            return tab[c]
    return {}


def compare_figures():
    out("## 3. Figure and table values (reproduced vs released)")
    out()
    paths = {k: os.path.join(LOGS, f"figures_{k}.log") for k in ("reproduced", "released")}
    out("| check | result | detail |")
    out("|---|---|---|")
    if not all(os.path.exists(p) for p in paths.values()):
        check("figure logs present", False, "run step 3 (figures) first")
        out()
        return None
    txt = {k: open(p).read() for k, p in paths.items()}
    sp = {k: parse_table(t, "speedup over NPU") for k, t in txt.items()}
    en = {k: parse_table(t, "vs NPU") for k, t in txt.items()}
    ed = {k: parse_table(t, "vs DensePIM") for k, t in txt.items()}
    hw = {k: parse_hw(t) for k, t in txt.items()}

    d = max_diff(sp["reproduced"], sp["released"])
    check("Fig. 12(a) speedup over NPU", d is not None and d <= TOL_SPEEDUP,
          f"max difference {d:.3f}x over all designs and PPL budgets" if d is not None else "not parsed")
    d = max_diff(en["reproduced"], en["released"])
    check("Fig. 12(b) energy saved vs NPU", d is not None and d <= TOL_PP,
          f"max difference {d:.2f} pp" if d is not None else "not parsed")
    d = max_diff(ed["reproduced"], ed["released"])
    check("Fig. 12(c) energy vs DensePIM", d is not None and d <= TOL_PP,
          f"max difference {d:.2f} pp" if d is not None else "not parsed")
    a, b = hw["reproduced"][0], hw["released"][0]
    ok = a is not None and b is not None and abs(a - b) <= TOL_PP
    check("Table III total area overhead", ok,
          f"+{a}% reproduced vs +{b}% released" if a is not None and b is not None else "not parsed")
    rr, rl = hw["reproduced"][2], hw["released"][2]
    dp = max((abs(rr[k][1] - rl[k][1]) for k in rl if k in rr), default=None)
    check("Table III per-module overhead", dp is not None and dp <= 0.1 and len(rr) == len(rl),
          f"max difference {dp:.1f} pp over {len(rr)} modules" if dp is not None else "not parsed")
    dd = [rel(rr[k][2], rl[k][2]) for k in rl if k in rr]
    ok = dd and all(d is not None for d in dd) and max(dd) <= TOL_SYNTH
    check("Table III module delay", ok,
          f"max relative difference {100*max(d for d in dd if d is not None):.2f}%" if dd and any(d is not None for d in dd) else "not parsed")
    out()
    out("Table III rows, released / reproduced:")
    out()
    out("| module | area (um^2) | overhead | delay (ps) |")
    out("|---|---|---|---|")
    fmt = lambda v: "--" if v is None else f"{v:,.0f}"
    for k in rl:
        x, y = rl[k], rr.get(k, (None,) * 3)
        out(f"| {k} | {fmt(x[0])} / {fmt(y[0])} | +{x[1]}% / +{y[1]}% | "
            f"{fmt(x[2])} / {fmt(y[2])} |")
    out()
    return sp["reproduced"], en["reproduced"], ed["reproduced"], hw["reproduced"]


# --------------------------------------------------------------------------
# 4. headline claims of the paper on the regenerated numbers
# --------------------------------------------------------------------------
def rng(v):
    return min(v), max(v)


def check_claims(res):
    out("## 4. Paper claims recomputed from the reproduced data (OPT-6.7B, C4 PPL budgets 16-30)")
    out()
    out("| claim (paper) | result | reproduced |")
    out("|---|---|---|")
    if res is None:
        check("claims", False, "figure values unavailable")
        return
    sp, en, ed, hw = res
    ab = col(sp, "UniPIM-AB (32")
    dp, spim = col(sp, "DensePIM"), col(sp, "SparsePIM")
    if not (ab and dp and spim):
        check("claims", False, "speedup table not parsed")
        return
    bud = sorted(ab)
    lo, hi = rng([ab[b] for b in bud])
    check("UniPIM-AB 2.2-2.7x NPU throughput", 2.15 <= lo and hi <= 2.75, f"{lo:.2f}-{hi:.2f}x")
    g = max(ab[b] / dp[b] - 1 for b in bud)
    check("up to 29% over quantized DensePIM", 0.26 <= g <= 0.32, f"up to {100*g:.1f}%")
    g = max(ab[b] / spim[b] for b in bud if b in spim)
    check("up to 2.1x SparsePIM throughput", 2.0 <= g <= 2.2, f"up to {g:.2f}x")
    ab16 = col(sp, "UniPIM-AB (16")
    if ab16:
        lo, hi = rng([ab16[b] for b in bud if b in ab16])
        check("16 B blocks: 2.3-2.8x NPU throughput", 2.25 <= lo and hi <= 2.85, f"{lo:.2f}-{hi:.2f}x")
    e = col(en, "UniPIM-AB (3")
    lo, hi = rng([e[b] for b in bud if b in e])
    check("81-84% lower energy than NPU", 80.0 <= lo and hi <= 85.0, f"{lo:.1f}-{hi:.1f}%")
    e20 = e.get(20.0)
    e = col(ed, "UniPIM-AB (3")
    lo, hi = rng([e[b] for b in bud if b in e])
    check("7-23% lower energy than DensePIM", 6.0 <= lo and hi <= 24.0, f"{lo:.1f}-{hi:.1f}%")
    if 20.0 in e and e20 is not None:
        check("PPL budget 20: 16% vs DensePIM, ~82% vs NPU",
              15.0 <= e[20.0] <= 17.0 and 81.0 <= e20 <= 83.0, f"{e[20.0]:.1f}% / {e20:.1f}%")
    ov, base, rows = hw
    check("6.2% area overhead (Table III)", ov is not None and abs(ov - 6.2) <= 0.2, f"+{ov}%")
    dl = [r[2] for r in rows.values() if r[2] is not None]
    ok = base is not None and dl and len(dl) == len(rows) and max(dl) < base
    check("no added module exceeds the datapath critical path (Table III)", ok,
          f"longest {max(dl):,.0f} ps < DensePIM {base:,.0f} ps" if base is not None and dl else "not parsed")
    out()


def main():
    out("# UniPIM artifact evaluation: comparison summary")
    out()
    env = os.path.join(LOGS, "environment.txt")
    if os.path.exists(env):
        out("```")
        out(open(env).read().rstrip())
        out("```")
        out()
    compare_synthesis()
    compare_simulation()
    res = compare_figures()
    check_claims(res)
    out("Figures: `ae/out/figures/reproduced/` (from regenerated data) and "
        "`ae/out/figures/released/` (from released data).")
    out()
    out(f"**{'ALL CHECKS PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}**")
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {os.path.join(OUT, 'summary.md')}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
