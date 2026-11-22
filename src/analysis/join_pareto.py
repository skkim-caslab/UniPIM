"""Join accuracy points with validated throughput into loss-vs-speedup rows.

Inputs
  --losses CSV   columns: model, group_bytes, sparsity, scope, dense_mean_percent,
                 sparse_mean_percent, loss_pp  (one row per measured
                 point; one dense control per row, same protocol as the sparse run)
  --sweep CSV    data/simulator/throughput.csv (simulator, DensePIM = 1)
  --corrections JSON  {model-substring: {sparsity: {"row": factor}}} real-mask /
                 analytic factor for independent pruning + window, per
                 model family whose masks were dumped; missing -> uncorrected, flagged

Throughput per point: count16 -> simulator `archab` at that sparsity (AB = compute
bound; matches the cycle model to 0.3 %); row -> simulator `archab_w8` x correction
(the window cannot remove the slowest bank's excess density); 16 B blocks use the
32 B latency (cycle model: next-pairing within 1 % of 32 B) and are flagged.
Sparsities not on the sweep grid are linearly interpolated in latency.
Each selected sweep models one decoder layer at 1K context and batch 1.
layer_steps_per_s = 1/latency is a per-layer rate. The legacy
model_tokens_per_s_32layers columns are always a 32-layer normalization,
including Qwen rows: Qwen's actual 28-layer modeled decoder rate is 32/28
times this reference. Repeating the layer excludes embedding
and the output head, so it is not measured end-to-end throughput. Surrogate
shape/granularity rows remain flagged and must not claim model-specific rates.

Output: a table and CSV with loss_pp, speedup_vs_densepim, provenance flags.
"""
import argparse
import csv
import json
import math

import numpy as np


def load_sweep(path):
    lat = {}
    for r in csv.DictReader(open(path)):
        lat.setdefault(r["config"], {})[float(r["sparsity"])] = float(r["latency"])
    return lat


def latency_at(curve, s):
    xs = sorted(curve)
    if s in curve:
        return curve[s], False
    return float(np.interp(s, xs, [curve[x] for x in xs])), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--losses", required=True, nargs="+")
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--sweep-qwen", default=None, help="bs=1 sweep of the Qwen2.5-7B-shaped layer (d 3584, 28/4 heads, gated 18944); used for Qwen-family rows")
    ap.add_argument("--sweep-llama", default=None, help="bs=1 sweep of the LLaMA-8B-shaped layer (GQA, gated FFN); used for LLaMA rows when given")
    ap.add_argument("--sweep-3b", default=None, help="bs=1 sweep of the LLaMA-3.2-3B-shaped layer (d 3072, 24/8 heads, gated 8192); used for 3B rows when given")
    ap.add_argument("--corrections", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lat_default = load_sweep(a.sweep)
    lat_llama = load_sweep(a.sweep_llama) if a.sweep_llama else None
    lat_qwen = load_sweep(a.sweep_qwen) if a.sweep_qwen else None
    lat_3b = load_sweep(a.sweep_3b) if a.sweep_3b else None
    corr = json.load(open(a.corrections)) if a.corrections else {}
    rows = []
    for f in a.losses:
        for r in csv.DictReader(open(f)):
            s = float(r["sparsity"]); scope = r["scope"]; gb = int(float(r.get("group_bytes", 32)))
            flags = []
            model_text = (r.get("model", "") + " " + r.get("sparse_run", "") + " " + r.get("source", "")).lower()
            is_qwen = "qwen" in model_text
            is_llama = ("llama" in model_text) and not is_qwen
            is_3b = is_llama and "3.2-3b" in model_text
            if is_qwen and lat_qwen is not None:
                lat, sim_shape = lat_qwen, "qwen7b-shape"
            elif is_3b and lat_3b is not None:
                lat, sim_shape = lat_3b, "llama3b-shape"
            elif is_llama and lat_llama is not None:
                lat, sim_shape = lat_llama, "llama8b-shape"
            else:
                lat, sim_shape = lat_default, "opt6.7b-shape"
            dense = lat["densepim"][0.0]
            if is_3b and lat_3b is None and lat_llama is not None:
                flags.append("3B-uses-8B-shape-ratio")
            if scope.startswith("count"):
                l, interp = latency_at(lat["archab"], s); cfg = "archab"
            else:
                l, interp = latency_at(lat["archab_w8"], s); cfg = "archab_w8"
                text = (r.get("model", "") + " " + r.get("sparse_run", "") + " " + r.get("source", "")).lower()
                fam = next((k for k in corr if not k.startswith("_") and k.lower() in text), None)
                if fam is None:
                    fam = next((v for k, v in corr.get("_aliases", {}).items() if k.lower() in text), None)
                # correction keys are written as the sparsity ('0.10', '0.025'); f"{s:.2f}" alone
                # would round 0.025 to '0.03' and miss it
                c = next((corr[fam][k].get("row") for k in (f"{s:.2f}", f"{s:.3f}", f"{s:g}")
                          if fam and k in corr[fam]), None) if fam else None
                if c is None:
                    flags.append("row-correction-missing")
                else:
                    l = l / c; flags.append(f"row-corrected(mask {fam}) x{c:.3f}")
            if interp:
                flags.append("latency-interpolated")
            if gb != 32:
                flags.append("16B-uses-32B-latency")
            rows.append(dict(model=r.get("model", r.get("sparse_run", "")), group_bytes=gb, sparsity=s, scope=scope,
                             dense_acc=float(r["dense_mean_percent"]), sparse_acc=float(r["sparse_mean_percent"]),
                             loss_pp=float(r["loss_pp"]), sim_config=cfg, sim_shape=sim_shape, speedup_vs_densepim=dense / l,
                             layer_steps_per_s=1.0 / l, densepim_layer_steps_per_s=1.0 / dense,
                             model_tokens_per_s_32layers=1.0 / (32 * l), densepim_model_tokens_per_s_32layers=1.0 / (32 * dense),
                             flags=";".join(flags), source=f.split("/")[-1]))
    rows.sort(key=lambda r: (r["model"], r["group_bytes"], r["scope"], r["sparsity"]))
    print(f"{'model':<26}{'gb':>3}{'s':>6}{'scope':<9}{'dense':>7}{'sparse':>7}{'loss pp':>8}{'speedup':>9}  flags")
    for r in rows:
        print(f"{r['model'][:26]:<26}{r['group_bytes']:>3}{r['sparsity']:>6.2f}{r['scope']:<9}{r['dense_acc']:>7.1f}{r['sparse_acc']:>7.1f}{r['loss_pp']:>8.2f}{r['speedup_vs_densepim']:>9.3f}  {r['flags']}")
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print("->", a.out)


if __name__ == "__main__":
    main()
