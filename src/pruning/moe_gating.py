"""MoE expert-gating analysis -- does routing look like the block sparsity
\arch already executes, and does it carry the same all-bank skew?

An MoE layer routes each token to top-k of E expert FFNs. That is a
block-granular, input-dependent gating decision: exactly what \arch's bitmap
expresses as a runtime write, and exactly the form of the KV eviction in
Sec. VI. This script instruments a real MoE model (OLMoE-1B-7B) and measures
two things the paper's Discussion (Sec. V-G) claims:

  (A) Activation is block-sparse. Per token only k of E experts fire; we report
      the per-expert load (how often each expert is chosen) and the fraction of
      experts a token activates.

  (B) Gating carries input-index skew. Treat a cohort of B tokens as the B
      lanes of one all-bank step; the experts that must be loaded for the
      cohort are the UNION of their selected experts. |U|/n (n = top-k) is the
      same skew metric as fig:union: 1 means the cohort agrees on its experts
      (lockstep-friendly), E/k means every lane wants different experts
      (regresses to loading all experts). This is the obstacle \archab removes.

Router logits are captured by hooking each layer's gate Linear; top-k and E
come from the model config, so no architecture-specific code is needed.

  python moe_gating.py --model allenai/OLMoE-1B-7B-0924 --nsamples 32 \
      --banks 2 4 8 16 32

Outputs (shard = 'olmoe' by default):
  moe_load_<shard>.csv    layer, expert, count, frac         (per-expert load)
  moe_union_<shard>.csv   model, layer, banks, top_k, n_experts, U_over_n
"""
import argparse
import csv
import os

import numpy as np
import torch

from datautils import get_loaders


def load_model(model_id, dtype):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype,
                                             trust_remote_code=True)
    m.eval()
    return m


def find_gates(model):
    """Return {layer_index: gate_linear} for every MoE router in the model.

    The router is the Linear whose out_features equals the expert count; it is
    conventionally named '...gate' and sits beside an 'experts' ModuleList.
    """
    ne = getattr(model.config, "num_experts",
                 getattr(model.config, "num_local_experts", None))
    gates = {}
    idx = 0
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.endswith("gate") \
                and ne is not None and mod.out_features == ne:
            gates[idx] = (name, mod)
            idx += 1
    return gates


@torch.no_grad()
def collect(model, enc, dev, seqlen, nsamples, top_k):
    """Run nsamples sequences and record, per MoE layer, the top-k expert set
    of every token. Returns {layer: LongTensor[num_tokens, top_k]}."""
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc
    n = min(nsamples, ids.numel() // seqlen)

    gates = find_gates(model)
    if not gates:
        raise SystemExit("[moe] no router gates found -- is this an MoE model?")
    print(f"[moe] {len(gates)} MoE layers, top_k={top_k}")

    captured = {i: [] for i in gates}
    handles = []

    def mk_hook(i):
        def hook(mod, inp, out):
            logits = out[0] if isinstance(out, tuple) else out
            logits = logits.reshape(-1, logits.shape[-1]).float()
            topk = logits.topk(top_k, dim=-1).indices.cpu()   # [tokens, k]
            captured[i].append(topk)
        return hook

    for i, (name, mod) in gates.items():
        handles.append(mod.register_forward_hook(mk_hook(i)))

    for s in range(n):
        batch = ids[:, s * seqlen:(s + 1) * seqlen].to(dev)
        model(batch)
        print(f"  seq {s+1}/{n}")

    for h in handles:
        h.remove()
    return {i: torch.cat(v, dim=0) for i, v in captured.items() if v}


def union_over_n(topk_rows, banks):
    """Mean |U|/top_k over consecutive `banks`-token cohorts.

    topk_rows: LongTensor[num_tokens, top_k]. Each cohort of `banks` tokens is
    one all-bank step; the union of their expert sets is what must be loaded.
    """
    T, k = topk_rows.shape
    rows = topk_rows.tolist()
    ratios = []
    for r0 in range(0, T - banks + 1, banks):
        u = set()
        for r in range(r0, r0 + banks):
            u.update(rows[r])
        ratios.append(len(u) / k)
    return float(np.mean(ratios)) if ratios else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    ap.add_argument("--dataset", default="c4")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--banks", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    ap.add_argument("--shard", default="olmoe")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, torch.float16).to(dev)
    cfg = model.config
    E = getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", None))
    top_k = getattr(cfg, "num_experts_per_tok", getattr(cfg, "top_k", None))
    print(f"[moe] E={E} experts, top_k={top_k}")

    # OLMoE ships a GPTNeoX tokenizer that has no slow variant, but datautils'
    # get_tokenizer forces use_fast=False -- inject a fast tokenizer instead.
    import datautils
    from transformers import AutoTokenizer
    datautils.get_tokenizer = lambda m: AutoTokenizer.from_pretrained(
        m, use_fast=True, trust_remote_code=True)
    _, enc = get_loaders(args.dataset, seed=args.seed, model=args.model,
                         seqlen=args.seqlen)
    routes = collect(model, enc, dev, args.seqlen, args.nsamples, top_k)

    # ---- (A) per-expert load --------------------------------------------
    load_path = f"moe_load_{args.shard}.csv"
    with open(load_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "expert", "count", "frac"])
        for i, topk in routes.items():
            counts = torch.bincount(topk.reshape(-1), minlength=E)
            tot = int(counts.sum())
            for e in range(E):
                w.writerow([i, e, int(counts[e]),
                            f"{counts[e].item()/tot:.6f}"])
    # a compact per-layer summary to stdout: how concentrated is the load
    print(f"\n{'layer':>6}{'experts used':>14}{'load CV':>10}"
          f"{'top-1 share':>13}")
    for i, topk in routes.items():
        counts = torch.bincount(topk.reshape(-1), minlength=E).float()
        frac = counts / counts.sum()
        used = int((counts > 0).sum())
        cv = float(frac.std() / frac.mean())
        print(f"{i:>6}{used:>10}/{E:<3}{cv:>10.2f}{frac.max().item():>12.1%}")

    # ---- (B) expert-gating union ----------------------------------------
    union_path = f"moe_union_{args.shard}.csv"
    with open(union_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "layer", "banks", "top_k", "n_experts",
                    "U_over_n"])
        print(f"\n{'banks':>6}" + "".join(f"L{i:>5}" for i in
                                          sorted(routes)[:6]) + "   mean")
        for B in args.banks:
            per_layer = {}
            for i, topk in routes.items():
                r = union_over_n(topk, B)
                per_layer[i] = r
                w.writerow([args.model, i, B, top_k, E, f"{r:.4f}"])
            row = f"{B:>6}" + "".join(f"{per_layer[i]:>6.2f}"
                                     for i in sorted(routes)[:6])
            mean = np.mean(list(per_layer.values()))
            ceil = min(E, B * top_k) / top_k
            print(f"{row}   {mean:.2f}  (ceil {ceil:.1f}, ideal 1.0)")

    print(f"\nSaved: {load_path}, {union_path}")


if __name__ == "__main__":
    main()
