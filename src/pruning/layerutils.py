"""Shared per-layer sparsity helpers (extracted so opt/llama/bloom agree).

Spec grammar accepted by --layer-sparsities:
  1) CSV      : '0.2,0.3,0.4,...'   (length == num_layers)
  2) tokens   : '0:0.1,1:0.2,5-7:0.5,*:0.3'
                single index 'i:v', inclusive range 'a-b:v', default '*:v'
"""


def _validate_value(v: float):
    if not (0.0 <= v < 1.0):
        raise ValueError(f"Sparsity must be in [0,1), got {v}.")


def _validate_sparsities(vals):
    for v in vals:
        _validate_value(v)


def parse_layer_sparsities(spec: str, num_layers: int):
    parts = [t.strip() for t in spec.split(',') if t.strip()]

    # 1) plain CSV list
    try:
        vals = [float(x) for x in parts]
        if len(vals) == num_layers:
            _validate_sparsities(vals)
            return vals
    except Exception:
        pass

    # 2) token grammar
    result = [None] * num_layers
    default_val = None
    for tok in parts:
        if ':' not in tok:
            raise ValueError(f"Invalid token '{tok}'. Expected CSV or 'i:v' / 'a-b:v' / '*:v'.")
        key, vstr = tok.split(':', 1)
        val = float(vstr.strip())
        _validate_value(val)
        key = key.strip()

        if key == '*':
            default_val = val
            continue
        if '-' in key:
            a, b = key.split('-', 1)
            a, b = int(a.strip()), int(b.strip())
            if a < 0 or b >= num_layers or a > b:
                raise ValueError(f"Invalid range '{key}' for num_layers={num_layers}.")
            for i in range(a, b + 1):
                result[i] = val
        else:
            idx = int(key)
            if idx < 0 or idx >= num_layers:
                raise ValueError(f"Invalid layer index '{idx}' for num_layers={num_layers}.")
            result[idx] = val

    if default_val is None and any(v is None for v in result):
        missing = [i for i, v in enumerate(result) if v is None]
        raise ValueError(f"Missing sparsity for layers {missing}; provide them or use '*:val'.")

    filled = [default_val if v is None else v for v in result]
    _validate_sparsities(filled)
    return filled


def build_layer_sparsities(args, num_layers: int):
    """Exactly one of --sparsity / --layer-sparsities / (--prunen & --prunem)."""
    has_glob = getattr(args, "sparsity", None) is not None
    has_list = getattr(args, "layer_sparsities", None) is not None
    has_nm = bool(getattr(args, "prunen", 0)) and bool(getattr(args, "prunem", 0))

    if int(has_glob) + int(has_list) + int(has_nm) != 1:
        raise ValueError(
            "Specify exactly ONE of: --sparsity OR --layer-sparsities OR (--prunen & --prunem)."
        )
    if has_nm:
        s = float(args.prunen) / float(args.prunem)
        _validate_value(s)
        return [s] * num_layers, "structured"
    if has_list:
        return parse_layer_sparsities(args.layer_sparsities, num_layers), "unstructured"
    _validate_value(args.sparsity)
    return [float(args.sparsity)] * num_layers, "unstructured"


# ---------------------------------------------------------------------------
# Achieved per-layer sparsity reporting (--dump-layer-sparsity)
# ---------------------------------------------------------------------------
_LAYER_SPARSITY = []


def record_layer_sparsity(layer_idx, name, weight):
    """Measure the sparsity actually realized in a pruned weight tensor."""
    total = weight.numel()
    zeros = int((weight == 0).sum().item())
    _LAYER_SPARSITY.append({
        "layer": int(layer_idx), "module": name,
        "params": int(total), "zeros": zeros,
        "sparsity": zeros / total if total else 0.0,
    })
    return _LAYER_SPARSITY[-1]


def report_layer_sparsity(path="", target=None):
    """Print the per-layer / per-module sparsity table; optionally write a CSV."""
    rows = _LAYER_SPARSITY
    if not rows:
        return
    import collections
    by_layer = collections.OrderedDict()
    for r in rows:
        by_layer.setdefault(r["layer"], []).append(r)

    print("\n===== achieved sparsity per layer =====")
    if target is not None:
        print(f"(global target = {target:.4f})")
    print(f"{'layer':>5}  {'sparsity':>9}  {'params':>12}   modules")
    for li, rs in by_layer.items():
        tot = sum(r["params"] for r in rs)
        zer = sum(r["zeros"] for r in rs)
        detail = "  ".join(f"{r['module'].split('.')[-1]}:{r['sparsity']:.3f}" for r in rs)
        print(f"{li:>5}  {zer / tot:>9.4f}  {tot:>12,}   {detail}")
    tot = sum(r["params"] for r in rows)
    zer = sum(r["zeros"] for r in rows)
    print(f"{'ALL':>5}  {zer / tot:>9.4f}  {tot:>12,}")
    spread = [sum(r["zeros"] for r in rs) / sum(r["params"] for r in rs)
              for rs in by_layer.values()]
    print(f"per-layer spread: min={min(spread):.4f} max={max(spread):.4f} "
          f"(uniform pruning would give a flat column)")

    if path:
        import csv
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["layer", "module", "params",
                                               "zeros", "sparsity"])
            w.writeheader()
            w.writerows(rows)
        print(f"[INFO] per-layer sparsity written to {path}")
