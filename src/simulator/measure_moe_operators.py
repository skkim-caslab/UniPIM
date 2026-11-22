"""Export explicit MoE operator costs, with an exact attention-token count.

CPU-only simulator.  One process prices one design (--config) at every sparsity
and batch: sw_matmul reads PIM_AB_MODE / PIM_AB_WINDOW / PIM_BLOCK_BYTES at import,
so the script re-executes itself with the design's environment before importing
the simulator and asserts the module constants afterwards (an in-process switch
would price every design in the default mode).  Each process writes its own
tile-config copy into --out-dir, so concurrent processes never share a file.

Operators per (sparsity, batch b), all from the simulator:
  attention        norm, q/k/v, q.K, softmax, a.V, o projection (PIM / NPU)
  ffn_norm         the second norm, once per token batch
  router_linear    the dense d x E router on PIM (never pruned)
  router_softmax_topk  softmax over [b, E] on the NPU, priced twice: once for the
                   softmax and once for top-k selection (k <= 8 compare passes per
                   element cost no more than the softmax's max/exp/sum/divide)
  combine          the weighted sum of the k expert outputs, b x k x d elements on
                   the NPU, priced as an elementwise GeLU of that size (an upper
                   bound for a multiply-add)
  expert_linears   gate, up and down projections of one expert at batch b (PIM)
  expert_act_product  SiLU and the gated product of one expert at batch b: the
                   simulator's FFN activation on [b, ffn] (the dense models' SiLU
                   proxy) counted twice
Dispatch and gather are data movement inside the expert projections: each
projection reads its b input rows and writes its b output rows.

  python measure_moe_operators.py --model mixtral --config archab --sparsities 0.1 0.25 --out-dir DIR
"""
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
from pathlib import Path

import measure_throughput as mt   # DESIGNS / BANKS / WINDOW / config template only (no simulator import)

PROFILES = {
    "olmoe":   dict(name="allenai/OLMoE-1B-7B-0924", dim=2048, heads=16, kv_heads=16, expert_ffn=1024,
                    experts=64, topk=8),
    "mixtral": dict(name="mistralai/Mixtral-8x7B-v0.1", dim=4096, heads=32, kv_heads=8, expert_ffn=14336,
                    experts=8, topk=2),
}
ATTENTION_OPS = ["attention_norm", "q_projection", "k_projection", "v_projection",
                 "q_mul_k", "attention_softmax", "a_mul_v", "o_projection",
                 "attention_allreduce", "flash_attention"]
EXPERT_OPS = ["expert_up", "expert_gate", "expert_down"]
PARTS = ("attention", "ffn_norm", "router_linear", "router_softmax_topk", "combine",
         "expert_linears", "expert_act_product")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def design_env(tag):
    d = mt.DESIGNS[tag]
    return {"PIM_AB_MODE": d[2], "PIM_AB_BANKS": str(mt.BANKS),
            "PIM_AB_WINDOW": str(d[4] if len(d) > 4 else mt.WINDOW),
            "PIM_BLOCK_BYTES": str(d[5] if len(d) > 5 else 32)}


def tile_config(pim_config, out_dir):
    """measure_throughput.config_file's content, written to this process's own file."""
    base = json.load(open(mt.BASE_CONFIG_PATH))
    for op in base.values():
        op["pim_config"] = pim_config
    path = out_dir / f"tile_{pim_config}.json"
    path.write_text(json.dumps(base, indent=4))
    return str(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(PROFILES), default="olmoe")
    ap.add_argument("--config", required=True, choices=["densepim", "archab", "archab_w8"])
    ap.add_argument("--sparsities", nargs="+", type=float, default=[0.1])
    ap.add_argument("--batches", nargs="+", type=int, default=list(range(1, 17)))
    # simulate.py (every dense sweep and measure_moe.py) prices the step after a 1024-token
    # prompt and 1024 output tokens: 2048 cached tokens + the current one
    ap.add_argument("--attention-tokens", type=int, default=2049,
                    help="KV tokens including the current token (default: simulate.py's 1024 + 1024 + 1)")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.attention_tokens < 1 or any(b < 1 for b in a.batches):
        ap.error("Token and batch counts must be positive")
    env = design_env(a.config)
    if any(os.environ.get(k) != v for k, v in env.items()):
        os.execvpe(sys.executable, [sys.executable, "-u"] + sys.argv, dict(os.environ, **env))

    from hardware_model.hw_system import system_dict
    from software_model import sw_matmul
    from software_model.sw_transformer import TransformerBlockAutoRegressionTP
    from software_model.sw_matmul import Matmul
    from software_model.sw_softmax import Softmax
    from software_model.sw_gelu import GeLU
    from software_model.sw_utils import Tensor, data_type_dict
    assert sw_matmul.PIM_AB_MODE == env["PIM_AB_MODE"] and sw_matmul.PIM_AB_WINDOW == int(env["PIM_AB_WINDOW"])
    assert sw_matmul.PIM_BLOCK_BYTES == int(env["PIM_BLOCK_BYTES"])

    P = PROFILES[a.model]
    d, E, k, ffn = P["dim"], P["experts"], P["topk"], P["expert_ffn"]
    a.out_dir.mkdir(parents=True, exist_ok=False)
    design = mt.DESIGNS[a.config]
    config = tile_config(design[0], a.out_dir)
    source_files = ["measure_moe_operators.py", "measure_throughput.py",
                    "software_model/sw_transformer.py", "software_model/sw_matmul.py",
                    "software_model/sw_softmax.py", "software_model/sw_layernorm.py",
                    "software_model/sw_gelu.py", "hardware_model/hw_system.py"]
    sparsities = a.sparsities if design[3] else [0.0]
    manifest = {
        "host": platform.node(), "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "torch"]},
        "source_sha256": {p: sha(p) for p in source_files},
        "model": P, "config": a.config, "design": list(design), "environment": env,
        "verilog_per_op_ns": {kk: v for kk, v in sw_matmul.PIM_LATENCY_BATCH.items()} if hasattr(sw_matmul, "PIM_LATENCY_BATCH") else None,
        "sparsities": sparsities, "batches": a.batches,
        "shape": {"attention_tokens": a.attention_tokens, "cached_past_tokens": a.attention_tokens - 1,
                  "precision": "int8", "TP": 1},
        "operators": PARTS,
        "limitations": ["Norm/attention/softmax/GeLU are the simulator's abstractions, as for the dense models.",
                        "combine and expert_act_product use elementwise GeLU pricing (an upper bound).",
                        "Mask-specific finite-window padding is applied by the caller (moe_system.py)."],
    }
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    npu = system_dict["NPU_int8"]
    device = system_dict["PIM_int8"]
    dtype = data_type_dict["int8"]
    f_npu = npu.device.compute_module.clock_freq
    f_pim = device.device.compute_module.clock_freq
    records = []
    for sp in sparsities:
        for batch in a.batches:
            name = f"{a.config}_s{sp:.4f}_b{batch}"
            log_path = a.out_dir / (name + ".log")
            with log_path.open("w") as log, contextlib.redirect_stdout(log):
                model = TransformerBlockAutoRegressionTP(
                    d, P["heads"], 1, dtype, npu, config, n_kv_heads=P["kv_heads"], ffn_dim=ffn, gated=True)
                model(Tensor([batch, 1, d], dtype), a.attention_tokens - 1)
                assert model.K_cache.shape[-1] == a.attention_tokens
                assert model.V_cache.shape[-2] == a.attention_tokens
                total = model.compile_and_simulate(npu, device, sparsity=sp)
                ops = model.operator_latencies
                assert math.isclose(sum(ops.values()), total, rel_tol=1e-12)
                # the dense, quantized router: one d x E linear on PIM, W1's tiling entry
                router = Matmul(dtype)
                router(Tensor([batch, 1, d], dtype), Tensor([d, E], dtype), config)
                router_s = (router.compile_and_simulate(device.device, "w1_projection_router", sparsity=0.0)
                            + device.device.compute_module.overhead.matmul) / f_pim
                sm = Softmax(dtype)
                sm(Tensor([batch, 1, E], dtype), E, config)
                softmax_s = (sm.compile_and_simulate(npu.device) + npu.device.compute_module.overhead.softmax) / f_npu
                comb = GeLU(dtype)
                comb(Tensor([batch, 1, k * d], dtype))
                combine_s = (comb.compile_and_simulate(npu.device) + npu.device.compute_module.overhead.gelu) / f_npu
            vals = [total, router_s, softmax_s, combine_s, *ops.values()]
            assert all(math.isfinite(x) and x >= 0 for x in vals)
            parts = {"attention": sum(ops[o] for o in ATTENTION_OPS),
                     "ffn_norm": ops["ffn_norm"],
                     "router_linear": router_s,
                     "router_softmax_topk": 2 * softmax_s,
                     "combine": combine_s,
                     "expert_linears": sum(ops[o] for o in EXPERT_OPS),
                     "expert_act_product": 2 * ops["legacy_gelu_proxy"]}
            records.append({"model": a.model, "config": a.config, "sparsity": sp, "batch": batch,
                            "attention_tokens": a.attention_tokens, "pim_ab_mode": env["PIM_AB_MODE"],
                            "pim_ab_window": int(env["PIM_AB_WINDOW"]),
                            "clock_hz": {"pim": f_pim, "npu": f_npu},
                            "operator_seconds": ops, "legacy_layer_total_seconds": total,
                            "parts_seconds": parts, "log_sha256": sha(log_path), "complete": True})
            (a.out_dir / "operators.json").write_text(json.dumps(records, indent=2) + "\n")
            print("DONE", name, {kk: f"{v:.3e}" for kk, v in parts.items()}, flush=True)
    assert len(records) == len(sparsities) * len(a.batches)
    (a.out_dir / "complete.json").write_text(json.dumps({"rows": len(records), "finite": True}) + "\n")


if __name__ == "__main__":
    main()
