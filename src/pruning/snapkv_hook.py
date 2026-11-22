"""SNAPKV_OUT (exploratory): KV-block eviction on the model just pruned in process.

llama.py / opt.py call run() after their perplexity (and zero-shot) passes when SNAPKV_OUT is set.
It evaluates the pruned W8A8 model (weights fake-quantized by the pruning pass, activations through
the same add_act_quant hooks as the other evaluations) under snapkv_eval.py's protocol -- Table II's:
C4, 1K-token prompts, 256-token continuations, observation window 32, pool 7, 32 sequences, seed 0 --
for every retention in SNAPKV_RETENTIONS (default 1.0 0.5 0.25) and, below 1.0, every granularity in
SNAPKV_GRANS (default 1 32: per-token reference and 32-token block budget), and appends one row per
point to SNAPKV_OUT:

  model,scope,sparsity,wbits,abits,dataset,prompt_len,cont_len,obs,pool,retention,granularity,kept_frac,ppl

The KV cache itself is not quantized (as in Table II).
"""
import csv
import gc
import os

import torch

from datautils import get_loaders
from snapkv_eval import evaluate

HEADER = ["model", "scope", "sparsity", "wbits", "abits", "dataset", "prompt_len", "cont_len", "obs", "pool",
          "retention", "granularity", "kept_frac", "ppl"]


def _eager(model):
    """SnapKV scores need the attention probabilities: eager attention."""
    try:
        model.set_attn_implementation("eager")
    except Exception:
        for m in model.modules():
            cfg = getattr(m, "config", None)
            if cfg is not None and hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = "eager"
    print(f"[snapkv] attention implementation: {model.config._attn_implementation}")


@torch.no_grad()
def run(model, layers_of, model_id, wbits, abits, dev, add_act_quant, remove_act_quant, place):
    out = os.environ["SNAPKV_OUT"]
    rets = [float(x) for x in os.environ.get("SNAPKV_RETENTIONS", "1.0 0.5 0.25").split()]
    grans = [int(x) for x in os.environ.get("SNAPKV_GRANS", "1 32").split()]
    nsamples = int(os.environ.get("SNAPKV_NSAMPLES", "32"))
    prompt_len, cont_len, obs, pool = 1024, 256, 32, 7
    scope = os.environ.get("SCOPE_NAME", "")
    sparsity = os.environ.get("SPARSITY_TAG", "")

    # the calibration / perplexity passes leave their [nsamples, seqlen, hidden] buffers referenced by
    # function-local Catcher classes, which only the cycle collector frees (an 8B model then OOMed on
    # a 24 GB card): collect before placing the whole model on the GPU
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[snapkv] GPU memory before placement: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    tm = place(model, dev)
    # SNAPKV_DTYPE=float32 (DeepSeek-7B / Qwen2): eager attention multiplies q and k before
    # scaling, which overflows FP16 on Qwen2 (NaN even at full retention); the fake-quantized weights
    # are FP16 values, so the upcast is exact
    if os.environ.get("SNAPKV_DTYPE"):
        tm = tm.to(getattr(torch, os.environ["SNAPKV_DTYPE"]))
        print(f"[snapkv] model dtype for the SnapKV pass: {next(tm.parameters()).dtype}")
    _eager(tm)
    tm.config.use_cache = True
    _, enc = get_loaders("c4", seed=0, model=model_id, seqlen=prompt_len + cont_len)
    ah = add_act_quant(layers_of(tm), abits)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(HEADER)
        for r in rets:
            for g in ([1] if r >= 1.0 else grans):
                ppl, kf = evaluate(tm, enc, dev, prompt_len, cont_len, obs, pool, r, g, nsamples, "block")
                w.writerow([model_id, scope, sparsity, wbits, abits, "c4", prompt_len, cont_len, obs, pool,
                            f"{r:.4f}", g, f"{kf:.4f}", f"{ppl:.6f}"])
                fh.flush()
                print(f"[snapkv] {scope} s={sparsity} retention={r:.2f} G={g}: kept {kf:.3f} PPL {ppl:.4f}")
    remove_act_quant(ah)
