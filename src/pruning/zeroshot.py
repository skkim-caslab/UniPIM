"""Zero-shot downstream evaluation of the pruned+quantized model in memory.

The pruning scripts fake-quantize weights during the sequential pass and add
activation-quant hooks around evaluation, so the model object they end up
holding IS the deployed W8A8 network. This wraps that object in
lm-eval-harness (pip install lm-eval) and appends one CSV row per task, so
the measurement composes with any scope/sparsity the runner sets via the
BLOCK_SCOPE environment, exactly like the perplexity sweeps.

CSV: zeroshot_<shard>.csv
     model,precision,sparsity,scope,task,acc,acc_norm,nsamples
The shard tag comes from the SHARD env (default: model family), matching
run_structured.sh so concurrent machines write disjoint files.

Standard task set (the SparseGPT/Wanda comparison set):
  boolq,piqa,arc_easy,arc_challenge,hellaswag,winogrande
Papers quote acc for BoolQ/PIQA/WinoGrande and acc_norm for ARC/HellaSwag;
both columns are recorded so the table can choose later.
"""
import os
import sys


DEFAULT_TASKS = "boolq,piqa,arc_easy,arc_challenge,hellaswag,winogrande"


def _place_for_eval(model, device):
    """Put the model where the harness can run it.

    `.to(device)` is right for everything that fits on one card, and that is
    every model here up to 8B.  Llama-3.1-70B is ~131 GiB and does not fit on
    any single GPU we have, so it is spread across every visible GPU with the
    remainder offloaded to host memory.  The arithmetic is unchanged; only
    where each layer lives differs, and the offloaded part costs transfer
    time per forward pass rather than accuracy.

    ZS_FORCE_DISPATCH=1 takes the sharded path regardless of what fits, and
    ZS_MAX_GIB caps each card, which together let a small model be run
    through the same offload placement the 70B run uses and compared
    against its single-device scores.
    """
    import os
    import torch
    # Dispatching a model that accelerate has already dispatched replaces its
    # weights with meta tensors -- the second pass offloads what the first
    # one had already moved, and there is nothing left to copy from.  The
    # failure surfaces later as `Cannot copy out of meta tensor`, far from
    # the second call, so refuse it here.
    if getattr(model, "hf_device_map", None) is not None:
        return model
    forced = os.environ.get("ZS_FORCE_DISPATCH", "") == "1"
    need = sum(p.numel() * p.element_size() for p in model.parameters())
    if not forced and torch.cuda.is_available() and str(device).startswith("cuda"):
        free, _ = torch.cuda.mem_get_info(device)
        if need < 0.8 * free:                       # leaves room for activations
            return model.to(device)
    try:
        from accelerate import dispatch_model, infer_auto_device_map
    except ImportError:
        print("[zeroshot] model does not fit and accelerate is missing; "
              "falling back to .to(device)", file=sys.stderr)
        return model.to(device)
    # leave a slice of each card for activations and the harness's own batch
    # Size from TOTAL minus a fixed activation reserve. `free` is whatever
    # the allocator happens to have released, which understates the card and
    # pushes layers to CPU that did not need to go -- and every such layer
    # costs a host transfer on every forward pass, which is what dominates
    # the run.
    # ZS_MAX_GIB caps each card outright instead.  A reserve cannot force the
    # offload path on a small model -- it is subtracted from cards far larger
    # than the model -- so this is the only way to exercise CPU offload on
    # something cheap enough to cross-check against a single-device run.
    reserve = int(os.environ.get("ZS_RESERVE_GIB", "5")) * 2**30
    cap = os.environ.get("ZS_MAX_GIB", "")
    max_memory = {}
    for i in range(torch.cuda.device_count()):
        total = torch.cuda.get_device_properties(i).total_memory
        max_memory[i] = (min(total, int(float(cap) * 2**30)) if cap
                         else max(0, total - reserve))
    max_memory["cpu"] = int(2 * need)               # host RAM is the overflow
    no_split = getattr(model, "_no_split_modules", None) or []
    dmap = infer_auto_device_map(model, max_memory=max_memory,
                                 no_split_module_classes=list(no_split))
    on_cpu = sum(1 for v in dmap.values() if v in ("cpu", "disk"))
    print(f"[zeroshot] {need / 2**30:.1f} GiB model dispatched across "
          f"{torch.cuda.device_count()} GPU(s); {on_cpu} module(s) on CPU")
    return dispatch_model(model, device_map=dmap)


def run_zeroshot(model, model_name, args, device):
    """Evaluate `model` (already pruned/quantized, act-quant hooks active)
    and append results. Never raises into the caller: a broken harness must
    not lose the pruning run that precedes it."""
    tasks = [t for t in (args.zeroshot or "").split(",") if t]
    if not tasks:
        return
    try:
        import lm_eval
        from lm_eval.models.huggingface import HFLM
    except ImportError:
        print("[zeroshot] lm-eval not installed -- pip install lm-eval",
              file=sys.stderr)
        return
    try:
        import gc
        import torch
        # the pruning pass and perplexity eval leave calibration tensors and
        # cache behind. This has to happen BEFORE placement, not after: the
        # device map is sized from what is free, and measuring while the
        # allocator still holds the pruning buffers sent 35 of Llama-70B's
        # modules to host memory when they would have fit on the cards.
        gc.collect()
        torch.cuda.empty_cache()
        model = _place_for_eval(model, device)
        # lm-eval leaves `add_special_tokens` unset when `add_bos_token` is
        # None, so the tokenizer's own default decides whether a BOS is
        # prepended -- for Llama it is, and every request therefore starts
        # with the attention-sink token.  That is invisible in the call and
        # it changes results: on Llama-3.1-70B at W8A8 it moves arc_easy from
        # 0.80 to 0.35.  Pass it explicitly so the convention is recorded in
        # the run rather than inherited from a library default.
        add_bos = os.environ.get("ZS_ADD_BOS")
        kw = {} if add_bos is None else {"add_bos_token": add_bos == "1"}
        lm = HFLM(pretrained=model, tokenizer=model_name,
                  batch_size=args.zs_batch, **kw)
        print(f"[zeroshot] add_bos_token={getattr(lm, 'add_bos_token', None)!r} "
              f"(tokenizer default applies when None)")
        out = lm_eval.simple_evaluate(
            model=lm, tasks=tasks,
            limit=(args.zs_limit if args.zs_limit > 0 else None))
    except Exception as e:
        print(f"[zeroshot] harness failed: {e!r}", file=sys.stderr)
        return

    shard = os.environ.get("SHARD") or _family(model_name)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        f"zeroshot_{shard}.csv")
    header = "model,precision,sparsity,scope,task,acc,acc_norm,nsamples\n"
    new = not os.path.exists(path)
    prec = os.environ.get("PREC") or f"INT8-w{args.wbits}a{args.abits}"
    scope = os.environ.get("SCOPE_NAME") \
        or os.environ.get("BLOCK_SCOPE", "row")
    # a per-layer allocation has no single sparsity: SPARSITY_TAG names the
    # budget so those rows never land on top of the dense ones
    spars = os.environ.get("SPARSITY_TAG") or (
        args.sparsity if args.sparsity is not None else 0.0)
    lim = args.zs_limit if args.zs_limit > 0 else "full"
    with open(path, "a") as fh:
        if new:
            fh.write(header)
        for task in tasks:
            r = out["results"].get(task, {})
            acc = r.get("acc,none", r.get("acc", ""))
            accn = r.get("acc_norm,none", r.get("acc_norm", ""))
            fh.write(f"{model_name},{prec},{spars},{scope},{task},"
                     f"{acc},{accn},{lim}\n")
            print(f"[zeroshot] {task}: acc={acc} acc_norm={accn}")
    print(f"[zeroshot] appended {len(tasks)} rows -> {path}")


def _family(name):
    n = name.lower()
    # deepseek/qwen precede llama: distill names contain both family tags
    for k in ("deepseek", "qwen", "llama", "bloom", "opt"):
        if k in n:
            return k
    return "misc"


def add_zeroshot_args(parser):
    parser.add_argument(
        "--zeroshot", type=str, default=None,
        help=f"Comma-separated lm-eval tasks (e.g. {DEFAULT_TASKS}). "
             "Runs after perplexity evaluation on the same W8A8 model.")
    parser.add_argument(
        "--zs-limit", type=int, default=0,
        help="Per-task sample cap for smoke tests; 0 = full task.")
    parser.add_argument(
        "--zs-batch", type=str, default="8",
        help="lm-eval batch size (int or 'auto').")
