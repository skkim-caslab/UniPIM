"""SnapKV-style KV eviction, at per-token and at block granularity.

SnapKV [Li et al., NeurIPS'24] scores each prompt KV position by how much
attention the tail of the prompt pays it, pools the scores so neighbours
survive together, and keeps the top fraction per head. That is a per-TOKEN
decision, and it is the decision \arch cannot execute: its KV cache is stored
in 32-byte blocks with one bitmap bit each, so eviction is quantized to blocks
-- a block survives if any token inside it ranks within the retained set
(paper Sec. VI-A).

This measures what that quantization costs. For each sequence:

    prompt = first P tokens, continuation = the rest
    1. prefill the prompt, capture attention
    2. score  = attention from the last OBS query positions, summed, per head
    3. pool   = max-pool the scores (kernel K) -- SnapKV's locality step
    4. select = top (retention * P) positions per head; the observation window
                itself is always kept, as in SnapKV
    5. quantize the selection to blocks of G consecutive tokens when G > 1
    6. teacher-force the continuation against the compressed cache and report
       its perplexity

G=1 reproduces SnapKV. G>1 is what the hardware actually does, and the gap
between them at equal retention is the number the paper needs.

  python snapkv_eval.py facebook/opt-6.7b --retentions 1.0 0.5 0.25 \
      --granularities 1 4 16 32 --nsamples 32

Output: kv_snapkv_<shard>.csv
  model,dataset,prompt_len,cont_len,obs,pool,retention,granularity,
  kept_frac,ppl
"""
import argparse
import csv
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from datautils import get_loaders


def get_model(model_id, dtype):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype,
                                             attn_implementation="eager")
    m.eval()
    return m


def to_legacy(past):
    """past_key_values -> [(k, v), ...] as plain 4D tensors, any tf version.

    The cache object has changed shape several times. Newest transformers backs
    a DynamicCache with a .layers list, each layer carrying .keys/.values
    tensors; iterating the cache no longer yields clean (k, v) pairs (BLOOM hit
    "too many values to unpack" this way). Older versions expose
    to_legacy_cache() or are already a tuple of pairs. Read the per-layer key
    and value directly, in that order of preference.
    """
    if past is None:
        return []
    layers = getattr(past, "layers", None)
    if layers is not None and all(hasattr(l, "keys") and
                                  not callable(getattr(l, "keys")) for l in layers):
        return [(l.keys, l.values) for l in layers]
    if hasattr(past, "to_legacy_cache"):
        return list(past.to_legacy_cache())
    # a bare tuple/list of per-layer entries; keep only the K and V tensors
    return [(entry[0], entry[1]) for entry in past]


def from_legacy(layers):
    """[(k, v), ...] -> whatever this transformers version wants back.

    Since v4.4x the decoder calls past_key_values.get_seq_length(), so a bare
    tuple no longer works; older versions take the tuple and have no Cache
    class at all. Newer DynamicCache dropped from_legacy_cache in favor of
    update(), so fall through to building the cache layer by layer.
    """
    legacy = tuple((k, v) for k, v in layers)
    try:
        from transformers.cache_utils import DynamicCache
    except ImportError:
        return legacy
    if hasattr(DynamicCache, "from_legacy_cache"):
        return DynamicCache.from_legacy_cache(legacy)
    cache = DynamicCache()
    for i, (k, v) in enumerate(legacy):
        cache.update(k, v, i)
    return cache


def snapkv_scores(attn, obs, pool_kernel):
    """attn: [B, H, Q, K] for one layer -> [B, H, K] importance scores.

    Only the last `obs` query rows vote, which is SnapKV's observation window:
    what the tail of the prompt attends to predicts what the continuation will.
    """
    v = attn[:, :, -obs:, :].sum(dim=2)                      # [B, H, K]
    if pool_kernel > 1:
        v = F.max_pool1d(v, kernel_size=pool_kernel, stride=1,
                         padding=pool_kernel // 2)[..., :attn.shape[-1]]
    return v


def to_kv_heads(scores, num_kv):
    """[B, num_q, K] query-head scores -> [B, num_kv, K], GQA-aware.

    Under grouped-query attention the cache stores num_kv < num_q heads, each
    shared by a contiguous group of num_q/num_kv query heads (the layout
    repeat_kv expands). A KV head must be evicted as a unit, so its importance
    is the group's: sum the scores of the query heads that read it. Without
    this the mask (num_q heads) and the cache (num_kv heads) disagree, and the
    eviction keeps the wrong positions -- which is what corrupted the LLaMA
    measurement (perplexity worse at higher retention). num_kv == num_q (MHA,
    as in OPT and BLOOM) leaves the scores untouched.
    """
    B, H, K = scores.shape
    if H == num_kv:
        return scores
    group = H // num_kv
    return scores.view(B, num_kv, group, K).sum(dim=2)


def select(scores, keep, obs, granularity, policy="block"):
    """scores: [B, H, K] -> bool keep-mask [B, H, K].

    The observation window is always retained (SnapKV keeps it verbatim).
    Two block policies, which differ in what `keep` budgets:

    policy="block"  (the evaluated one): the decision is taken on blocks of G
        consecutive positions scored by their best member, and `keep` budgets
        BLOCKS -- kept_frac equals keep by construction, so physical retention
        is the budget and the question is what quality that buys.
    policy="token": SnapKV selects `keep` of the TOKENS, then every block that
        holds a selected token is retained whole.  `keep` budgets tokens; the
        physical retention (blocks kept x G / K) is whatever the any-token rule
        amplifies it to.  This is the amplification Reviewer D/C asked about.
        Use select_stats() to get both numbers.
    """
    B, H, K = scores.shape
    s = scores.clone().float()
    s[..., -obs:] = float("inf")                             # always keep
    if granularity > 1 and policy == "token":
        bm, bs, _, _ = _token_policy(s, keep, granularity)
        return fill_blocks(bm, bs, int(bm.sum(-1).max()), granularity, K)
    if granularity > 1:
        pad = (-K) % granularity
        sp = F.pad(s, (0, pad), value=float("-inf"))
        blocks = sp.view(B, H, -1, granularity).amax(dim=3)  # any-member rule
        nb = blocks.shape[-1]
        kb = max(1, min(nb, int(round(keep * K / granularity))))
        idx = blocks.topk(kb, dim=-1).indices
        bm = torch.zeros_like(blocks, dtype=torch.bool)
        bm.scatter_(-1, idx, True)
        mask = bm.repeat_interleave(granularity, dim=-1)[..., :K]
    else:
        k = max(1, min(K, int(round(keep * K))))
        idx = s.topk(k, dim=-1).indices
        mask = torch.zeros_like(s, dtype=torch.bool)
        mask.scatter_(-1, idx, True)
    return mask


def _token_policy(s, keep, granularity):
    """SnapKV token budget -> any-token block retention.

    Returns (any-token block mask [B,H,nb], block scores with kept blocks at
    +inf, nominal token fraction, any-token fraction).  Filling to a common
    count is done by fill_blocks(), because the cache holds one length for
    every layer and head.
    """
    B, H, K = s.shape
    k = max(1, min(K, int(round(keep * K))))
    idx = s.topk(k, dim=-1).indices
    tok = torch.zeros_like(s, dtype=torch.bool)
    tok.scatter_(-1, idx, True)
    pad = (-K) % granularity
    tp = F.pad(tok, (0, pad), value=False)
    sp = F.pad(s, (0, pad), value=float("-inf"))
    bm = tp.view(B, H, -1, granularity).any(dim=3)           # any selected token keeps the block
    blockscore = sp.view(B, H, -1, granularity).amax(dim=3)
    blockscore = torch.where(bm, torch.full_like(blockscore, float("inf")), blockscore)
    anytoken = float((bm.float().sum(-1) * granularity / K).mean())
    return bm, blockscore, k / K, anytoken


def fill_blocks(bm, blockscore, n, granularity, K):
    """Every head keeps exactly n blocks: its any-token blocks first, then its
    next-best blocks.  Returns the token mask [B,H,K]."""
    B, H, nb = bm.shape
    n = max(1, min(nb, int(n)))
    out = torch.zeros_like(bm)
    top = blockscore.topk(n, dim=-1).indices                 # inf (kept) first, then next-best
    out.scatter_(-1, top, True)
    return out.repeat_interleave(granularity, dim=-1)[..., :K]


def select_stats(scores, keep, obs, granularity, policy):
    """Block policy: (mask, phys, phys, phys).  Token policy: (None, nominal,
    any-token fraction, per-layer rectangular fraction) plus the (bm, blockscore)
    needed to fill later -- see evaluate()."""
    K = scores.shape[-1]
    if policy == "token" and granularity > 1:
        s = scores.clone().float()
        s[..., -obs:] = float("inf")
        bm, bs, nominal, anytoken = _token_policy(s, keep, granularity)
        layer_n = int(bm.sum(-1).max())                      # this layer's fullest head
        return (bm, bs, layer_n), nominal, anytoken, layer_n * granularity / K
    mask = select(scores, keep, obs, granularity, policy)
    phys = float(mask[0, 0].float().mean())
    return mask, phys, phys, phys                            # block policy budgets blocks


def compress_cache(past, masks):
    """Drop evicted positions from every layer's K and V.

    Every head keeps the same COUNT so the tensors stay rectangular -- which is
    also what the hardware needs, since banks must hold equal work -- but each
    head keeps its own positions.
    """
    out = []
    for layer, mask in zip(past, masks):
        k, v = layer[0], layer[1]                            # [B, H, K, D]
        B, H, K, D = k.shape
        n = int(mask[0, 0].sum())
        keep_idx = torch.stack([torch.stack(
            [mask[b, h].nonzero(as_tuple=True)[0][:n] for h in range(H)])
            for b in range(B)])                              # [B, H, n]
        gi = keep_idx.unsqueeze(-1).expand(B, H, n, D)
        out.append((k.gather(2, gi), v.gather(2, gi)))
    return out


@torch.no_grad()
def evaluate(model, enc, dev, prompt_len, cont_len, obs, pool,
             retention, granularity, nsamples, policy="block"):
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc
    total = prompt_len + cont_len
    n = min(nsamples, ids.numel() // total)
    nll, ntok, kept_frac, nominal_frac, anytoken_frac, layer_frac = 0.0, 0, [], [], [], []

    for i in range(n):
        seq = ids[:, i * total:(i + 1) * total].to(dev)
        prompt, cont = seq[:, :prompt_len], seq[:, prompt_len:]

        out = model(prompt, use_cache=True, output_attentions=retention < 1.0)
        past = to_legacy(out.past_key_values)

        if retention < 1.0:
            # reduce each layer's per-query-head scores to its cache's KV-head
            # count before selecting, so mask and cache share head layout (GQA)
            stats = [select_stats(to_kv_heads(snapkv_scores(a.float(), obs, pool),
                                              past[l][0].shape[1]),
                                  retention, obs, granularity, policy)
                     for l, a in enumerate(out.attentions)]
            if policy == "token" and granularity > 1:
                # one cache length for the whole model: every layer and head is
                # filled to the fullest head anywhere (an upper bound on what a
                # per-layer allocation would store; the per-layer figure is
                # recorded separately)
                K = past[0][0].shape[2]
                n_global = max(st[0][2] for st in stats)
                masks = [fill_blocks(st[0][0], st[0][1], n_global, granularity, K) for st in stats]
                layer_frac.append(sum(p for _, _, _, p in stats) / len(stats))
                kept_frac.append(float(masks[0][0, 0].float().mean()))
            else:
                masks = [m for m, _, _, _ in stats]
                kept_frac.append(sum(p for _, _, _, p in stats) / len(stats))
                layer_frac.append(kept_frac[-1])
            anytoken_frac.append(sum(a for _, _, a, _ in stats) / len(stats))
            nominal_frac.append(sum(q for _, q, _, _ in stats) / len(stats))
            past = compress_cache(past, masks)
        else:
            kept_frac.append(1.0)
            nominal_frac.append(1.0)
            anytoken_frac.append(1.0)
            layer_frac.append(1.0)
        del out

        # teacher-force the continuation against the (compressed) cache
        cur = torch.cat([prompt[:, -1:], cont[:, :-1]], dim=1)
        klen = past[0][0].shape[2]
        attn_mask = torch.ones(cur.shape[0], klen + cur.shape[1],
                               dtype=torch.long, device=dev)
        # Query positions must be the tokens' true absolute positions, not
        # klen+i. Eviction shortens the cache, so the default (past length)
        # would place the continuation at the wrong position; for a RoPE model
        # (LLaMA) that corrupts every relative distance to the retained keys,
        # which still carry their original-position rotation from prefill --
        # the reason LLaMA measured worse at higher retention. OPT (learned
        # absolute) and BLOOM (ALiBi) do not bake position into the cached key
        # and are unaffected, but passing the true positions is correct for all.
        start = prompt_len - 1
        pos = torch.arange(start, start + cur.shape[1],
                           device=dev).unsqueeze(0).expand(cur.shape[0], -1)
        logits = model(cur, past_key_values=from_legacy(past),
                       attention_mask=attn_mask, position_ids=pos,
                       use_cache=False).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                               cont.reshape(-1))
        nll += float(loss) * cont.numel()
        ntok += cont.numel()
        del past, logits

    ppl = float(torch.exp(torch.tensor(nll / ntok)))
    if policy == "token":
        return (ppl, sum(kept_frac) / len(kept_frac), sum(nominal_frac) / len(nominal_frac),
                sum(anytoken_frac) / len(anytoken_frac), sum(layer_frac) / len(layer_frac))
    return ppl, sum(kept_frac) / len(kept_frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--dataset", default="c4")
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--cont-len", type=int, default=256)
    ap.add_argument("--obs", type=int, default=32,
                    help="SnapKV observation window (prompt tail)")
    ap.add_argument("--pool", type=int, default=7,
                    help="SnapKV max-pool kernel over the scores")
    ap.add_argument("--retentions", type=float, nargs="+",
                    default=[1.0, 0.75, 0.5, 0.35, 0.25])
    ap.add_argument("--granularities", type=int, nargs="+",
                    default=[1, 4, 16, 32],
                    help="tokens per KV block; 1 = SnapKV per-token")
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--policy", choices=["block", "token"], default="block",
                    help="block: budget blocks (the evaluated design); token: SnapKV "
                         "token budget, any-token block retention (reports amplification)")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = get_model(args.model, torch.float16).to(dev)
    seqlen = args.prompt_len + args.cont_len
    _, enc = get_loaders(args.dataset, seed=args.seed, model=args.model,
                         seqlen=seqlen)

    shard = args.shard or ("deepseek" if "deepseek" in args.model.lower() else
                           "qwen" if "qwen" in args.model.lower() else
                           "llama" if "llama" in args.model.lower() else
                           "bloom" if "bloom" in args.model.lower() else
                           "opt" if "opt" in args.model.lower() else "misc")
    if args.policy == "token":
        # its own file and schema: the kv_snapkv_* readers must not see these rows
        out = f"kvpolicy_{shard}.csv"
        header = ["model", "dataset", "prompt_len", "cont_len", "obs", "pool", "policy",
                  "retention", "granularity", "nominal_frac", "anytoken_frac", "layer_frac",
                  "physical_frac", "ppl"]
    else:
        out = f"kv_snapkv_{shard}.csv"
        header = ["model", "dataset", "prompt_len", "cont_len", "obs", "pool",
                  "retention", "granularity", "kept_frac", "ppl"]
    done = set()
    if os.path.exists(out):
        with open(out, newline="") as f:
            rd = csv.reader(f)
            next(rd, None)
            for r in rd:
                if len(r) == len(header):
                    done.add((r[0], r[6], r[7]) if args.policy == "block" else (r[0], r[7], r[8]))

    with open(out, "a" if done else "w", newline="") as f:
        w = csv.writer(f)
        if not done:
            w.writerow(header)
        for ret in args.retentions:
            grans = [1] if ret >= 1.0 else args.granularities
            for g in grans:
                key = (args.model, f"{ret:.4f}", str(g))
                if key in done:
                    print(f"  [SKIP] retention={ret} G={g}")
                    continue
                print(f">>> retention={ret:.2f}  granularity={g} token(s)/block")
                res = evaluate(model, enc, dev, args.prompt_len,
                               args.cont_len, args.obs, args.pool,
                               ret, g, args.nsamples, args.policy)
                if args.policy == "token":
                    ppl, phys, nom, anyt, lay = res
                    w.writerow([args.model, args.dataset, args.prompt_len,
                                args.cont_len, args.obs, args.pool, "token",
                                f"{ret:.4f}", g, f"{nom:.4f}", f"{anyt:.4f}", f"{lay:.4f}",
                                f"{phys:.4f}", f"{ppl:.6f}"])
                    print(f"    tokens {nom*100:.1f}% -> any-token {anyt*100:.1f}% -> per-layer {lay*100:.1f}% -> stored {phys*100:.1f}%   PPL = {ppl:.4f}")
                else:
                    ppl, kf = res
                    w.writerow([args.model, args.dataset, args.prompt_len,
                                args.cont_len, args.obs, args.pool,
                                f"{ret:.4f}", g, f"{kf:.4f}", f"{ppl:.6f}"])
                    print(f"    kept {kf*100:.1f}%   PPL = {ppl:.4f}")
                f.flush()
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
