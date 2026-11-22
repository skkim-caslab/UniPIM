"""KV sparsity policies at UniPIM's block granularity, decoded token by token.

snapkv_eval.py evicts once, after prefill, and teacher-forces the continuation in a single
pass.  Policies that change the retained set during decoding cannot be measured that way.
This decodes the continuation one token at a time (teacher-forced), keeps the full cache
physically, and masks the attention of every layer and KV head to the blocks the policy
holds at that step -- equivalent to dropping them, positions intact.  Decisions are on
blocks of G = 32 consecutive tokens (one 32 B INT8 block along the token dimension), and
every step's per-layer, per-head block mask is written out for a bank-schedule analysis.

Policies (retention r):
  full       no eviction (the reference)
  snapkv     Table II: once after prefill, observation window 32, max-pool 7, the top
             r of the prompt's blocks per KV head (any-member block score); appended
             blocks are kept.  Reproduces kv_snapkv_<shard>.csv at G = 32.
  adakv      as snapkv, but the layer's block budget is shared by its KV heads (one
             top-k over every head's blocks, the observation block kept per head), so
             heads hold different counts [Feng et al., Ada-KV].
  streaming  the blocks holding the first 4 tokens (attention sinks) and the most recent
             blocks [Xiao et al., StreamingLLM]; the oldest non-sink block leaves when a block opens.
  h2o        accumulated attention [Zhang et al., H2O]: half the budget the most recent
             blocks, half the heaviest; decoding accumulates every step's attention and
             evicts the lightest unprotected block when a block opens.
  tova       the current query's attention [Oren et al., TOVA]: when a block opens, the
             block the latest query attends to least leaves.
  quest      query-aware selection without eviction [Tang et al., Quest]: every step and
             layer, each KV head reads the top r of its blocks ranked by the upper bound
             sum_d max(q_d kmax_d, q_d kmin_d) over the block's per-channel key range
             (summed over the head's query group), plus the open tail block.

--granularity 1 runs every policy per token (G = 1), the reference for the block cost; quest then
ranks tokens by their exact score.  For the decode-time evictors (streaming, h2o, tova) the budget is r of the blocks cached
so far, N(t) = round(r * blocks(t)), so retention stays r throughout; snapkv / adakv keep r
of the prompt and every appended block (Table II's protocol); quest stores everything and
reads round(r * blocks(t)).  Under grouped-query attention a KV head's score is the sum
over its query heads.

The continuation protocol is snapkv_eval.py's: the cache holds the prompt, decoding starts
from the prompt's last token at position P-1, and token t is predicted at position P-1+t.

  python kv_dynamic_eval.py meta-llama/Llama-3.1-8B --policies full snapkv h2o \
      --retentions 0.5 0.25 --prompt-len 1024 --cont-len 256 --nsamples 64 --batch 4 \
      --out kvdyn_llama.csv --dump-dir kvdyn/llama

Output: one CSV row per (policy, retention, prompt length):
  model,policy,retention,prompt_len,cont_len,nsamples,G,live_frac,read_frac,ppl,ppl_first32,seconds
live_frac is the time-averaged fraction of cached blocks stored, read_frac the fraction
read (= live_frac except for quest).  Masks: <dump-dir>/<policy>_r<r>_P<P>.npz with
`mask` uint8 [steps, layers, nsamples, kv_heads, ceil(blocks/8)] (np.packbits over blocks,
blocks(t) = (P + t) // G + 1 valid), `prefill` uint8 [layers, nsamples, kv_heads, ceil(P/G/8)] (the
blocks stored right after prefill, before decoding), `nll` [nsamples, steps] and
`meta` = [P, steps, G, nsamples, layers, query heads].
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from datautils import get_loaders
from snapkv_eval import get_model, select

G = 32                     # tokens per block; --granularity 1 gives each policy's per-token form
SINK = 4                   # StreamingLLM's attention-sink tokens (one block at G = 32)
OBS, POOL = 32, 7
POLICIES = ["full", "snapkv", "adakv", "streaming", "h2o", "tova", "quest"]
EVICTORS = ("streaming", "h2o", "tova")


class Ctx:
    """State shared between the decode loop and the patched attention."""

    def __init__(self):
        self.phase = None          # None | "prefill" | "decode"
        self.policy = None
        self.r = 1.0
        self.live = None           # per layer: bool [B, Hkv, nb_max] stored blocks
        self.read = None           # per layer: bool [B, Hkv, nb_max] blocks read this step
        self.obs = {}              # prefill: per layer [B, Hq, P] observation-window attention
        self.acc = {}              # h2o: per layer [B, Hkv, P + cont] accumulated attention
        self.last = {}             # tova: per layer [B, Hkv, K] latest query's attention

    def token_mask(self, l, query, key):
        """bool [B, Hkv, K] of the positions layer l's heads may attend to at this step."""
        B, Hkv, K, D = key.shape
        nb = (K + G - 1) // G
        if self.policy == "quest":
            rep = query.shape[1] // Hkv
            pad = nb * G - K
            k32 = key.float()
            kmax = F.pad(k32, (0, 0, 0, pad), value=float("-inf")).view(B, Hkv, nb, G, D).amax(3)
            kmin = F.pad(k32, (0, 0, 0, pad), value=float("inf")).view(B, Hkv, nb, G, D).amin(3)
            q = query[:, :, -1, :].float().view(B, Hkv, rep, 1, D)
            ub = torch.maximum(q * kmax.unsqueeze(2), q * kmin.unsqueeze(2)).sum(-1).sum(2)  # [B, Hkv, nb]
            ub[..., nb - 1] = float("inf")                                                # the open tail block
            n = max(1, min(nb, int(round(self.r * nb))))
            sel = torch.zeros(B, Hkv, nb, dtype=torch.bool, device=key.device)
            sel.scatter_(-1, ub.topk(n, dim=-1).indices, True)
            self.read[l][..., :nb] = sel
            blocks = sel
        else:
            blocks = self.live[l][..., :nb]
            self.read[l][..., :nb] = blocks
        return blocks.repeat_interleave(G, dim=-1)[..., :K]

    def capture(self, l, p, Hkv):
        """p: [B, Hq, Q, K] attention probabilities (float32)."""
        B, Hq, Q, K = p.shape
        rep = Hq // Hkv
        if self.phase == "prefill":
            if self.policy in ("snapkv", "adakv"):
                self.obs[l] = p[:, :, -OBS:, :].sum(2)
            if self.policy == "h2o":
                self.acc[l][..., :K] = p.sum(2).view(B, Hkv, rep, K).sum(2)
            if self.policy == "tova":
                self.last[l] = p[:, :, -1, :].view(B, Hkv, rep, K).sum(2)
        elif self.phase == "decode":
            cur = p[:, :, -1, :].view(B, Hkv, rep, K).sum(2)
            if self.policy == "h2o":
                self.acc[l][..., :K] += cur
            if self.policy == "tova":
                self.last[l] = cur


CTX = Ctx()


def kv_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """eager_attention_forward of LLaMA / OPT (transformers 4.55-4.57), plus the policy mask."""
    l = module.layer_idx
    B, Hq, Q, D = query.shape
    Hkv, K = key.shape[1], key.shape[2]
    rep = Hq // Hkv
    k = key.repeat_interleave(rep, dim=1) if rep > 1 else key   # = repeat_kv
    v = value.repeat_interleave(rep, dim=1) if rep > 1 else value
    w = torch.matmul(query, k.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, :K]
    if CTX.phase == "decode" and CTX.policy != "full":
        m = CTX.token_mask(l, query, key)
        w = w.masked_fill(~m.repeat_interleave(rep, dim=1)[:, :, None, :], float("-inf"))
    p = F.softmax(w, dim=-1, dtype=torch.float32)
    if CTX.phase is not None and CTX.policy != "full":
        CTX.capture(l, p, Hkv)
    out = torch.matmul(p.to(value.dtype), v)
    return out.transpose(1, 2).contiguous(), None


def patch_attention():
    import transformers.models.llama.modeling_llama as ml
    import transformers.models.opt.modeling_opt as mo
    ml.eager_attention_forward = kv_attention
    mo.eager_attention_forward = kv_attention


def pooled_kv_scores(obs, Hkv):
    """snapkv_eval.snapkv_scores + to_kv_heads: pool per query head, then sum the group."""
    B, Hq, K = obs.shape
    s = F.max_pool1d(obs, kernel_size=POOL, stride=1, padding=POOL // 2)[..., :K]
    return s.view(B, Hkv, Hq // Hkv, K).sum(2)


def block_sum(s, nb):
    B, H, K = s.shape
    return F.pad(s, (0, nb * G - K)).view(B, H, nb, G).sum(-1)


def prefill_selection(policy, r, P, Hkv, B, nb_max, dev, layers):
    """Per layer bool [B, Hkv, nb_max]: the blocks stored after prefill."""
    nbp = (P + G - 1) // G
    n0 = max(1, min(nbp, int(round(r * nbp))))
    out = []
    for l in range(layers):
        live = torch.zeros(B, Hkv, nb_max, dtype=torch.bool, device=dev)
        if policy in ("full", "quest") or r >= 1.0:
            live[..., :nbp] = True
        elif policy == "snapkv":
            m = select(pooled_kv_scores(CTX.obs[l], Hkv), r, OBS, G, "block")    # [B, Hkv, P]
            live[..., :nbp] = F.pad(m, (0, nbp * G - P)).view(B, Hkv, nbp, G).any(-1)
        elif policy == "adakv":
            s = pooled_kv_scores(CTX.obs[l], Hkv)
            s[..., -OBS:] = float("inf")
            bs = F.pad(s, (0, nbp * G - P), value=float("-inf")).view(B, Hkv, nbp, G).amax(-1)
            idx = bs.reshape(B, Hkv * nbp).topk(Hkv * n0, dim=-1).indices
            flat = torch.zeros(B, Hkv * nbp, dtype=torch.bool, device=dev)
            flat.scatter_(-1, idx, True)
            live[..., :nbp] = flat.view(B, Hkv, nbp)
        elif policy == "streaming":
            ns = min(n0, (SINK + G - 1) // G)
            live[..., :ns] = True
            if n0 > ns:
                live[..., nbp - (n0 - ns):nbp] = True
        elif policy == "h2o":
            nrec = max(1, n0 // 2)
            live[..., nbp - nrec:nbp] = True
            bs = block_sum(CTX.acc[l][..., :P], nbp)
            bs[..., nbp - nrec:] = float("-inf")
            if n0 > nrec:
                sel = torch.zeros(B, Hkv, nbp, dtype=torch.bool, device=dev)
                sel.scatter_(-1, bs.topk(n0 - nrec, dim=-1).indices, True)
                live[..., :nbp] |= sel
        elif policy == "tova":
            bs = block_sum(CTX.last[l], nbp)
            sel = torch.zeros(B, Hkv, nbp, dtype=torch.bool, device=dev)
            sel.scatter_(-1, bs.topk(n0, dim=-1).indices, True)
            live[..., :nbp] = sel
        out.append(live)
    return out


def evict_one(policy, l, live, nb, K):
    """A block opened (index nb-1): evict one stored block per head, never the new one."""
    B, Hkv, _ = live.shape
    cand = live[..., :nb].clone()
    cand[..., nb - 1] = False
    if policy == "streaming":
        cand[..., :(SINK + G - 1) // G] = False                  # the sink stays
        idx = torch.arange(nb, device=live.device).expand(B, Hkv, nb)
        score = torch.where(cand, idx.float(), torch.full_like(idx, nb, dtype=torch.float))
    elif policy == "h2o":
        # protect the most recent half of the budget
        n_live = int(live[0, 0, :nb].sum())
        nrec = max(1, (n_live - 1) // 2)
        order = torch.cumsum(live[..., :nb].flip(-1).int(), -1).flip(-1)   # rank from the tail
        cand &= order > nrec
        score = block_sum(CTX.acc[l][..., :K], nb)
    else:  # tova
        score = block_sum(CTX.last[l], nb)
    score = torch.where(cand, score, torch.full_like(score, float("inf")))
    victim = score.argmin(-1)                                       # [B, Hkv]
    live.scatter_(-1, victim.unsqueeze(-1), False)


@torch.no_grad()
def run_point(model, seqs, policy, r, P, cont, bsz, dev, dump):
    layers = model.config.num_hidden_layers
    Hq = model.config.num_attention_heads
    Hkv = getattr(model.config, "num_key_value_heads", None) or Hq
    nb_max = (P + cont + G - 1) // G
    nseq = seqs.shape[0]
    nll = np.zeros((nseq, cont))
    masks = np.zeros((cont, layers, nseq, Hkv, (nb_max + 7) // 8), dtype=np.uint8) if dump else None
    nbp = (P + G - 1) // G
    pre = np.zeros((layers, nseq, Hkv, (nbp + 7) // 8), dtype=np.uint8) if dump else None
    live_sum = read_sum = cached_sum = 0.0
    CTX.policy, CTX.r = policy, r
    for s0 in range(0, nseq, bsz):
        batch = seqs[s0:s0 + bsz].to(dev)
        B = batch.shape[0]
        prompt, cont_ids = batch[:, :P], batch[:, P:]
        CTX.obs, CTX.last = {}, {}
        CTX.acc = {l: torch.zeros(B, Hkv, P + cont, device=dev) for l in range(layers)} if policy == "h2o" else {}
        CTX.phase = "prefill"
        out = model(prompt, use_cache=True)
        past = out.past_key_values
        del out
        CTX.live = prefill_selection(policy, r, P, Hkv, B, nb_max, dev, layers)
        CTX.read = [torch.zeros_like(x) for x in CTX.live]
        if dump:
            pre[:, s0:s0 + B] = np.packbits(torch.stack(CTX.live)[..., :nbp].cpu().numpy(), axis=-1)
        CTX.obs = {}
        CTX.phase = "decode"
        cur = torch.cat([prompt[:, -1:], cont_ids[:, :-1]], dim=1)
        for t in range(cont):
            idx = P + t                                   # cache index of the token appended now
            nb = idx // G + 1
            K = idx + 1
            if idx % G == 0:                              # a block opens
                for l in range(layers):
                    live = CTX.live[l]
                    live[..., nb - 1] = True
                    if policy in EVICTORS and r < 1.0:
                        budget = max(1, int(round(r * nb)))
                        while int(live[0, 0, :nb].sum()) > budget:
                            evict_one(policy, l, live, nb, K - 1)
            pos = torch.full((B, 1), P - 1 + t, dtype=torch.long, device=dev)
            logits = model(cur[:, t:t + 1], past_key_values=past, position_ids=pos, use_cache=True).logits
            nll[s0:s0 + B, t] = F.cross_entropy(logits[:, -1].float(), cont_ids[:, t], reduction="none").cpu().numpy()
            stored = torch.stack([x[..., :nb] for x in CTX.live]).float()
            readm = torch.stack([x[..., :nb] for x in CTX.read]).float() if policy != "full" else stored
            live_sum += float(stored.mean()) * B
            read_sum += float(readm.mean()) * B
            cached_sum += B
            if dump:
                m = torch.stack([x for x in (CTX.read if policy != "full" else CTX.live)])   # [L, B, Hkv, nb_max]
                masks[t, :, s0:s0 + B] = np.packbits(m.cpu().numpy(), axis=-1)
        CTX.phase = None
        del past
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    ppl = float(np.exp(nll.mean()))
    ppl32 = float(np.exp(nll[:32].mean()))
    return ppl, ppl32, live_sum / cached_sum, read_sum / cached_sum, nll, masks, pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--policies", nargs="+", default=POLICIES, choices=POLICIES)
    ap.add_argument("--retentions", type=float, nargs="+", default=[0.5, 0.25])
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--cont-len", type=int, default=256)
    ap.add_argument("--nsamples", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4, help="sequences decoded together")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--granularity", type=int, default=32, help="tokens per block (1 = per-token)")
    args = ap.parse_args()
    global G
    G = args.granularity

    patch_attention()
    dev = torch.device(args.device)
    model = get_model(args.model, getattr(torch, args.dtype)).to(dev)
    model.config.use_cache = True
    P, C = args.prompt_len, args.cont_len
    _, enc = get_loaders("c4", seed=0, model=args.model, seqlen=P + C)
    ids = enc.input_ids if hasattr(enc, "input_ids") else enc
    n = min(args.nsamples, ids.numel() // (P + C))
    seqs = torch.stack([ids[0, i * (P + C):(i + 1) * (P + C)] for i in range(n)])
    print(f"[kvdyn] {args.model}: {n} sequences of {P}+{C}, G={G}, batch {args.batch}", flush=True)

    header = ["model", "policy", "retention", "prompt_len", "cont_len", "nsamples", "G",
              "live_frac", "read_frac", "ppl", "ppl_first32", "seconds"]
    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            for row in csv.DictReader(f):
                done.add((row["model"], row["policy"], row["retention"], row["prompt_len"], row["G"]))
    if args.dump_dir:
        os.makedirs(args.dump_dir, exist_ok=True)
    with open(args.out, "a", newline="") as f:
        w = csv.writer(f)
        if not done:
            w.writerow(header)
        for policy in args.policies:
            for r in ([1.0] if policy == "full" else args.retentions):
                key = (args.model, policy, f"{r:.4f}", str(P), str(G))
                if key in done:
                    print(f"  [SKIP] {policy} r={r}")
                    continue
                t0 = time.time()
                ppl, ppl32, lf, rf, nll, masks, pre = run_point(model, seqs, policy, r, P, C, args.batch, dev,
                                                          args.dump_dir is not None)
                secs = time.time() - t0
                w.writerow([args.model, policy, f"{r:.4f}", P, C, n, G, f"{lf:.4f}", f"{rf:.4f}",
                            f"{ppl:.6f}", f"{ppl32:.6f}", f"{secs:.0f}"])
                f.flush()
                if args.dump_dir:
                    np.savez_compressed(os.path.join(args.dump_dir, f"{policy}_r{r:.2f}_P{P}"
                                                     + ("" if G == 32 else f"_G{G}") + ".npz"),
                                        mask=masks, prefill=pre, nll=nll.astype(np.float32),
                                        meta=np.array([P, C, G, n, model.config.num_hidden_layers,
                                                       model.config.num_attention_heads]))
                print(f"[kvdyn] {policy} r={r:.2f} P={P}: stored {lf:.3f} read {rf:.3f} "
                      f"PPL {ppl:.4f} (first 32: {ppl32:.4f}) {secs:.0f}s", flush=True)
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
