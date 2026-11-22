"""kv_dynamic_eval.py's policies at long context, all points from one prefill (Fig. 13b).

kv_dynamic_eval.py prefills every sequence once per (policy, retention, G) point; at 32K tokens the
eager prefill dominates and its attention does not fit one pass.  Here each batch is prefilled once,
in chunks of --prefill-chunk queries (0 = one pass, kv_dynamic_eval.py's computation), capturing what
every policy needs (SnapKV / Ada-KV observation window, H2O accumulated attention, TOVA's last query).
Each point then selects from that state, decodes the continuation exactly as run_point does, and the
cache is cropped back to the prompt for the next point.  Same protocol and masks as kv_dynamic_eval.py;
with --prefill-chunk 0 on the same card and batch it reproduces that script's rows.

Survivors (G > 1 points): the share of the tokens the block budget keeps that the same policy per token
(G = 1, same scores, same budget) would evict, |B \\ T| / |B| over layers, KV heads and sequences --
measured on the prompt after prefill selection (snapkv, adakv, streaming, h2o, tova) and on every
decode step's read set (quest, against the exact top-k of the summed q.k).  quest2 is quest with layers 0
and 1 read in full, Quest's own setting (kv_dynamic_eval.py's quest selects in every layer); questsink is
quest that always reads block 0 (the attention sink) besides the open tail block.

Sequences: --dataset c4 (kv_dynamic_eval.py's windows) or --seqs-file, an int64 .npy [n, P + C] built by
--build-pg19 (the first P + C tokens of each PG-19 test book long enough, in split order).

  python kv_long_eval.py meta-llama/Llama-3.1-8B --build-pg19 pg19_32768.npy --prompt-len 32512 --cont-len 256
  python kv_long_eval.py meta-llama/Llama-3.1-8B --seqs-file pg19_32768.npy --prompt-len 32512 --cont-len 256 \
      --nsamples 64 --batch 4 --prefill-chunk 512 --granularities 32 1 --state-dir st --out kvlong.csv \
      --dump-dir masks

Per batch, every point's NLL and counters go to <state-dir>/b<first>.npz; a restart skips finished
batches.  The CSV and the G = 32 mask files (kv_dynamic_eval.py's format) are written once all batches are.
"""
import argparse
import csv
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import kv_dynamic_eval as kde
from datautils import get_loaders
from snapkv_eval import get_model

PREFILL_POLICIES = ("snapkv", "adakv", "streaming", "h2o", "tova")


class LongCtx(kde.Ctx):
    def __init__(self):
        super().__init__()
        self.surv = [0.0, 0.0]          # quest: |B \ T|, |B| summed over decode steps

    def capture(self, l, p, Hkv):
        if self.phase != "prefill_all":
            return super().capture(l, p, Hkv)
        B, Hq, Q, K = p.shape
        rep = Hq // Hkv
        self.obs[l] = p[:, :, -kde.OBS:, :].sum(2)          # the last chunk (>= OBS queries) overwrites
        self.acc[l][..., :K] += p.sum(2).view(B, Hkv, rep, K).sum(2)
        self.last[l] = p[:, :, -1, :].view(B, Hkv, rep, K).sum(2)

    def token_mask(self, l, query, key):
        if self.policy == "questsink":              # Quest that always reads the attention-sink block 0
            B, Hkv, K, D = key.shape
            G = kde.G
            nb = (K + G - 1) // G
            rep = query.shape[1] // Hkv
            pad = nb * G - K
            k32 = key.float()
            kmax = F.pad(k32, (0, 0, 0, pad), value=float("-inf")).view(B, Hkv, nb, G, D).amax(3)
            kmin = F.pad(k32, (0, 0, 0, pad), value=float("inf")).view(B, Hkv, nb, G, D).amin(3)
            q = query[:, :, -1, :].float().view(B, Hkv, rep, 1, D)
            ub = torch.maximum(q * kmax.unsqueeze(2), q * kmin.unsqueeze(2)).sum(-1).sum(2)
            ub[..., nb - 1] = float("inf")
            ub[..., 0] = float("inf")
            n = max(1, min(nb, int(round(self.r * nb))))
            sel = torch.zeros(B, Hkv, nb, dtype=torch.bool, device=key.device)
            sel.scatter_(-1, ub.topk(n, dim=-1).indices, True)
            self.read[l][..., :nb] = sel
            return sel.repeat_interleave(G, dim=-1)[..., :K]
        if self.policy == "quest2":                 # Quest with its first two layers dense [Tang et al.]
            if l < 2:
                B, Hkv, K, _ = key.shape
                self.read[l][..., :(K + kde.G - 1) // kde.G] = True
                return torch.ones(B, Hkv, K, dtype=torch.bool, device=key.device)
            self.policy = "quest"
            try:
                return self.token_mask(l, query, key)
            finally:
                self.policy = "quest2"
        m = super().token_mask(l, query, key)
        if self.policy == "quest" and kde.G > 1 and self.r < 1.0:
            B, Hkv, K, D = key.shape
            q = query[:, :, -1, :].float().view(B, Hkv, -1, D)
            s = torch.einsum("bhrd,bhkd->bhk", q, key.float())  # the G = 1 bound: summed q.k
            s[..., K - 1] = float("inf")                        # the open tail token
            n = max(1, min(K, int(round(self.r * K))))
            t = torch.zeros_like(m)
            t.scatter_(-1, s.topk(n, dim=-1).indices, True)
            self.surv[0] += float((m & ~t).sum())
            self.surv[1] += float(m.sum())
        return m


def kv_attention_grouped(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """kde.kv_attention for one decode query without materializing repeat_kv: each KV head's query
    group is one [rep, D] x [D, K] product (same head order, same masks and capture).  At 32K the
    repeated K / V copies were most of a decode step's memory traffic."""
    C = kde.CTX
    if query.shape[2] != 1 or C.phase != "decode":
        return kde.kv_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
    l = module.layer_idx
    B, Hq, _, D = query.shape
    Hkv, K = key.shape[1], key.shape[2]
    rep = Hq // Hkv
    w = (torch.matmul(query.view(B, Hkv, rep, D), key.transpose(-1, -2)) * scaling).view(B, Hq, 1, K)
    if attention_mask is not None:
        w = w + attention_mask[:, :, :, :K]
    if C.policy != "full":
        m = C.token_mask(l, query, key)
        w = w.masked_fill(~m.repeat_interleave(rep, dim=1)[:, :, None, :], float("-inf"))
    p = F.softmax(w, dim=-1, dtype=torch.float32)
    if C.policy != "full":
        C.capture(l, p, Hkv)
    out = torch.matmul(p.to(value.dtype).view(B, Hkv, rep, K), value).view(B, Hq, 1, D)
    return out.transpose(1, 2).contiguous(), None


def prefill(model, prompt, chunk):
    if chunk <= 0:
        return model(prompt, use_cache=True).past_key_values
    assert prompt.shape[1] % chunk == 0 or prompt.shape[1] % chunk >= kde.OBS
    past = None
    for c in range(0, prompt.shape[1], chunk):
        out = model(prompt[:, c:c + chunk], past_key_values=past, use_cache=True)
        past = out.past_key_values
        del out
    return past


def prefill_survivors(policy, r, P, Hkv, B, cont, dev, layers, live_blk, g):
    """|B \\ T|, |B| of the prompt tokens: B from the G = g selection, T from G = 1 on the same state."""
    kde.G = 1
    live_tok = kde.prefill_selection(policy, r, P, Hkv, B, P + cont, dev, layers)
    kde.G = g
    num = den = 0.0
    for lb, lt in zip(live_blk, live_tok):
        b = lb.repeat_interleave(g, dim=-1)[..., :P]
        num += float((b & ~lt[..., :P]).sum())
        den += float(b.sum())
    return num, den


@torch.no_grad()
def run_batch(model, batch, points, P, cont, dev, chunk, dump):
    layers = model.config.num_hidden_layers
    Hq = model.config.num_attention_heads
    Hkv = getattr(model.config, "num_key_value_heads", None) or Hq
    B = batch.shape[0]
    prompt, cont_ids = batch[:, :P], batch[:, P:]
    C = kde.CTX
    C.obs, C.last = {}, {}
    C.acc = {l: torch.zeros(B, Hkv, P + cont, device=dev) for l in range(layers)}
    C.phase, C.policy, C.r = "prefill_all", "all", 1.0
    t0 = time.time()
    past = prefill(model, prompt, chunk)
    C.phase = None
    acc0, last0, obs0 = C.acc, dict(C.last), dict(C.obs)
    res = {"prefill_seconds": np.array([time.time() - t0])}
    cur = torch.cat([prompt[:, -1:], cont_ids[:, :-1]], dim=1)
    for policy, r, g in points:
        key = f"{policy}_r{r:.2f}_G{g}"
        t0 = time.time()
        kde.G = g
        nb_max = (P + cont + g - 1) // g
        nbp = (P + g - 1) // g
        C.policy, C.r = policy, r
        C.obs, C.last = obs0, dict(last0)
        C.acc = {l: a.clone() for l, a in acc0.items()} if policy == "h2o" else {}
        C.live = kde.prefill_selection("quest" if policy in ("quest2", "questsink") else policy, r, P, Hkv, B, nb_max, dev, layers)
        C.read = [torch.zeros_like(x) for x in C.live]
        surv = (0.0, 0.0)
        if g > 1 and policy in PREFILL_POLICIES and r < 1.0:
            surv = prefill_survivors(policy, r, P, Hkv, B, cont, dev, layers, C.live, g)
        C.surv = [0.0, 0.0]
        dump_pt = dump and g == 32
        masks = np.zeros((cont, layers, B, Hkv, (nb_max + 7) // 8), dtype=np.uint8) if dump_pt else None
        if dump_pt:
            res["pre_" + key] = np.packbits(torch.stack(C.live)[..., :nbp].cpu().numpy(), axis=-1)
        nll = np.zeros((B, cont))
        live_sum = read_sum = 0.0
        C.phase = "decode"
        for t in range(cont):
            idx = P + t
            nb = idx // g + 1
            K = idx + 1
            if idx % g == 0:
                for l in range(layers):
                    live = C.live[l]
                    live[..., nb - 1] = True
                    if policy in kde.EVICTORS and r < 1.0:
                        budget = max(1, int(round(r * nb)))
                        while int(live[0, 0, :nb].sum()) > budget:
                            kde.evict_one(policy, l, live, nb, K - 1)
            pos = torch.full((B, 1), P - 1 + t, dtype=torch.long, device=dev)
            logits = model(cur[:, t:t + 1], past_key_values=past, position_ids=pos, use_cache=True).logits
            nll[:, t] = F.cross_entropy(logits[:, -1].float(), cont_ids[:, t], reduction="none").cpu().numpy()
            stored = torch.stack([x[..., :nb] for x in C.live]).float()
            readm = torch.stack([x[..., :nb] for x in C.read]).float() if policy != "full" else stored
            live_sum += float(stored.mean()) * B
            read_sum += float(readm.mean()) * B
            if dump_pt:
                m = torch.stack([x for x in (C.read if policy != "full" else C.live)])
                masks[t] = np.packbits(m.cpu().numpy(), axis=-1)
        C.phase = None
        if policy in ("quest", "quest2"):
            surv = tuple(C.surv)
        past.crop(P)
        res["nll_" + key] = nll
        res["stat_" + key] = np.array([live_sum, read_sum, float(B * cont), surv[0], surv[1], time.time() - t0])
        if dump_pt:
            res["mask_" + key] = masks
    del past
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def build_pg19(model_id, path, L, n_max=100):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    ds = load_dataset("emozilla/pg19-test", split="test")
    rows, books = [], []
    for i, ex in enumerate(ds):
        ids = tok(ex["text"][:8 * L], return_tensors="pt").input_ids[0]
        if ids.numel() >= L:
            rows.append(ids[:L].numpy())
            books.append(i)
        if len(rows) == n_max:
            break
    np.save(path, np.stack(rows).astype(np.int64))
    with open(path + ".books.txt", "w") as f:
        f.write(" ".join(map(str, books)) + "\n")
    print(f"[pg19] {len(rows)} sequences of {L} tokens -> {path} (books {books[:5]}...)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--policies", nargs="+", default=kde.POLICIES, choices=kde.POLICIES + ["quest2", "questsink"])
    ap.add_argument("--retentions", type=float, nargs="+", default=[0.5, 0.25])
    ap.add_argument("--granularities", type=int, nargs="+", default=[32, 1])
    ap.add_argument("--prompt-len", type=int, default=1792)
    ap.add_argument("--cont-len", type=int, default=256)
    ap.add_argument("--nsamples", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--dataset", default="c4", choices=["c4"])
    ap.add_argument("--seqs-file", default=None)
    ap.add_argument("--build-pg19", default=None, help="write the PG-19 sequences to this .npy and exit")
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--grouped-decode", action="store_true",
                    help="decode attention without repeat_kv (kv_attention_grouped); prefill unchanged")
    args = ap.parse_args()
    P, Cn = args.prompt_len, args.cont_len
    if args.build_pg19:
        return build_pg19(args.model, args.build_pg19, P + Cn)

    if args.seqs_file:
        ids = torch.from_numpy(np.load(args.seqs_file))
        assert ids.shape[1] == P + Cn, ids.shape
        seqs = ids[:args.nsamples]
        source = os.path.basename(args.seqs_file)
    else:
        _, enc = get_loaders("c4", seed=0, model=args.model, seqlen=P + Cn)
        ids = enc.input_ids if hasattr(enc, "input_ids") else enc
        n = min(args.nsamples, ids.numel() // (P + Cn))
        seqs = torch.stack([ids[0, i * (P + Cn):(i + 1) * (P + Cn)] for i in range(n)])
        source = "c4"
    n = seqs.shape[0]
    points = []
    for policy in args.policies:
        for g in ([32] if policy == "full" else args.granularities):
            for r in ([1.0] if policy == "full" else args.retentions):
                points.append((policy, r, g))
    print(f"[kvlong] {args.model}: {n} {source} sequences of {P}+{Cn}, batch {args.batch}, "
          f"prefill chunk {args.prefill_chunk}, {len(points)} points", flush=True)

    kde.CTX = LongCtx()
    kde.patch_attention()
    if args.grouped_decode:
        import transformers.models.llama.modeling_llama as ml
        ml.eager_attention_forward = kv_attention_grouped
    dev = torch.device(args.device)
    model = get_model(args.model, torch.float16).to(dev)
    model.config.use_cache = True
    os.makedirs(args.state_dir, exist_ok=True)
    for s0 in range(0, n, args.batch):
        path = os.path.join(args.state_dir, f"b{s0:04d}.npz")
        if os.path.exists(path):
            continue
        res = run_batch(model, seqs[s0:s0 + args.batch].to(dev), points, P, Cn, dev, args.prefill_chunk,
                        args.dump_dir is not None)
        np.savez(path + ".tmp.npz", **res)
        os.replace(path + ".tmp.npz", path)
        q = [res["stat_" + f"{p}_r{r:.2f}_G{g}"] for p, r, g in points]
        print(f"[kvlong] batch {s0}: prefill {res['prefill_seconds'][0]:.0f}s, points {sum(x[5] for x in q):.0f}s",
              flush=True)

    files = sorted(glob.glob(os.path.join(args.state_dir, "b*.npz")))
    assert len(files) == (n + args.batch - 1) // args.batch, len(files)
    parts = [np.load(f) for f in files]
    header = ["model", "source", "policy", "retention", "prompt_len", "cont_len", "nsamples", "G",
              "live_frac", "read_frac", "ppl", "ppl_first32", "survivor_frac", "seconds"]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for policy, r, g in points:
            key = f"{policy}_r{r:.2f}_G{g}"
            nll = np.concatenate([p["nll_" + key] for p in parts])
            st = np.sum([p["stat_" + key] for p in parts], axis=0)
            surv = f"{st[3] / st[4]:.4f}" if st[4] > 0 else ""
            w.writerow([args.model, source, policy, f"{r:.4f}", P, Cn, n, g, f"{st[0] / st[2]:.4f}",
                        f"{st[1] / st[2]:.4f}", f"{np.exp(nll.mean()):.6f}", f"{np.exp(nll[:32].mean()):.6f}",
                        surv, f"{st[5]:.0f}"])
            if args.dump_dir and g == 32:
                os.makedirs(args.dump_dir, exist_ok=True)
                np.savez_compressed(os.path.join(args.dump_dir, f"{policy}_r{r:.2f}_P{P}.npz"),
                                    mask=np.concatenate([p["mask_" + key] for p in parts], axis=2),
                                    prefill=np.concatenate([p["pre_" + key] for p in parts], axis=1),
                                    nll=nll.astype(np.float32),
                                    meta=np.array([P, Cn, g, n, model.config.num_hidden_layers,
                                                   model.config.num_attention_heads]))
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
