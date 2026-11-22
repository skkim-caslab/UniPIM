"""
BlockPIM per-layer sparsity allocator (OPT / LLaMA / BLOOM).

Produces a per-decoder-layer block-sparsity vector for BlockPIM's
sensitivity-aware hybrid allocation (paper Sec. 4.3), under three policies:

  global  : single global Hessian-saliency threshold (BlockPIM, Eq. (2)).
            Each 32-byte block scored by  sum_{k in blk} W_k^2/[H^-1]_kk^2
            (SparseGPT.block_saliency, BLOCK_AGG='sum'); one threshold tau meets
            the global budget and each layer's sparsity is the fraction of its
            blocks below tau -- equal-marginal-error (water-filling) allocation.
  owl     : Outlier Weighed Layerwise sparsity [Yin et al., ICML'24] baseline.
            Layers with more Wanda outliers (|W|*||X|| > M*mean) stay denser;
            per-layer sparsity spread by +/- lambda around the global budget.
  uniform : same sparsity on every layer (naive baseline).

Two phases so budgets/policies can be swept cheaply:
  1. collect (GPU+model): one non-destructive calibration pass; saves
     block_saliency.pt = { saliency[i][name], wanda_hist[i], hist_edges, meta }.
  2. allocate (offline, from the .pt): prints the `--layer-sparsities` spec and
     writes layer_alloc.csv (idx, layer_type, n_blocks, sparsity).

The output spec feeds opt.py / llama.py / bloom.py --layer-sparsities directly.
The block granularity follows --datatype (32-byte block = 32 INT8 / 16 FP16 /
8 FP32 weights), matching set_block_elem_bits() in the pruning scripts.

Examples:
  python blockpim_alloc.py facebook/opt-6.7b --datatype INT8 --global-sparsity 0.5
  python blockpim_alloc.py meta-llama/Llama-3.1-8B --datatype FP16 --collect-only \
         --save-saliency llama8b.pt
  python blockpim_alloc.py --from-saliency llama8b.pt --method owl \
         --global-sparsity 0.6 --out-csv owl60.csv
"""
import argparse
import csv

import torch
import torch.nn as nn

from sparsegpt import SparseGPT, set_block_elem_bits, ELEM_BITS_OF
from modelutils import find_layers
from datautils import get_loaders


# --------------------------------------------------------------------------
# Model-family adapters -> (model, decoder_layers, pre_modules, capture_keys,
# always_keys). capture_keys are grabbed from the first block's forward;
# always_keys are packed even when None (mirrors llama_sequential's kwargs).
# --------------------------------------------------------------------------
def _opt(model_id, torch_dtype):
    from transformers import OPTForCausalLM
    m = OPTForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    m.seqlen = m.config.max_position_embeddings
    dec = m.model.decoder
    pre = [dec.embed_tokens, dec.embed_positions]
    if getattr(dec, 'project_in', None):
        pre.append(dec.project_in)
    if getattr(dec, 'project_out', None):
        pre.append(dec.project_out)
    return m, dec.layers, pre, ('attention_mask',), ('attention_mask',)


def _llama(model_id, torch_dtype):
    from transformers import LlamaForCausalLM
    m = LlamaForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    m.seqlen = 2048
    pre = [m.model.embed_tokens, m.model.norm]
    keys = ('attention_mask', 'position_ids', 'position_embeddings')
    return m, m.model.layers, pre, keys, ('attention_mask',)


def _bloom(model_id, torch_dtype):
    from transformers import BloomForCausalLM
    m = BloomForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
    m.seqlen = 2048
    pre = [m.transformer.word_embeddings, m.transformer.word_embeddings_layernorm]
    keys = ('attention_mask', 'alibi')
    return m, m.transformer.h, pre, keys, ('attention_mask', 'alibi')


def load_model(model_id, torch_dtype):
    n = model_id.lower()
    if 'opt' in n:
        return _opt(model_id, torch_dtype)
    if 'llama' in n:
        return _llama(model_id, torch_dtype)
    if 'bloom' in n:
        return _bloom(model_id, torch_dtype)
    raise ValueError(f'unrecognized model family for {model_id!r} '
                     '(expected opt / llama / bloom in the name)')


# --------------------------------------------------------------------------
# Non-destructive calibration: block saliencies + Wanda outlier histograms.
# --------------------------------------------------------------------------
@torch.no_grad()
def collect(model_id, dataset, nsamples, seed, group_bytes, torch_dtype, dev,
            owl_hmax=100.0, owl_bins=2000):
    model, layers, pre, capture_keys, always_keys = load_model(model_id, torch_dtype)
    model.eval()
    model.config.use_cache = False
    dataloader, _ = get_loaders(dataset, nsamples=nsamples, seed=seed,
                                model=model_id, seqlen=model.seqlen)

    for mod in pre:
        mod.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros((nsamples, model.seqlen, model.config.hidden_size),
                       dtype=dtype, device=dev)
    cache = {'i': 0, 'kw': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['kw'] = {k: kwargs.get(k) for k in capture_keys}
            raise ValueError

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    for mod in pre:
        mod.cpu()
    torch.cuda.empty_cache()

    # pack kwargs: always_keys unconditionally, others only when present
    fwd_kwargs = {}
    for k in capture_keys:
        v = cache['kw'].get(k)
        if k in always_keys or v is not None:
            fwd_kwargs[k] = v

    outs = torch.zeros_like(inps)
    saliency, wanda_hist = {}, {}
    for i in range(len(layers)):
        layer = layers[i].to(dev)
        subset = find_layers(layer)

        gpts = {name: SparseGPT(subset[name]) for name in subset}
        handles = []

        def hook(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp
        for name in subset:
            handles.append(subset[name].register_forward_hook(hook(name)))
        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), **fwd_kwargs)[0]
        for h in handles:
            h.remove()

        saliency[i] = {}
        hist = torch.zeros(owl_bins)
        for name in subset:
            saliency[i][name] = gpts[name].block_saliency(group_bytes)
            h, _ = gpts[name].wanda_ratio_hist(owl_hmax, owl_bins)
            hist += h
            gpts[name].free()
        wanda_hist[i] = hist
        print(f'layer {i:3d}: {len(subset)} sublayers scored')

        inps, outs = outs, inps          # dense propagation (NO pruning)
        layers[i] = layer.cpu()
        del layer, gpts
        torch.cuda.empty_cache()

    edges = torch.linspace(0.0, owl_hmax, owl_bins + 1)
    return {'saliency': saliency, 'wanda_hist': wanda_hist, 'hist_edges': edges,
            'meta': {'model': model_id, 'group_bytes': group_bytes,
                     'nsamples': nsamples}}


# --------------------------------------------------------------------------
# Allocation policies (operate on collected data, offline).
# --------------------------------------------------------------------------
def _layer_type(name):
    n = name.lower()
    if any(t in n for t in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'out_proj',
                            'query_key_value', 'dense', 'attn')):
        return 'attn' if 'dense_' not in n else 'ffn'
    if any(t in n for t in ('fc', 'mlp', 'gate', 'up_proj', 'down_proj',
                           'dense_h_to_4h', 'dense_4h_to_h')):
        return 'ffn'
    return 'other'


def _dom_type(names):
    types = [_layer_type(n) for n in names]
    return max(set(types), key=types.count)


def _clamp_to_budget(sparsities, weights, target, lo, hi, iters=50):
    s = list(sparsities)
    W = sum(weights)
    for _ in range(iters):
        mean = sum(w * si for w, si in zip(weights, s)) / W
        delta = target - mean
        if abs(delta) < 1e-4:
            break
        s = [min(max(si + delta, lo), hi) for si in s]
    return s


def allocate_global(data, target, norm='none', lo=0.0, hi=0.95, exact=True):
    saliency = data['saliency']

    def scaled(t):
        if norm == 'layer':
            med = t.median()
            return t / med if med > 0 else t
        return t

    # per-layer sorted block scores (a block is pruned when score <= tau)
    scores, weights, meta = [], [], []
    for i in sorted(saliency):
        blocks = torch.cat([scaled(t).flatten() for t in saliency[i].values()])
        scores.append(torch.sort(blocks)[0])
        weights.append(blocks.numel())
        meta.append((i, _dom_type(saliency[i].keys()), blocks.numel()))
    total = float(sum(weights))

    def alloc_at(tau):
        tt = torch.tensor(tau, dtype=scores[0].dtype)
        sps, acc = [], 0.0
        for s_sorted, w in zip(scores, weights):
            cnt = int(torch.searchsorted(s_sorted, tt, right=True))
            s = min(max(cnt / w, lo), hi)
            sps.append(s)
            acc += s * w
        return sps, acc / total

    allb = torch.cat(scores)
    k = min(max(int(allb.numel() * target), 0), allb.numel() - 1)
    tau = float(torch.sort(allb)[0][k])
    sps, achieved = alloc_at(tau)

    # per-layer caps perturb the budget; bisect tau (achieved is monotone in
    # tau) to hit the target block budget exactly when feasible.
    if exact and abs(achieved - target) > 1e-4:
        a, b = float(allb.min()), float(allb.max())
        for _ in range(48):
            tau = 0.5 * (a + b)
            sps, achieved = alloc_at(tau)
            if achieved < target:
                a = tau
            else:
                b = tau
            if abs(achieved - target) < 1e-4:
                break

    out = [(meta[j][0], meta[j][1], meta[j][2], sps[j]) for j in range(len(sps))]
    return out, {'tau': tau, 'achieved': achieved}


def allocate_owl(data, target, owl_m=5.0, owl_lambda=0.08, lo=0.0, hi=0.95):
    saliency, hists, edges = data['saliency'], data['wanda_hist'], data['hist_edges']
    centers = 0.5 * (edges[:-1] + edges[1:])
    D, weights, meta = [], [], []
    for i in sorted(saliency):
        h = hists[i]
        tot = h.sum().item()
        outl = h[centers > owl_m].sum().item()
        D.append(outl / tot if tot > 0 else 0.0)
        nblk = sum(t.numel() for t in saliency[i].values())
        weights.append(nblk)
        meta.append((i, _dom_type(saliency[i].keys()), nblk))
    D = torch.tensor(D)
    dmin, dmax = D.min().item(), D.max().item()
    if dmax - dmin < 1e-12:
        s = [target] * len(D)
    else:
        dhat = (D - dmin) / (dmax - dmin)               # high outlier -> 1
        s = [(target + owl_lambda) - 2 * owl_lambda * v.item() for v in dhat]
    s = _clamp_to_budget(s, weights, target, max(lo, target - owl_lambda),
                         min(hi, target + owl_lambda))
    out = [(meta[j][0], meta[j][1], meta[j][2], s[j]) for j in range(len(s))]
    return out, {'owl_m': owl_m, 'owl_lambda': owl_lambda}


def allocate_uniform(data, target):
    saliency = data['saliency']
    out = []
    for i in sorted(saliency):
        nblk = sum(t.numel() for t in saliency[i].values())
        out.append((i, _dom_type(saliency[i].keys()), nblk, target))
    return out, {}


def allocate_keepdense(data, target, keep_dense=4, owl_m=5.0, hi=0.95):
    """Leave the most outlier-heavy layers dense and push the whole block
    budget onto the rest.

    This is the allocation the format's dense case is for: a dense layer is
    an all-ones bitmap, so it costs no separate hardware and no second
    layout, and the budget it declines is absorbed by the layers that
    tolerate pruning. Sensitivity is ranked by the same outlier ratio OWL
    uses, so the two policies differ only in whether the response is a
    gradient or an exemption.
    """
    saliency, hists, edges = data['saliency'], data['wanda_hist'], data['hist_edges']
    centers = 0.5 * (edges[:-1] + edges[1:])
    D, weights, meta = [], [], []
    for i in sorted(saliency):
        h = hists[i]
        tot = h.sum().item()
        D.append(h[centers > owl_m].sum().item() / tot if tot > 0 else 0.0)
        nblk = sum(t.numel() for t in saliency[i].values())
        weights.append(nblk)
        meta.append((i, _dom_type(saliency[i].keys()), nblk))
    k = max(0, min(int(keep_dense), len(D) - 1))
    dense = set(sorted(range(len(D)), key=lambda j: -D[j])[:k])
    total = float(sum(weights))
    rest = float(sum(w for j, w in enumerate(weights) if j not in dense))
    if rest <= 0:
        raise SystemExit('keepdense: every layer would be dense')
    s_rest = target * total / rest
    if s_rest > hi:
        raise SystemExit(f'keepdense: {k} dense layers force {s_rest:.3f} '
                         f'on the rest, above the {hi} cap')
    s = [0.0 if j in dense else s_rest for j in range(len(D))]
    out = [(meta[j][0], meta[j][1], meta[j][2], s[j]) for j in range(len(s))]
    return out, {'keep_dense': k, 'sparsity_elsewhere': round(s_rest, 4)}


ALLOCATORS = {'global': allocate_global, 'owl': allocate_owl,
              'uniform': allocate_uniform,
              'keepdense': allocate_keepdense}


def emit(rows, info, target, out_csv):
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['layer_idx', 'layer_type', 'n_blocks', 'sparsity'])
        w.writerows(rows)
    per_layer = [r[3] for r in rows]
    achieved = sum(r[2] * r[3] for r in rows) / sum(r[2] for r in rows)
    print(f'\n{info}')
    print(f'target = {target:.3f}  achieved (block-weighted) = {achieved:.3f}')
    print(f'per-layer sparsity in [{min(per_layer):.3f}, {max(per_layer):.3f}]'
          f', #dense layers = {sum(1 for s in per_layer if s == 0.0)}')
    spec = ','.join(f'{r[0]}:{r[3]:.4f}' for r in rows)
    print('\n--layer-sparsities argument:\n' + spec + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model', nargs='?', help='HF id/path (opt|llama|bloom); '
                   'omit with --from-saliency')
    p.add_argument('--from-saliency', type=str, default=None,
                   help='load a saved block_saliency.pt and only allocate')
    p.add_argument('--collect-only', action='store_true')
    p.add_argument('--method', choices=list(ALLOCATORS), default='global')
    p.add_argument('--global-sparsity', type=float, default=0.5)
    p.add_argument('--datatype', type=str, default='INT8',
                   choices=['FP32', 'FP16', 'INT8'])
    p.add_argument('--group-bytes', type=int, default=32)
    p.add_argument('--nsamples', type=int, default=128)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--dataset', type=str, default='c4')
    p.add_argument('--norm', choices=['none', 'layer'], default='none')
    p.add_argument('--owl-m', type=float, default=5.0)
    p.add_argument('--keep-dense', type=int, default=4,
                   help='layers left dense by method=keepdense')
    p.add_argument('--owl-lambda', type=float, default=0.08)
    p.add_argument('--min-sparsity', type=float, default=0.0)
    p.add_argument('--max-sparsity', type=float, default=0.95)
    p.add_argument('--out-csv', type=str, default='layer_alloc.csv')
    p.add_argument('--save-saliency', type=str, default='block_saliency.pt')
    args = p.parse_args()

    if args.from_saliency:
        data = torch.load(args.from_saliency)
    else:
        if not args.model:
            p.error('provide a model id, or --from-saliency FILE')
        set_block_elem_bits(ELEM_BITS_OF[args.datatype])
        torch_dtype = torch.float32 if args.datatype == 'FP32' else torch.float16
        dev = torch.device('cuda:0')
        data = collect(args.model, args.dataset, args.nsamples, args.seed,
                       args.group_bytes, torch_dtype, dev)
        if args.save_saliency:
            torch.save(data, args.save_saliency)
            print(f'saved saliency -> {args.save_saliency}')

    if args.collect_only:
        return

    t = args.global_sparsity
    if args.method == 'global':
        rows, info = allocate_global(data, t, norm=args.norm,
                                     lo=args.min_sparsity, hi=args.max_sparsity)
    elif args.method == 'owl':
        rows, info = allocate_owl(data, t, owl_m=args.owl_m,
                                  owl_lambda=args.owl_lambda,
                                  lo=args.min_sparsity, hi=args.max_sparsity)
    elif args.method == 'keepdense':
        rows, info = allocate_keepdense(data, t, keep_dense=args.keep_dense,
                                        owl_m=args.owl_m, hi=args.max_sparsity)
    else:
        rows, info = allocate_uniform(data, t)
    emit(rows, f'method={args.method} {info}', t, args.out_csv)


if __name__ == '__main__':
    main()
