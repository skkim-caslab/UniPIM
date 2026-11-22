import os
import time

import torch
import torch.nn as nn

from sparsegpt import *
from modelutils import *
from actquant import add_act_quant, remove_act_quant
from zeroshot import run_zeroshot, add_zeroshot_args
from layerutils import record_layer_sparsity, report_layer_sparsity
from quant import *

try:
    import wandb
    has_wandb = True
except:
    has_wandb = False


# ====================================================================
# Layer-wise Sparsity Parsing Helpers (Ported from opt.py)
# ====================================================================

def _validate_value(v: float):
    if not (0.0 <= v < 1.0):
        raise ValueError(f"Sparsity must be in [0,1), got {v}.")

def _validate_sparsities(vals):
    for v in vals:
        _validate_value(v)

def _parse_layer_sparsities_inline(spec: str, num_layers: int):
    """
    허용 문법:
      1) CSV: '0.2,0.3,0.4,...'  (len == num_layers)
      2) 토큰: '0:0.1,1:0.2,5-7:0.5,*:0.3'
         - 단일 인덱스 'i:v'
         - 구간 'a-b:v' (a,b 포함)
         - 기본값 '*:v' (지정 안 된 레이어에 적용)
    반환: 길이 num_layers 의 float 리스트
    """
    parts = [t.strip() for t in spec.split(',') if t.strip()]

    # 1) CSV 시도
    try:
        vals = [float(x) for x in parts]
        if len(vals) == num_layers:
            _validate_sparsities(vals)
            return vals
    except Exception:
        pass  # CSV가 아니면 토큰 문법으로 해석

    # 2) 토큰 문법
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
            a = int(a.strip()); b = int(b.strip())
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

def _parse_layer_sparsities(spec: str, num_layers: int):
    return _parse_layer_sparsities_inline(spec, num_layers)

def _is_structured_nm(args) -> bool:
    return (args.prunen and args.prunen > 0) and (args.prunem and args.prunem > 0)

def _build_layer_sparsities_strict(args, num_layers: int):
    """
    입력 제약: --sparsity, --layer-sparsities, (--prunen & --prunem) 셋 중 '정확히 하나'만 제공.
    반환: (layer_sparsities_list, prune_mode)
    """
    has_glob = (args.sparsity is not None)
    has_list = (args.layer_sparsities is not None)
    has_nm   = _is_structured_nm(args)

    cnt = int(bool(has_glob)) + int(bool(has_list)) + int(bool(has_nm))
    if cnt != 1:
        raise ValueError("Specify exactly ONE of: --sparsity  OR  --layer-sparsities  OR  (--prunen & --prunem).")

    if has_nm:
        s = float(args.prunen) / float(args.prunem)
        _validate_value(s)
        return [s] * num_layers, "structured"

    if has_list:
        lst = _parse_layer_sparsities(args.layer_sparsities, num_layers)
        return lst, "unstructured"

    _validate_value(args.sparsity)
    return [float(args.sparsity)] * num_layers, "unstructured"


# ====================================================================
# Model Loading & Sequential Pruning Logic
# ====================================================================

# module names (exact) that are quantized but not pruned, e.g. "mlp.gate" for
# OLMoE's router: PRUNE_EXCLUDE="mlp.gate"
PRUNE_EXCLUDE = {n for n in os.environ.get("PRUNE_EXCLUDE", "").split(",") if n}


def get_llama(model, torch_dtype='auto'):
    import torch
    def skip(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    # Llama-family loader: Llama, Qwen2/2.5, Mistral, and the DeepSeek-R1
    # distills share the module layout this driver assumes
    # (model.model.layers, self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj),
    # so AutoModel covers them all with one code path.
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch_dtype,
        trust_remote_code=os.environ.get('TRUST_REMOTE_CODE', '0') == '1')
    model.seqlen = int(os.environ.get('SEQLEN', '2048'))
    return model


@torch.no_grad()
def llama_sequential(model, dataloader, dev):
    print("Starting...")

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    
    # Llama 3/3.1 대응 및 KeyError 방지
    cache = {"i": 0, "attention_mask": None, "position_ids": None, "position_embeddings": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs.get("attention_mask")
            cache["position_ids"] = kwargs.get("position_ids")
            cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise ValueError

        def __getattr__(self, name):
            # newer transformers read layer attributes (e.g. Qwen2's
            # attention_type) before calling forward; delegate anything
            # nn.Module doesn't resolve to the wrapped layer
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.module, name)

    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    
    # 동적 kwargs 패킹 (안전한 .get() 사용)
    layer_kwargs = {"attention_mask": cache.get("attention_mask")}
    if cache.get("position_ids") is not None:
        layer_kwargs["position_ids"] = cache.get("position_ids")
    if cache.get("position_embeddings") is not None:
        layer_kwargs["position_embeddings"] = cache.get("position_embeddings")

    print("Ready.")

    quantizers = {}
    pruned_weights_dict = {}
    for i in range(len(layers)):
        layer = layers[i].to(dev)
        full = find_layers(layer)

        if args.true_sequential:
            sequential = [
                ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
                ["self_attn.o_proj"],
                ["mlp.up_proj", "mlp.gate_proj"],
                ["mlp.down_proj"],
            ]
            # architectures with extra or renamed projections fall back to
            # one group so no linear silently escapes pruning
            sequential = [[n for n in g if n in full] for g in sequential]
            sequential = [g for g in sequential if g]
            if sum(len(g) for g in sequential) != len(full):
                sequential = [list(full.keys())]
        else:
            sequential = [list(full.keys())]

        for names in sequential:
            subset = {n: full[n] for n in names}

            gpts = {}
            for name in subset:
                if (
                    not (args.minlayer <= i < args.maxlayer and args.prune_only in name)
                ) == (not args.invert):
                    continue
                gpts[name] = SparseGPT(subset[name])
                if args.wbits < 16:
                    gpts[name].quantizer = Quantizer()
                    gpts[name].quantizer.configure(
                        args.wbits, perchannel=True, sym=False, mse=False
                    )

            def add_batch(name):
                def tmp(_, inp, out):
                    gpts[name].add_batch(inp[0].data, out.data)

                return tmp

            handles = []
            for name in subset:
                handles.append(subset[name].register_forward_hook(add_batch(name)))
            
            for j in range(args.nsamples):
                # 수정된 layer_kwargs 사용
                outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]
                
            for h in handles:
                h.remove()

            for name in subset:
                print(i, name)
                print("Pruning ...")
                # 레이어별 지정 방식 반영
                sparsity = args.layer_sparsities_list[i]
                prunen, prunem = args.prunen, args.prunem
                # MoE (OLMoE): the router is quantized but never pruned, since a
                # pruned router changes which experts run.  PRUNE_EXCLUDE lists
                # module names (exact match) that keep sparsity 0.
                if name in PRUNE_EXCLUDE:
                    sparsity, prunen, prunem = 0.0, 0, 0
                    print(f"  {name}: excluded from pruning (quantized only)")
                # An expert that received no calibration token has an all-zero
                # Hessian; fasterprune would zero every 'dead' input column, i.e.
                # the whole expert.  Prune it by magnitude instead (H = I).
                if gpts[name].nsamples == 0:
                    gpts[name].H = torch.eye(gpts[name].columns, device=gpts[name].dev)
                    print(f"  {name}: no calibration tokens routed; magnitude pruning (H = I)")
                gpts[name].fasterprune(
                    sparsity,
                    prunen=prunen,
                    prunem=prunem,
                    percdamp=args.percdamp,
                    blocksize=args.blocksize,
                    group_bytes=args.group_bytes  # group_bytes 파라미터 전달
                )
                gpts[name].free()
                if getattr(args, 'dump_layer_sparsity', None) is not None:
                    record_layer_sparsity(i, name, subset[name].weight.data)

                if getattr(args, "save_sparse_weights", ""):
                    if os.environ.get("SAVE_BLOCK_BITMAP"):
                        # the packed bitmap now, not a weight copy: an 8B model's
                        # clones would hold 16 GB of host memory until the end
                        from dumpmask import block_bitmap
                        pruned_weights_dict[f"layer_{i}_{name}"] = block_bitmap(
                            subset[name].weight.data, int(args.group_bytes), max(1, int(args.wbits) // 8))
                    else:
                        pruned_weights_dict[f"layer_{i}_{name}"] = (
                            subset[name].weight.data.clone().cpu()
                        )

        for j in range(args.nsamples):
            # 수정된 layer_kwargs 사용
            outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]

        layers[i] = layer.cpu()
        del layer
        del gpts
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache

    if getattr(args, "save_sparse_weights", ""):
        save_path = args.save_sparse_weights
        if save_path.endswith(".pt"):
            save_path = save_path.replace(".pt", ".safetensors")
        if os.environ.get("SAVE_BLOCK_BITMAP"):
            # block bitmaps only (~1/128 of a weight dump), same archive format as pack_masks.py
            from dumpmask import write_packed_bitmaps
            write_packed_bitmaps(pruned_weights_dict.items(), save_path, int(args.group_bytes),
                                elem_bytes=max(1, int(args.wbits) // 8),
                                note=f"{args.model} sparsity={getattr(args, 'sparsity', None)} scope={os.environ.get('BLOCK_SCOPE', 'row')} nsamples={args.nsamples}")
        else:
            from safetensors.torch import save_file
            save_file(pruned_weights_dict, save_path)
            print(f"\n[INFO] Pruned linear weights safely saved to {save_path}\n")

    return quantizers


@torch.no_grad()
def llama_eval(model, testenc, dev,  dataset: str, log_wandb: bool = False):
    print("Evaluating ...")

    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    # inps and outs are each [nsamples, seqlen, hidden], and nsamples comes
    # from the test set rather than a knob -- on a 70B model with a long
    # corpus that is several GiB more than the card has left once a layer is
    # resident, so the eval dies where the pruning did not. Keep them on the
    # GPU while they fit, which is every model measured so far, so those
    # numbers are untouched; stage through host memory only when they would
    # not. The arithmetic is identical either way; only where the tensor
    # lives changes.
    _elem = torch.empty(0, dtype=dtype).element_size()
    _need = 2 * nsamples * model.seqlen * model.config.hidden_size * _elem
    _buf_dev = dev
    # EVAL_BUF_DEV=cpu forces the staged path regardless of what fits, which
    # is how the two paths were checked against each other.
    if os.environ.get("EVAL_BUF_DEV", "").lower() == "cpu":
        _buf_dev = torch.device("cpu")
    elif torch.cuda.is_available() and str(dev).startswith("cuda"):
        _free, _ = torch.cuda.mem_get_info(dev)
        if _need > 0.6 * _free:
            _buf_dev = torch.device("cpu")
            print(f"[eval] activation buffers on CPU: {_need / 2**30:.1f} GiB "
                  f"needed, {_free / 2**30:.1f} GiB free on {dev}")
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype,
        device=_buf_dev
    )
    
    # Llama 3/3.1 대응 및 KeyError 방지
    cache = {"i": 0, "attention_mask": None, "position_ids": None, "position_embeddings": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs.get("attention_mask")
            cache["position_ids"] = kwargs.get("position_ids")
            cache["position_embeddings"] = kwargs.get("position_embeddings")
            raise ValueError

        def __getattr__(self, name):
            # newer transformers read layer attributes (e.g. Qwen2's
            # attention_type) before calling forward; delegate anything
            # nn.Module doesn't resolve to the wrapped layer
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.module, name)

    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.embed_tokens = model.model.embed_tokens.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    
    # 동적 kwargs 패킹 (안전한 .get() 사용)
    layer_kwargs = {"attention_mask": cache.get("attention_mask")}
    if cache.get("position_ids") is not None:
        layer_kwargs["position_ids"] = cache.get("position_ids")
    if cache.get("position_embeddings") is not None:
        layer_kwargs["position_embeddings"] = cache.get("position_embeddings")

    for i in range(len(layers)):
        print(i)
        layer = layers[i].to(dev)

        # `args` is a module global only when this file runs as a script, so
        # reach for it defensively -- llama_eval is imported by other drivers.
        _args = globals().get("args")
        if _args is not None and getattr(_args, "gmp", False):
            subset = find_layers(layer)
            si = _args.layer_sparsities_list[i]
            for name in subset:
                W = subset[name].weight.data
                thresh = torch.sort(torch.abs(W.flatten()))[0][
                    int(W.numel() * si)
                ]
                W.data[torch.abs(W.data) <= thresh] = 0

        for j in range(nsamples):
            # 수정된 layer_kwargs 사용
            # .to(dev) is a no-op when the buffers are already there
            outs[j] = layer(inps[j].unsqueeze(0).to(dev), **layer_kwargs)[0]
            
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if model.model.norm is not None:
        model.model.norm = model.model.norm.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0).to(dev)
        if model.model.norm is not None:
            hidden_states = model.model.norm(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(f"Perplexity: {ppl.item():3f}")
    if log_wandb:
        wandb.log({f"{dataset}/perplexity": ppl.item()})

    model.config.use_cache = use_cache
    return ppl.item()


if __name__ == "__main__":
    import argparse
    from datautils import *

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model", type=str,
        help="Llama-family model to load (Llama, Qwen2/2.5, Mistral, "
             "DeepSeek-R1-Distill-*)")
    parser.add_argument(
        "dataset",
        type=str,
        choices=["c4"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for sampling the calibration data."
    )
    parser.add_argument(
        "--nsamples", type=int, default=128, help="Number of calibration data samples."
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=0.01,
        help="Percent of the average Hessian diagonal to use for dampening.",
    )
    parser.add_argument("--sparsity", type=float, default=None, help="Target sparsity")
    add_zeroshot_args(parser)
    parser.add_argument(
        '--layer-sparsities', type=str, default=None,
        help=(
            "Per-layer sparsity spec. Formats:\n"
            "  - CSV list (len==#layers): '0.1,0.2,0.3,...'\n"
            "  - Key:Val tokens: '0:0.1,1:0.2,5-7:0.5,*:0.3'\n"
            "    (ranges inclusive, * is default)\n"
        )
    )
    parser.add_argument("--prunen", type=int, default=0, help="N for N:M pruning.")
    parser.add_argument("--prunem", type=int, default=0, help="M for N:M pruning.")
    parser.add_argument(
        "--blocksize",
        type=int,
        default=128,
        help="Blocksize to use for adaptive mask selection.",
    )
    parser.add_argument(
        '--group_bytes', type=int, default=0,
        help='Unstructured pruning chunk size in bytes (0=per-weight). E.g., 256 or 8192.'
    )
    parser.add_argument(
        "--gmp", action="store_true", help="Whether to run the GMP baseline."
    )
    parser.add_argument(
        "--abits", type=int, default=16,
        help="Fake-quantize activations to this many bits (16 = off)."
    )
    parser.add_argument(
        '--dump-layer-sparsity', type=str, nargs='?', const='', default=None,
        help='Print achieved per-layer sparsity after pruning; optional path writes a CSV.'
    )
    parser.add_argument(
        "--wbits", type=int, default=16, help="Whether to quantize as well."
    )
    parser.add_argument(
        "--minlayer", type=int, default=-1, help="Prune all layers with id >= this."
    )
    parser.add_argument(
        "--maxlayer", type=int, default=1000, help="Prune all layers with id < this."
    )
    parser.add_argument(
        "--prune_only",
        type=str,
        default="",
        help="Prune only layers that contain this text.",
    )
    parser.add_argument("--invert", action="store_true", help="Invert subset.")
    parser.add_argument("--save", type=str, default="", help="Path to saved model.")
    parser.add_argument(
        "--true-sequential",
        action="store_true",
        help="Whether to run in true sequential model.",
    )
    parser.add_argument(
        "--log_wandb", action="store_true", help="Whether to log to wandb."
    )
    parser.add_argument(
        '--save_sparse_weights', type=str, default='',
        help='Path to save only the pruned linear weights for analysis (.safetensors)'
    )
    parser.add_argument(
        '--datatype', type=str, default='FP16', choices=['FP32', 'FP16', 'INT8', 'INT4'],
        help='Deployment precision (INT8 loads in FP16, as in opt.py).'
    )

    args = parser.parse_args()

    # init W&B logging
    if args.log_wandb:
        assert has_wandb, "wandb not installed try `pip install wandb`"
        wandb.init(config=args)

    torch_dtype = 'auto'
    if args.datatype == 'FP32':
        torch_dtype = torch.float32
    elif args.datatype in ('FP16', 'INT8', 'INT4'):
        torch_dtype = torch.float16
    # Qwen2-family checkpoints are bf16-trained with activations that
    # overflow fp16 (dense PPL lands in the thousands); MODEL_DTYPE=bfloat16
    # overrides the datatype mapping for them
    if os.environ.get('MODEL_DTYPE'):
        torch_dtype = getattr(torch, os.environ['MODEL_DTYPE'])
    set_block_elem_bits(ELEM_BITS_OF[args.datatype])
    model = get_llama(args.model, torch_dtype=torch_dtype)
    model.eval()

    num_layers = len(model.model.layers)

    has_glob = (args.sparsity is not None)
    has_list = (args.layer_sparsities is not None)
    has_nm   = (args.prunen and args.prunem)

    if has_glob or has_list or has_nm:
        args.layer_sparsities_list, args.prune_mode = _build_layer_sparsities_strict(args, num_layers)
        print(f"[INFO] num_layers={num_layers}")
        print(f"[INFO] prune_mode={args.prune_mode}")
        print(f"[INFO] first 5 sparsities: {args.layer_sparsities_list[:5]}")
        print(f"[INFO] last 5 sparsities : {args.layer_sparsities_list[-5:]}")
    else:
        args.layer_sparsities_list = None
        args.prune_mode = "none"
        print(f"[INFO] num_layers={num_layers}")
        print(f"[INFO] prune_mode=none (no pruning)")

    dataloader, testloader = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
    )

    if (args.layer_sparsities_list is not None) and not args.gmp:
        tick = time.time()
        llama_sequential(model, dataloader, DEV)
        if getattr(args, 'dump_layer_sparsity', None) is not None:
            report_layer_sparsity(args.dump_layer_sparsity,
                                  target=getattr(args, 'sparsity', None))
        for n, p in model.named_parameters():
            print(n, torch.mean((p == 0).float()))
            if 'down_proj' in n:
                break
        print(time.time() - tick)

    # EVAL_DATASETS widens the perplexity evaluation (e.g. 'c4,wikitext2')
    for dataset in os.environ.get('EVAL_DATASETS', 'c4').split(','):
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, model=args.model, seqlen=model.seqlen
        )
        print("Dataset:", dataset)
        _ah = add_act_quant(model.model.layers, args.abits)
        llama_eval(model, testloader, DEV, dataset, args.log_wandb)
        remove_act_quant(_ah)

    if args.zeroshot:
        _ah = add_act_quant(model.model.layers, args.abits)
        # ZS_HAND=1 also scores the task by hand, on this same object under
        # this same quantization and placement, so the harness can be
        # compared against a scorer that shares everything else with it.
        if os.environ.get("ZS_HAND") == "1":
            from handscore import hand_score
            from zeroshot import _place_for_eval
            hand_score(_place_for_eval(model, DEV), args.model, DEV)
        run_zeroshot(model, args.model, args, DEV)
        remove_act_quant(_ah)

    # SNAPKV_OUT (exploratory): Table II's KV-block eviction on this pruned W8A8 model
    if os.environ.get("SNAPKV_OUT"):
        import snapkv_hook
        from zeroshot import _place_for_eval
        snapkv_hook.run(model, lambda m: m.model.layers, args.model, args.wbits, args.abits, DEV,
                        add_act_quant, remove_act_quant, _place_for_eval)

    # MOE_TRACE_OUT: decode routes of this pruned model under W8A8
    # activation quantization, three seeds x 128/512-token prefixes as the FP16
    # traces, into MOE_TRACE_OUT/<scope>_s<sparsity>/seed<k>_p<n>
    if os.environ.get("MOE_TRACE_OUT"):
        from moe_decode_trace import record
        base = os.path.join(os.environ["MOE_TRACE_OUT"],
                            f"{os.environ.get('SCOPE_NAME', 'row')}_s{os.environ.get('SPARSITY_TAG', args.sparsity)}")
        from zeroshot import _place_for_eval      # one card when it fits, else spread/offloaded (Mixtral)
        tm = _place_for_eval(model, DEV)
        _ah = add_act_quant(tm.model.layers, args.abits)
        for seed in (0, 1, 2):
            for prefix in (128, 512):
                record(tm, args.model, os.path.join(base, f"seed{seed}_p{prefix}"), steps=32, seed=seed,
                       prefix_tokens=prefix, validate_router=True, dev=DEV,
                       extra={"quantization": f"W{args.wbits}A{args.abits} fake-quant, pruned in process",
                              "sparsity": os.environ.get("SPARSITY_TAG"), "scope": os.environ.get("SCOPE_NAME"),
                              "group_bytes": args.group_bytes, "nsamples": args.nsamples, "prune_seed": args.seed})
        remove_act_quant(_ah)

    if args.save:
        model.save_pretrained(args.save)
