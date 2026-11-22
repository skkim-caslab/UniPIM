import os
import time

import torch
import torch.nn as nn

from actquant import add_act_quant, remove_act_quant
from zeroshot import run_zeroshot, add_zeroshot_args
from layerutils import record_layer_sparsity, report_layer_sparsity
from quant import *
from sparsegpt import *
from modelutils import *

try:
    import wandb
    has_wandb = True
except:
    has_wandb = False 

def _validate_value(v: float):
    if not (0.0 <= v < 1.0):
        raise ValueError(f"Sparsity must be in [0,1), got {v}.")

def _validate_sparsities(vals):
    for v in vals:
        _validate_value(v)

# sparsity string, layer 개수 -> layer별 sparsity 리스트(float)
def _parse_layer_sparsities_inline(spec: str, num_layers: int):
    """
    허용 문법(파일 입력 없음):
      1) CSV: '0.2,0.3,0.4,...'  (len == num_layers)
      2) 토큰: '0:0.1,1:0.2,5-7:0.5,*:0.3'
         - 단일 인덱스 'i:v'
         - 구간 'a-b:v' (a,b 포함)
         - 기본값 '*:v' (지정 안 된 레이어에 적용)
    반환: 길이 num_layers 의 float 리스트
    """
    parts = [t.strip() for t in spec.split(',') if t.strip()]   #쉼표 기준으로 split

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
    # 파일 지원 없음: 항상 inline 해석
    return _parse_layer_sparsities_inline(spec, num_layers)


# N:M 구조적 프루닝인지 확인

def _is_structured_nm(args) -> bool:
    # prunen > 0 and prunem > 0 이면 N:M 구조적 프루닝
    return (args.prunen and args.prunen > 0) and (args.prunem and args.prunem > 0)

def _build_layer_sparsities_strict(args, num_layers: int):
    """
    입력 제약: --sparsity, --layer-sparsities, (--prunen & --prunem) 셋 중 '정확히 하나'만 제공.
    반환: (layer_sparsities_list, prune_mode)  # prune_mode in {"structured","unstructured"}
    """
    has_glob = (args.sparsity is not None)
    has_list = (args.layer_sparsities is not None)
    has_nm   = _is_structured_nm(args)

    cnt = int(bool(has_glob)) + int(bool(has_list)) + int(bool(has_nm))
    if cnt != 1:
        raise ValueError("Specify exactly ONE of: --sparsity  OR  --layer-sparsities  OR  (--prunen & --prunem).")

    if has_nm:
        # 구조적: 비율은 N/M. 레이어별 리스트는 내부 일관성 위해 N/M을 방송(broadcast)
        s = float(args.prunen) / float(args.prunem)
        _validate_value(s)
        return [s] * num_layers, "structured"

    if has_list:
        lst = _parse_layer_sparsities(args.layer_sparsities, num_layers)
        return lst, "unstructured"

    # has_glob
    _validate_value(args.sparsity)
    return [float(args.sparsity)] * num_layers, "unstructured"




def get_opt(model, torch_dtype='auto'):
    import torch
    def skip(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    from transformers import OPTForCausalLM
    model = OPTForCausalLM.from_pretrained(model, torch_dtype=torch_dtype)
    model.seqlen = model.config.max_position_embeddings
    return model

@torch.no_grad()
def opt_sequential(model, dataloader, dev):
    print('Starting ...')

    pruned_weights_dict = {}

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.decoder.layers

    #GPU로 옮기기
    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev) 
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev) 
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.to(dev) 
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.cpu()
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)   #output activation 저장
    attention_mask = cache['attention_mask']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i].to(dev)

        subset = find_layers(layer) #pruning 가능 layer
        
        gpts = {}   #SparseGPT 객체들 저장
        for name in subset:
            if (not (args.minlayer <= i < args.maxlayer and args.prune_only in name)) == (not args.invert):
              continue
            gpts[name] = SparseGPT(subset[name])    #pruning 가능 layer -> SparseGPT 객체
            if args.wbits < 16: #양자화
                gpts[name].quantizer = Quantizer()
                gpts[name].quantizer.configure(
                    args.wbits, perchannel=True, sym=False, mse=False
                )
        
        #actication collection
        def add_batch(name):
            def tmp(_, inp, out):
                gpts[name].add_batch(inp[0].data, out.data)
            return tmp
        handles = []
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        for h in handles:
            h.remove()

        #실제 pruning
        for name in gpts:
            print(i, name)
            print('Pruning ...')
            sparsity = args.layer_sparsities_list[i]  # 레이어별/모드 무관
            gpts[name].fasterprune(
                sparsity, prunen=args.prunen, prunem=args.prunem, percdamp=args.percdamp, blocksize=args.blocksize, group_bytes=args.group_bytes
            )
            gpts[name].free()
            if getattr(args, 'dump_layer_sparsity', None) is not None:
                record_layer_sparsity(i, name, subset[name].weight.data)

            if args.save_sparse_weights:
                W_pruned = subset[name].weight.data.clone().cpu()
                pruned_weights_dict[f"layer_{i}_{name}"] = W_pruned
                

        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]

        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache

    if args.save_sparse_weights:
        # 파일 확장자를 강제로 .safetensors로 변경 (권장)
        save_path = args.save_sparse_weights
        if save_path.endswith('.pt'):
            save_path = save_path.replace('.pt', '.safetensors')
        if os.environ.get("SAVE_BLOCK_BITMAP"):
            # block bitmaps only, same archive format as pack_masks.py (as in llama.py)
            from dumpmask import write_block_bitmaps
            write_block_bitmaps(pruned_weights_dict.items(), save_path, int(args.group_bytes),
                                elem_bytes=max(1, int(args.wbits) // 8),
                                note=f"{args.model} sparsity={getattr(args, 'sparsity', None)} scope={os.environ.get('BLOCK_SCOPE', 'row')} nsamples={args.nsamples}")
        else:
            from safetensors.torch import save_file
            save_file(pruned_weights_dict, save_path)
            print(f"\n[INFO] Pruned linear weights safely saved to {save_path}\n")

@torch.no_grad()
def opt_eval(model, testenc, dev, dataset: str, log_wandb: bool = False):
    print('Evaluating ...')

    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.model.decoder.layers

    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev) 
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.to(dev) 
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for i in range(nsamples):
        batch = testenc[:, (i * model.seqlen):((i + 1) * model.seqlen)].to(dev)
        try:
            model(batch)
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
    model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
    if hasattr(model.model.decoder, 'project_out') and model.model.decoder.project_out:
        model.model.decoder.project_out = model.model.decoder.project_out.cpu()
    if hasattr(model.model.decoder, 'project_in') and model.model.decoder.project_in:
        model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']

    for i in range(len(layers)):
        print(i)
        layer = layers[i].to(dev)

        if args.gmp:
            subset = find_layers(layer)
            si = args.layer_sparsities_list[i]
            for name in subset:
                W = subset[name].weight.data
                thresh = torch.sort(torch.abs(W.flatten()))[0][int(W.numel() * si)]
                W.data[torch.abs(W.data) <= thresh] = 0

        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask)[0]
        layers[i] = layer.cpu()
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if model.model.decoder.final_layer_norm is not None:
        model.model.decoder.final_layer_norm = model.model.decoder.final_layer_norm.to(dev)
    if model.model.decoder.project_out is not None:
        model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        if model.model.decoder.final_layer_norm is not None:
            hidden_states = model.model.decoder.final_layer_norm(hidden_states)
        if model.model.decoder.project_out is not None:
            hidden_states = model.model.decoder.project_out(hidden_states)
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :].contiguous()
        shift_labels = testenc[
            :, (i * model.seqlen):((i + 1) * model.seqlen)
        ][:, 1:]
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        neg_log_likelihood = loss.float() * model.seqlen
        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
    print(f"Perplexity: {ppl.item():3f}")
    if log_wandb:
         wandb.log({f'{dataset}/perplexity': ppl.item()})

    model.config.use_cache = use_cache


if __name__ == '__main__':
    import argparse
    from datautils import *

    parser = argparse.ArgumentParser()

    parser.add_argument(
        'model', type=str, 
        help='OPT model to load; pass `facebook/opt-X`.'
    )
    parser.add_argument(
        'dataset', type=str, choices=['wikitext2', 'ptb', 'c4'],
        help='Where to extract calibration data from.'
    )
    parser.add_argument(
        '--seed',
        type=int, default=0, help='Seed for sampling the calibration data.'
    )
    parser.add_argument(
        '--nsamples', type=int, default=128,
        help='Number of calibration data samples.'
    )
    parser.add_argument(
        '--percdamp', type=float, default=.01,
        help='Percent of the average Hessian diagonal to use for dampening.'
    )
    parser.add_argument(
        '--sparsity', type=float, default=None,
        help='Target sparsity'
    )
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
    parser.add_argument(
        '--prunen', type=int, default=0,
        help='N for N:M pruning.'
    )
    parser.add_argument(
        '--prunem', type=int, default=0,
        help='M for N:M pruning.'
    )
    parser.add_argument(
        '--blocksize', type=int, default=128,
        help='Blocksize to use for adaptive mask selection.'
    )
    parser.add_argument(
        '--group_bytes', type=int, default=0,
        help='Unstructured pruning chunk size in bytes (0=per-weight). E.g., 256 or 8192.'
    )
    parser.add_argument(
        '--gmp', action='store_true',
        help='Whether to run the GMP baseline.'
    )
    parser.add_argument(
        '--abits', type=int, default=16,
        help='Fake-quantize activations to this many bits (16 = off).'
    )
    parser.add_argument(
        '--dump-layer-sparsity', type=str, nargs='?', const='', default=None,
        help='Print achieved per-layer sparsity after pruning; optional path writes a CSV.'
    )
    parser.add_argument(
        '--wbits', type=int, default=16,
        help='Whether to quantize as well.'
    )
    parser.add_argument(
        '--minlayer', type=int, default=-1,
        help='Prune all layers with id >= this.'
    )
    parser.add_argument(
        '--maxlayer', type=int, default=1000,
        help='Prune all layers with id < this.'
    )
    parser.add_argument(
        '--prune_only', type=str, default='',
        help='Prune only layers that contain this text.'
    )
    parser.add_argument(
       '--invert', action='store_true', 
       help='Invert subset.'
    )
    parser.add_argument(
       '--save', type=str, default='',
       help='Path to saved model.'
    )
    parser.add_argument(
       '--log_wandb', action='store_true',
       help='Whether to log to wandb.'
    )
    parser.add_argument(
       '--save_sparse_weights', type=str, default='',
       help='Path to save only the pruned linear weights for analysis (.pt)'
    )
    parser.add_argument('--datatype', type=str, default='FP16', choices=['FP32', 'FP16', 'INT8', 'INT4'])


    args = parser.parse_args()

    torch_dtype = 'auto'
    if args.datatype == 'FP32': torch_dtype = torch.float32
    elif args.datatype == 'FP16': torch_dtype = torch.float16
    elif args.datatype in ('INT8', 'INT4'):
        torch_dtype = torch.float16


    # init W&B logging
    if args.log_wandb:
        assert has_wandb, "wandb not installed try `pip install wandb`"
        wandb.init(config=args)

    set_block_elem_bits(ELEM_BITS_OF[args.datatype])
    model = get_opt(args.model, torch_dtype=torch_dtype)
    model.eval()

    num_layers = len(model.model.decoder.layers)

    has_glob = (args.sparsity is not None)
    has_list = (args.layer_sparsities is not None)
    has_nm   = (args.prunen and args.prunem)

    if has_glob or has_list or has_nm:
        # 프루닝 모드 1개가 주어진 경우에만 per-layer sparsity 구성
        args.layer_sparsities_list, args.prune_mode = _build_layer_sparsities_strict(args, num_layers)
        print(f"[INFO] num_layers={num_layers}")
        print(f"[INFO] prune_mode={args.prune_mode}")
        print(f"[INFO] first 5 sparsities: {args.layer_sparsities_list[:5]}")
        print(f"[INFO] last 5 sparsities : {args.layer_sparsities_list[-5:]}")
    else:
        # 아무 프루닝 인자도 없으면 baseline 모드 (프루닝 스킵)
        args.layer_sparsities_list = None
        args.prune_mode = "none"
        print(f"[INFO] num_layers={num_layers}")
        print(f"[INFO] prune_mode=none (no pruning)")




    dataloader, testloader = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
    )

    if ((args.sparsity is not None) or (args.layer_sparsities is not None) or (args.prunen and args.prunem)) and not args.gmp:
        tick = time.time()
        opt_sequential(model, dataloader, DEV)
        if getattr(args, 'dump_layer_sparsity', None) is not None:
            report_layer_sparsity(args.dump_layer_sparsity,
                                  target=getattr(args, 'sparsity', None))
        for n, p in model.named_parameters():       #sparsity 확인
            print(n, torch.mean((p == 0).float()))
            if 'fc2' in n:
                break
        print(time.time() - tick)

    #for dataset in ['wikitext2', 'ptb', 'c4']:
    #skkim
    # EVAL_DATASETS widens the perplexity evaluation (e.g. 'c4,wikitext2')
    for dataset in os.environ.get('EVAL_DATASETS', 'c4').split(','):
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, model=args.model, seqlen=model.seqlen
        )
        print(dataset)
        _ah = add_act_quant(model.model.decoder.layers, args.abits)
        opt_eval(model, testloader, DEV, dataset, args.log_wandb)
        remove_act_quant(_ah)

    if args.zeroshot:
        _ah = add_act_quant(model.model.decoder.layers, args.abits)
        run_zeroshot(model, args.model, args, DEV)
        remove_act_quant(_ah)

    # SNAPKV_OUT (exploratory): Table II's KV-block eviction on this pruned W8A8 model
    if os.environ.get("SNAPKV_OUT"):
        import snapkv_hook
        from zeroshot import _place_for_eval
        snapkv_hook.run(model, lambda m: m.model.decoder.layers, args.model, args.wbits, args.abits, DEV,
                        add_act_quant, remove_act_quant, _place_for_eval)

    if args.save:
        model.save_pretrained(args.save)
