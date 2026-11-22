import math
import os
import time

import torch
import torch.nn as nn
import transformers

from sparsegpt import *
from modelutils import *
from layerutils import (build_layer_sparsities, record_layer_sparsity,
                        report_layer_sparsity)
from actquant import add_act_quant, remove_act_quant
from zeroshot import run_zeroshot, add_zeroshot_args
from quant import Quantizer

try:
    import wandb
    has_wandb = True
except:
    has_wandb = False    


def get_bloom(model, torch_dtype='auto'):
    import torch
    def skip(*args, **kwargs):
        pass
    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    from transformers import BloomForCausalLM
    model = BloomForCausalLM.from_pretrained(model, torch_dtype=torch_dtype)
    model.seqlen = 2048
    return model

@torch.no_grad()
def bloom_sequential(model, dataloader, dev, means=None, stds=None):
    print('Starting ...')
    pruned_weights_dict = {}

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.transformer.h

    model.transformer.word_embeddings = model.transformer.word_embeddings.to(dev)
    model.transformer.word_embeddings_layernorm = model.transformer.word_embeddings_layernorm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None, 'alibi': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['alibi'] = kwargs['alibi']
            raise ValueError
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    layers[0] = layers[0].cpu()
    model.transformer.word_embeddings = model.transformer.word_embeddings.cpu()
    model.transformer.word_embeddings_layernorm = model.transformer.word_embeddings_layernorm.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    alibi = cache['alibi']

    print('Ready.')

    for i in range(len(layers)):
        layer = layers[i].to(dev)

        subset = find_layers(layer)
        gpts = {}
        for name in subset:
            if (not (args.minlayer <= i < args.maxlayer and args.prune_only in name)) == (not args.invert):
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
        for name in gpts:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, alibi=alibi)[0]
        for h in handles:
            h.remove()

        for name in gpts:
            print(i, name)
            print('pruning ...')
            sparsity = args.layer_sparsities_list[i]
            gpts[name].fasterprune(
                sparsity, prunen=args.prunen, prunem=args.prunem,
                percdamp=args.percdamp, blocksize=args.blocksize,
                group_bytes=args.group_bytes
            )
            gpts[name].free()
            if getattr(args, 'dump_layer_sparsity', None) is not None:
                record_layer_sparsity(i, name, subset[name].weight.data)

            if getattr(args, 'save_sparse_weights', ''):
                pruned_weights_dict[f"layer_{i}_{name}"] = (
                    subset[name].weight.data.clone().cpu()
                )
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, alibi=alibi)[0]

        layers[i] = layer.cpu()
        del gpts 
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache

    if getattr(args, 'save_sparse_weights', ''):
        from safetensors.torch import save_file
        save_path = args.save_sparse_weights
        if save_path.endswith('.pt'):
            save_path = save_path.replace('.pt', '.safetensors')
        save_file(pruned_weights_dict, save_path)
        print(f"\n[INFO] Pruned linear weights safely saved to {save_path}\n")

@torch.no_grad()
def bloom_eval(model, testenc, dev, dataset: str, log_wandb: bool = False):
    print('Evaluation...')

    testenc = testenc.input_ids
    nsamples = testenc.numel() // model.seqlen

    use_cache = model.config.use_cache
    model.config.use_cache = False
    layers = model.transformer.h

    model.transformer.word_embeddings = model.transformer.word_embeddings.to(dev)
    model.transformer.word_embeddings_layernorm = model.transformer.word_embeddings_layernorm.to(dev)
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {'i': 0, 'attention_mask': None, 'alibi': None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
        def forward(self, inp, **kwargs):
            inps[cache['i']] = inp
            cache['i'] += 1
            cache['attention_mask'] = kwargs['attention_mask']
            cache['alibi'] = kwargs['alibi']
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
    model.transformer.word_embeddings = model.transformer.word_embeddings.cpu()
    model.transformer.word_embeddings_layernorm = model.transformer.word_embeddings_layernorm.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache['attention_mask']
    alibi = cache['alibi']

    for i in range(len(layers)):
        print(i)
        layer = layers[i].to(dev)

        if args.gmp:
            subset = find_layers(layer)
            for name in subset:
                W = subset[name].weight.data
                thresh = torch.sort(torch.abs(W.flatten()))[0][int(W.numel() * args.sparsity)]
                W.data[torch.abs(W.data) <= thresh] = 0

        for j in range(nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, alibi=alibi)[0]
        layers[i] = layer.cpu() 
        del layer
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    model.transformer.ln_f = model.transformer.ln_f.to(dev)
    model.lm_head = model.lm_head.to(dev)

    testenc = testenc.to(dev)
    nlls = []
    for i in range(nsamples):
        hidden_states = inps[i].unsqueeze(0)
        hidden_states = model.transformer.ln_f(hidden_states)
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
        help='BLOOM model to load; pass `bigscience/bloom-X`.'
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
        help=("Per-layer sparsity spec. CSV list (len==#layers) or key:val "
              "tokens: '0:0.1,1:0.2,5-7:0.5,*:0.3' (ranges inclusive, * default)")
    )
    parser.add_argument(
        '--blocksize', type=int, default=128,
        help='Blocksize to use for adaptive mask selection.'
    )
    parser.add_argument(
        '--group_bytes', type=int, default=0,
        help='Block pruning chunk size in bytes (0=per-weight). E.g. 32.'
    )
    parser.add_argument(
        '--save_sparse_weights', type=str, default='',
        help='Path to save only the pruned linear weights for analysis (.safetensors)'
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
        help='Quantize weights to this many bits jointly with pruning (16 = off).'
    )
    parser.add_argument(
        '--datatype', type=str, default='FP16', choices=['FP32', 'FP16', 'INT8', 'INT4'],
        help='Deployment precision (INT8 loads in FP16, as in opt.py).'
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
        '--gmp', action='store_true',
        help='Whether to run the GMP baseline.'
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

    args = parser.parse_args()

    # init W&B logging
    if args.log_wandb:
        assert has_wandb, "wandb not installed try `pip install wandb`"
        wandb.init(config=args)

    torch_dtype = 'auto'
    if args.datatype == 'FP32':
        torch_dtype = torch.float32
    elif args.datatype in ('FP16', 'INT8', 'INT4'):  # INT8/INT4 are deployment formats
        torch_dtype = torch.float16

    set_block_elem_bits(ELEM_BITS_OF[args.datatype])
    model = get_bloom(args.model, torch_dtype=torch_dtype)
    model.eval()

    # per-layer sparsity list (exactly one of --sparsity / --layer-sparsities / N:M)
    num_layers = len(model.transformer.h)
    args.layer_sparsities_list, args.prune_mode = build_layer_sparsities(args, num_layers)
    print(f"[INFO] num_layers={num_layers} mode={args.prune_mode}")
    print(f"[INFO] first 5 sparsities: {args.layer_sparsities_list[:5]}")

    dataloader, testloader = get_loaders(
        args.dataset, nsamples=args.nsamples, seed=args.seed, model=args.model, seqlen=model.seqlen
    )

    if (args.sparsity or args.layer_sparsities or args.prunen) and not args.gmp:
        tick = time.time()
        bloom_sequential(model, dataloader, DEV)
        if getattr(args, 'dump_layer_sparsity', None) is not None:
            report_layer_sparsity(args.dump_layer_sparsity,
                                  target=getattr(args, 'sparsity', None))
        for n, p in model.named_parameters():
            print(n, torch.mean((p == 0).float()))
            if 'dense_4h_to_h' in n:
                break
        print(time.time() - tick)

    # EVAL_DATASETS widens the perplexity evaluation (e.g. 'c4,wikitext2')
    for dataset in os.environ.get('EVAL_DATASETS', 'c4').split(','):
        dataloader, testloader = get_loaders(
            dataset, seed=args.seed, model=args.model, seqlen=model.seqlen
        )
        print("Dataset:", dataset)
        _ah = add_act_quant(model.transformer.h, args.abits)
        bloom_eval(model, testloader, DEV, dataset, args.log_wandb)
        remove_act_quant(_ah)

    if args.zeroshot:
        _ah = add_act_quant(model.transformer.h, args.abits)
        run_zeroshot(model, args.model, args, DEV)
        remove_act_quant(_ah)
    
    if args.save:
        model.save_pretrained(args.save)
