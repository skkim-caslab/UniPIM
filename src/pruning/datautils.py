import os
import random

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, LlamaTokenizer


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)

def get_tokenizer(model):
    if "llama" in model.lower():
        # FIX: Use AutoTokenizer instead of LlamaTokenizer and allow the fast tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model)
        
        # fix for transformer 4.28.0.dev0 compatibility
        if tokenizer.bos_token_id != 1 or tokenizer.eos_token_id != 2:
            try:
                tokenizer.bos_token_id = 1
                tokenizer.eos_token_id = 2
            except AttributeError:
                pass
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
        except (ValueError, OSError, ImportError):
            # Qwen2/DeepSeek ship only a fast tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model)
    return tokenizer

def get_wikitext2(nsamples, seed, seqlen, model, tokenizer):
    
#    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
#    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    traindata = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')

    trainenc = tokenizer(" ".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, model, tokenizer):
    try:
        traindata = load_dataset('ptb_text_only', 'penn_treebank', split='train')
        testdata = load_dataset('ptb_text_only', 'penn_treebank', split='test')
    except RuntimeError:
        # datasets>=3 removed script datasets; load the hub's parquet export
        base = ('hf://datasets/ptb-text-only/ptb_text_only'
                '@refs/convert/parquet/penn_treebank')
        traindata = load_dataset(
            'parquet', data_files=f'{base}/train/0000.parquet', split='train')
        testdata = load_dataset(
            'parquet', data_files=f'{base}/test/0000.parquet', split='train')

    trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
    testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, model, tokenizer):
    traindata = load_dataset(
        'allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train'
    )
    valdata = load_dataset(
        'allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation'
    )

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        if os.environ.get('CALIB_BOS') == '1':     # diagnostic: calibration windows start with BOS
            inp = inp.clone()
            inp[:, 0] = tokenizer.bos_token_id
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
    valenc = valenc.input_ids[:, :(256 * seqlen)]

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids
    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc

def get_loaders(name, nsamples=128, seed=0, seqlen=2048, model=''):
    print("SKKIM", name)
    tokenizer = get_tokenizer(model)
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model, tokenizer)
    if 'ptb' in name:
        return get_ptb(nsamples, seed, seqlen, model, tokenizer)
    if name == 'c4bos':
        # diagnostic: C4's validation windows with each window's first token replaced by
        # BOS, the way every zero-shot request starts; windows and targets otherwise as 'c4'
        trainloader, valenc = get_c4(nsamples, seed, seqlen, model, tokenizer)
        n = valenc.input_ids.numel() // seqlen
        ids = valenc.input_ids[:, :n * seqlen].clone().view(n, seqlen)
        ids[:, 0] = tokenizer.bos_token_id
        valenc.input_ids = ids.view(1, -1)
        return trainloader, valenc
    if 'c4' in name:
        print("return get_c4")
        return get_c4(nsamples, seed, seqlen, model, tokenizer)
