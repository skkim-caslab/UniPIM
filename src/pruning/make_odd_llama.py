"""Odd-dimension control model for the block-score aggregation study (sum / mean / max).

Every evaluated model has reduction dimensions that are multiples of 32, so each
32-element block is full and the mean of a block is its sum / 32: sum and mean
rank blocks identically and produce the same mask.  They differ only when a row
ends in a partial block.  No public LLM checked has such a dimension, so this
builds one the way width pruning (e.g. LLM-Pruner) does: LLaMA-3.1-8B with the
DROP lowest-importance FFN neurons of every layer removed, importance
||W_down[:, j]||_2 * ||W_up[j, :]||_2 (the neuron's input and output norms).

With DROP = 16 the FFN width is 14320 = 447 x 32 + 16, so
  * down_proj has K = 14320: every row ends in a 16-element block (and the last
    128-column SparseGPT window holds 3 full blocks + that tail);
  * gate_proj / up_proj have 14320 rows: the last 32-row tile is half full.
Attention and embeddings are untouched.  The removed indices are written next
to the checkpoint; the build is deterministic (same weights -> same files).

  python make_odd_llama.py --out ../../models/llama-3.1-8b-ffn14320 [--drop 16]
"""
import argparse
import hashlib
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC = "meta-llama/Llama-3.1-8B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop", type=int, default=16)
    a = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(SRC, torch_dtype=torch.float16)
    removed = {}
    for i, layer in enumerate(model.model.layers):
        mlp = layer.mlp
        imp = mlp.down_proj.weight.float().norm(dim=0) * mlp.up_proj.weight.float().norm(dim=1)
        drop = torch.topk(imp, a.drop, largest=False).indices.sort().values
        keep = torch.ones(imp.numel(), dtype=torch.bool)
        keep[drop] = False
        for name in ("gate_proj", "up_proj"):
            lin = getattr(mlp, name)
            lin.weight = torch.nn.Parameter(lin.weight.data[keep].clone())
            lin.out_features = int(keep.sum())
        mlp.down_proj.weight = torch.nn.Parameter(mlp.down_proj.weight.data[:, keep].clone())
        mlp.down_proj.in_features = int(keep.sum())
        mlp.intermediate_size = int(keep.sum())
        removed[i] = drop.tolist()
    model.config.intermediate_size = model.model.layers[0].mlp.intermediate_size
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(SRC).save_pretrained(a.out)
    h = hashlib.sha256()
    for layer in model.model.layers:
        h.update(layer.mlp.down_proj.weight.data.numpy().tobytes())
    meta = dict(source=SRC, drop_per_layer=a.drop, intermediate_size=model.config.intermediate_size,
                importance="||W_down[:,j]||_2 * ||W_up[j,:]||_2", removed=removed,
                down_proj_sha256=h.hexdigest())
    json.dump(meta, open(os.path.join(a.out, "odd_build.json"), "w"), indent=1)
    print(f"saved {a.out}: intermediate_size={model.config.intermediate_size} "
          f"({model.config.intermediate_size % 32} elements in each down_proj row's last block); "
          f"down_proj sha256 {h.hexdigest()[:16]}")


if __name__ == "__main__":
    main()
