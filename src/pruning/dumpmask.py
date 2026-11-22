"""Write a pruned model's block bitmaps directly, without dumping the weights.

Archive format: one bit per block at the run's block size, packed rows, and a
JSON sidecar; src/analysis/granularity_model.py reads it.  An 8B model's bitmap archive is ~1 GB
against a 16 GB weight dump, which is what lets a mask run finish on a full
disk.  Enabled from llama.py/opt.py by SAVE_BLOCK_BITMAP=1 with the usual
--save_sparse_weights PATH; the archive lands at PATH with .safetensors
replaced by .blockmask.npz/.json and no weights are written.
"""
import json
import os
import re

import numpy as np
import torch


def block_bitmap(W, block_bytes, elem_bytes=1):
    """One weight [R, K] -> (packed bitmap [R, ceil(nb/8)] uint8, sidecar entry)."""
    block_elems = max(1, block_bytes // elem_bytes)
    R, K = W.shape
    pad = (-K) % block_elems
    Wb = (W.detach() != 0)
    if pad:
        Wb = torch.cat([Wb, torch.zeros(R, pad, dtype=torch.bool, device=Wb.device)], dim=1)
    nb = (K + pad) // block_elems
    bm = Wb.view(R, nb, block_elems).any(dim=2).cpu().numpy()
    return np.packbits(bm, axis=1), dict(shape=[int(R), int(K)], blocks_per_row=int(nb), k_pad=int(pad),
                                         retained=int(bm.sum()), density=float(bm.mean()))


def write_packed_bitmaps(items, path, block_bytes, elem_bytes=1, note=""):
    """items: iterable of (name, (packed, meta)) from block_bitmap.  Writes the archive."""
    packed, meta = {}, {}
    for name, (pk, mt) in items:
        packed[name], meta[name] = pk, mt
    stem = re.sub(r"\.safetensors$", "", path)
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    np.savez_compressed(stem + ".blockmask.npz", **packed)
    with open(stem + ".blockmask.json", "w") as f:
        json.dump(dict(source=os.path.abspath(path) + " (bitmap written in-run; no weight dump)",
                       source_sha256="", source_bytes=0, block_bytes=int(block_bytes), elem_bytes=int(elem_bytes),
                       note=note, matrices=meta, skipped=[]), f, indent=1)
    tot = sum(m["retained"] for m in meta.values())
    print(f"[dumpmask] {os.path.basename(stem)}: {len(meta)} matrices, {tot} retained blocks -> {stem}.blockmask.npz")
    return stem + ".blockmask.npz"


def write_block_bitmaps(tensors, path, block_bytes, elem_bytes=1, note=""):
    """tensors: iterable of (name, torch weight [R, K]).  path: the --save_sparse_weights path."""
    return write_packed_bitmaps(((name, block_bitmap(W, block_bytes, elem_bytes)) for name, W in tensors if W.ndim == 2),
                                path, block_bytes, elem_bytes, note)
