"""Activation fake-quantization for iso-precision PIM comparisons.

A PIM MAC array runs at one precision: both operands are 16-bit or both are
8-bit.  Weight-only PTQ (GPTQ/AWQ, and SparseGPT's --wbits) therefore does not
describe what such a unit executes -- comparing "W8 weights" against "FP16
weights + pruning" silently gives the quantized side an FP16 multiplier.

This module quantizes the ACTIVATIONS entering each pruned Linear, so a
configuration can be stated honestly as WxAx.  Quantization is fake (values are
snapped to the x-bit grid and kept in the compute dtype), which is the standard
way to measure the accuracy of a quantized datapath without one.

Default is per-token asymmetric: scale and zero-point are computed per row of
the token dimension at run time.  That is the usual dynamic-activation setting
(what SmoothQuant and friends compare against) and is far kinder than static
per-tensor scaling, so it does not stack the deck against quantization.

  from actquant import add_act_quant
  handles = add_act_quant(layers, bits=8)   # layers = transformer blocks
  ...evaluate...
  remove_act_quant(handles)
"""
import torch
import torch.nn as nn

from modelutils import find_layers


def fake_quant_act(x, bits, per_token=True):
    """Snap `x` to a `bits`-wide asymmetric grid, keeping dtype/shape."""
    if bits is None or bits >= 16:
        return x
    qmax = 2 ** bits - 1
    dtype = x.dtype
    xf = x.float()
    if per_token:                      # per row of the last dimension
        xmin = xf.amin(dim=-1, keepdim=True)
        xmax = xf.amax(dim=-1, keepdim=True)
    else:                              # per tensor
        xmin, xmax = xf.min(), xf.max()
    xmin = torch.clamp(xmin, max=0.0)  # keep zero representable
    xmax = torch.clamp(xmax, min=0.0)
    scale = (xmax - xmin).clamp(min=1e-8) / qmax
    zero = torch.round(-xmin / scale)
    q = torch.clamp(torch.round(xf / scale) + zero, 0, qmax)
    return ((q - zero) * scale).to(dtype)


def add_act_quant(layers, bits, per_token=True, skip=()):
    """Fake-quantize the input of every Linear inside `layers`.

    `layers` is the module list of transformer blocks -- the same scope that
    gets pruned -- so embeddings and the LM head stay at full precision, as
    they do in deployed quantization pipelines.  Returns hook handles.
    """
    if bits is None or bits >= 16:
        return []
    handles = []
    for i in range(len(layers)):
        for name, module in find_layers(layers[i]).items():
            if any(s in name for s in skip):
                continue

            def pre_hook(mod, args, b=bits, pt=per_token):
                if not args:
                    return None
                return (fake_quant_act(args[0], b, pt),) + tuple(args[1:])

            handles.append(module.register_forward_pre_hook(pre_hook))
    print(f"[INFO] activation fake-quant: {bits} bit, "
          f"{'per-token' if per_token else 'per-tensor'}, "
          f"{len(handles)} Linear inputs hooked")
    return handles


def remove_act_quant(handles):
    for h in handles:
        h.remove()
