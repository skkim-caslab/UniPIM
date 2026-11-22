import math
import os
import sys
import time

import torch
import torch.nn as nn
import transformers

from quant import *

DEBUG = False
DEBUG2 = False
DEBUG3 = False

# Block-pruning (group_bytes>0) aggregation rule: max | sum | mean.
# 'sum' (default) = total block-removal cost under the diagonal-Hessian saliency;
# empirically ~20% lower PPL than 'max' at 50% block sparsity (OPT-6.7B).
# 'max' = the earlier critical-weight-survival rule (protect each outlier's block).
BLOCK_AGG = os.environ.get("BLOCK_AGG", "sum").lower()

# Block-selection scope: row | col.
# 'row' (default) = unstructured blocks: each output row keeps its own set of
#   blocks (per-row bitmap).  'col' = STRUCTURED: block-columns are kept or
#   dropped for ALL rows together, so every row shares one bitmap -- the
#   bank-aligned limit of the skew-aware objective (lambda -> inf), where the
#   broadcast union |U| collapses to n and no staging window is needed.
BLOCK_SCOPE = os.environ.get("BLOCK_SCOPE", "row").lower()
# Hybrid pruning (exploratory) -- blocks are selected as usual (group_bytes, BLOCK_SCOPE,
# --sparsity = block sparsity), then N of every M weights inside the retained blocks are pruned
# by the same OBS score as SparseGPT's N:M.  "N:M"; empty = off.  M must divide the block.
NM_IN_BLOCKS = os.environ.get("NM_IN_BLOCKS", "")
# An unrecognized scope used to fall through to the unstructured branch, which
# silently measures per-row pruning under whatever name was asked for. Refuse
# instead: a run against a stale checkout should fail, not return a plausible
# number that takes a re-measurement to catch.
if BLOCK_SCOPE not in ("row", "col", "group", "count", "set"):
    raise ValueError(f"unknown BLOCK_SCOPE={BLOCK_SCOPE!r}; "
                     "expected one of row, col, group, count, set")
# scope='group': one bitmap per BLOCK_GROUP_ROWS consecutive output rows -- the
# intermediate points of the lambda spectrum between scope='row' (per-row,
# lambda=0) and scope='col' (whole layer, lambda->inf). G = the all-bank cohort
# size (16: one row per bank) makes |U|/n = 1 by construction within every
# lockstep window while constraining 16 rows instead of all of them.
BLOCK_GROUP_ROWS = int(os.environ.get("BLOCK_GROUP_ROWS", "16"))
# Spacing between the rows of a group. The rows a bank must agree with are not
# its neighbours: a tile of 32 consecutive output rows lands in ONE bank (the
# bitmap segment is 32 bits wide and its bit position names an entry of that
# bank's output register), so the rows that execute concurrently in different
# banks sit one tile apart. With stride 32 and G=16, a group is one row from
# each of the sixteen banks, spanning 512 consecutive rows while constraining
# only 16 of them. Stride 1 keeps the earlier consecutive-row grouping.
BLOCK_GROUP_STRIDE = int(os.environ.get("BLOCK_GROUP_STRIDE", "1"))
# scope='count': how far a bank's per-column count may stray from its cohort's
# agreed count. 0 (default) is the exact-count constraint the recorded results
# were measured under. The staging window is what makes a nonzero value legal:
# a window of depth W already buffers chunks to re-align banks, so a bounded
# count mismatch is absorbed by the same mechanism rather than needing a
# schedule change. Each bank still spends exactly the same TOTAL, so the
# sparsity is unchanged -- only where it puts its blocks moves.
BLOCK_COUNT_SLACK = int(os.environ.get("BLOCK_COUNT_SLACK", "0"))
if BLOCK_COUNT_SLACK < 0:
    raise ValueError(f"BLOCK_COUNT_SLACK must be >= 0, got {BLOCK_COUNT_SLACK}")

# Deployed element size (bytes) defining the block granularity, so that a
# 32-byte block covers   32 INT8 / 16 FP16 / 8 FP32 weights.
# The pruning working copy is float32, so W.element_size() would always be 4;
# the DEPLOYMENT precision is what the PIM datapath actually reads.
# Callers (opt/llama/bloom) derive this from --datatype via
# set_block_elem_bytes(); an explicit BLOCK_ELEM_BYTES env var overrides them.
# Tracked in BITS so sub-byte formats work: a 32-byte block spans
#   8 (FP32) / 16 (FP16) / 32 (INT8) / 64 (INT4) weights.
# BLOCK_ELEM_BITS env overrides; BLOCK_ELEM_BYTES is still honoured for
# backward compatibility with existing run scripts.
_ELEM_BITS_ENV = os.environ.get("BLOCK_ELEM_BITS")
_ELEM_BYTES_ENV = os.environ.get("BLOCK_ELEM_BYTES")
if _ELEM_BITS_ENV:
    BLOCK_ELEM_BITS = int(_ELEM_BITS_ENV)
elif _ELEM_BYTES_ENV:
    BLOCK_ELEM_BITS = int(_ELEM_BYTES_ENV) * 8
else:
    BLOCK_ELEM_BITS = 8

ELEM_BITS_OF = {"INT4": 4, "INT8": 8, "FP16": 16, "FP32": 32}
ELEM_BYTES_OF = {"INT8": 1, "FP16": 2, "FP32": 4}   # legacy callers


def set_block_elem_bits(n):
    """Set the deployed element size (BITS). Env override wins."""
    global BLOCK_ELEM_BITS
    if _ELEM_BITS_ENV is None and _ELEM_BYTES_ENV is None:
        BLOCK_ELEM_BITS = int(n)
    # the block size itself is --group_bytes, passed per call to fasterprune;
    # this line only fixes the element width, so do not quote a block size
    # here -- an earlier version said "32-byte block" unconditionally and was
    # read as evidence that a 16 B run had not taken effect
    print(f"[INFO] block element size = {BLOCK_ELEM_BITS} bit "
          f"({32 * 8 // BLOCK_ELEM_BITS} elements per 32 B)")


def set_block_elem_bytes(n):
    """Legacy shim: element size given in bytes."""
    set_block_elem_bits(int(n) * 8)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _block_keep_mask(score, group_size, keep_ratio, agg="max", scope="row"):
    """Vectorized block selection.

    Group `score` [R, C] into contiguous blocks of `group_size` along dim=1,
    aggregate a per-block score (max/sum/mean), then keep the highest-scoring
    blocks so that ~`keep_ratio` of the elements survive.  Returns a bool
    keep-mask [R, C] (True = keep).  Replaces the per-element Python greedy
    loop with pure tensor ops (orders of magnitude faster, GPU-resident).

    scope='row'  : unstructured blocks -- ONE threshold over the whole
                   layer, so every block competes with every other and a
                   row keeps as many as it earns. The bitmap is per-row;
                   the selection is not (it is not a per-row top-k, and
                   per-tile counts come out uneven -- the contrast with
                   scope='count' at G=1, which holds them exactly equal).
    scope='col'  : structured blocks -- a block-COLUMN (same block index across
                   all R rows) is kept or dropped as a unit; the column score
                   is the row-sum of the per-block scores.  All rows then share
                   one bitmap (bank-aligned structured sparsity).
    scope='group': col, but per group of BLOCK_GROUP_ROWS consecutive rows --
                   each group sums its rows' block scores and keeps its own
                   top-k block-columns.  Every row keeps exactly k blocks, so
                   the target sparsity is exact per row as well as globally.
    scope='set'  : the aligned pattern of set-associate block-wise zero
                   skipping (Yue et al., ISSCC 2021): a set of BLOCK_GROUP_ROWS
                   consecutive output rows has W = G*keep_ratio ways, and every
                   block-column keeps exactly its W highest-scoring blocks of
                   the set -- a fixed per-set, per-segment count.
    """
    R, C = score.shape
    keep = torch.zeros_like(score, dtype=torch.bool)
    nfull = C // group_size
    rem = C - nfull * group_size

    block_scores = []
    if nfull > 0:
        sc = score[:, : nfull * group_size].reshape(R, nfull, group_size)
        if agg == "sum":
            block_scores.append(sc.sum(dim=2))
        elif agg == "mean":
            block_scores.append(sc.mean(dim=2))
        else:
            block_scores.append(sc.amax(dim=2))
    if rem > 0:
        rsc = score[:, nfull * group_size :]
        if agg == "sum":
            block_scores.append(rsc.sum(dim=1, keepdim=True))
        elif agg == "mean":
            block_scores.append(rsc.mean(dim=1, keepdim=True))
        else:
            block_scores.append(rsc.amax(dim=1, keepdim=True))

    all_scores = torch.cat(block_scores, dim=1)          # [R, nblocks]

    if scope == "col":
        col_scores = all_scores.sum(dim=0)               # [nblocks]
        nb = col_scores.numel()
        k = int(round(nb * keep_ratio))                  # block-columns to keep
        if k <= 0:
            return keep
        if k >= nb:
            return ~keep
        thresh = torch.topk(col_scores, k, largest=True).values.min()
        keep_blocks = (col_scores >= thresh).unsqueeze(0).expand(R, -1)
    elif scope == "count":
        # NOTE on G=1: the cohort collapses to one tile, so no two banks are
        # made to agree -- but the branch still holds each 32-row tile to
        # exactly K blocks, which scope='row' does not. count1 is therefore
        # "per-tile budget, no cross-bank agreement", not "no constraint",
        # and it is not expected to equal row.
        #
        # Count alignment. Lockstep needs every bank to spend the same number
        # of cycles on each broadcast chunk, and that number is the popcount
        # of the chunk's segment -- how many of a tile's 32 blocks survive in
        # that column. WHICH of them survive is invisible to the schedule, so
        # the banks of a cohort are made to agree on the count alone and each
        # picks its own rows. That is a far weaker constraint than sharing a
        # bitmap, and it removes skew just as completely.
        #
        # Choosing the counts is a separable concave knapsack: raising column
        # c's count from j-1 to j gains the sum over the cohort's tiles of
        # their j-th largest score there, and that gain falls as j grows.
        # Greedy on the marginal gains is therefore exact -- take the K
        # largest gains and each column's chosen set is automatically a
        # prefix, which is the count.
        S, G = 32, max(1, BLOCK_GROUP_ROWS)          # one tile = one bank
        nb = all_scores.shape[1]
        K = int(round(S * nb * keep_ratio))          # blocks kept per tile
        if K <= 0:
            return keep
        if K >= S * nb:
            return ~keep
        ntile = (R + S - 1) // S
        ngrp = (ntile + G - 1) // G
        gs = all_scores
        padr = ngrp * G * S - R
        if padr:
            gs = torch.cat([gs, gs.new_full((padr, nb), float("-inf"))], dim=0)
        sc = gs.reshape(ngrp, G, S, nb)
        srt, idx = sc.sort(dim=2, descending=True)   # per tile-column ranking
        # Padded rows (a matrix whose rows are not a multiple of S*G) sort
        # last as -inf.  They must contribute NOTHING to a count's gain, not
        # -inf: with -inf, one partial tile in a cohort makes every gain past
        # its valid rows -inf and the K picks among equal -inf entries become
        # arbitrary -- the full tiles of that cohort would then be pruned by
        # accident rather than by saliency.  With 0 the counts are chosen by
        # the tiles that have rows there, and a partial tile keeps
        # min(count, valid rows) in every column: never more than the
        # cohort's count, so never the straggler.
        gain = srt.masked_fill(torch.isinf(srt), 0).sum(dim=1)   # [ngrp, j, nb], falling in j
        flat = gain.reshape(ngrp, S * nb)
        take = torch.zeros_like(flat, dtype=torch.bool)
        take.scatter_(1, torch.topk(flat, K, dim=1).indices, True)
        kc = take.reshape(ngrp, S, nb).sum(dim=1)    # [ngrp, nb] counts per column
        rank = torch.arange(S, device=sc.device).view(1, 1, S, 1)
        if BLOCK_COUNT_SLACK > 0:
            # Counts agree to within +/-slack instead of exactly, which is what
            # the staging window can absorb without a schedule change. Each
            # tile re-spends its budget across columns:
            #     max sum_c (top-m(c) scores of that tile's column c)
            #     s.t. |m(c) - kc(c)| <= slack  and  sum_c m(c) = K,
            # so the per-tile block count -- and therefore the sparsity -- is
            # exactly what the exact-count scheme produces. The objective is
            # separable and concave (a column's t-th block is worth its t-th
            # largest score, falling in t), so starting every column at its
            # lower bound and greedily taking the best remaining marginals is
            # exact, the same argument the count choice itself rests on.
            lo = (kc - BLOCK_COUNT_SLACK).clamp(min=0)          # [ngrp, nb]
            hi = (kc + BLOCK_COUNT_SLACK).clamp(max=S)
            need = K - lo.sum(dim=1)                            # [ngrp]
            window = (rank >= lo.view(ngrp, 1, 1, nb)) & \
                     (rank < hi.view(ngrp, 1, 1, nb))
            # lo <= kc and sum(kc) == K give need >= 0; hi >= kc gives
            # need <= the number of slots in the window, so the greedy below
            # never has to reach past the window into a -inf entry.
            inc = torch.zeros(ngrp, G, S * nb, dtype=torch.bool,
                              device=sc.device)
            kmax = int(need.max().item())
            if kmax > 0:
                cand = srt.masked_fill(~window, float("-inf"))
                topi = cand.reshape(ngrp, G, S * nb).topk(kmax, dim=2).indices
                sel = (torch.arange(kmax, device=sc.device).view(1, 1, kmax)
                       < need.view(ngrp, 1, 1)).expand(ngrp, G, kmax)
                inc.scatter_(2, topi, sel.contiguous())
            inc = inc.reshape(ngrp, G, S, nb) & window
            m = lo.view(ngrp, 1, nb) + inc.sum(dim=2)           # [ngrp, G, nb]
            keep_sorted = rank < m.view(ngrp, G, 1, nb)
        else:
            keep_sorted = (rank < kc.view(ngrp, 1, 1, nb)).expand_as(sc)
        keep_blocks = torch.zeros_like(sc, dtype=torch.bool)
        keep_blocks.scatter_(2, idx, keep_sorted)
        keep_blocks = keep_blocks.reshape(ngrp * G * S, nb)[:R]
    elif scope == "group":
        G = max(1, BLOCK_GROUP_ROWS)
        nb = all_scores.shape[1]
        k = int(round(nb * keep_ratio))
        if k <= 0:
            return keep
        if k >= nb:
            return ~keep
        S = max(1, BLOCK_GROUP_STRIDE)
        if S == 1:
            ngrp = (R + G - 1) // G
            pad = ngrp * G - R
            gs = all_scores
            if pad:
                gs = torch.cat([gs, gs.new_zeros(pad, nb)], dim=0)
            grp = gs.reshape(ngrp, G, nb).sum(dim=1)     # [ngrp, nblocks]
            idx = torch.topk(grp, k, dim=1, largest=True).indices
            gmask = torch.zeros_like(grp, dtype=torch.bool)
            gmask.scatter_(1, idx, True)
            keep_blocks = gmask.repeat_interleave(G, dim=0)[:R]
        else:
            # rows are grouped by their position within a tile of S rows, so a
            # group holds one row from each of G consecutive tiles -- the rows
            # that G banks execute against the same broadcast.
            ntile = (R + S - 1) // S
            ngrp = (ntile + G - 1) // G
            gs = all_scores
            padr = ngrp * G * S - R
            if padr:
                gs = torch.cat([gs, gs.new_zeros(padr, nb)], dim=0)
            grp = gs.reshape(ngrp, G, S, nb).sum(dim=1)  # [ngrp, S, nblocks]
            idx = torch.topk(grp, k, dim=2, largest=True).indices
            gmask = torch.zeros_like(grp, dtype=torch.bool)
            gmask.scatter_(2, idx, True)
            keep_blocks = (gmask.unsqueeze(1)
                                .expand(ngrp, G, S, nb)
                                .reshape(ngrp * G * S, nb)[:R])
    elif scope == "set":
        # Set-associate block-wise zero skipping (SABZA, Yue et al., ISSCC 2021):
        # the retained blocks of a set of G output channels are packed into W
        # ways, and a block computes in the cycle its input segment is applied
        # only if it sits in that segment's column; a segment holding more than
        # W of the set's blocks spills one into another column and costs an
        # extra cycle. The aligned, densely packed pattern -- the one that
        # needs no extra cycle -- therefore keeps exactly W = G*keep_ratio
        # blocks of every set in every block-column. Unlike scope='count' the
        # count is fixed for every column rather than chosen by saliency and
        # agreed across banks. A partial last set keeps min(W, its rows).
        G = max(1, BLOCK_GROUP_ROWS)
        Wy = int(round(G * keep_ratio))                  # ways per set
        nb = all_scores.shape[1]
        if Wy <= 0:
            return keep
        if Wy >= G:
            return ~keep
        ngrp = (R + G - 1) // G
        pad = ngrp * G - R
        gs = all_scores
        if pad:
            gs = torch.cat([gs, gs.new_full((pad, nb), float("-inf"))], dim=0)
        sc = gs.reshape(ngrp, G, nb)
        idx = torch.topk(sc, Wy, dim=1, largest=True).indices   # [ngrp, W, nb]
        km = torch.zeros_like(sc, dtype=torch.bool)
        km.scatter_(1, idx, True)
        keep_blocks = km.reshape(ngrp * G, nb)[:R]
    else:
        nb = all_scores.numel()
        k = int(round(nb * keep_ratio))                  # blocks to keep
        if k <= 0:
            return keep
        if k >= nb:
            return ~keep
        thresh = torch.topk(all_scores.flatten(), k, largest=True).values.min()
        keep_blocks = all_scores >= thresh               # [R, nblocks]
    if nfull > 0:
        keep[:, : nfull * group_size] = keep_blocks[:, :nfull].repeat_interleave(
            group_size, dim=1
        )
    if rem > 0:
        keep[:, nfull * group_size :] = keep_blocks[:, nfull : nfull + 1]
    return keep


class SparseGPT:

    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), device=self.dev)
        self.nsamples = 0

    def add_batch(self, inp, out, blocksize=1024):
        if DEBUG:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(2 / self.nsamples) * inp.float()
        self.H += inp.matmul(inp.t())

    def fasterprune(
        self, sparsity, prunen=0, prunem=0, blocksize=128, percdamp=.01, group_bytes: int =0, layer_name="unnamed_layer"
    ):
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()

        if hasattr(self, 'quantizer'):
            if not self.quantizer.ready():
                self.quantizer.find_params(W, weight=True)

        tick = time.time()

        H = self.H
        del self.H
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        Losses = torch.zeros(self.rows, device=self.dev)

        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        mask = None

        # block granularity follows the DEPLOYED precision, not the float32
        # working copy (see BLOCK_ELEM_BITS above); tracked in bits so INT4
        # (64 weights per 32-byte block) works.
        bits_per_elem = BLOCK_ELEM_BITS
        if group_bytes > 0 and prunen == 0:
            if (group_bytes * 8) % bits_per_elem != 0:
                raise ValueError("group_bytes*8 must be divisible by the element size in bits")
            group_size = (group_bytes * 8) // bits_per_elem
        else:
            group_size = 1
        hyb_n = hyb_m = 0
        if NM_IN_BLOCKS and prunen == 0 and group_bytes > 0 and sparsity > 0:
            hyb_n, hyb_m = (int(v) for v in NM_IN_BLOCKS.split(":"))
            if not (0 < hyb_n < hyb_m) or group_size % hyb_m or blocksize % hyb_m:
                raise ValueError(f"NM_IN_BLOCKS={NM_IN_BLOCKS} must split the {group_size}-weight blocks")

        # 'col' and 'group' keep or drop a whole block-column, and that choice
        # belongs to the layer. Taken inside the loop below it would see one
        # blocksize-wide window, whose blocksize/group_size block-columns
        # quantize the keep ratio to multiples of group_size/blocksize: at the
        # defaults that is 25%, so a 12.5% target prunes nothing and 15%, 20%,
        # 25% and 30% all prune exactly 25%. Decide once over every column
        # here and let the loop consume it through the precomputed-mask path.
        # The scores come from the original weights rather than the
        # error-compensated ones a later window would see; a layer-wide
        # structural decision cannot wait for that compensation anyway.
        if group_size > 1 and prunen == 0 and BLOCK_SCOPE in ("col", "group"):
            tmp = W ** 2 / (torch.diag(Hinv).reshape((1, -1))) ** 2
            keep_ratio = 1.0 - sparsity
            if isinstance(self.layer, transformers.Conv1D):
                mask = ~_block_keep_mask(
                    tmp.t().contiguous(), group_size, keep_ratio,
                    BLOCK_AGG, BLOCK_SCOPE
                ).t()
            else:
                mask = ~_block_keep_mask(
                    tmp, group_size, keep_ratio, BLOCK_AGG, BLOCK_SCOPE
                )
            del tmp
            # A structural scope cannot always hit the target exactly, but it
            # should come close. Anything further off means the granularity is
            # coarser than the sweep step and the run is measuring a sparsity
            # nobody asked for -- the failure this precompute exists to fix.
            achieved = mask.float().mean().item()
            if abs(achieved - sparsity) > 0.02:
                print(f"WARNING: scope={BLOCK_SCOPE} target sparsity "
                      f"{sparsity:.4f} but mask achieves {achieved:.4f}",
                      file=sys.stderr)

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            Hinv1 = Hinv[i1:i2, i1:i2]

            if prunen == 0: 
                if mask is not None:
                    mask1 = mask[:, i1:i2]
                else:
                    tmp = W1 ** 2 / (torch.diag(Hinv1).reshape((1, -1))) ** 2
                    # every block run (group_bytes > 0) selects through
                    # _block_keep_mask, including one-element blocks (1 B at
                    # INT8), so their count/set scopes apply; group_bytes = 0
                    # keeps SparseGPT's unstructured threshold
                    if group_size > 1 or (group_bytes > 0 and prunen == 0):
                        # Vectorized block selection along the reduction dim.
                        # nn.Linear: group columns (same output row); Conv1D:
                        # group rows (same column) -> operate on the transpose.
                        keep_ratio = 1.0 - sparsity
                        if isinstance(self.layer, transformers.Conv1D):
                            keep_mask = _block_keep_mask(
                                tmp.t().contiguous(), group_size, keep_ratio,
                                BLOCK_AGG, BLOCK_SCOPE
                            ).t()
                        else:
                            keep_mask = _block_keep_mask(
                                tmp, group_size, keep_ratio, BLOCK_AGG, BLOCK_SCOPE
                            )
                        mask1 = ~keep_mask
                        if DEBUG2:
                            actual_sparsity = mask1.float().mean().item()
                            print(f"Block {i1}-{i2}: sparsity {actual_sparsity:.4f} "
                                  f"(target {sparsity}, agg={BLOCK_AGG})")
                    else:
                        thresh = torch.sort(tmp.flatten())[0][int(tmp.numel() * sparsity)]
                        mask1 = tmp <= thresh
            else:
                mask1 = torch.zeros_like(W1) == 1

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if prunen != 0 and i % prunem == 0:
                    tmp = W1[:, i:(i + prunem)] ** 2 / (torch.diag(Hinv1)[i:(i + prunem)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, prunen, dim=1, largest=False)[1], True)
                elif hyb_n and i % hyb_m == 0:
                    # groups lie inside one block: a pruned block's group is already all
                    # masked (scattering into it changes nothing); a retained block's group
                    # loses its hyb_n lowest-score weights
                    tmp = W1[:, i:(i + hyb_m)] ** 2 / (torch.diag(Hinv1)[i:(i + hyb_m)].reshape((1, -1))) ** 2
                    mask1.scatter_(1, i + torch.topk(tmp, hyb_n, dim=1, largest=False)[1], True)

                q = w.clone()
                q[mask1[:, i]] = 0

                if hasattr(self, 'quantizer'):
                    q = quantize(
                        q.unsqueeze(1), self.quantizer.scale, self.quantizer.zero, self.quantizer.maxq
                    ).flatten()

                Q1[:, i] = q
                Losses1[:, i] = (w - q) ** 2 / d ** 2

                err1 = (w - q) / d
                W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
                Err1[:, i] = err1

            W[:, i1:i2] = Q1
            Losses += torch.sum(Losses1, 1) / 2

            W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])

            if DEBUG:
                self.layer.weight.data[:, :i2] = W[:, :i2]
                self.layer.weight.data[:, i2:] = W[:, i2:]
                print(torch.sum((self.layer(self.inp1) - self.out1) ** 2))
                print(torch.sum(Losses))

        torch.cuda.synchronize()
        print('time %.2f' % (time.time() - tick))
        print('error', torch.sum(Losses).item())

        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.layer.weight.data = W.reshape(self.layer.weight.shape).to(self.layer.weight.data.dtype)

        if DEBUG3:
            try:
                self.save_pruned_weights(layer_name, sparsity)
            except Exception as e:
                print(f"⚠️ Failed to save results: {e}")
                import traceback
                traceback.print_exc()

        if DEBUG:
            print(torch.sum((self.layer(self.inp1) - self.out1) ** 2))


    def block_saliency(self, group_bytes, percdamp=.01):
        """Non-destructive per-block saliency for BlockPIM global allocation.

        Returns a [rows, num_groups] tensor of block scores using the SAME
        metric and grouping as fasterprune()'s group mode: the element saliency
        W^2 / [H^-1]_kk^2 aggregated over each 32-byte block (group_size =
        group_bytes*8 // BLOCK_ELEM_BITS) by BLOCK_AGG (default 'sum' = total
        block-removal reconstruction cost). Weights are left untouched.
        """
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float()

        H = self.H.clone()
        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0
        damp = percdamp * torch.mean(torch.diag(H))
        diag = torch.arange(self.columns, device=self.dev)
        H[diag, diag] += damp
        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)
        Hinv = H

        score = W ** 2 / (torch.diag(Hinv).reshape((1, -1))) ** 2   # [R, C]
        group_size = max(1, (group_bytes * 8) // BLOCK_ELEM_BITS)
        nfull = self.columns // group_size
        sc = score[:, :nfull * group_size].reshape(self.rows, nfull, group_size)
        if BLOCK_AGG == "max":
            block = sc.amax(dim=2)
        elif BLOCK_AGG == "mean":
            block = sc.mean(dim=2)
        else:
            block = sc.sum(dim=2)
        return block.cpu()

    def wanda_ratio_hist(self, hmax=100.0, nbins=2000):
        """Histogram of the Wanda importance |W|*||X||_2 normalized by the layer
        mean, for the OWL baseline. Outlier ratio at multiplier M is the mass
        above bin M -- swept offline without re-running calibration. Returns
        (hist[nbins] on CPU, element_count)."""
        W = self.layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        W = W.float().abs()
        col_norm = torch.sqrt(torch.clamp(torch.diag(self.H), min=0.0))
        metric = W * col_norm.reshape((1, -1))
        mean = metric.mean()
        if mean <= 0:
            return torch.zeros(nbins), 0
        ratio = (metric / mean).clamp(max=hmax - 1e-6)
        return torch.histc(ratio, bins=nbins, min=0.0, max=hmax).cpu(), metric.numel()

    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H = None
        torch.cuda.empty_cache()

    def save_pruned_weights(self, layer_name, sparsity_level, all_results=None):
        """Write every pruning result to one TXT file, with a 30x30 weight preview."""
        import os
        
        save_dir = './spresults'
        os.makedirs(save_dir, exist_ok=True)
        
        # 단일 파일로 모든 결과 저장
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        single_filepath = f"./spresults/sparsity_results_{timestamp}.txt"
        
        W_final = self.layer.weight.data.clone()
        original_shape = self.layer.weight.shape
        
        # 형태 복원
        if isinstance(self.layer, transformers.Conv1D):
            if W_final.shape != original_shape:
                W_final = W_final.t()
        if isinstance(self.layer, nn.Conv2d):
            if W_final.shape != original_shape:
                W_final = W_final.reshape(original_shape)
        
        # CPU로 이동
        W_final_cpu = W_final.cpu()
        total_elements = W_final_cpu.numel()
        zero_elements = (W_final_cpu == 0).sum().item()
        actual_sparsity = zero_elements / total_elements
        
        try:
            with open(single_filepath, 'a') as f:  # 'a' 모드로 추가
                # 레이어 구분선
                f.write(f"\n{'='*80}\n")
                f.write(f"LAYER: {layer_name}\n")
                f.write(f"{'='*80}\n")
                
                f.write(f"Layer Type: {type(self.layer).__name__}\n")
                f.write(f"Shape: {original_shape}\n")
                f.write(f"Target Sparsity: {sparsity_level}\n")
                f.write(f"Actual Sparsity: {actual_sparsity:.6f}\n")
                f.write(f"Compression: {1-actual_sparsity:.1%}\n")
                f.write(f"Total/Zero/Non-zero: {total_elements:,} / {zero_elements:,} / {total_elements-zero_elements:,}\n")
                
                # Non-zero 통계
                non_zero_weights = W_final_cpu[W_final_cpu != 0]
                if len(non_zero_weights) > 0:
                    f.write(f"\nNon-zero Stats:\n")
                    f.write(f"  Mean: {non_zero_weights.float().mean():.6f}\n")
                    f.write(f"  Std:  {non_zero_weights.float().std():.6f}\n")
                    f.write(f"  Min:  {non_zero_weights.float().min():.6f}\n")
                    f.write(f"  Max:  {non_zero_weights.float().max():.6f}\n")
                
                # 30x30 Weight Preview
                f.write(f"\nWEIGHT PREVIEW (30x30):\n")
                f.write(f"{'-'*60}\n")
                
                preview_size = min(30, W_final_cpu.shape[0], W_final_cpu.shape[1])
                preview = W_final_cpu[:preview_size, :preview_size]
                
                # 각 행 출력
                for i in range(preview_size):
                    row = preview[i]
                    # 6자리 소수점, 0은 '0.000000'으로 표시
                    row_str = [f"{x:8.6f}" if abs(x) > 1e-6 else " 0.000000" for x in row]
                    non_zero_count = (row != 0).sum().item()
                    f.write(f"Row {i:2d} [{non_zero_count:2d}/30]: {' '.join(row_str)}\n")
                
                f.write(f"{'-'*60}\n")
                f.write(f"Sparsity in preview: {((preview == 0).float().mean()):.4f}\n")
                
                # 추가 결과 (all_results가 있을 때)
                if all_results:
                    f.write(f"\nADDITIONAL RESULTS:\n")
                    for key, value in all_results.items():
                        f.write(f"  {key}: {value}\n")
            
            print(f"✓ Saved to {single_filepath} (layer: {layer_name})")
            print(f"  Sparsity: {actual_sparsity:.4f}")
            
        except Exception as e:
            print(f"✗ Save failed: {e}")
            return None
        
        return single_filepath