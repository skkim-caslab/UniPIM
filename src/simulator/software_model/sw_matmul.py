from utils import size
from typing import List, Tuple
from hardware_model.hw_device import Device
from software_model.sw_operators import Operator
from software_model.sw_utils import Tensor, DataType
from math import ceil, log2, floor
import torch
import time
import statistics
import numpy as np
import pandas as pd
import math
import os
from statistics import NormalDist
from scalesim.scale_sim import scalesim
import copy
import json
import re

def parse_verilog_latency(filename):
    try:
        if not os.path.exists(filename):
            return None
        with open(filename, 'r') as f:
            for line in f:
                # Look for "5319.37   data arrival time" or "-5319.37   data arrival time"
                if "data arrival time" in line and "slack" not in line.lower():
                    # Match floating point number before "data arrival time"
                    match = re.search(r"([-+]?[0-9]*\.?[0-9]+)\s+data arrival time", line)
                    if match:
                        return abs(float(match.group(1))) * 1e-12 # ps to s
    except Exception as e:
        print(f"Warning: Could not parse {filename}: {e}")
    return None

def load_verilog_latencies(table, block_bytes=32):
    """Per-op PIM compute time: the STA 'data arrival time' of each format's
    synthesized slice in data/synthesis/int8/ (one 32-byte op; the block format
    takes the array of its block size, dense_stackpim_32 or _16).

    A missing report raises, unless PIM_ALLOW_NO_VERILOG=1 (every entry then
    stays 0 and the PIM path is traffic-only)."""
    import sys
    base_dir = os.path.dirname(os.path.abspath(__file__))
    verilog_dir = os.path.abspath(os.path.join(base_dir, "../../../data/synthesis/int8"))
    mapping = {
        'csr': 'csr.out',
        'coo': 'coo.out',
        'psyncpim': 'coo.out',   # pSyncPIM executes COO (its own engine is not synthesized)
        'dense': 'dense.out',
        'stackpim': f'dense_stackpim_{block_bytes}.out',
    }
    base_latencies, missing = {}, []
    for cfg, fname in mapping.items():
        val = parse_verilog_latency(os.path.join(verilog_dir, fname))
        if val is None:
            missing.append(fname)
        else:
            base_latencies[cfg] = val
    if missing:
        msg = f"PIM compute timing: no STA report {missing} in {verilog_dir}"
        if os.environ.get("PIM_ALLOW_NO_VERILOG") != "1":
            raise FileNotFoundError(msg + " (PIM_ALLOW_NO_VERILOG=1 runs traffic-only)")
        print("WARNING: " + msg + "; traffic-only", file=sys.stderr)
    for dtype in table:
        for cfg, val in base_latencies.items():
            table[dtype][cfg] = val
    print("[verilog] per-op ns: " + ", ".join(f"{k}={v * 1e9:.3f}" for k, v in sorted(base_latencies.items())),
          file=sys.stderr)


class BatchedMatmul(Operator):
    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.input1_shape = None
        self.input2_shape = None
        self.output3_shape = None
        self.config_file = None

    def __call__(self, input1: Tensor, input2: Tensor, config_file) -> Tensor:
        # [b, M, K] * [b, K, N] = [b, M, N]
        assert self.data_type == input1.data_type
        assert self.data_type == input2.data_type
        self.input1_shape = input1.shape
        self.input2_shape = input2.shape
        assert size(self.input1_shape[:-2]) == size(self.input2_shape[:-2])
        self.bs = size(self.input1_shape[:-2])
        self.M = self.input1_shape[-2]
        self.K = self.input1_shape[-1]
        assert self.input2_shape[-2] == self.K
        self.N = self.input2_shape[-1]
#        print(f'SKKIM batchedmatmul dimension1: {self.input1_shape}, {self.input2_shape}')
#        print(f'SKKIM batchedmatmul dimension: {self.M}, {self.N}, {self.K}')
        self.output_shape = self.input1_shape[:-2] + [self.M, self.N]
        output = Tensor(self.output_shape, self.data_type)
        self.config_file = config_file
        return output

    def compile_and_simulate(self, pcb_module: Device, ops_name: str):
        matmul = Matmul(self.data_type)
        _ = matmul(
            Tensor([self.M, self.K * self.bs], self.data_type), Tensor([self.K * self.bs, self.N], self.data_type), self.config_file
        )
        matmul_cycle = matmul.compile_and_simulate(pcb_module, ops_name)
        
        extra_io_cycles = (
            (self.bs - 1)
            * self.M
            * self.N
            * self.data_type.word_size
            / pcb_module.compute_module.l2_bandwidth_per_cycle 
        )
        
        # Note: extra_io_cycles should be int/ceil
        import math
        extra_io_cycles = math.ceil(extra_io_cycles)

        total_cycle = matmul_cycle + extra_io_cycles
        
        self.latency = total_cycle / pcb_module.compute_module.clock_freq
        self.latency = total_cycle / pcb_module.compute_module.clock_freq
        return total_cycle


# PIM Configuration Tables
#
# The fixed-width PIM_BATCH_SIZES table that used to sit here was the
# superseded 4B/8B-index convention -- a third, disagreeing account of
# psyncpim's storage -- and nothing but a debug printer read it. Index widths
# come from compute_pim_overhead() above, bit-accurately, for every format.

PIM_LATENCY_BATCH = { # Seconds (Defaults, will be updated from verilog/ if files exist)
    'int8': {'csr': 0, 'coo': 0, 'dense': 0, 'stackpim': 0, 'psyncpim': 0},
    'fp16': {'csr': 0, 'coo': 0, 'dense': 0, 'stackpim': 0, 'psyncpim': 0},
    'fp32': {'csr': 0, 'coo': 0, 'dense': 0, 'stackpim': 0, 'psyncpim': 0},
}

# Weight block size of the block format, in bytes: 32 (the default) or 16, the
# paired option that issues two 16-byte blocks per 32-byte beat.
# Read at import like PIM_AB_*, so drivers set it in the subprocess environment.
PIM_BLOCK_BYTES = int(os.environ.get("PIM_BLOCK_BYTES", "32"))

# Per-op compute time from the synthesized slices (raises if a report is missing)
load_verilog_latencies(PIM_LATENCY_BATCH, PIM_BLOCK_BYTES)


def block_row_read_overhead(block_bytes):
    """Bytes streamed per retained payload byte for the 1 KB row layout:
    (8192 - 256) // (8b + 8) blocks (30 at 32 B, 58 at
    16 B) fill 32-byte payload columns (30 and 29); streaming a row reads them and
    the bitmap column, while the staging column is written by the PE, not
    streamed, so the factor is (columns + 1) / columns -- 31/30 at 32 B, 30/29 at
    16 B."""
    cap = (8192 - 256) // (8 * block_bytes + 8)
    payload = cap * block_bytes
    if payload % 32:
        raise ValueError(f"{block_bytes} B blocks leave a partial payload column")
    cols = payload // 32
    return (cols + 1) / cols


BLOCK_ROW_READ_OVERHEAD = float(os.environ.get(
    "PIM_BLOCK_ROW_OVERHEAD", str(block_row_read_overhead(PIM_BLOCK_BYTES))))
# block-format KV rows keep 32-byte token blocks whatever the weight block size
KV_BLOCK_ROW_READ_OVERHEAD = float(os.environ.get(
    "PIM_BLOCK_ROW_OVERHEAD", str(block_row_read_overhead(32))))


# N:M structured sparsity on the all-bank pipeline (comparison point).
# "nm<N><M>": N of every M consecutive input positions pruned; each retained weight
# carries a ceil(log2 M)-bit in-group index, streamed with the 32-byte weight beats;
# every group keeps M - N weights, so all banks issue the same number of operations.
# The MAC adds a per-lane M:1 operand select (src/verilog/nm); its per-op time is taken
# as the bitmap datapath's (PIM_NM_DELAY_AS=dense for the dense array's).
NM_FORMATS = {"nm12": (1, 2), "nm24": (2, 4), "nm48": (4, 8),
              # lower ratios: 25 % as 1:4 and 2:8, 12.5 % as 1:8
              "nm14": (1, 4), "nm28": (2, 8), "nm18": (1, 8)}


# Exploratory: UniPIM bitmap blocks with N:M inside the retained blocks ("abnm<N><M>").
# The block part is the bitmap format (row overhead, lockstep/AB, per-op time, KV); the retained
# blocks keep (M - N)/M of their weights, packed 32 per beat with their N:M metadata.
HYB_FORMATS = {"ab" + k: v for k, v in NM_FORMATS.items()}


def is_bitmap_format(pim_config):
    return pim_config == "stackpim" or pim_config in HYB_FORMATS


def kv_in_bitmap(pim_config):
    """The KV cache sits in bitmap rows (block eviction possible): the bitmap formats, and with
    NM_KV_BITMAP=1 the N:M formats too -- a UniPIM + N:M device that keeps its
    weights in plain N:M rows and only the KV cache in bitmap rows.  Unset, N:M keeps a dense KV."""
    return is_bitmap_format(pim_config) or (
        pim_config in NM_FORMATS and os.environ.get("NM_KV_BITMAP", "0") == "1")


# Bank balance of KV-sparse attention.  KV_RETENTION spreads the retained
# blocks evenly over the banks; on real decode-time masks the busiest bank holds more than its share.
# KV_QK_SCALE / KV_AV_SCALE are that busiest-bank work relative to the even spread, measured on
# decode-time KV masks, and stretch q.K / a.V of the bitmap KV rows (bank reads, MACs and
# block decode).  1.0, the default, leaves every previous result unchanged.
def kv_bank_scale(ops_name):
    if ops_name == "q_mul_k":
        return float(os.environ.get("KV_QK_SCALE", "1.0"))
    if ops_name == "a_mul_v":
        return float(os.environ.get("KV_AV_SCALE", "1.0"))
    return 1.0


def nm_density(pim_config):
    n, m = (NM_FORMATS.get(pim_config) or HYB_FORMATS.get(pim_config) or (0, 1))
    return (m - n) / m


def nm_lanes(pim_config):
    """MAC lanes a beat fills: whole groups only (no lane rotation across group
    boundaries) -- 32 at 50 %, 30 for 1:4 / 2:8, 28 for 1:8."""
    n, m = NM_FORMATS.get(pim_config) or HYB_FORMATS[pim_config]
    keep = m - n
    return (32 // keep) * keep


def nm_index_bits(pim_config):
    """Metadata bits per retained weight: the cheaper of an in-group index per
    retained weight (ceil(log2 M)) and the pruned positions per group
    (N * ceil(log2 M) over the M - N retained) -- 1, 2, 3 bits for 1:2, 2:4, 4:8;
    2/3, 1 and 3/7 bit for 1:4, 2:8 and 1:8."""
    n, m = NM_FORMATS.get(pim_config) or HYB_FORMATS[pim_config]
    b = ceil(log2(m))
    return min(b, n * b / (m - n))


def compute_pim_overhead(pim_config, K, N, data_type, sparsity=None):
    """Storage/IO overhead multiplier over a dense layout, with sparse-format
    index widths DETERMINED BY THE MATRIX DIMENSIONS (bit-accurate), not fixed
    byte widths.  Consistent with the metadata-ratio / rowbuffer figures.

        data_bits = word_size * 8            (INT8->8, FP16->16)
        col index = ceil(log2 K)             (position along the reduction dim)
        row index = ceil(log2 N)             (output dim; COO's 2nd index)

      dense/stackpim : 1x (block bitmap ~1/(32*data_bits), treated as ~0)
      csr            : (data_bits + col) / data_bits
      sigma          : (data_bits + 1 / (1 - s)) / data_bits -- SIGMA's bitmap, one
                       bit per element of the dense matrix (its Sec. IV-C), spread
                       over the retained weights; needs the sparsity s
      coo            : (data_bits + col + row) / data_bits
      psyncpim       : (data_bits + 2*local) / data_bits, local index
                       widths from its 1 KB submatrices (10 b at INT8)
    """
    data_bits = data_type.word_size * 8
    col_bits = ceil(log2(K)) if K and K > 1 else 1
    row_bits = ceil(log2(N)) if N and N > 1 else 1
    if pim_config == "dense":
        return 1.0
    if pim_config in NM_FORMATS:
        return (data_bits + nm_index_bits(pim_config)) / data_bits
    if pim_config in HYB_FORMATS:
        return BLOCK_ROW_READ_OVERHEAD * (data_bits + nm_index_bits(pim_config)) / data_bits
    if pim_config == "stackpim":
        # The block format's 1 KB row holds 30 payload blocks, one 32 B bitmap
        # column (eight 32-bit segments) and the output-staging column. Streaming
        # a row reads the bitmap column with the payload -- 31 column reads per
        # 30 blocks -- so the bytes moved per retained block are 31/30 of the
        # payload, not the 1/256 a per-bit count suggests (the staging column is
        # written by the PE, not streamed).  PIM_BLOCK_ROW_OVERHEAD overrides it
        # (1.0 charges the payload only, 32/30 charges the whole row).
        return BLOCK_ROW_READ_OVERHEAD
    if pim_config == "sigma":
        # SIGMA stores a bitmap, not CSR
        if sparsity is None:
            raise ValueError("sigma's bitmap overhead depends on the sparsity")
        return (data_bits + 1.0 / max(1e-9, 1.0 - float(sparsity))) / data_bits
    if pim_config == "csr":
        return (data_bits + col_bits) / data_bits
    if pim_config == "psyncpim":
        # pSyncPIM stores COO (its Sec. V-C rejects bitmap and CSR/CSC), but
        # partitions the matrix into submatrices sized to one 1 KB HBM2
        # memory row per dimension (Sec. V-B), so BOTH coordinates are
        # submatrix-local rather than global: ceil(log2(1024 / word_size))
        # bits each -- 10 at INT8 -- and never wider than the global index
        # they replace.
        local = ceil(log2(max(2, 1024 // data_type.word_size)))
        return (data_bits + min(local, col_bits)
                + min(local, row_bits)) / data_bits
    if pim_config == "coo":
        return (data_bits + col_bits + row_bits) / data_bits
    return 1.0


# --------------------------------------------------------------------------
# All-bank lockstep timing model  (analytic; see paper Sec. VII-A)
#
# Time is counted in broadcast slots, one 32-byte chunk per slot per bank, and
# reported RELATIVE TO DENSE ALL-BANK (= 1.0). For a layer whose reduction
# dimension holds N chunks per bank at density d = 1 - sparsity, with B banks:
#
#   dense, bank-serial          T = B*N        no all-bank, nothing pruned
#   dense, all-bank             T = N          the reference
#   compressed, bank-serial     T = B*d*N      every bank gets its own operand,
#                                              but issue serializes over banks
#   compressed, all-bank, W=1   T = |U|        lockstep must broadcast the union
#                                              and banks idle on what they pruned
#   UniPIM-AB                     T = max(n, |U|/beta) + padding(W)
#
# |U| is the broadcast union. Under independent retention E[|U|] = N(1-(1-d)^B);
# a measured ratio from analyze_union.py should be passed in as union_over_n
# instead, since real retention is correlated across banks through the shared
# per-column factor of the saliency.
#
# padding(W) interpolates the two regimes the paper bounds: at W=1 no chunk can
# be buffered, so every bank must be padded up to the union (T = |U|), and by
# W >= W_STAR the window absorbs the lead and padding vanishes (T = the compute
# bound). Between them the paper establishes only that padding decreases
# monotonically in W and is governed by local clustering of misalignment; the
# shape here is a modelling choice, not a result, so it is exposed rather than
# buried. Endpoints are exact either way.
# --------------------------------------------------------------------------
PIM_AB_W_STAR = 8          # window at which padding vanishes (Sec. VII-A)
PIM_AB_BETA = 2.0          # broadcast chunks per slot

# Execution regime applied on top of the storage format. Set through the
# environment so measurement drivers can sweep it without threading a new
# argument through every compile_and_simulate() call site.
#
#   ideal  : compressed work only, no lockstep constraint  (the model's
#            historical behaviour: ops scale as (1-s))
#   naive  : all-bank lockstep over compressed storage, |U|-bound
#   align  : UniPIM-AB -- the compressor equalizes each column's retained block
#            count across the banks, so every bank retires the same number of
#            blocks on every broadcast and the schedule is compute-bound with
#            no window and no padding
#   window : staging window of PIM_AB_WINDOW plus padding, for skew the
#            compressor cannot remove (retention decided at run time)
#   nonab  : bank-serial commands, B x the all-bank issue cost
#
# 'ideal' is the default so previously recorded results are unchanged.
PIM_AB_MODE = os.environ.get("PIM_AB_MODE", "ideal").lower()
PIM_AB_BANKS = int(os.environ.get("PIM_AB_BANKS", "16"))
PIM_AB_WINDOW = int(os.environ.get("PIM_AB_WINDOW", str(PIM_AB_W_STAR)))
if os.environ.get("PIM_AB_BETA"):
    PIM_AB_BETA = float(os.environ["PIM_AB_BETA"])


def lockstep_time_multiplier(pim_config, sparsity, mode=None, banks=None,
                             window=None, union_over_n=None):
    """Execution time relative to DENSE ALL-BANK for one compressed layer.

    Returns the factor that multiplies M*N*K, so it replaces the plain (1-s)
    the model used before: at `ideal` it IS (1-s), and the other modes inflate
    it by whatever lockstep costs.
    """
    mode = (mode or PIM_AB_MODE).lower()
    B = int(banks or PIM_AB_BANKS)
    d = max(1e-9, 1.0 - float(sparsity))
    if pim_config in NM_FORMATS:
        # every group keeps M - N: per-bank counts are equal by construction
        return B * d if mode == "nonab" else d
    if pim_config in HYB_FORMATS:
        # blocks as the bitmap format, then (M - N)/M of each retained block
        return lockstep_time_multiplier("stackpim", sparsity, mode, banks, window, union_over_n) * nm_density(pim_config)
    if pim_config not in ("stackpim", "csr", "coo", "psyncpim", "sigma"):
        # dense: nothing to skip, but bank-serial issue still costs B commands
        return float(B) if mode == "nonab" else 1.0
    if pim_config != "stackpim":
        # index formats cannot take all-bank commands uniformly (unequal
        # per-bank non-zero counts), so lockstep never applies to them.
        return d if mode != "nonab" else B * d
    if mode == "ideal":
        return d
    if mode == "align":
        # count alignment costs nothing in time: a bank spends its column's
        # popcount of cycles on each broadcast and every bank spends the same,
        # so the makespan is the retained block count itself
        return d
    if mode == "nonab":
        return B * d
    u = (min(1.0, float(union_over_n) * d) if union_over_n is not None
         else 1.0 - (1.0 - d) ** B)                 # |U|/N
    if mode == "naive":
        return u
    if mode == "window":
        W = int(window or PIM_AB_WINDOW)
        compute_bound = max(d, u / max(1e-9, PIM_AB_BETA))
        return compute_bound + (u - compute_bound) * _padding_decay(W)
    raise ValueError(f"unknown PIM_AB_MODE={mode}")



def _padding_decay(W, w_star=PIM_AB_W_STAR, shape="geometric"):
    """Fraction of the W=1 padding still required at window W. 1.0 at W=1,
    0.0 at W >= w_star, monotone in between."""
    W = max(1, int(W))
    if W >= w_star:
        return 0.0
    if shape == "linear":
        return (w_star - W) / (w_star - 1.0)
    # geometric: misalignment clusters locally, so the first few entries of the
    # window remove most violations. Normalized to hit 0 exactly at w_star.
    g = 0.5 ** (W - 1)
    g_end = 0.5 ** (w_star - 1)
    return (g - g_end) / (1.0 - g_end)


def pim_time_multiplier(pim_config, sparsity, banks, K=None, N_out=None,
                        data_type=None, union_over_n=None, window=None,
                        beta=PIM_AB_BETA, w_star=PIM_AB_W_STAR,
                        padding_shape="geometric"):
    """Execution time relative to dense all-bank PIM (lower is faster).

    pim_config selects one of the five configurations the evaluation compares:
      'dense_nonab'   dense weights, bank-serial commands
      'dense'         dense weights, all-bank              -> 1.0 by definition
      'block_nonab'   block-compressed, bank-serial
      'block_ab'      block-compressed, naive all-bank lockstep (W=1)
      'blockab'       block-compressed, UniPIM-AB (staging window + padding)
    and the index formats, which cannot take all-bank commands uniformly at all
    because their per-bank non-zero counts differ (Sec. VII-A):
      'csr' / 'sigma' / 'coo' / 'psyncpim'  -> bank-serial, plus the metadata
                                               they must additionally stream.

    union_over_n: measured |U|/n from analyze_union.py. When omitted the
    independent-retention expectation is used, which UNDERSTATES block-format
    performance because real retention is correlated across banks.
    """
    d = max(1e-9, 1.0 - float(sparsity))
    B = max(1, int(banks))

    if pim_config == "dense":
        return 1.0
    if pim_config == "dense_nonab":
        return float(B)

    # |U|/N for the compressed layouts
    if union_over_n is not None:
        u_over_N = min(1.0, float(union_over_n) * d)
    else:
        u_over_N = 1.0 - (1.0 - d) ** B

    if pim_config == "block_nonab":
        return B * d
    if pim_config == "block_ab":
        return u_over_N
    if pim_config == "blockab":
        compute_bound = max(d, u_over_N / max(1e-9, beta))
        pad = (u_over_N - compute_bound) * _padding_decay(
            window if window is not None else w_star, w_star, padding_shape)
        return compute_bound + pad

    # index formats: bank-serial, and every byte carries its index
    overhead = 1.0
    if K is not None and N_out is not None and data_type is not None:
        overhead = compute_pim_overhead(pim_config, K, N_out, data_type, sparsity)
    return B * d * overhead


class Matmul(Operator):
    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.input1_shape = None
        self.input2_shape = None
        self.output_shape = None
        self.look_up_table = None
        self.best_mapping = None
        self.tile_config = None

    def __call__(self, input1: Tensor, input2: Tensor, config_file) -> Tensor:
        # [bs, M, K] * [K, N] = [bs, M, N]
        assert self.data_type == input1.data_type
        assert self.data_type == input2.data_type
        self.input1_shape = input1.shape
        self.input2_shape = input2.shape
        self.M = size(self.input1_shape[:-1])
        self.K = self.input1_shape[-1]
        assert self.input2_shape[-2] == self.K
        self.N = self.input2_shape[-1]
        if len(self.input1_shape) == 2:
            self.output_shape = [self.M, self.N]
        else:
            self.output_shape = self.input1_shape[:-1] + [self.N]
        output = Tensor(self.output_shape, self.data_type)
        self.computational_graph = self.ComputationalGraph(
            self.M, self.N, self.K, self.data_type
        )
        self.flop_count = 2 * self.M * self.K * self.N
        self.io_count = self.M * self.K + self.K * self.N + self.M * self.N
#        print(f'SKKIM matmul dimension1: {self.input1_shape}, {self.input2_shape}')
#        print(f'SKKIM matmul dimension: {self.M}, {self.N}, {self.K}')
        with open(config_file, 'r') as f:
            self.tile_config = json.load(f)
        return output

    @staticmethod
    def generate_tile_loops(loop_M: int, loop_N: int, loop_K: int, loop_order: str):
        assert loop_order in ["mkn", "mnk", "nkm", "nmk", "knm", "kmn"]
        if loop_order == "mnk":
            for m in range(loop_M):
                for n in range(loop_N):
                    for k in range(loop_K):
                        yield m, n, k
        elif loop_order == "mkn":
            for m in range(loop_M):
                for k in range(loop_K):
                    for n in range(loop_N):
                        yield m, n, k
        elif loop_order == "nmk":
            for n in range(loop_N):
                for m in range(loop_M):
                    for k in range(loop_K):
                        yield m, n, k
        elif loop_order == "nkm":
            for n in range(loop_N):
                for k in range(loop_K):
                    for m in range(loop_M):
                        yield m, n, k
        elif loop_order == "knm":
            for k in range(loop_K):
                for n in range(loop_N):
                    for m in range(loop_M):
                        yield m, n, k
        elif loop_order == "kmn":
            for k in range(loop_K):
                for m in range(loop_M):
                    for n in range(loop_N):
                        yield m, n, k
        

    class ComputationalGraph:
        def __init__(self, M: int, N: int, K: int, data_type: DataType):
            self.M = M
            self.N = N
            self.K = K
            self.data_type = data_type

        def display(self):
            print("-" * 10 + " Computational Graph " + "-"*10)
            print(
                f"M: {self.M}, N: {self.N}, K: {self.K}, word_size(B): {self.data_type.word_size}"
            )

    class Mapping:
        def __init__(
            self,
            l2_tile_M: int,
            l2_tile_N: int,
            l2_tile_K: int,
            is_l2_double_buffering: bool,
            l1_tile_M: int,
            l1_tile_N: int,
            l1_tile_K: int,
            l2_loop_order: str,
            l1_loop_order: str,
            l0_M_tiling_factor: int,
            l0_N_tiling_factor: int,
            l0_K_tiling_factor: int,
            dataflow: str = "os",
            pim_config: str = "csr",
            sparsity: float = 0.0,
        ):
            self.l2_tile_M = l2_tile_M
            self.l2_tile_N = l2_tile_N
            self.l2_tile_K = l2_tile_K
            self.is_l2_double_buffering = is_l2_double_buffering
            self.l1_tile_M = l1_tile_M
            self.l1_tile_N = l1_tile_N
            self.l1_tile_K = l1_tile_K
            self.l2_loop_order = l2_loop_order
            self.l1_loop_order = l1_loop_order
            self.l0_M_tiling_factor = l0_M_tiling_factor
            self.l0_N_tiling_factor = l0_N_tiling_factor
            self.l0_K_tiling_factor = l0_K_tiling_factor
            self.dataflow = dataflow
            self.pim_config = pim_config
            self.sparsity = sparsity

        def display(self):
            print(f'{"-"*10} Mapping {"-"*10}')
            print(
                f"l2_tile_M: {self.l2_tile_M}, l2_tile_N: {self.l2_tile_N}, l2_tile_K: {self.l2_tile_K}, is_l2_double_buffering: {self.is_l2_double_buffering}, l2_loop_order: {self.l2_loop_order}"
            )
            print(
                f"l1_tile_M: {self.l1_tile_M}, l1_tile_N: {self.l1_tile_N}, l1_tile_K: {self.l1_tile_K}, l1_loop_order: {self.l1_loop_order}"
            )
            print(
                f"l0_M_tiling_factor: {self.l0_M_tiling_factor}, l0_N_tiling_factor: {self.l0_N_tiling_factor}, l0_K_tiling_factor: {self.l0_K_tiling_factor}"
            )

    def compile_and_simulate(
        self,
        pcb_module: Device,
        ops_name : str,
        sparsity: float = 0.0,
    ):

        min_cycle_count = 2**63 - 1
        best_mapping = None
        M = self.computational_graph.M
        N = self.computational_graph.N
        K = self.computational_graph.K

        l2_tile_M = self.computational_graph.M
        l2_tile_N = self.computational_graph.N
        l2_tile_K = self.computational_graph.K

        is_l2_double_buffering = False
        for key in self.tile_config:
            if key in ops_name:
                l1_tile_M = self.tile_config[key]['l1_tile_M']
                l1_tile_N = self.tile_config[key]['l1_tile_N']
                l1_tile_K = self.tile_config[key]['l1_tile_K']
                pim_config = self.tile_config[key].get('pim_config', 'csr')
                
                # Check for PIM device (small SRAM) and override tile sizes
                if pcb_module.compute_module.core.SRAM_size <= 128*6:
                     l1_tile_M = 1
                     l1_tile_N = 1
                     l1_tile_K = 128

                next_ops_name = self.tile_config[key]['next_ops_name']
                break

        else:
            raise Exception('Not matmul case')

        cache_config = f"configs/{ops_name}_{pcb_module.compute_module.l2_bandwidth_per_cycle}_{pcb_module.compute_module.core.SRAM_size}_{self.M}_{self.N}_{self.K}_{l1_tile_M}_{l1_tile_N}_{l1_tile_K}.cfg"
        '''
        if os.path.exists(cache_config):
            with open(cache_config, 'r') as f:
                cached_data = json.load(f)
                self.best_cycle_count = cached_data.get('best_cycle_count', 0)
                self.latency = cached_data.get('latency', self.latency)
                print("total cycle:",self.best_cycle_count)
                return self.best_cycle_count
        '''
        #skkim: for fast exp.

        l2_loop_order = "knm"
        l1_loop_order = "knm"
        l0_M_tiling_factor = 1
        l0_N_tiling_factor = 1
        l0_K_tiling_factor = 1
#                    ) in [(1, 2, 1)]: #skkim
        mapping = self.Mapping(
            l2_tile_M,
            l2_tile_N,
            l2_tile_K,
            is_l2_double_buffering,
            l1_tile_M,
            l1_tile_N,
            l1_tile_K,
            l2_loop_order,
            l1_loop_order,
            l0_M_tiling_factor,
            l0_N_tiling_factor,
            l0_K_tiling_factor,
            dataflow="os",
            pim_config=pim_config,
            sparsity=sparsity,
        )
#                        mapping.display()
            # start=time.time()
        cycle_count, compute_count, io_count = self.simulate(
            self.computational_graph,
            mapping,
            pcb_module,
            ops_name,
            next_ops_name
        )
            # end=time.time()
            # print(f'simulation time: {end-start}')

        self.best_mapping = mapping
        M_size = self.best_mapping.l1_tile_M
        N_size = self.best_mapping.l1_tile_N
        K_size = self.best_mapping.l1_tile_K
        if mapping.is_l2_double_buffering:
            occupancy = (M_size*N_size + M_size*K_size + K_size*N_size) * self.data_type.word_size * 2 / pcb_module.compute_module.core.SRAM_size * 100
        else:
            occupancy = (M_size*N_size + M_size*K_size + K_size*N_size) * self.data_type.word_size / pcb_module.compute_module.core.SRAM_size * 100
        self.best_cycle_count = cycle_count
        self.best_latency = cycle_count / pcb_module.compute_module.clock_freq
        self.latency = self.best_latency
        
        import sys
        if not hasattr(sys, 'total_compute_latency'):
            sys.total_compute_latency = 0.0
            sys.total_io_latency = 0.0
        sys.total_compute_latency += compute_count / pcb_module.compute_module.clock_freq
        sys.total_io_latency += io_count / pcb_module.compute_module.clock_freq
        
        self.best_mapping.display()
        cached_data = {
            'best_cycle_count': self.best_cycle_count,
            'latency': self.latency,
        }
        # the cache dir is machine-local scratch and is not tracked, so it
        # may legitimately not exist yet
        os.makedirs(os.path.dirname(cache_config) or '.', exist_ok=True)
        with open(cache_config, 'w') as f:
            json.dump(cached_data, f, indent=4)

        #print("DEBUG cycle", cycle_count)
        #print("DEBUG latency", self.latency)
        #return self.latency
        #print("DEBUG cycle", cycle_count)
        #print("DEBUG latency", self.latency)
        #return self.latency
        return self.best_cycle_count

    def simulate(
        self,
        computational_graph: ComputationalGraph,
        mapping: Mapping,
        pcb_module: Device,
        ops_name : str,
        next_ops_name : str,
    ) -> int:
        if self.look_up_table is None:
            self.look_up_table = pd.read_csv(
                f"./systolic_array_model/look_up_table_{pcb_module.compute_module.core.systolic_array.array_height}_{pcb_module.compute_module.core.systolic_array.array_width}.csv",
                header=None,
                names=[
                    "M",
                    "N",
                    "K",
                    "ArrayHeight",
                    "ArrayWidth",
                    "Dataflow",
                    "cycle_count",
                    "util_rate",
                ],
            )
            self.look_up_table.drop_duplicates(
                inplace=True,
                subset=["M", "N", "K", "ArrayHeight", "ArrayWidth", "Dataflow"],
            )
            self.look_up_table.set_index(
                ["M", "N", "K", "ArrayHeight", "ArrayWidth", "Dataflow"],
                inplace=True,
            )
        M = computational_graph.M
        N = computational_graph.N
        K = computational_graph.K
        data_type = computational_graph.data_type

        l2_tile_M = mapping.l2_tile_M
        l2_tile_N = mapping.l2_tile_N
        l2_tile_K = mapping.l2_tile_K

        if mapping.is_l2_double_buffering:
            assert (
                l2_tile_M * l2_tile_N + l2_tile_N * l2_tile_K + l2_tile_M * l2_tile_K
                <= pcb_module.compute_module.l2_size // self.data_type.word_size // 2
            )
        else:
            assert (
                l2_tile_M * l2_tile_N + l2_tile_N * l2_tile_K + l2_tile_M * l2_tile_K
                <= pcb_module.compute_module.l2_size // self.data_type.word_size
            )

        M_l2_t = M // l2_tile_M
        N_l2_t = N // l2_tile_N
        K_l2_t = K // l2_tile_K
        M_remain = M % l2_tile_M
        N_remain = N % l2_tile_N
        K_remain = K % l2_tile_K

        l2_tiles = np.empty(
            [ceil(M / l2_tile_M), ceil(N / l2_tile_N), ceil(K / l2_tile_K)],
            dtype=self.L2TileSimulator,
        )
#        print('-'*20)
#        print(l2_tiles.shape)
        if M_l2_t * N_l2_t * K_l2_t != 0:
            l2_tiles[:M_l2_t, :N_l2_t, :K_l2_t] = self.L2TileSimulator(
                l2_tile_M,
                l2_tile_N,
                l2_tile_K,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )
        if M_remain != 0:
            l2_tiles[-1, :N_l2_t, :K_l2_t] = self.L2TileSimulator(
                M_remain,
                l2_tile_N,
                l2_tile_K,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )
        if N_remain != 0:
            l2_tiles[:M_l2_t, -1, :K_l2_t] = self.L2TileSimulator(
                l2_tile_M,
                N_remain,
                l2_tile_K,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )
        if K_remain != 0:
            l2_tiles[:M_l2_t, :N_l2_t, -1] = self.L2TileSimulator(
                l2_tile_M,
                l2_tile_N,
                K_remain,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )
        if M_remain * N_remain != 0:
            l2_tiles[-1, -1, :K_l2_t] = self.L2TileSimulator(
                M_remain,
                N_remain,
                l2_tile_K,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )
        if M_remain * K_remain != 0:
            l2_tiles[-1, :N_l2_t, -1] = self.L2TileSimulator(
                M_remain,
                l2_tile_N,
                K_remain,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )
        if N_remain * K_remain != 0:
            l2_tiles[:M_l2_t, -1, -1] = self.L2TileSimulator(
                l2_tile_M,
                N_remain,
                K_remain,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )
        if M_remain * N_remain * K_remain != 0:
            l2_tiles[-1, -1, -1] = self.L2TileSimulator(
                M_remain,
                N_remain,
                K_remain,
                data_type,
                mapping,
                pcb_module,
                self.look_up_table,
                ops_name,
                next_ops_name,
            )

        # compute and write last tile
        # compute and write last tile
        return (l2_tiles[-1, -1, -1].compute_cycle_count, 
                l2_tiles[-1, -1, -1].compute_only_cycle_count, 
                l2_tiles[-1, -1, -1].io_only_cycle_count)
        

    class L2TileSimulator:
        def __init__(
            self,
            M: int,
            N: int,
            K: int,
            data_type: DataType,
            mapping: "Matmul.Mapping",
            pcb_module: Device,
            look_up_table: pd.DataFrame,
            ops_name : str,
            next_ops_name : str,
        ):
            # print(f'L2 tile: {M} {N} {K}')
            self.M = M
            self.N = N
            self.K = K
            self.K_reduction_cycle_count = ceil(
                M * N / pcb_module.compute_module.total_vector_flops_per_cycle
            ) + 2 * ceil(
                M
                * N
                * data_type.word_size
                / pcb_module.compute_module.l2_bandwidth_per_cycle
            )
            self.K_reduction_io_count = 2 * M * N * data_type.word_size
            self.M_K_io_cycle_count = self.simulate_l2_tile_io_cycle_count(
                M, K, data_type, pcb_module
            )
            self.K_N_io_cycle_count = self.simulate_l2_tile_io_cycle_count(
                K, N, data_type, pcb_module
            )
            self.M_N_io_cycle_count = self.simulate_l2_tile_io_cycle_count(
                M, N, data_type, pcb_module
            )
            self.compute_cycle_count, self.compute_only_cycle_count, self.io_only_cycle_count = self.simulate_l2_tile_compute_cycle_count(
                M, N, K, data_type, mapping, pcb_module, look_up_table, ops_name
            )
            #print("class Matmul > def compile_and_simulate > def simulate > class L2TileSimulator > def __init__")
            #print("result of simulate_l2_tile_io_cycle_count: ")
            #print(self.M_K_io_cycle_count)
            #print(self.K_N_io_cycle_count)
            #print(self.M_N_io_cycle_count)
            #print("result of simulate_l2_tile_compute_cycle_count: ")
            #print(self.compute_cycle_count)

        def simulate_l2_tile_io_cycle_count(
            self, M: int, N: int, data_type: DataType, chiplet_module: Device
        ):
            return ceil(
                M
                * N
                * data_type.word_size
                / (
                    chiplet_module.io_module.bandwidth
                    / chiplet_module.compute_module.clock_freq
                )
            )

        def simulate_l2_tile_compute_cycle_count(
            self,
            M: int,
            N: int,
            K: int,
            data_type,
            mapping,
            chiplet_module,
            look_up_table,
            ops_name: str,
        ) -> tuple:
            # Extract L1 tile dimensions
            l1_tile_M, l1_tile_N, l1_tile_K = mapping.l1_tile_M, mapping.l1_tile_N, mapping.l1_tile_K

            # Calculate L1 tile configurations
            M_l1_t, N_l1_t, K_l1_t = M // l1_tile_M, N // l1_tile_N, K // l1_tile_K
            M_remain, N_remain, K_remain = M % l1_tile_M, N % l1_tile_N, K % l1_tile_K

            # Initialize L1 tiles
            l1_tiles = np.empty(
                [ceil(M / l1_tile_M), ceil(N / l1_tile_N), ceil(K / l1_tile_K)],
                dtype=object,
            )

            def initialize_tile(m, n, k, tile_M, tile_N, tile_K):
                l1_tiles[m, n, k] = Matmul.L1TileSimulator(
                    tile_M, tile_N, tile_K, data_type, mapping, chiplet_module, look_up_table, ops_name
                )

            # Populate L1 tiles
            for m in range(M_l1_t):
                for n in range(N_l1_t):
                    for k in range(K_l1_t):
                        initialize_tile(m, n, k, l1_tile_M, l1_tile_N, l1_tile_K)

            if M_remain:
                for n in range(N_l1_t):
                    for k in range(K_l1_t):
                        initialize_tile(M_l1_t, n, k, M_remain, l1_tile_N, l1_tile_K)
            if N_remain:
                for m in range(M_l1_t):
                    for k in range(K_l1_t):
                        initialize_tile(m, N_l1_t, k, l1_tile_M, N_remain, l1_tile_K)
            if K_remain:
                for m in range(M_l1_t):
                    for n in range(N_l1_t):
                        initialize_tile(m, n, K_l1_t, l1_tile_M, l1_tile_N, K_remain)

            if M_remain and N_remain:
                for k in range(K_l1_t):
                    initialize_tile(M_l1_t, N_l1_t, k, M_remain, N_remain, l1_tile_K)
            if M_remain and K_remain:
                for n in range(N_l1_t):
                    initialize_tile(M_l1_t, n, K_l1_t, M_remain, l1_tile_N, K_remain)
            if N_remain and K_remain:
                for m in range(M_l1_t):
                    initialize_tile(m, N_l1_t, K_l1_t, l1_tile_M, N_remain, K_remain)
            if M_remain and N_remain and K_remain:
                initialize_tile(M_l1_t, N_l1_t, K_l1_t, M_remain, N_remain, K_remain)

            util_rate = l1_tiles[0,0,0].util_rate
            M_K_tile_size = np.zeros(
                [ceil(M / l1_tile_M), ceil(K / l1_tile_K)], dtype=int
            )
            M_K_tile_size[:M_l1_t, :K_l1_t] = l1_tile_M * l1_tile_K
            if M_remain > 0:
                M_K_tile_size[-1, :K_l1_t] = M_remain * l1_tile_K
            if K_remain > 0:
                M_K_tile_size[:M_l1_t, -1] = l1_tile_M * K_remain
            if M_remain > 0 and K_remain > 0:
                M_K_tile_size[-1, -1] = M_remain * K_remain

            K_N_tile_size = np.zeros(
                [ceil(K / l1_tile_K), ceil(N / l1_tile_N)], dtype=int
            )
            K_N_tile_size[:K_l1_t, :N_l1_t] = l1_tile_K * l1_tile_N
            if K_remain > 0:
                K_N_tile_size[-1, :N_l1_t] = K_remain * l1_tile_N
            if N_remain > 0:
                K_N_tile_size[:K_l1_t, -1] = l1_tile_K * N_remain
            if K_remain > 0 and N_remain > 0:
                K_N_tile_size[-1, -1] = K_remain * N_remain
            
            # Apply Sparsity to Weight IO (K_N) for PIM and SIGMA and StackPIM.
            # This is the TIME path: weight streaming sets the decode latency.
            # Compression shrinks the bytes stored, but under all-bank lockstep
            # a bank still steps through |U| broadcast positions and idles on
            # the ones it pruned, so the elapsed time follows the lockstep
            # multiplier rather than (1-s). At PIM_AB_MODE=ideal the multiplier
            # IS (1-s) and this reduces to the previous expression.
            if mapping.pim_config in ["csr", "coo", "sigma", "stackpim", "psyncpim"] or mapping.pim_config in NM_FORMATS or mapping.pim_config in HYB_FORMATS:
                # Index widths determined by matrix dimensions (bit-accurate).
                overhead = compute_pim_overhead(mapping.pim_config, K, N, data_type, mapping.sparsity)

                import os
                # KV_RETENTION is the fraction of KV entries SnapKV keeps
                # (1.0 = no eviction). KV_CACHE_PRUNING=1 is the legacy switch
                # and still means the 0.2 retention it always hard-coded.
                kv_pruning = os.environ.get("KV_CACHE_PRUNING", "0") == "1"
                kv_ret = float(os.environ.get("KV_RETENTION",
                                              "0.2" if kv_pruning else "1.0"))
                lockstep = lockstep_time_multiplier(mapping.pim_config,
                                                    mapping.sparsity)

                if ops_name in ["q_mul_k", "a_mul_v"]:
                    # the KV cache carries the same format metadata as weights;
                    # block-format rows (stackpim) pay the bitmap column at any
                    # retention, index formats only once entries are evicted
                    if kv_in_bitmap(mapping.pim_config):
                        effective_ratio = (kv_ret if kv_ret < 1.0 else 1.0) * KV_BLOCK_ROW_READ_OVERHEAD \
                            * kv_bank_scale(ops_name)
                    else:
                        effective_ratio = kv_ret * overhead if kv_ret < 1.0 else 1.0
                else:
                    effective_ratio = lockstep * overhead

                K_N_tile_size = np.ceil(K_N_tile_size * effective_ratio).astype(int)
            elif PIM_AB_MODE == "nonab":
                # dense weights still pay B bank-serial commands per broadcast
                K_N_tile_size = np.ceil(
                    K_N_tile_size * float(PIM_AB_BANKS)).astype(int)

            M_N_tile_size = np.zeros(
                [ceil(M / l1_tile_M), ceil(N / l1_tile_N)], dtype=int
            )
            M_N_tile_size[:M_l1_t, :N_l1_t] = l1_tile_M * l1_tile_N
            if M_remain > 0:
                M_N_tile_size[-1, :N_l1_t] = M_remain * l1_tile_N
            if N_remain > 0:
                M_N_tile_size[:M_l1_t, -1] = l1_tile_M * N_remain
            if M_remain > 0 and N_remain > 0:
                M_N_tile_size[-1, -1] = M_remain * N_remain


            total_cycle_count = 0
            total_compute_cycle_count = 0
            total_io_cycle_count = 0
            previous_batch_Read_M_K = np.zeros(
                [ceil(M / l1_tile_M), ceil(K / l1_tile_K)], dtype=bool
            )
            previous_batch_Read_K_N = np.zeros(
                [ceil(K / l1_tile_K), ceil(N / l1_tile_N)], dtype=bool
            )
            previous_batch_Read_M_N = np.zeros(
                [ceil(M / l1_tile_M), ceil(N / l1_tile_N)], dtype=bool
            )
            previous_batch_Write_M_N = np.zeros(
                [ceil(M / l1_tile_M), ceil(N / l1_tile_N)], dtype=bool
            )
            previous_batch_compute_cycle_count = 0
            active_l1_tile_list = []

#            print("SKKIM", M, N, K, l1_tile_M, l1_tile_N, l1_tile_K)
            for m, n, k in Matmul.generate_tile_loops(
                ceil(M / l1_tile_M),
                ceil(N / l1_tile_N),
                ceil(K / l1_tile_K),
                mapping.l1_loop_order,
            ):
                active_l1_tile_list.append((m, n, k, l1_tiles[m, n, k]))
                if (
                    m == ceil(M / l1_tile_M) - 1
                    and n == ceil(N / l1_tile_N) - 1
                    and k == ceil(K / l1_tile_K) - 1
                ):
                    pass
                elif (
                    len(active_l1_tile_list) < chiplet_module.compute_module.core_count
                ):
                    continue

                assert (
                    len(active_l1_tile_list) <= chiplet_module.compute_module.core_count
                )
                current_batch_Read_M_K = np.zeros(
                    [ceil(M / l1_tile_M), ceil(K / l1_tile_K)], dtype=bool
                )
                current_batch_Read_K_N = np.zeros(
                    [ceil(K / l1_tile_K), ceil(N / l1_tile_N)], dtype=bool
                )
                current_batch_Read_M_N = np.zeros(
                    [ceil(M / l1_tile_M), ceil(N / l1_tile_N)], dtype=bool
                )
                current_batch_Write_M_N = np.zeros(
                    [ceil(M / l1_tile_M), ceil(N / l1_tile_N)], dtype=bool
                )

                current_batch_compute_cycle_count = 0
                for i in range(len(active_l1_tile_list)):
                    temp_m, temp_n, temp_k, temp_l1_tile = active_l1_tile_list[i]
                    current_batch_Read_M_K[temp_m, temp_k] = 1
                    current_batch_Read_K_N[temp_k, temp_n] = 1
                    current_batch_Read_M_N[temp_m, temp_n] = temp_k > 0
                    current_batch_Write_M_N[temp_m, temp_n] = 1
                    temp_l1_tile_compute_cycle_count = temp_l1_tile.compute_cycle_count
                    if temp_k > 0:
                        temp_l1_tile_compute_cycle_count += ceil(
                            temp_l1_tile.M
                            * temp_l1_tile.N
                            / chiplet_module.compute_module.core.vector_unit.total_vector_flops_per_cycle
                        )
                    current_batch_compute_cycle_count = max(
                        current_batch_compute_cycle_count,
                        temp_l1_tile_compute_cycle_count,
                    )

                # if one output tile in this batch shares input/output with another output tile in the previous batch, assign them to the same core to avoid data movement
                # note that of the three input matrix mk, kn, mn, at most one of them can be the same if we change m,n,k
                current_batch_M_K_read_count = np.sum(
                    (current_batch_Read_M_K * (~previous_batch_Read_M_K))
                    * M_K_tile_size
                )
                current_batch_K_N_read_count = np.sum(
                    (current_batch_Read_K_N * (~previous_batch_Read_K_N))
                    * K_N_tile_size
                )
                current_batch_M_N_read_count = np.sum(
                    (
                        current_batch_Read_M_N
                        * (~(previous_batch_Read_M_N + previous_batch_Write_M_N))
                    )
                    * M_N_tile_size
                )
                previous_batch_M_N_write_count = np.sum(
                    (previous_batch_Write_M_N * (~current_batch_Read_M_N))
                    * M_N_tile_size
                )

                # read current batch while compute and write previous batch
                current_batch_read_count = (
                    current_batch_M_K_read_count
                    + current_batch_K_N_read_count
                    + current_batch_M_N_read_count
                )
                current_batch_read_cycle_count = ceil(
                    current_batch_read_count
                    * chiplet_module.compute_module.core.systolic_array.input_word_size
                    / chiplet_module.compute_module.l2_bandwidth_per_cycle
                )
                #print("too small read count", current_batch_M_K_read_count  ,current_batch_K_N_read_count,current_batch_M_N_read_count)
                prvious_batch_write_cycle_count = ceil(
                    previous_batch_M_N_write_count
                    * chiplet_module.compute_module.core.systolic_array.output_word_size
                    / chiplet_module.compute_module.l2_bandwidth_per_cycle
                )
                current_cycle_count = (
                    max(
                        current_batch_read_cycle_count,
                        previous_batch_compute_cycle_count,
                    )
                    + prvious_batch_write_cycle_count
                )

                total_cycle_count += (
                    max(
                        current_batch_read_cycle_count,
                        previous_batch_compute_cycle_count,
                    )
                    + prvious_batch_write_cycle_count
                )
#                print("SKKIM LOG",m,n,k)
#                print("SKKIM LOG",current_batch_read_cycle_count, prvious_batch_write_cycle_count, previous_batch_compute_cycle_count)
                print("total cycle(X) : ",total_cycle_count)
                print("compute cycle(X1) : ",previous_batch_compute_cycle_count)
                print("io cycle(X2) : ",(current_batch_read_cycle_count + prvious_batch_write_cycle_count))
                print("current cycle(X3) : ",current_cycle_count)
                loadable_amount = current_cycle_count-(current_batch_read_cycle_count + prvious_batch_write_cycle_count)
                
                total_compute_cycle_count += previous_batch_compute_cycle_count
                total_io_cycle_count += (max(current_batch_read_cycle_count-previous_batch_compute_cycle_count, 0) + prvious_batch_write_cycle_count)


                previous_batch_compute_cycle_count = current_batch_compute_cycle_count
                previous_batch_Read_M_K = copy.deepcopy(current_batch_Read_M_K)
                previous_batch_Read_K_N = copy.deepcopy(current_batch_Read_K_N)
                previous_batch_Read_M_N = copy.deepcopy(current_batch_Read_M_N)
                previous_batch_Write_M_N = copy.deepcopy(current_batch_Write_M_N)

                active_l1_tile_list = []

            # last batch's compute and write
            total_cycle_count += previous_batch_compute_cycle_count + ceil(
                np.sum(previous_batch_Write_M_N * M_N_tile_size)
                * data_type.word_size
                / chiplet_module.compute_module.l2_bandwidth_per_cycle
            )
            total_compute_cycle_count += previous_batch_compute_cycle_count

            last_write_cycle_count = ceil(
                np.sum(previous_batch_Write_M_N * M_N_tile_size)
                * data_type.word_size
                / chiplet_module.compute_module.l2_bandwidth_per_cycle
            )
            total_io_cycle_count += last_write_cycle_count

            io_cycle_count = total_io_cycle_count
            print("total cycle(X) : ",total_cycle_count)
            print("compute cycle(X1) : ", previous_batch_compute_cycle_count)
            print("io cycle(X2) : ", last_write_cycle_count)
            print("current cycle(X3) : ", previous_batch_compute_cycle_count + last_write_cycle_count)


            return total_cycle_count, total_compute_cycle_count, io_cycle_count
            


    class L1TileSimulator:
        def __init__(
            self,
            M: int,
            N: int,
            K: int,
            data_type: DataType,
            mapping: "Matmul.Mapping",
            chiplet_module: Device,
            look_up_table: pd.DataFrame,
            ops_name: str = "",
        ):
            self.M = M
            self.N = N
            self.K = K
            self.compute_cycle_count, self.util_rate = self.simulate_l1_tile_compute_cycle_count(
                M, N, K, data_type, mapping, chiplet_module, look_up_table, ops_name
            )

            self.sram_loads, self.memory_usage = self.simulate_l1_tile_sram_usage(
                M, N, K, data_type, mapping, chiplet_module, ops_name
            )
#            print("Load:",self.sram_loads, "Occu:",self.memory_usage)

        def simulate_l1_tile_sram_usage(
            self,
            M: int,
            N: int,
            K: int,
            data_type: DataType,
            mapping: "Matmul.Mapping",
            chiplet_module: Device,
            ops_name: str
        ):
            effective_ratio = 1.0
            if (mapping.pim_config in ["csr", "coo", "sigma", "stackpim", "psyncpim"] or mapping.pim_config in NM_FORMATS or mapping.pim_config in HYB_FORMATS) and ops_name not in ["q_mul_k", "a_mul_v"]:
                # Index widths determined by matrix dimensions (bit-accurate).
                overhead = compute_pim_overhead(mapping.pim_config, K, N, data_type, mapping.sparsity)
                # capacity, not time: lockstep does not change what is stored
                effective_ratio = (1.0 - mapping.sparsity) * overhead

            weight_size = K * N * effective_ratio
            sram_loads = ceil((M * K + weight_size + M * N) * data_type.word_size / chiplet_module.compute_module.core.SRAM_size)
            memory_usage = (M * K + weight_size + M * N) * data_type.word_size
            return sram_loads, memory_usage

        def simulate_l1_tile_compute_cycle_count(
            self,
            M: int,
            N: int,
            K: int,
            data_type: DataType,
            mapping: "Matmul.Mapping",
            chiplet_module: Device,
            look_up_table: pd.DataFrame,
            ops_name: str
        ):
            '''
            assert (
                M * K + K * N + M * N
                <= chiplet_module.compute_module.core.SRAM_size
                // data_type.word_size
                // 2
            )
            '''
            effective_ratio = 1.0
            if mapping.pim_config in ["csr", "coo", "sigma", "stackpim", "psyncpim"] or mapping.pim_config in NM_FORMATS or mapping.pim_config in HYB_FORMATS:
                # Index widths determined by matrix dimensions (bit-accurate).
                overhead = compute_pim_overhead(mapping.pim_config, K, N, data_type, mapping.sparsity)

                import os
                kv_pruning = os.environ.get("KV_CACHE_PRUNING", "0") == "1"
                kv_ret = float(os.environ.get("KV_RETENTION",
                                              "0.2" if kv_pruning else "1.0"))

                if ops_name in ["q_mul_k", "a_mul_v"]:
                    if kv_in_bitmap(mapping.pim_config):
                        effective_ratio = (kv_ret if kv_ret < 1.0 else 1.0) * KV_BLOCK_ROW_READ_OVERHEAD
                    else:
                        effective_ratio = kv_ret * overhead if kv_ret < 1.0 else 1.0
                else:
                    effective_ratio = (1.0 - mapping.sparsity) * overhead

            required_space = M * K + (K * N * effective_ratio) + M * N
            available_space = chiplet_module.compute_module.core.SRAM_size // data_type.word_size // 2
            #print("WARN", required_space / 1024, "KB")
            assert required_space <= available_space, (
               f"SRAM capacity exceeded: required={required_space}, available={available_space} "
               f"M={M}, N={N}, K={K}"
               f"({required_space / 1024:.2f} KB required, {available_space * data_type.word_size / 1024:.2f} KB available)"
            )            


            M_tiling_factor = mapping.l0_M_tiling_factor
            N_tiling_factor = mapping.l0_N_tiling_factor
            K_tiling_factor = mapping.l0_K_tiling_factor
#            print(">>>>>>",M_tiling_factor ,K_tiling_factor ,N_tiling_factor)
#            print(">>>>>>",chiplet_module.compute_module.core.systolic_array_count)
            assert (
                M_tiling_factor * K_tiling_factor * N_tiling_factor
                <= chiplet_module.compute_module.core.systolic_array_count
            )
            # Custom PIM Latency Calculation
            if chiplet_module.compute_module.clock_freq == 350e6:
                 # PIM Mode
                 # csr: 1.19ns per batch of 32,751 MACs
                 # coo: 1.40ns per batch of 21,845 MACs
                 # PIM Mode Multi-DataType Support
                 dtype_name = data_type.name # int8, fp16, fp32
                 lookup_config = mapping.pim_config
                 nm = lookup_config in NM_FORMATS or lookup_config in HYB_FORMATS
                 if nm:
                     lookup_config = os.environ.get("PIM_NM_DELAY_AS", "stackpim")
                 if lookup_config not in ['csr', 'coo', 'dense', 'stackpim', 'psyncpim']:
                     lookup_config = 'csr'
                     
                 # Per-format compute timing stays from verilog; the MAC batch
                 # (useful elements per 32-byte op) follows the bit-accurate
                 # per-element cost = value + model-determined index bits.
                 try:
                     pim_latency_per_batch = PIM_LATENCY_BATCH[dtype_name][lookup_config]
                 except KeyError:
                     print(f"Warning: Missing PIM config for {dtype_name}/{lookup_config}. Using INT8 CSR defaults.")
                     pim_latency_per_batch = 1.19e-9
                 dense_batch = 32.0 / data_type.word_size          # dense elements per 32-byte op
                 batch_size = dense_batch / compute_pim_overhead(lookup_config, K, N, data_type)
                 if nm:
                     # the index bits share the column reads with the weights; the KV cache
                     # of an N:M design stays dense
                     if ops_name in ("q_mul_k", "a_mul_v"):
                         # N:M designs keep a dense KV; hybrids keep the bitmap KV rows
                         batch_size = dense_batch / (BLOCK_ROW_READ_OVERHEAD if kv_in_bitmap(mapping.pim_config) else 1.0)
                     else:
                         batch_size = dense_batch * nm_lanes(mapping.pim_config) / 32.0 / \
                             compute_pim_overhead(mapping.pim_config, K, N, data_type, mapping.sparsity)
                 
                 # (1-s) is only the ideal; the lockstep regime decides how
                 # much of the compression actually becomes time (Sec. VII-A).
                 # a hybrid's N:M applies to its weights, not to the KV cache (bitmap rows)
                 lockstep = lockstep_time_multiplier(
                     "stackpim" if (kv_in_bitmap(mapping.pim_config) and ops_name in ("q_mul_k", "a_mul_v"))
                     else mapping.pim_config, mapping.sparsity)
                 # KV block eviction in the bitmap format: evicted
                 # KV blocks are neither stored nor issued, so q.K and a.V spend MAC
                 # slots only on the retained fraction, as pruned weight blocks do
                 # (the traffic side is scaled in the tile-size path above)
                 kv_density = 1.0
                 if kv_in_bitmap(mapping.pim_config) and ops_name in ("q_mul_k", "a_mul_v"):
                     kv_density = min(1.0, float(os.environ.get(
                         "KV_RETENTION", "0.2" if os.environ.get("KV_CACHE_PRUNING", "0") == "1" else "1.0")))
                     kv_density *= kv_bank_scale(ops_name)
                 total_ops = M * N * K * lockstep * kv_density
                 
                 print(f"DEBUG PIM: config={mapping.pim_config} mode={PIM_AB_MODE} "
                       f"sparsity={mapping.sparsity} lockstep={lockstep:.4f} "
                       f"M={M} N={N} K={K} ops={total_ops}")
                     
                 execution_time = (total_ops / batch_size) * pim_latency_per_batch
                 
                 # StackPIM Overhead: 0.1ns per 512 bytes of *data*
                 # Scale by word size (1 for int8, 2 for fp16, 4 for fp32)
                 if is_bitmap_format(mapping.pim_config) or (
                         kv_in_bitmap(mapping.pim_config) and ops_name in ("q_mul_k", "a_mul_v")):
                     word_size = data_type.word_size
                     sparse_weight_bytes = (mapping.l1_tile_K * mapping.l1_tile_N) * (1.0 - mapping.sparsity) * kv_density * word_size
                     if ops_name not in ("q_mul_k", "a_mul_v"):
                         sparse_weight_bytes *= nm_density(mapping.pim_config)
                     # per decoded block: 16-byte blocks decode twice as many per byte
                     overhead_time = (sparse_weight_bytes / 512.0) * 0.1e-9 * (32.0 / PIM_BLOCK_BYTES)
                     execution_time += overhead_time 
                 

                 
                 tmp_compute_cycle = execution_time * chiplet_module.compute_module.clock_freq
                 util_rate = 1.0 # Assuming perfect utilization for simplified model
            elif mapping.pim_config == "sigma":
                 # SIGMA Mode
                 # To ensure SIGMA perfectly matches NPU at 0% sparsity, we first get the dense NPU cycles
                 # and then scale it down by the sparsity ratio.
                 dense_compute_cycle, util_rate = Matmul.simulate_systolic_array_cycle_count(
                        look_up_table,
                        ceil(M / M_tiling_factor),
                        ceil(N / N_tiling_factor),
                        ceil(K / K_tiling_factor),
                        chiplet_module.compute_module.core.systolic_array.array_height,
                        chiplet_module.compute_module.core.systolic_array.array_width,
                        chiplet_module.compute_module.core.systolic_array.mac_per_cycle,
                        mapping.dataflow,
                 )
                 tmp_compute_cycle = dense_compute_cycle * (1.0 - mapping.sparsity)
                 
                 # Adjust utilization rate based on load balancing efficiency if needed (kept as baseline util_rate)

            else:
                tmp_compute_cycle, util_rate = Matmul.simulate_systolic_array_cycle_count(
                        look_up_table,
                        ceil(M / M_tiling_factor),
                        ceil(N / N_tiling_factor),
                        ceil(K / K_tiling_factor),
                        chiplet_module.compute_module.core.systolic_array.array_height,
                        chiplet_module.compute_module.core.systolic_array.array_width,
                        chiplet_module.compute_module.core.systolic_array.mac_per_cycle,
                        mapping.dataflow,
                )
#            print("SKKIM matmul", tmp_compute_cycle)
#            print("SKKIM CHECK (MAC ", chiplet_module.compute_module.core.systolic_array.mac_per_cycle, "):",tmp_compute_cycle)

            compute_cycle_count = ceil(tmp_compute_cycle + (K_tiling_factor - 1)
                * M
                * N
                / chiplet_module.compute_module.core.vector_unit.total_vector_flops_per_cycle
            )
#            print("###########################", compute_cycle_count)
#            print(f"#### ceil({tmp_compute_cycle} + ({K_tiling_factor} -1) * {M} * {N} / {chiplet_module.compute_module.core.vector_unit.total_vector_flops_per_cycle} ############")

#            print("sa util[%](Y3) : ", util_rate)
#`            return compute_cycle_count
#            print("SKKIM matmul", M,N,K,compute_cycle_count)
            return compute_cycle_count, util_rate

    @staticmethod
    def simulate_systolic_array_cycle_count(
        look_up_table: pd.DataFrame,
        M,
        N,
        K,
        array_height,
        array_width,
        mac_per_clock,
        dataflow="os",
    ):
#        print(f'SKKIM {M} {N} {K} {array_height} {array_width} {mac_per_clock} {dataflow}')
        util_rate = -1
        assert M * N * K * array_height * array_width * mac_per_clock != 0
        if M >= array_height and N >= array_width:
#            print(f"Utilization Rate 6: 1")
            util_rate = 1
            if (
                M * N * K / array_height / array_width / max(array_height, array_width)
                >= 128
            ):
#                print("SKKIM TEST1")
                return ceil(
                    M * N * K / array_height / array_width / mac_per_clock / 0.99
                ), 1
            elif (
                M * N * K / array_height / array_width / max(array_height, array_width)
                >= 64
            ):
#                print("SKKIM TEST2")
                return ceil(
                    M * N * K / array_height / array_width / mac_per_clock / 0.98
                ),1
        elif M >= array_height and N < array_width:
            if K * M / array_height / max(array_height, array_width) >= 64:
                util_rate = N / array_width / 0.98 
#                print(f"Utilization Rate 1: {util_rate:.3f}")
#                print("SKKIM TEST3")
                return ceil(
                    M * N * K / array_height / array_width / mac_per_clock / util_rate
                ), util_rate
        elif M < array_height and N >= array_width:
            if K * N / array_width / max(array_height, array_width) >= 64:
                util_rate = M / array_height / 0.98 
#                print("SKKIM TEST4")
                return ceil(
                    M * N * K / array_height / array_width / mac_per_clock / util_rate
                ), util_rate

        else:
            assert M < array_height and N < array_width
            if K / max(array_height, array_width) >= 64:
                util_rate = M / array_height * N / array_width / 0.98 
#                print(f"Utilization Rate 3: {util_rate:.3f}")
#                print("SKKIM TEST5")
#                print("SKKIM DEBUG", M , N , K , array_height , array_width , mac_per_clock , util_rate)
                return ceil(
                    M * N * K / array_height / array_width / mac_per_clock / util_rate
                ), util_rate

        # print('start look up table')
#        print("Look-up table indices:", look_up_table.index)
        key = (M,N,K,array_height, array_width, dataflow)
#        print("Look-up key:", key) 
#        print("Is exist", look_up_table.loc[key]) 
        try:
            cycle_count = look_up_table.loc[
                (M, N, K, array_height, array_width, dataflow), "cycle_count"
            ].item()
            util_rate = look_up_table.loc[
                (M, N, K, array_height, array_width, dataflow), "util_rate"
            ].item()
        except KeyError:
            try:
                cycle_count = look_up_table.loc[
                    (N, M, K, array_height, array_width, dataflow), "cycle_count"
                ].item()
                util_rate = look_up_table.loc[
                    (N, M, K, array_height, array_width, dataflow), "util_rate"
                ].item()
#                print(f"Utilization Rate 4: {util_rate:.3f}")
            except KeyError:
                # print('not found in look up table')
                config = f"./systolic_array_model/temp/systolic_array_{os.getpid()}.cfg"
                with open(config, "w") as f:
                    f.writelines("[general]\n")
                    f.writelines("run_name = systolic_array\n\n")
                    f.writelines("[architecture_presets]\n")
                    f.writelines("ArrayHeight:    " + str(array_height) + "\n")
                    f.writelines("ArrayWidth:     " + str(array_width) + "\n")
                    f.writelines("IfmapSramSzkB:    " + str(1024) + "\n")
                    f.writelines("FilterSramSzkB:   " + str(1024) + "\n")
                    f.writelines("OfmapSramSzkB:    " + str(1024) + "\n")
                    f.writelines("IfmapOffset:    0\n")
                    f.writelines("FilterOffset:   10000000\n")
                    f.writelines("OfmapOffset:    20000000\n")
                    f.writelines("Dataflow : " + dataflow + "\n")
                    f.writelines("Bandwidth : " + "100" + "\n")
                    f.writelines("MemoryBanks: 1\n\n")
                    f.writelines("[run_presets]\n")
                    f.writelines("InterfaceBandwidth: CALC\n")

                topology = f"./systolic_array_model/temp/matmul_{os.getpid()}.csv"
                with open(topology, "w") as f:
                    f.writelines("Layer, M, N, K\n")
                    f.writelines(f"matmul1, {M}, {N}, {K},\n")

                logpath = f"./systolic_array_model/temp/"
                s = scalesim(
                    save_disk_space=True,
                    verbose=False,
                    config=config,
                    topology=topology,
                    input_type_gemm=True,
                )
                s.run_scale(top_path=logpath)

                cycle_count = s.runner.single_layer_sim_object_list[0].total_cycles
                util_rate = s.runner.single_layer_sim_object_list[0].overall_util / 100
                '''
                scalesim/single_layer_sim.py defines
                self.overall_util = (self.num_compute * 100) / (self.total_cycles * self.num_mac_unit)
                '''
#                print(f"Utilization Rate 5: {util_rate:.3f}")
                with open(
                    f"./systolic_array_model/look_up_table_{array_height}_{array_width}.csv",
                    "a",
                ) as f:
                    f.writelines(
                        f"{M},{N},{K},{array_height},{array_width},{dataflow},{cycle_count},{util_rate:.3f}\n"
                    )
                look_up_table.loc[(M, N, K, array_height, array_width, dataflow), :] = [
                    cycle_count,
                    util_rate,
                ]
                if len(look_up_table) % 10 == 0:
                    look_up_table.sort_index(inplace=True)
        # if (
        #     dataflow == "os"
        # ):  # scalesim assumes collecting output is not on critical path in os
        #     cycle_count += min(array_height, array_width, M, N)
        # if True:
        #     print(f"{M}x{N}x{K}x{array_height}x{array_width}x{dataflow}: {cycle_count}")
        # new_table = look_up_table[~look_up_table.index.duplicated(keep='first')]
        # if look_up_table.shape[0]-new_table.shape[0]>=1:
        #     print(look_up_table)
        #     print(look_up_table.duplicated(keep=False))
        #     exit()
        # print(f'end: {M} {N} {K} {array_height} {array_width} {mac_per_clock} {dataflow}')
        # assert isinstance(cycle_count, float), f"cycle_count: {cycle_count}"
#        print("SKKIM TEST6")
        return ceil(cycle_count / mac_per_clock), util_rate

    @staticmethod
    def simulate_sigma_cycle_count(
        M,
        N,
        K,
        num_DPE,
        mac_per_cycle_per_DPE,
        sparsity,
        util_rate=0.9
    ):
        """
        Simulate SIGMA-style sparse accelerator.
        Cycles = (Total_Ops * (1-Sparsity)) / (Num_DPE * MAC/Cycle) / Utilization
        """
        total_dense_ops = M * N * K
        total_sparse_ops = total_dense_ops * (1.0 - sparsity)
        
        throughput_per_cycle = num_DPE * mac_per_cycle_per_DPE
        
        # Load Balance Efficiency (0.8 ~ 0.95)
        # Using constant 0.9 for now as per plan
        
        ideal_cycles = ceil(total_sparse_ops / throughput_per_cycle)
        compute_cycle = ceil(ideal_cycles / util_rate)
        
        if sparsity >= 0.5:
             # Debug print only for high sparsity to avoid clutter
             print(f"DEBUG SIGMA: M={M} N={N} K={K} Sparsity={sparsity} SparseOps={total_sparse_ops} DPEs={num_DPE} MAC={mac_per_cycle_per_DPE} Util={util_rate} Cycles={compute_cycle}")
        
        return compute_cycle, util_rate


