"""Throughput and storage of block-pruned layers at any block size b and datapath width D (Fig. 10).

Datapath width: --word-bytes D sets the native transfer width.  A D-byte weight beat
carries K = D/b retained blocks, a D-byte broadcast word spans D/b columns, and the dense reference takes
32 cycles per word per bank tile (32 rows); a dense INT8 row holds 1024/b blocks.  --bcast-scale fixed
(default) keeps `bcast` cycles per word (the broadcast bus widens with the datapath); bytes scales it by
D/32.  D = 32 reproduces the earlier results exactly.

Execution follows the generalized slice src/verilog/granularity/stream_pe_gran.v:
a 32 B weight beat carries K = 32/b retained blocks, the 32 INT8 lanes split
into K sub-lanes, and a bank takes the first K blocks of its traversal order
across columns.  So, per bank tile, compute is ceil(retained blocks / K) beats
(one cycle each) -- the slot count of 32 B blocks at K = 1, of `next`-paired
16 B blocks at K = 2.  A cohort of 16 banks shares the activation broadcast:
32 B words, `bcast` cycles each, only words some bank needs (the union).  A
bank also accepts at most one column segment (bitmap + operand) per cycle, as
the RTL does, so a bank needs max(beats, nonempty columns) cycles -- the
second term binds at 1-2 B, where a 32 B word spans 16-32 columns.  A cohort's
time bound is max(slowest bank, broadcast); at 16/32 B this is the compute bound that
a W = 8 staging window reaches on real masks.
This is not a finite-window cycle replay for arbitrary block sizes.  Only full
32-row-bank cohorts are supported; partial cohorts must not be silently dropped.

Physical rows (1 KB = 8192 b) generalize the paper's layout and its segment
rule: each retained block costs 8b payload bits plus an
8-bit output-staging entry; every column (empty ones included) has one 32-bit
bitmap segment, stored once in the row where the column starts, and a column
that does not fit continues in the next row without a segment (GRF_A keeps
it).  `--bitmap scaled` (default, the main result): a row's bitmap region holds
as many segments as the columns starting in it need, so a row is full when its
payload, staging and segments reach 8192 b -- the paper's 30 x 32 B row
(7680 + 240 + 256) is the 32 B case.  `--bitmap fixed8` (sensitivity): the
paper's region kept at eight segments (256 b) for every block size, so small
blocks run out of segments before payload.  `--no-staging` drops the staging
entry.  With `--rowswitch R` every row a bank opens stalls it R cycles.

Dense reference (DensePIM): 32 B words, 32 cycles per word per bank tile, rows
of 32 blocks without bitmap (one row per word).

  python granularity_model.py ARCHIVE.blockmask.npz [...] [--json OUT]
  python granularity_model.py --dense SIDECAR.json --sizes 1,4,8,16,32 [--json OUT]
      all-ones bitmaps on the sidecar's matrix shapes (dense layers at each b)
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROWS_PER_BANK = 32
ROW_BITS = 8192
SEG_BITS = 32
STAGE_BITS = 8


def pack_rows(m, b, staging=True, bitmap="scaled"):
    """m: [T, C] retained blocks per (bank tile, column).  Rows per tile [T] under
    the paper's segment rule (one segment per column where it starts, GRF_A carry)."""
    q = 8 * b + (STAGE_BITS if staging else 0)
    T, C = m.shape
    rows = np.zeros(T, dtype=np.int64)
    if bitmap == "fixed8":
        cap = (ROW_BITS - 8 * SEG_BITS) // q
        nblk = np.zeros(T, dtype=np.int64)
        nseg = np.zeros(T, dtype=np.int64)
        for c in range(C):
            left = m[:, c].astype(np.int64)
            new = (nseg >= 8) | (nblk >= cap)                   # the column starts the next row
            rows += new; nblk[new] = 0; nseg[new] = 0
            nseg += 1
            while (left > 0).any():
                full = (left > 0) & (nblk >= cap)                # continuation row, no segment
                rows += full; nblk[full] = 0; nseg[full] = 0
                take = np.minimum(left, cap - nblk)
                nblk += take; left -= take
        return rows + ((nblk > 0) | (nseg > 0))
    used = np.zeros(T, dtype=np.int64)
    for c in range(C):
        left = m[:, c].astype(np.int64)
        new = used + SEG_BITS > ROW_BITS                         # no room for the segment
        rows += new; used[new] = 0
        used += SEG_BITS
        while (left > 0).any():
            full = (left > 0) & (used + q > ROW_BITS)            # continuation row, no segment
            rows += full; used[full] = 0
            take = np.minimum(left, (ROW_BITS - used) // q)
            used += take * q; left -= take
    return rows + (used > 0)


def require_full_cohorts(rows, banks, name="matrix"):
    """Reject unmodeled output tails instead of omitting their work and storage."""
    if banks <= 0 or rows <= 0 or rows % (ROWS_PER_BANK * banks):
        raise ValueError(f"{name}: {rows} output rows cannot be represented by full "
                         f"{ROWS_PER_BANK}-row banks in {banks}-bank cohorts; "
                         "partial-cohort cost is unsupported (no rows were discarded)")


def cohorts(bits, banks):
    """bits [R, nb] bool -> per-(cohort, bank, column) counts [N, B, nb]."""
    R, nb = bits.shape
    require_full_cohorts(R, banks)
    rpc = ROWS_PER_BANK * banks
    n = R // rpc
    return bits.reshape(n, banks, ROWS_PER_BANK, nb).sum(axis=2, dtype=np.int64)


def evaluate(mats, b, banks, bcast, rowswitch, staging, bitmap="scaled", word_bytes=32, bcast_scale="fixed"):
    """mats: iterable of [N, B, nb] count arrays at block size b.  Returns totals."""
    D = word_bytes
    if D % b:
        raise ValueError(f"block size {b} B does not divide the datapath width {D} B")
    K = D // b
    cols_per_word = D // b
    bcast_eff = bcast * (D / 32.0 if bcast_scale == "bytes" else 1.0)
    tot = dict(words=0, union_words=0, dense=0, compute=0, beats_bound=0, segment_bound=0, bcast=0, cycles=0, cycles_rs=0, dense_rs=0,
               blocks=0, rows=0, dense_rows=0, tiles=0)
    for m in mats:
        N, B, nb = m.shape
        words = math.ceil(nb / cols_per_word)
        pad = words * cols_per_word - nb
        mw = np.pad(m, ((0, 0), (0, 0), (0, pad))).reshape(N, B, words, cols_per_word).sum(axis=3)
        union = (mw.sum(axis=1) > 0).sum(axis=1)                     # [N]
        blocks = m.sum(axis=2)                                       # [N, B]
        beats = -(-blocks // K)                                      # ceil
        segs = (m > 0).sum(axis=2)                                   # one segment accepted per cycle
        comp = np.maximum(beats, segs)
        rows = pack_rows(m.reshape(N * B, nb), b, staging, bitmap).reshape(N, B)
        bc = union * bcast_eff
        tot["words"] += N * words
        tot["union_words"] += int(union.sum())
        tot["dense"] += N * words * 32
        # a dense word of D bytes x 32 rows spans D/32 DRAM rows, so row switches scale with the width
        tot["dense_rs"] += N * words * (32 + rowswitch * D / 32.0)
        tot["compute"] += int(comp.max(axis=1).sum())
        tot["beats_bound"] += int(beats.max(axis=1).sum())
        tot["segment_bound"] += int(segs.max(axis=1).sum())
        tot["bcast"] += int(bc.sum())
        tot["cycles"] += int(np.maximum(comp.max(axis=1), bc).sum())
        tot["cycles_rs"] += int(np.maximum((comp + rowswitch * rows).max(axis=1), bc).sum())
        tot["blocks"] += int(blocks.sum())
        tot["rows"] += int(rows.sum())
        if (32 * nb * b) % 1024:
            raise ValueError(f"tile of {nb} x {b} B blocks is not a whole number of 1 KB rows")
        tot["dense_rows"] += N * B * (32 * nb * b) // 1024            # 1024/b dense blocks per row
        tot["tiles"] += N * B
    tot["word_bytes"] = D
    tot["speedup"] = tot["dense"] / tot["cycles"]
    tot["speedup_rs"] = tot["dense_rs"] / tot["cycles_rs"]
    tot["footprint_vs_dense"] = tot["rows"] / tot["dense_rows"]
    return tot


def load_archive(path, banks):
    with open(path[: -len(".npz")] + ".json") as f:
        side = json.load(f)
    for name, meta in side["matrices"].items():
        require_full_cohorts(meta["shape"][0], banks, name)
    out = []
    with np.load(path) as z:
        for name in z.files:
            meta = side["matrices"][name]
            require_full_cohorts(meta["shape"][0], banks, name)
            bits = np.unpackbits(z[name], axis=1)[:, : meta["blocks_per_row"]].astype(bool)
            out.append(cohorts(bits, banks))
    return side, out


def dense_mats(sidecar, b, banks):
    with open(sidecar) as f:
        side = json.load(f)
    out = []
    for name, meta in side["matrices"].items():
        R, Kin = meta["shape"]
        require_full_cohorts(R, banks, name)
        nb = math.ceil(Kin / b)
        out.append(np.full((R // (ROWS_PER_BANK * banks), banks, nb), ROWS_PER_BANK, dtype=np.int64))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="*")
    ap.add_argument("--dense", help="sidecar JSON whose shapes get all-ones bitmaps")
    ap.add_argument("--sizes", default="1,4,8,16,32")
    ap.add_argument("--banks", type=int, default=16)
    ap.add_argument("--bcast", type=int, default=16)
    ap.add_argument("--rowswitch", type=int, default=26)
    ap.add_argument("--no-staging", action="store_true")
    ap.add_argument("--bitmap", choices=["scaled", "fixed8"], default="scaled")
    ap.add_argument("--word-bytes", type=int, default=32, help="datapath width D in bytes (default 32)")
    ap.add_argument("--bcast-scale", choices=["fixed", "bytes"], default="fixed")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = dict(semantics=__doc__.split("\n\n")[1].strip(), banks=a.banks, bcast=a.bcast, rowswitch=a.rowswitch,
               staging=not a.no_staging, bitmap=a.bitmap, word_bytes=a.word_bytes, bcast_scale=a.bcast_scale, results={})
    jobs = []
    if a.dense:
        for b in [int(x) for x in a.sizes.split(",")]:
            jobs.append((f"dense@{b}B", b, lambda b=b: dense_mats(a.dense, b, a.banks)))
    for p in a.archives:
        side = json.load(open(p[: -len(".npz")] + ".json"))
        jobs.append((os.path.basename(p), int(side["block_bytes"]), lambda p=p: load_archive(p, a.banks)[1]))
    for name, b, get in jobs:
        t = evaluate(get(), b, a.banks, a.bcast, a.rowswitch, not a.no_staging, a.bitmap, a.word_bytes, a.bcast_scale)
        t["block_bytes"] = b
        res["results"][name] = t
        print(f"{name:<60} b={b:>2}  speedup {t['speedup']:.3f}  (rows exposed {t['speedup_rs']:.3f})  "
              f"footprint {t['footprint_vs_dense']:.3f} of dense INT8 rows  bcast/compute {t['bcast'] / max(1, t['compute']):.2f}",
              flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
        print("->", a.json)


if __name__ == "__main__":
    main()
