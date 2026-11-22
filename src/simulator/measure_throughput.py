"""Decode latency of every design across sparsity (data/simulator/throughput.csv).

One sweep, all designs, so the evaluation can pick each format's operating
point at a MATCHED perplexity budget rather than a matched sparsity (which
would flatter whichever format carries the least metadata; see Sec. III-B).

  npu         dense weights on the NPU                      (--npu_only)
  densepim    dense weights on PIM                          pim_config=dense
  sigma       CSR on an NPU-side sparse engine  [SIGMA]     --sigma
  spacea      CSR on PIM                        [SpaceA]    pim_config=csr
  sparsepim   COO on PIM                        [SparsePIM] pim_config=coo
  psyncpim    block-compressed COO              [pSyncPIM]  pim_config=psyncpim
  blockpim    32B blocks, naive all-bank lockstep           PIM_AB_MODE=naive
  archab      32B blocks, count-aligned retention           PIM_AB_MODE=align
  archab_w*   32B blocks, staging window + padding          PIM_AB_MODE=window
  archab16*   paired 16B blocks, as archab / archab_w8      PIM_BLOCK_BYTES=16

npu and densepim have no sparsity axis and are measured once.

  cd src/simulator
  python -u measure_throughput.py
  SPARSITIES="0 0.25 0.5" CONFIGS="archab spacea" python -u measure_throughput.py

Output: ../../data/simulator/throughput.csv (set OUTFILE to write elsewhere;
        an existing OUTFILE is resumed, not overwritten)
Plot  : python ../ae/figure11/plot_throughput.py
"""
import csv
import json
import os
import re
import subprocess

SEQ_LEN = 1024
DIM = 4096
HEAD_NUM = 32
DATATYPE = "int8"
BASE_CONFIG_PATH = "./Tiles/test_tile/double_512_N_large.json"
OUTFILE = os.environ.get("OUTFILE", "../../data/simulator/throughput.csv")   # env override: a fresh file avoids resuming from a stale one

# tag -> (simulator pim_config, extra argv, PIM_AB_MODE, has_sparsity_axis,
#         staging window; None takes the PIM_AB_WINDOW default)
DESIGNS = {
    "npu":       ("dense",    ["--npu_only"], "ideal",  False),
    "densepim":  ("dense",    [],             "ideal",  False),
    # SIGMA is an NPU-side sparse engine, so it runs on the NPU device at
    # LPDDR5 bandwidth; without --npu_only it is simulated on the PIM device
    # and collapses onto SpaceA, whose memory path is the same CSR model.
    "sigma":     ("sigma",    ["--sigma", "--npu_only"], "ideal",  True),
    "spacea":    ("csr",      [],             "ideal",  True),
    "sparsepim": ("coo",      [],             "ideal",  True),
    "psyncpim":  ("psyncpim", [],             "ideal",  True),
    # N:M structured sparsity, per-lane M:1 operand select, balanced banks
    "nm12":      ("nm12",     [],             "ideal",  True),
    "nm24":      ("nm24",     [],             "ideal",  True),
    "nm48":      ("nm48",     [],             "ideal",  True),
    "nm14":      ("nm14",     [],             "ideal",  True),
    "nm28":      ("nm28",     [],             "ideal",  True),
    "nm18":      ("nm18",     [],             "ideal",  True),
    # exploratory: UniPIM-AB bitmap blocks with N:M inside the retained blocks
    "abnm18":    ("abnm18",   [],             "align",  True),
    "abnm28":    ("abnm28",   [],             "align",  True),
    "abnm14":    ("abnm14",   [],             "align",  True),
    "abnm24":    ("abnm24",   [],             "align",  True),
    "abnm12":    ("abnm12",   [],             "align",  True),
    "abnm48":    ("abnm48",   [],             "align",  True),
    "blockpim_nonab": ("stackpim", [],        "nonab",  True),
    # W=1 is the naive lockstep point; the window sweep shows how quickly
    # padding decays as entries are added, up to W* where it vanishes
    "blockpim":  ("stackpim", [],             "naive",  True,  1),
    "archab_w2": ("stackpim", [],             "window", True,  2),
    "archab_w4": ("stackpim", [],             "window", True,  4),
    "archab_w8": ("stackpim", [],             "window", True,  8),
    "archab":    ("stackpim", [],             "align",  True,  1),
    # paired 16-byte blocks (PIM_BLOCK_BYTES=16, sixth field): two blocks per
    # 32 B beat; the weight row holds 58 blocks, 29 payload columns + bitmap
    "archab16":    ("stackpim", [],           "align",  True,  1, 16),
    "archab16_w8": ("stackpim", [],           "window", True,  8, 16),
}
ORDER = [c for c in os.environ.get("CONFIGS", " ".join(DESIGNS)).split()
         if c in DESIGNS]
SPARSITIES = [float(x) for x in os.environ.get(
    "SPARSITIES", "0.0 0.1 0.2 0.25 0.3 0.4 0.5 0.6 0.7").split()]
BANKS = os.environ.get("PIM_AB_BANKS", "16")
WINDOW = os.environ.get("PIM_AB_WINDOW", "8")


def config_file(pim_config):
    with open(BASE_CONFIG_PATH) as f:
        base = json.load(f)
    data = json.loads(json.dumps(base))
    for op in data.values():
        op["pim_config"] = pim_config
    path = (f"./Tiles/test_tile/double_512_N_large_{pim_config}_"
            f"{DATATYPE}_tp.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    return path


def block_bytes_of(tag):
    return DESIGNS[tag][5] if len(DESIGNS[tag]) > 5 else 32


def run(pim_config, extra, mode, sparsity, tag, window=None, block_bytes=32):
    env = dict(os.environ, PIM_AB_MODE=mode, PIM_AB_BANKS=BANKS,
               PIM_AB_WINDOW=str(window or WINDOW),
               PIM_BLOCK_BYTES=str(block_bytes))
    cmd = (["python", "-u", "simulate.py", str(SEQ_LEN),
            config_file(pim_config), str(DIM), str(HEAD_NUM),
            "--datatype", DATATYPE, "--sparsity", f"{sparsity:.4f}",
            "--tag", tag] + extra)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    m = re.search(r"Latency,\s*([0-9\.eE\-\+]+)", r.stdout)
    if not m:
        print(f"  ERROR: no latency for {tag}")
        for stream, name in ((r.stderr, "stderr"), (r.stdout, "stdout")):
            tail = [l for l in stream.splitlines() if l.strip()][-6:]
            for l in tail:
                print(f"    {name}|", l)
            if tail and name == "stderr":
                break
        return None
    return float(m.group(1))


def main():
    header = ["config", "pim_config", "ab_mode", "sparsity", "banks",
              "window", "latency"]
    os.makedirs(os.path.dirname(OUTFILE), exist_ok=True)

    done = {}
    if os.path.exists(OUTFILE):
        with open(OUTFILE, newline="") as f:
            rd = csv.reader(f)
            next(rd, None)
            for row in rd:
                if len(row) == len(header) and row[-1] not in ("", "Error"):
                    done[(row[0], row[3])] = row
        with open(OUTFILE, "w", newline="") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(done.values())
        print(f"Resuming: {len(done)} rows already done")

    with open(OUTFILE, "a" if done else "w", newline="") as f:
        w = csv.writer(f)
        if not done:
            w.writerow(header)
        for tag in ORDER:
            pim_config, extra, mode, has_sp = DESIGNS[tag][:4]
            win = str(DESIGNS[tag][4] or WINDOW) if len(DESIGNS[tag]) > 4 \
                else WINDOW
            grid = SPARSITIES if has_sp else [0.0]
            for sp in grid:
                key = (tag, f"{sp:.4f}")
                if key in done:
                    print(f"  [SKIP] {tag} s={sp}")
                    continue
                print(f">>> {tag:<10} pim_config={pim_config:<9} "
                      f"mode={mode:<7} sparsity={sp:.3f}")
                lat = run(pim_config, extra, mode, sp,
                          f"TP_{tag}_{sp:.2f}", window=win,
                          block_bytes=block_bytes_of(tag))
                if lat is None:
                    continue
                w.writerow([tag, pim_config, mode, f"{sp:.4f}", BANKS,
                            win, lat])
                f.flush()
                done[key] = 1
                print(f"    latency = {lat:.6e}")
    print(f"Done -> {OUTFILE}")


if __name__ == "__main__":
    main()
