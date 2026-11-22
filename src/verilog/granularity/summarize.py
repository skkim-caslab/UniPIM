#!/usr/bin/env python3
"""Area and arrival time of stream_pe_gran per block size and mapping flow (run.sh)."""
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = {}
for log in sorted(out.glob('b*_*.synthesis.log')):
    tag = log.name[:-len('.synthesis.log')]
    b, flow = tag[1:].split('_')
    s = log.read_text()
    t = (out / f'{tag}.sta.log').read_text()
    if re.search(r'^Error:', t, re.M):
        raise SystemExit(f'{tag}: STA error')
    rows.setdefault(flow, {})[int(b)] = dict(
        area_um2=float(re.findall(r'Chip area for module .*?:\s*([0-9.]+)', s)[-1]),
        cells=int(re.findall(r'Number of cells:\s*(\d+)', s)[-1]),
        arrival_ps=float(re.findall(r'([0-9.]+)\s+data arrival time', t)[-1]),
        slack_ps=float(re.findall(r'(-?[0-9.]+)\s+slack', t)[-1]))
for flow, r in rows.items():
    if 32 in r:
        for b in r:
            r[b]['area_vs_32B'] = r[b]['area_um2'] / r[32]['area_um2']
print(json.dumps(dict(scope='per-bank execution slice stream_pe_gran (K = 32/b sub-lanes, max(2, K) segment slots); not whole PIM',
                      flows=dict(area='abc area mapping, 940 MHz SDC', delay='abc -D 2857 + buffer/upsize, 350 MHz SDC'),
                      rows={f: {str(b): v for b, v in sorted(r.items(), reverse=True)} for f, r in rows.items()},
                      timing_closed=False), indent=2))
