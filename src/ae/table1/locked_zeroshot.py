"""Read explicitly selected Table I sources; never choose by glob order.

A source lock preserves numeric provenance, not runtime protocol equivalence.
When results/configurations change, review and update the lock explicitly.
"""
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path

METRICS = dict(boolq='acc', piqa='acc', arc_easy='acc_norm',
               arc_challenge='acc_norm', hellaswag='acc_norm', winogrande='acc')


def point_key(row):
    return row['model'], row['precision'], float(row['sparsity']), row['scope']


def csv_scope(scope):
    """A configured scope may carry a block-size tag, 'row@16': the source file is
    what holds the 16 B run, and its rows say 'row'.  Untagged scopes are 32 B."""
    return scope.split('@')[0]


def locked_rows(root, lock_path, configs, model):
    """Return six raw task rows per configured point, with strict paper scores.

    File SHA256 and subset are pinned, and a point must come from one source.
    Unselected shards cannot replace a cell; missing/changed/duplicate evidence
    raises before the caller writes the table. No acc_norm fallback is allowed.
    """
    root = Path(root).resolve()
    lock = json.loads(Path(lock_path).read_text())
    if lock.get('schema_version') != 1 or lock.get('metrics') != METRICS:
        raise ValueError('Unsupported source lock or paper metric rule')
    expected = [(m, c[3], float(c[1]), c[2]) for m, cs in configs.items() for c in cs]
    points = {point_key(p): p for p in lock['points']}
    if (len(points) != len(lock['points']) or len(set(expected)) != len(expected)
            or set(points) != set(expected)):
        raise ValueError('Source lock/configuration coverage mismatch; review the lock')
    if model not in configs:
        raise ValueError('Model is not in the locked table')
    if set(lock['sources_sha256']) != {p['source'] for p in points.values()}:
        raise ValueError('Source hash coverage mismatch')
    cache = {}
    result = []
    for k in expected:
        if k[0] != model:
            continue
        point = points[k]
        source = point['source']
        path = (root / source).resolve()
        if Path(source).is_absolute() or not path.is_relative_to(root):
            raise ValueError('Locked source must be inside the repository')
        if source not in cache:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != lock['sources_sha256'][source]:
                raise ValueError(f'Locked source changed: {source}; review before regenerating')
            cache[source] = list(csv.DictReader(io.StringIO(data.decode())))
        rows = [r for r in cache[source] if point_key(r) == k[:3] + (csv_scope(k[3]),)
                and r['nsamples'] == point['evaluation_subset'] and r['task'] in METRICS]
        if Counter(r['task'] for r in rows) != Counter({t: 1 for t in METRICS}):
            raise ValueError(f'Missing/duplicate locked task rows: {k}')
        by_task = {r['task']: r for r in rows}
        for task, metric in METRICS.items():
            row = by_task[task]
            try:
                value = float(row[metric])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Missing paper metric {metric}: {k}/{task}') from exc
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'Invalid paper score: {k}/{task}')
            result.append(dict(row, sparsity=float(row['sparsity']), scope=k[3], score=value,
                               _source=source, _provenance_status=point['provenance_status']))
    return result
