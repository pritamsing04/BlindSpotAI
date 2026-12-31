"""Phase 02. Offline, descriptive outputs only. No scoring or fitting."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from uuid import UUID, uuid4

import numpy as np
import pandas as pd

from provenance import COLUMNS, EXPECTED, SHA, acquire, digest

ROOT = Path(__file__).resolve().parent
PARENT = 'bcb74c0dff4b4180885b6655addd15ba'
WIDTH = 21600
KEYS = {'Original': [], 'Exact': COLUMNS, 'WithTime': COLUMNS[:-1],
        'WithoutTime': COLUMNS[1:-1]}
INDEX = pd.MultiIndex.from_product([range(8), (0, 1)], names=['block', 'class'])


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def parent_info(folder: Path) -> dict:
    m = json.loads((folder/'data_manifest.json').read_text())
    check(m['run_id'] == folder.name and m['mode'] == 'replay'
          and m['counts'] == EXPECTED and m['sha256'] == SHA
          and m['config']['split'] == 86400, 'Invalid replay parent')
    for name in ('provenance.py', 'requirements.lock', 'experiment.py'):
        check(digest(ROOT/name) == m['code_and_reference_sha256'][name], name)
    for name in ('audit.csv', 'hourly.csv', 'summary.csv'):
        key = 'results/'+name
        check(digest(folder/name) == digest(ROOT/key) == m['code_and_reference_sha256'][key],
              'Parent mismatch: '+name)
    return m


def block_stats(d: pd.DataFrame) -> pd.DataFrame:
    group = d.Amount.groupby([(d.Time // WIDTH).astype(int).rename('block'),
                              d.Class.rename('class')])
    counts = group.agg(n='size', zero_amounts=lambda a: int(a.eq(0).sum()))
    quant = group.quantile([.25, .5, .75, .95, 1]).unstack()
    quant.columns = ['p25', 'median', 'p75', 'p95', 'max']
    return counts.reindex(INDEX, fill_value=0).join(quant).reset_index()


def key_stats(ids: pd.Series, d: pd.DataFrame) -> dict:
    train = d.Time.lt(86400)
    a, b = ids[train], ids[~train]
    shared = pd.Index(a.unique()).intersection(b.unique())
    labels = d.Class.groupby(ids, sort=False).nunique()
    conflict = labels.index[labels.gt(1)]
    return dict(distinct_keys=len(labels), shared_keys=len(shared),
                train_rows=int(a.isin(shared).sum()), test_rows=int(b.isin(shared).sum()),
                conflicting_keys=len(conflict), conflicting_rows=int(ids.isin(conflict).sum()))


def variants(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cells, totals, overlap = [], [], []
    block = (d.Time // WIDTH).astype(int)
    groups = [block, d.Class]
    base = d.groupby(groups).size().reindex(INDEX, fill_value=0)
    for name, keys in KEYS.items():
        if not keys:
            repeat = pd.Series(False, index=d.index)
        else:
            ids = d.groupby(keys, sort=False, dropna=False).ngroup()
            repeat = ids.duplicated(keep='first')
            if name != 'Exact':
                overlap.append(dict(key=name, **key_stats(ids, d)))
            del ids
        removed = repeat.groupby(groups).sum().reindex(INDEX, fill_value=0)
        kept = d.Class[~repeat].groupby(groups).size().reindex(INDEX, fill_value=0)
        check((kept+removed).equals(base), 'Block accounting '+name)
        pos = int(d.Class[~repeat].sum())
        lost = int(d.Class[repeat].sum())
        check(kept.sum() == (~repeat).sum() and kept.xs(1, level=1).sum() == pos
              and pos+lost == d.Class.sum(), 'Variant accounting '+name)
        cells.append(pd.DataFrame(dict(variant=name, n=kept, removed=removed)).reset_index())
        totals.append(dict(variant=name, rows=int(kept.sum()), positives=pos,
                           removed=int(repeat.sum()), positives_removed=lost,
                           positive_rate=pos/int(kept.sum())))
    times = d.Time
    train = times.lt(86400)
    shared = pd.Index(times[train].unique()).intersection(times[~train].unique())
    overlap.append(dict(key='TimeOnly', distinct_keys=times.nunique(), shared_keys=len(shared),
                        train_rows=int(times[train].isin(shared).sum()),
                        test_rows=int(times[~train].isin(shared).sum()),
                        conflicting_keys=None, conflicting_rows=None))
    return pd.concat(cells, ignore_index=True), pd.DataFrame(totals), pd.DataFrame(overlap).convert_dtypes()


def charts(rates: pd.DataFrame, hist: pd.DataFrame) -> str:
    def panel(title: str, labels: list, values: list) -> str:
        top = max(max(values), .000001)
        rows = ''.join(f'<tr><th>{label}</th><td><div style="width:{100*v/top:.4f}%"></div>'
                       f'</td><td>{v:.3%}</td></tr>' for label, v in zip(labels, values))
        return f'<h2>{title}</h2><table>{rows}</table>'

    page = """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>BlindSpot AI | Two-day audit</title><style>
    body{max-width:850px;margin:4vw auto;padding:16px;color:#15334a;font:16px system-ui}
    table{width:100%;font-variant-numeric:tabular-nums}th{text-align:left;width:39%;font-weight:500}
    td:last-child{text-align:right;width:20%}div{height:15px;background:#067c78}
    tr:nth-child(odd){background:#eff6f7}td,th{padding:5px}h2{margin-top:2em}
    </style><h1>BlindSpot AI · 48 hours</h1><p>Original records, including repeats.
    Hours are elapsed. Each panel scales bars to its own maximum.
    Intervals include the left boundary only.</p>"""
    labels = [f'{i*6}–{i*6+6} h · {r.positives:,} / {r.rows:,}' for i, r in rates.iterrows()]
    page += panel('Fraud prevalence · positives / rows', labels, rates.positive_rate.tolist())
    for label, subset in hist.groupby('class'):
        n = int(subset.n.sum())
        labels = [f'[{a}, {b}) · {k:,}' for a, b, k in zip(subset.low, subset.high, subset.n)]
        page += panel(f'ln(1 + Amount) · class {label} · n = {n:,}', labels,
                      (subset.n/n).tolist())
    return page+'</html>'


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--csv', type=Path, default=ROOT/'data/creditcard.csv')
    p.add_argument('--parent', type=lambda value: UUID(value).hex, default=PARENT)
    args = p.parse_args()
    parent = ROOT/'runs'/args.parent
    m = parent_info(parent)
    d, info = acquire(args.csv, offline=True)
    check(info['bytes'] == m['bytes'] and info['sha256'] == m['sha256'], 'Input mismatch')
    blocks = block_stats(d)
    cells, totals, overlap = variants(d)
    ref = pd.read_csv(parent/'audit.csv', index_col=0)
    check(ref.index.tolist() == list(range(8)), 'Reference block order')
    rates = blocks.groupby('block').agg(rows=('n','sum'), zero_amounts=('zero_amounts','sum'))
    rates['positives'] = blocks[blocks['class']==1].set_index('block').n
    rates['positive_rate'] = rates.positives/rates.rows
    rates['exact_repeats'] = cells[cells.variant=='Exact'].groupby('block').removed.sum()
    check(np.array_equal(rates[['rows','positives','exact_repeats']].values, ref.values)
          and rates.rows.sum()==284807 and rates.positives.sum()==492
          and rates.zero_amounts.sum()==d.Amount.eq(0).sum(), 'Reference reconciliation')
    bins = np.arange(int(np.floor(np.log1p(d.Amount.max())))+2)
    hist = []
    for label, amounts in d.Amount.groupby(d.Class):
        n = np.histogram(np.log1p(amounts), bins=bins)[0]
        check(n.sum()==len(amounts), 'Histogram reconciliation')
        hist.append(pd.DataFrame({'class': label, 'low': bins[:-1], 'high': bins[1:], 'n': n}))
    hist = pd.concat(hist, ignore_index=True)
    out = ROOT/'runs'/uuid4().hex
    out.mkdir()
    for name, table in [('audit_blocks', blocks), ('prevalence', rates.reset_index()),
                        ('variant_blocks', cells), ('variants', totals), ('overlap', overlap),
                        ('log_amount', hist)]:
        table.to_csv(out/(name+'.csv'), index=False)
    (out/'audit.html').write_text(charts(rates, hist))
    info.update(run_id=out.name, parent_run_ids=[args.parent], mode='audit',
                created_utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), machine=platform.machine(),
                pandas=pd.__version__, numpy=np.__version__,
                code_sha256={f:digest(ROOT/f) for f in ('audit.py','provenance.py','requirements.lock')},
                parent_manifest_sha256=digest(parent/'data_manifest.json'),
                config=dict(block_seconds=WIDTH, split=86400, seed=None, keys=KEYS,
                            overlap_only={'TimeOnly':['Time']}, primary='Original', keep='first in source order', retrospective=['Exact'],
                            quantile_interpolation='linear', log_edges=bins.tolist()),
                outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'data_manifest.json').write_text(json.dumps(info, indent=2)+'\n')
    print(out.name, totals.to_string(index=False), overlap.to_string(index=False), sep='\n')


if __name__ == '__main__':
    main()
