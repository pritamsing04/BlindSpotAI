"""Offline research replay. No production scoring or live bank connection."""
from pathlib import Path
import argparse
from uuid import uuid4
from provenance import acquire, compare, manifest, SOURCE, SHA
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DAY = 86400
HOUR = 3600
POLICIES = ('Risk', 'Random audit', 'Disagreement')


def load(path: Path, offline: bool = False) -> pd.DataFrame:
    return acquire(path, offline)[0]


def features(d, train):
    x = d[[f'V{i}' for i in range(1,29)]].to_numpy()
    x = np.column_stack((x, np.log1p(d.Amount)))
    scale = x[train].std(0)
    z = np.clip((x-x[train].mean(0))/np.where(scale > 0, scale, 1), -8, 8)
    return np.column_stack((np.ones(len(z)), z, z*z))


def choose(risk, alternate, policy, k, rng):
    """Select local positions without reading outcomes. Break ties by file order."""
    if policy not in POLICIES or k < 1 or k > len(risk):
        raise ValueError('Invalid policy or budget')
    order = np.argsort(-risk, kind='stable')
    reserve = k//10 if policy != 'Risk' else 0
    if not reserve:
        return order[:k]
    head, rest = order[:k-reserve], order[k-reserve:]
    if policy == 'Random audit':
        extra = rng.choice(rest, reserve, replace=False)
    else:
        # Linear challenger nominates its strongest remaining candidates.
        extra = rest[np.argsort(-alternate[rest], kind='stable')[:reserve]]
    return np.r_[head, extra]


def replay(d, budgets, variant, delay=1, seed=42):
    t, y = d.Time.to_numpy(), d.Class.to_numpy()
    train = t < DAY
    x = features(d, train)
    # Ridge least-squares rankers. Scores are not calibrated probabilities.
    gram = x[train].T @ x[train] + 100*np.eye(x.shape[1])
    gram[0,0] -= 100
    rhs = x[train].T @ y[train]
    rows = []
    for k in budgets:
        for policy in POLICIES:
            rng = np.random.default_rng(seed)
            a, b, pending = gram.copy(), rhs.copy(), {}
            for hour in range(24):
                known = pending.pop(hour, np.array([], dtype=int))
                a += x[known].T @ x[known]
                b += x[known].T @ y[known]
                start = DAY + hour*HOUR
                ids = np.flatnonzero((t >= start) & (t < start+HOUR))
                score = x[ids] @ np.linalg.solve(a,b)
                alt = x[ids,:30] @ np.linalg.solve(a[:30,:30], b[:30])
                picked = ids[choose(score,alt,policy,k,rng)]
                pending[hour+delay] = picked
                rows.append(dict(variant=variant,budget=k,policy=policy,hour=hour,
                                 pool=len(ids),frauds=int(y[ids].sum()),reviews=len(picked),
                                 hits=int(y[picked].sum()),ids=picked))
    # Offline comparison only. Never feed another policy's labels into training.
    base = {}
    for r in rows:
        key = r['budget'],r['hour']
        picked = r.pop('ids')
        if r['policy']=='Risk':
            base[key] = picked
        r['extra'] = int(y[np.setdiff1d(picked,base[key])].sum())
        r['lost'] = int(y[np.setdiff1d(base[key],picked)].sum())
    return pd.DataFrame(rows)


def summarize(hourly):
    s = hourly.groupby(['variant','budget','policy'],sort=False)[
        ['pool','frauds','reviews','hits','extra','lost']].sum().reset_index()
    s['precision_pct'] = (100*s.hits/s.reviews).round(2)
    s['recall_pct'] = (100*s.hits/s.frauds).round(2)
    s['missed'] = s.frauds-s.hits
    s['false_alerts'] = s.reviews-s.hits
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv',type=Path,default=ROOT/'data/creditcard.csv')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    d, info = acquire(args.csv, args.offline)
    out = ROOT/'runs'/uuid4().hex
    out.mkdir(parents=True)
    print('Run:', out.relative_to(ROOT), info['counts'])
    manifest(ROOT, out, info, args.offline, 'validate' if args.validate_only else 'replay')
    if args.validate_only:
        return
    audit = d.assign(repeat=d.duplicated()).groupby(d.Time//21600).agg(
        rows=('Class','size'), frauds=('Class','sum'), repeats=('repeat','sum'))
    audit.index.name = 'six_hour_block'
    audit.to_csv(out/'audit.csv')
    hourly = pd.concat([replay(d,[10,25,50],'Original'),
                        replay(d.drop_duplicates(),[10,25,50],'Distinct'),
                        replay(d,[10,25,50],'Frozen',delay=24)],ignore_index=True)
    hourly.to_csv(out/'hourly.csv',index=False)
    summary = summarize(hourly)
    summary.to_csv(out/'summary.csv',index=False)
    print(summary[summary.budget==25].to_string(index=False))
    compare(ROOT, out, info['counts'])
    from dashboard import render
    render(summary,hourly,out/'dashboard.html')


if __name__ == '__main__':
    main()
