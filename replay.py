"""Phase 03 offline replay. Policies receive detached arrays only."""
from collections.abc import Iterator
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from typing import Protocol
from uuid import uuid4

import numpy as np
import pandas as pd

import audit
from experiment import DAY, HOUR, POLICIES, ROOT, choose
from provenance import COLUMNS, EXPECTED, SHA, acquire, digest

PARENT = 'cff8cedc56004b4fb6810557368dd499'
FEATURES = COLUMNS[1:-1]


class Policy(Protocol):
    def update(self, ids: np.ndarray, x: np.ndarray, y: np.ndarray) -> None: ...
    def select(self, ids: np.ndarray, x: np.ndarray, k: int) -> np.ndarray: ...


def batches(times: np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    """Source positions ordered by elapsed seconds, then original position."""
    if not np.isfinite(times).all() or (times < 0).any() or (times >= 2*DAY).any():
        raise ValueError('Outside two-day window')
    order = np.argsort(times, kind='stable')
    edges = np.searchsorted(times[order], DAY + HOUR*np.arange(25), side='left')
    for hour in range(24):
        yield hour, order[edges[hour]:edges[hour+1]].copy()


class Ridge:
    """Reference rankers. A new instance is required for each queue."""
    def __init__(self, name: str, seed: int = 42):
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.gram = 100*np.eye(59)
        self.gram[0, 0] = 0
        self.rhs = np.zeros(59)
        self.mean = None

    def transform(self, x: np.ndarray) -> np.ndarray:
        x[:, -1] = np.log1p(x[:, -1])
        if self.mean is None:
            self.mean = x.mean(0)
            scale = x.std(0)
            self.scale = np.where(scale > 0, scale, 1)
        z = np.clip((x-self.mean)/self.scale, -8, 8)
        return np.column_stack((np.ones(len(z)), z, z*z))

    def update(self, ids: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
        z = self.transform(x)
        self.gram += z.T @ z
        self.rhs += z.T @ y

    def select(self, ids: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
        z = self.transform(x)
        risk = z @ np.linalg.solve(self.gram, self.rhs)
        alt = z[:, :30] @ np.linalg.solve(self.gram[:30, :30], self.rhs[:30])
        return ids[choose(risk, alt, self.name, k, self.rng)]


def validate_selection(raw: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    picks = np.asarray(raw)
    if (picks.shape != (k,) or picks.dtype.kind not in 'iu'
            or len(np.unique(picks)) != k or not np.isin(picks, ids).all()):
        raise ValueError('Expected unique current source positions at capacity')
    return picks.astype(np.int64, copy=True)


class Evaluator:
    def __init__(self, frame: pd.DataFrame):
        t = frame.Time.to_numpy()
        self.windows = list(batches(t))
        self.train = np.flatnonzero(t < DAY)
        self.train = self.train[np.argsort(t[self.train], kind='stable')]
        all_ids = np.concatenate([self.train]+[ids for _, ids in self.windows])
        if not len(self.train) or not np.array_equal(np.sort(all_ids), np.arange(len(t))):
            raise ValueError('Require training history and complete disjoint partition')
        self.y = frame.Class.to_numpy(copy=True)
        self.x = frame[FEATURES].to_numpy(dtype=float, copy=False)

    def run(self, policy: Policy, budget: int, delay: int = 1) -> tuple[pd.DataFrame, list]:
        if any(type(v) is not int or v < 1 for v in (delay, budget)):
            raise ValueError('Positive integer delay and budget required')
        pending, rows, selected = {}, [], []

        def release(ids: np.ndarray) -> None:
            policy.update(ids.copy(), self.x[ids], self.y[ids])

        release(self.train)
        for hour, ids in self.windows:
            due = pending.pop(hour, None)
            if due is not None:
                release(due)
            k = min(budget, len(ids))
            picks = np.empty(0, dtype=np.int64)
            if k:
                raw = policy.select(ids.copy(), self.x[ids], k)
                picks = validate_selection(raw, ids, k)
                pending[hour+delay] = picks
            selected.append(picks)
            rows.append(dict(hour=hour, pool=len(ids), frauds=int(self.y[ids].sum()),
                             reviews=k, hits=int(self.y[picks].sum()),
                             released=0 if due is None else len(due)))
        return pd.DataFrame(rows), selected


def verify_parent() -> Path:
    folder = ROOT/'runs'/PARENT
    path = folder/'data_manifest.json'
    m = json.loads(path.read_text())
    prior = ROOT/'runs'/audit.PARENT
    audit.parent_info(prior)
    audit.check(m['run_id']==PARENT and m['mode']=='audit' and m['sha256']==SHA
                and m['counts']==EXPECTED and m['parent_run_ids']==[audit.PARENT]
                and m['parent_manifest_sha256']==digest(prior/'data_manifest.json')
                and m['config']['primary']=='Original' and m['config']['keys']==audit.KEYS
                and m['config']['split']==DAY, 'Invalid Phase 02 lineage')
    for f in ('audit.py','provenance.py','requirements.lock'):
        audit.check(digest(ROOT/f)==m['code_sha256'][f], f)
    for f in ('overlap.csv','variants.csv','variant_blocks.csv','audit_blocks.csv',
              'prevalence.csv','log_amount.csv','audit.html'):
        audit.check(digest(folder/f)==m['outputs'][f], f)
    return path


def main() -> None:
    parent = verify_parent()
    frame, info = acquire(ROOT/'data/creditcard.csv', offline=True)
    ev = Evaluator(frame)
    del frame
    ref = pd.read_csv(ROOT/'results/hourly.csv')
    tables = []
    for budget in (10,25,50):
        for name in POLICIES:
            table, _ = ev.run(Ridge(name), budget)
            expected = ref[(ref.variant=='Original') & (ref.policy==name) & (ref.budget==budget)]
            cols = ['hour','pool','frauds','reviews','hits']
            pd.testing.assert_frame_equal(table[cols], expected[cols].reset_index(drop=True))
            audit.check(len(table)==24 and table.frauds.sum()==211 and table.pool.sum()==140021,
                        'Incomplete evaluation')
            tables.append(table.assign(policy=name, budget=budget))
    out = ROOT/'runs'/uuid4().hex
    out.mkdir()
    pd.concat(tables).to_csv(out/'hourly.csv', index=False)
    info.update(run_id=out.name, mode='isolated_replay', parent_run_ids=[PARENT],
                parent_manifest_sha256=digest(parent), created_utc=datetime.now(timezone.utc).isoformat(),
                python=platform.python_version(), machine=platform.machine(), numpy=np.__version__,
                pandas=pd.__version__, code_sha256={f:digest(ROOT/f) for f in
                ('replay.py','experiment.py','audit.py','provenance.py','requirements.lock')},
                config=dict(variant='Original', features=FEATURES, seed=42, delay=1, split=DAY,
                            hour_seconds=HOUR, policies=POLICIES, budgets=[10,25,50], ridge=100),
                disjoint_complete=True, matched_reference_rows=216,
                windows=[dict(hour=h,start=DAY+h*HOUR,end_exclusive=DAY+(h+1)*HOUR,
                              rows=len(ids), positives=int(ev.y[ids].sum())) for h,ids in ev.windows],
                hourly_sha256=digest(out/'hourly.csv'))
    (out/'split_manifest.json').write_text(json.dumps(info, indent=2)+'\n')
    print(out.name, info['counts'])


if __name__ == '__main__':
    main()
