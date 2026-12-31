"""Day-one selection and separate frozen day-two replay, grid v1."""
from datetime import datetime, timezone
import json
import platform
import resource
import time
from uuid import uuid4

import numpy as np
import pandas as pd

import replay
from replay import DAY, HOUR, ROOT, FEATURES, Ridge, Evaluator
from provenance import acquire, digest, SHA, EXPECTED

PARENT = '79280bcc616749ffae920937b4f2097b'
GRID = json.loads((ROOT/'grid_v1.json').read_text())
MEMORY = 'getrusage SELF process high-water RSS through scoring, MiB'


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1/(1+np.exp(-np.clip(x, -500, 500)))


class Logistic:
    def fit(self, x, y, C, balanced):
        self.mean = x.mean(0)
        self.scale = x.std(0)
        self.scale[self.scale == 0] = 1
        z = np.column_stack((np.ones(len(y)), (x-self.mean)/self.scale))
        weights = len(y)/(2*np.bincount(y)[y]) if balanced else np.ones(len(y))
        penalty = np.eye(z.shape[1])/C
        penalty[0,0] = 0
        b = np.zeros(z.shape[1])

        def loss(v):
            s = z @ v
            return weights @ (np.logaddexp(0,s)-y*s) + .5*v @ penalty @ v

        for _ in range(60):
            p = sigmoid(z @ b)
            grad = z.T @ (weights*(p-y)) + penalty @ b
            hess = z.T @ (z*(weights*p*(1-p))[:,None]) + penalty
            step = np.linalg.solve(hess, grad)
            if grad @ step < 1e-8:
                self.coef = b
                return
            old = loss(b)
            rate = 1.
            while loss(b-rate*step) > old - 1e-4*rate*(grad @ step):
                rate *= .5
                if rate < 1e-10:
                    raise ArithmeticError('Newton line search failed')
            b -= rate*step
        raise ArithmeticError('Logistic convergence failed')

    def score(self, x):
        return ((x-self.mean)/self.scale) @ self.coef[1:] + self.coef[0]


class Histogram:
    """Best-first Newton trees for binary log loss, with training quantile bins."""
    def encode(self, x):
        return np.stack([np.searchsorted(c, col, side='left')
                         for c,col in zip(self.cuts,x.T)]).astype(np.uint8)

    def fit(self, x, y, max_leaf_nodes, learning_rate):
        cfg = GRID['boost']
        bins, minimum, reg = cfg['bins'], cfg['min_leaf'], cfg['l2']
        self.cuts = np.quantile(x, np.arange(1,bins)/bins, axis=0).T
        data = self.encode(x)
        self.base = np.log(y.mean()/(1-y.mean()))
        pred = np.full(len(y), self.base)
        self.trees = []
        for _ in range(cfg['iterations']):
            prob = sigmoid(pred)
            grad, hess = y-prob, prob*(1-prob)
            tree, queue = {}, {}

            def hist(ids):
                g, h = grad[ids], hess[ids]
                return np.array([[np.bincount(col,w,minlength=bins) for w in (None,g,h)]
                                 for col in data[:,ids].copy(order='C')])

            def leaf(key, ids, counts):
                cum = counts.cumsum(axis=2)
                n,g,h = cum[:,:,-1][0]
                size,left,weight = cum[:,:,:-1].transpose(1,0,2)
                gain = left**2/(weight+reg)+(g-left)**2/(h-weight+reg)-g*g/(h+reg)
                gain[(size<minimum)|(n-size<minimum)] = -np.inf
                f,t = np.unravel_index(gain.argmax(),gain.shape)
                tree[key] = learning_rate*g/(h+reg)
                if gain[f,t] > 1e-10:
                    queue[key] = (gain[f,t],ids,counts,f,t)

            ids = np.arange(len(y))
            leaf(1,ids,hist(ids))
            for _ in range(max_leaf_nodes-1):
                if not queue:
                    break
                key = max(queue,key=lambda k:queue[k][0])
                _,ids,counts,f,t = queue.pop(key)
                tree[key] = (f,t)
                mask = data[f,ids] <= t
                a,b = ids[mask],ids[~mask]
                if len(a) <= len(b):
                    ca = hist(a)
                    cb = counts-ca
                else:
                    cb = hist(b)
                    ca = counts-cb
                leaf(2*key,a,ca)
                leaf(2*key+1,b,cb)
            self.trees.append(tree)
            self.apply(tree,data,pred)

    @staticmethod
    def apply(tree, data, pred):
        stack = [(1,np.arange(len(pred)))]
        while stack:
            key, ids = stack.pop()
            node = tree[key]
            if isinstance(node,tuple):
                f,t = node
                mask = data[f,ids] <= t
                stack.extend([(2*key,ids[mask]),(2*key+1,ids[~mask])])
            else:
                pred[ids] += node

    def score(self,x):
        data = self.encode(x)
        pred = np.full(len(x),self.base)
        for tree in self.trees:
            self.apply(tree,data,pred)
        return pred


def rank(scores: np.ndarray, k: int) -> np.ndarray:
    if not np.isfinite(scores).all():
        raise ValueError('Invalid score')
    return np.argsort(-scores,kind='stable')[:k]


class Scorer:
    """Frozen Phase 03 policy. Inputs must follow replay.FEATURES."""
    def __init__(self, config_id: str):
        self.id, self.family, self.params = next(c for c in GRID['configs'] if c[0]==config_id)
        self.fitted = False
        self.scores = []
        self.fit_seconds = 0.

    def update(self, ids, x, y):
        if self.fitted:
            return
        start = time.perf_counter()
        y = y.astype(int)
        self.constant = len(np.unique(y)) < 2
        if not len(y):
            raise ValueError('Empty training fold')
        if not self.constant:
            if self.family=='ridge':
                self.model = Ridge('Risk')
                self.model.update(ids,x.copy(),y)
                w = self.params['width']
                self.beta = np.linalg.solve(self.model.gram[:w,:w],self.model.rhs[:w])
            else:
                self.model = Logistic() if self.family=='logistic' else Histogram()
                self.model.fit(x,y,**self.params)
        self.fitted = True
        self.fit_seconds = time.perf_counter()-start

    def score(self, x):
        if self.constant:
            return np.zeros(len(x))
        if self.family=='ridge':
            return self.model.transform(x.copy())[:,:len(self.beta)] @ self.beta
        return self.model.score(x)

    def select(self, ids, x, k):
        s = self.score(x)
        self.scores.append(s)
        return ids[rank(s,k)]


def ap(y, scores):
    if not y.sum():
        return np.nan
    order = rank(scores,len(scores))
    ends = np.r_[np.flatnonzero(np.diff(scores[order])),len(y)-1]
    tp = y[order].cumsum()[ends]
    return float(np.diff(np.r_[0,tp]) @ (tp/(ends+1))/tp[-1])


def row(model, start, end, y, reviews, hits, start_time):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(config_id=model.id, model=model.family, parameters=json.dumps(model.params),
                train_start_h=0, train_end_h=start, validation_start_h=start, validation_end_h=end,
                positives=int(y.sum()), reviews=reviews, hits=hits,
                precision_at_k=hits/reviews if reviews else np.nan,
                recall_at_k=hits/y.sum() if y.sum() else np.nan,
                average_precision=ap(y,np.concatenate(model.scores) if model.scores else np.array([])),
                fit_seconds=model.fit_seconds, runtime_seconds=time.perf_counter()-start_time,
                peak_mib=rss/(1048576 if platform.system()=='Darwin' else 1024),
                memory_method=MEMORY, constant_fallback=model.constant)


def tune(day: pd.DataFrame, configs=None) -> pd.DataFrame:
    if day.Time.lt(0).any() or day.Time.ge(DAY).any() or not day.Time.is_monotonic_increasing:
        raise ValueError('Expected chronological day one only')
    x = day[FEATURES].to_numpy(dtype=float)
    y = day.Class.to_numpy(dtype=int)
    t = day.Time.to_numpy()
    rows = []
    for a,b in GRID['fold_hours']:
        edges = np.searchsorted(t,np.arange(a,b+1)*HOUR)
        n = edges[0]
        for cid,_,_ in configs or GRID['configs']:
            start = time.perf_counter()
            model = Scorer(cid)
            model.update(np.arange(n),x[:n],y[:n])
            hits = reviews = 0
            for lo,hi in zip(edges,edges[1:]):
                if hi>lo:
                    picks = model.select(np.arange(lo,hi),x[lo:hi],min(hi-lo,GRID['budget']))
                    reviews += len(picks)
                    hits += int(y[picks].sum())
            rows.append(row(model,a,b,y[n:edges[-1]],reviews,hits,start))
            print(a,cid,hits,flush=True)
    return pd.DataFrame(rows)


def choose_configs(metrics):
    for cid,_,_ in GRID['configs']:
        subset = metrics.loc[metrics.config_id==cid,['validation_start_h','validation_end_h']]
        if sorted(subset.values.tolist()) != GRID['fold_hours']:
            raise ValueError('Missing or duplicated fold')
    pool = metrics.groupby(['config_id','model'],sort=False)[['hits','reviews','positives']].sum()
    pool = pool.reset_index().set_index('config_id').loc[[v[0] for v in GRID['configs']]]
    pool['precision_at_k'] = pool.hits/pool.reviews.replace(0,np.nan)
    pool['recall_at_k'] = pool.hits/pool.positives.replace(0,np.nan)
    winners = {f:pool[pool.model==f].hits.idxmax() for f in ('logistic','histogram')}
    winners['overall'] = pool.loc[list(winners.values())].hits.idxmax()
    return pool,winners


def verify():
    path = ROOT/'runs'/PARENT/'split_manifest.json'
    m = json.loads(path.read_text())
    if not (m['run_id']==PARENT and m['counts']==EXPECTED and m['sha256']==SHA):
        raise ValueError("Parent identity or data")
    if not (m['parent_run_ids']==[replay.PARENT] and m['mode']=='isolated_replay'):
        raise ValueError("Parent lineage")
    if not (digest(replay.verify_parent())==m['parent_manifest_sha256']):
        raise ValueError("Audit digest")
    if not (m['config']['features']==FEATURES and m['config']['split']==DAY):
        raise ValueError("Features or split")
    if not (len(m['windows'])==24 and m['disjoint_complete']):
        raise ValueError("Partition")
    for i, window in enumerate(m['windows']):
        if not ((window['hour'],window['start'],window['end_exclusive']) == (i,DAY+i*HOUR,DAY+(i+1)*HOUR)):
            raise ValueError("Window boundaries")
    if not (sum(w['rows'] for w in m['windows'])==EXPECTED['test_rows']):
        raise ValueError("Evaluation rows")
    if not (sum(w['positives'] for w in m['windows'])==EXPECTED['test_positives']):
        raise ValueError("Evaluation labels")
    if not (digest(path.parent/'hourly.csv')==m['hourly_sha256']):
        raise ValueError("Hourly digest")
    for f,h in m['code_sha256'].items():
        if not (digest(ROOT/f)==h):
            raise ValueError("Source digest")
    return digest(path)


def training(frame):
    return frame.iloc[:frame.Time.searchsorted(DAY)]


def main():
    parent = verify()
    d,info = acquire(ROOT/'data/creditcard.csv',offline=True)
    out = ROOT/'runs'/uuid4().hex
    out.mkdir()
    print(out.name,flush=True)
    metrics = tune(training(d))
    pool,winners = choose_configs(metrics)
    metrics.to_csv(out/'fold_metrics.csv',index=False,na_rep='NA')
    pool.to_csv(out/'pooled.csv',na_rep='NA')
    frozen = out/'chosen_model.json'
    config = dict(winners=winners,features=FEATURES,grid=GRID,
                  frozen_utc=datetime.now(timezone.utc).isoformat(),
                  grid_sha256=digest(ROOT/'grid_v1.json'),run_id=out.name)
    frozen.write_text(json.dumps(config,indent=2)+'\n')
    lock = digest(frozen)
    ev = Evaluator(d)
    rows = []
    for cid in [winners['logistic'],winners['histogram'],'R59','R30']:
        start = time.perf_counter()
        model = Scorer(cid)
        table,_ = ev.run(model,GRID['budget'],delay=24)
        y = ev.y[np.concatenate([ids for _,ids in ev.windows])]
        rows.append(row(model,24,48,y,int(table.reviews.sum()),int(table.hits.sum()),start))
    if not (digest(frozen)==lock):
        raise ValueError("Frozen selection changed")
    if not (all(r['positives']==211 and r['reviews']==600 for r in rows)):
        raise ValueError("Evaluation denominator")
    result = pd.DataFrame(rows)
    result['status'] = 'exploratory, previously examined day two'
    result.to_csv(out/'exploratory.csv',index=False,na_rep='NA')
    info.update(run_id=out.name,parent_run_ids=[PARENT],parent_manifest_sha256=parent,
                python=platform.python_version(),machine=platform.machine(),
                numpy=np.__version__,pandas=pd.__version__,seed=42,delay=24,
                code_sha256={f:digest(ROOT/f) for f in ('baselines.py','grid_v1.json',
                'requirements.lock','replay.py','experiment.py','provenance.py')},
                outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(pool,winners,result.to_string(index=False),sep='\n')


if __name__=='__main__':
    main()
