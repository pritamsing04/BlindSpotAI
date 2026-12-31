"""Phase 05. Frozen queue nominations and separate retrospective accounting."""
from datetime import datetime, timezone
import json
import platform
from uuid import uuid4

import numpy as np
import pandas as pd

import baselines as b
from provenance import acquire, digest, EXPECTED, SHA
from replay import ROOT, FEATURES, Evaluator

PARENT = '1a90e3b608b64c80a81db6665c708f75'
BASE = 'LR02'
K = 25
FOREST = dict(seed=42, trees=100, sample=256)
QUANTILES = {'risk': [.5,.9,.99], 'amount': [.25,.5,.75]}
SMALL = 10


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def verify_parent():
    folder = ROOT/'runs'/PARENT
    m = json.loads((folder/'manifest.json').read_text())
    require(m['run_id']==PARENT and m['parent_run_ids']==[b.PARENT]
            and m['parent_manifest_sha256']==b.verify() and m['sha256']==SHA
            and m['counts']==EXPECTED and m['delay']==24, 'Parent lineage')
    for f in ('baselines.py','grid_v1.json','requirements.lock','replay.py','experiment.py','provenance.py'):
        require(digest(ROOT/f)==m['code_sha256'][f], f)
    for f in ('chosen_model.json','pooled.csv','fold_metrics.csv','exploratory.csv'):
        require(digest(folder/f)==m['outputs'][f], f)
    frozen = json.loads((folder/'chosen_model.json').read_text())
    _, winners = b.choose_configs(pd.read_csv(folder/'fold_metrics.csv'))
    require(frozen['run_id']==PARENT and frozen['features']==FEATURES
            and frozen['grid_sha256']==digest(ROOT/'grid_v1.json') and frozen['grid']==b.GRID
            and frozen['winners']==winners and winners['overall']==BASE
            and b.GRID['budget']==K, 'Frozen selection')
    return folder


class IsolationForest:
    """Random isolation trees with exact harmonic path-length correction."""
    def __init__(self, seed=42, trees=100, sample=256):
        self.seed, self.trees, self.sample = seed, trees, sample

    def fit(self, x: np.ndarray) -> None:
        size = min(self.sample, len(x))
        require(size>=2 and self.trees>=1, 'Insufficient forest population')
        self.depth = int(np.ceil(np.log2(size)))
        rng = np.random.default_rng(self.seed)
        # c(n) = 2 H_(n-1) - 2(n-1)/n
        correction = np.zeros(size+1)
        correction[1:] = 2*np.cumsum(1/np.arange(1,size+1))-2
        self.normalizer = correction[size]
        self.population = len(x)
        self.nodes = []
        for _ in range(self.trees):
            width = 2**(self.depth+1)
            feature = np.zeros(width,dtype=int)
            cut = np.zeros(width)
            length = np.full(width,-1.)
            stack = [(1,0,x[rng.choice(len(x),size,replace=False)])]
            while stack:
                i,depth,rows = stack.pop()
                low, high = rows.min(0), rows.max(0)
                valid = np.flatnonzero(high>low)
                if depth==self.depth or not len(valid):
                    length[i] = depth + correction[len(rows)]
                    continue
                f = feature[i] = rng.choice(valid)
                cut[i] = min(rng.uniform(low[f],high[f]),np.nextafter(high[f],low[f]))
                left = rows[:,f]<=cut[i]
                stack.extend([(2*i,depth+1,rows[left]),(2*i+1,depth+1,rows[~left])])
            self.nodes.append((feature,cut,length))

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        total = np.zeros(len(x))
        for feature,cut,length in self.nodes:
            node = np.ones(len(x),dtype=int)
            for _ in range(self.depth):
                active = np.flatnonzero(length[node]<0)
                if not len(active):
                    break
                i = node[active]
                node[active] = 2*i + (x[active,feature[i]]>cut[i])
            total += length[node]
        return -np.exp2(-total/(self.trees*self.normalizer))


def nominate(ids: np.ndarray, risk: np.ndarray, alternate: np.ndarray, k: int) -> np.ndarray:
    """Retain risk head and fill the reserve from its risk-ordered remainder."""
    require(type(k) is int and k>=0 and ids.ndim==1 and ids.dtype.kind in 'iu'
            and ids.shape==risk.shape==alternate.shape and len(np.unique(ids))==len(ids)
            and np.isfinite(alternate).all(), 'Invalid nomination inputs')
    n = min(k,len(ids))
    slots = n//10
    order = b.rank(risk,len(ids))
    head, rest = order[:n-slots],order[n-slots:]
    extra = rest[b.rank(alternate[rest],slots)]
    return ids[np.concatenate((head,extra))]


class Challenger:
    def __init__(self, name: str):
        require(name in ('R30','IF42'), 'Unknown challenger')
        self.name = name
        self.risk = b.Scorer(BASE)
        self.alt = b.Scorer('R30') if name=='R30' else IsolationForest(**FOREST)

    def update(self, ids, x, y):
        require(not self.risk.fitted, 'Frozen policy requires delay 24')
        self.risk.update(ids,x,y)
        if self.name=='R30':
            self.alt.update(ids,x,y)
        else:
            self.alt.fit(x[y==0])

    def select(self, ids, x, k):
        alt = self.alt.score(x) if self.name=='R30' else -self.alt.score_samples(x)
        return nominate(ids,self.risk.score(x),alt,k)


def paired(positives, baseline, challenger) -> dict:
    f, left, right = map(set,(positives,baseline,challenger))
    require(len(left)==len(baseline)==len(right)==len(challenger), 'Unequal or duplicated reviews')
    parts = [f & left & right, f & (right-left), f & (left-right), f-(left|right)]
    shared,added,displaced,missed = map(len,parts)
    a,c = len(f & left),len(f & right)
    require(set.union(*parts)==f and sum(map(len,parts))==len(f)
            and shared+displaced==a and shared+added==c and added-displaced==c-a,
            'Fraud partition failed')
    return dict(positives=len(f),shared=shared,added=added,displaced=displaced,
                missed_both=missed,baseline_hits=a,challenger_hits=c,
                baseline_misses=len(f)-a,net=c-a)


def bands(values, cuts, y, selected):
    groups = np.searchsorted(cuts,values,side='right')
    for i in range(len(cuts)+1):
        mask = groups==i
        positives = int(y[mask].sum())
        missed = int(y[mask & ~selected].sum())
        yield dict(band=i,rows=int(mask.sum()),positives=positives,
                   reviewed=int(selected[mask].sum()),baseline_misses=missed,
                   small_group=positives<SMALL)


def main():
    folder = verify_parent()
    frame,info = acquire(ROOT/'data/creditcard.csv',offline=True)
    ev = Evaluator(frame)
    del frame
    run_id = uuid4().hex
    model = b.Scorer(BASE)
    # Define cutpoints from initial history before any evaluation.
    initial = b.Scorer(BASE)
    train = ev.train
    x = ev.x[train]
    initial.update(train,x,ev.y[train])
    cuts = dict(risk=np.quantile(initial.score(x),QUANTILES['risk']).tolist(),
                amount=np.quantile(x[:,-1],QUANTILES['amount']).tolist())
    del x,initial
    table, base = ev.run(model,K,delay=24)
    ref = pd.read_csv(folder/'exploratory.csv').set_index('config_id').loc[BASE]
    require(len(table)==24 and table.hits.sum()==ref.hits and table.reviews.sum()==ref.reviews
            and table.frauds.sum()==ref.positives, 'Baseline mismatch')
    rows = []
    for name in ('R30','IF42'):
        policy = Challenger(name)
        other, picks = ev.run(policy,K,delay=24)
        if name=='IF42':
            population = policy.alt.population
            require(population==EXPECTED['train_rows']-EXPECTED['train_positives'], 'Forest population')
        for h,ids in ev.windows:
            counts = paired(ids[ev.y[ids]==1],base[h],picks[h])
            require(counts['baseline_hits']==table.hits[h] and counts['challenger_hits']==other.hits[h]
                    and np.array_equal(base[h][:K-K//10],picks[h][:K-K//10]), 'Queue mismatch')
            rows.append(dict(run_id=run_id,hour=h,baseline=BASE,challenger=name,budget=K,
                             pool=len(ids),reviews=len(base[h]),**counts))
    ids = np.concatenate([ids for _,ids in ev.windows])
    selected = np.isin(ids,np.concatenate(base))
    summaries = []
    for key,values in [('risk',np.concatenate(model.scores)),('amount',ev.x[ids,-1])]:
        group = list(bands(values,cuts[key],ev.y[ids],selected))
        for field,total in [('rows',len(ids)),('positives',211),('reviewed',600),
                            ('baseline_misses',211-int(ref.hits))]:
            require(sum(r[field] for r in group)==total, 'Band reconciliation')
        summaries.extend(dict(run_id=run_id,baseline=BASE,budget=K,dimension=key,**r) for r in group)
    out = ROOT/'runs'/run_id
    out.mkdir()
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out/'paired_counts.csv',index=False)
    pd.DataFrame(summaries).to_csv(out/'miss_bands.csv',index=False)
    info.update(run_id=run_id,parent_run_ids=[PARENT],parent_manifest_sha256=digest(folder/'manifest.json'),
                created_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                machine=platform.machine(),numpy=np.__version__,pandas=pd.__version__,
                code_sha256={f:digest(ROOT/f) for f in ('blindspots.py','baselines.py','grid_v1.json',
                             'replay.py','experiment.py','provenance.py','requirements.lock')},
                config=dict(baseline=BASE,budget=K,delay=24,reserve='floor(K/10)',features=FEATURES,
                            linear='R30',forest=dict(**FOREST,depth=policy.alt.depth,training_rows=population,
                            population='day one Class 0',score='negative score_samples'),
                            quantiles=QUANTILES,day_one_cuts=cuts,small_below_positives=SMALL),
                outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(run_id,pairs.groupby('challenger').sum(numeric_only=True).to_string(),sep='\n')


if __name__=='__main__':
    main()
