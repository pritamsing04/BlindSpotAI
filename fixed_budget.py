"""Fixed-capacity comparisons. Original replay and its manifests remain unchanged."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import pandas as pd

import blindspots as bs
from blindspots import require, paired, FOREST, BASE
from provenance import acquire, digest, EXPECTED, SHA
from replay import ROOT, Evaluator, Ridge, validate_selection

PARENT = '12140c67d1a0414d85ccef27b7917450'
REFERENCE = 'c77c25e4806e4e3da3b8b37cf8c8d6d2'
POLICIES = ('risk','random','disagreement','anomaly','LR02')
KEYS = ['run_id','variant','policy','comparator','K']
COUNTS = ['available','reviews','positives','comparator_hits','hits','shared',
          'added','displaced','missed_both','net']


def verify():
    prior = bs.verify_parent()
    p = ROOT/'runs'/PARENT
    r = ROOT/'runs'/REFERENCE
    m = json.loads((p/'manifest.json').read_text())
    ref = json.loads((r/'data_manifest.json').read_text())
    for info, name in ((m,PARENT),(ref,REFERENCE)):
        require(info['run_id']==name and info['sha256']==SHA and info['counts']==EXPECTED, 'Lineage')
    require(m['parent_run_ids']==[bs.PARENT] and m['parent_manifest_sha256']==digest(prior/'manifest.json')
            and m['config']['baseline']==BASE and ref['mode']=='replay','Parent mismatch')
    for f,h in m['code_sha256'].items():
        require(digest(ROOT/f)==h,f)
    for f in ('paired_counts.csv','miss_bands.csv'):
        require(digest(p/f)==m['outputs'][f],f)
    for f in ('hourly.csv','summary.csv','audit.csv'):
        require(digest(r/f)==digest(ROOT/'results'/f)==ref['code_and_reference_sha256']['results/'+f],f)
    summary = pd.read_csv(r/'summary.csv').query("variant=='Original'").pivot(
        index='budget', columns='policy',values='hits')
    require(summary.loc[[10,25,50],['Risk','Disagreement']].values.tolist()
            ==[[130,130],[168,168],[177,180]], 'Reference gate')
    return pd.read_csv(r/'hourly.csv'), pd.read_csv(p/'paired_counts.csv')


def fraction(value):
    try:
        f = Decimal(str(value))
    except InvalidOperation as e:
        raise ValueError('Invalid reserve') from e
    require(f.is_finite() and 0<=f<=1,'Reserve must be in [0,1]')
    return f


def slots(k: int, n: int, f) -> tuple[int,int]:
    require(type(k) is int and k>=0,'K must be a nonnegative integer')
    a,b = fraction(f).as_integer_ratio()
    m = min(k,n)
    return m,m*a//b


def fill(order, m, reserve, nominations):
    """Use local indices. Ignore duplicates, head repeats and ineligible nominees."""
    keep = m-reserve
    result = list(order[:keep])
    seen = set(result)
    eligible = set(order[keep:])
    for source in (nominations,order[keep:]):
        for candidate in source:
            if len(result)==m:
                break
            if candidate in eligible and candidate not in seen:
                seen.add(candidate)
                result.append(candidate)
    require(len(result)==m,'Unfilled queue')
    return np.asarray(result,dtype=np.int64)


def allocate(ids, risk, k, f, policy, rng=None, alt=None):
    m,s = slots(k,len(ids),f)
    require(policy in POLICIES and len(risk)==len(ids),'Invalid policy or scores')
    order = bs.b.rank(risk,len(ids))
    if policy in ('risk','LR02'):
        s = 0
    rest = order[m-s:]
    nominations = []
    if s:
        if policy=='random':
            nominations = rng.choice(rest,s,replace=False)
        else:
            nominations = rest[bs.b.rank(alt[rest],s)]
    return validate_selection(ids[fill(order,m,s,nominations)],ids,m)


class Queue:
    def __init__(self, name, frozen, f, seed, forest):
        self.name, self.frozen, self.f = name, frozen, f
        self.rng = np.random.default_rng(seed)
        self.risk = bs.b.Scorer(BASE) if frozen else Ridge('Risk',seed)
        self.linear = bs.b.Scorer('R30') if frozen and name=='disagreement' else None
        self.forest = forest

    def update(self, ids, x, y):
        self.risk.update(ids,x,y)
        if self.linear:
            self.linear.update(ids,x,y)

    def select(self, ids, x, k):
        alt = None
        if self.frozen:
            risk = self.risk.score(x)
            if self.linear:
                alt = self.linear.score(x)
        else:
            z = self.risk.transform(x.copy())
            a,b = self.risk.gram,self.risk.rhs
            risk = z @ np.linalg.solve(a,b)
            if self.name=='disagreement':
                alt = z[:,:30] @ np.linalg.solve(a[:30,:30],b[:30])
        if self.name=='anomaly':
            alt = -self.forest.score_samples(x)
        return allocate(ids,risk,k,self.f,self.name,self.rng,alt)


def compare(ev, run_id, budgets, names, f, seed):
    rows = []
    forest = None
    if 'anomaly' in names and f:
        forest = bs.IsolationForest(**{**FOREST,'seed':seed})
        forest.fit(ev.x[ev.train[ev.y[ev.train]==0]])
    for k in budgets:
        selections = {}
        for variant,comparator in [('Original','risk'),('FrozenLR','LR02')]:
            if variant=='FrozenLR' and not set(names).intersection(('random','disagreement','anomaly')):
                continue
            for name in dict.fromkeys([comparator,*names]):
                if variant=='FrozenLR' and name=='risk':
                    continue
                frozen = variant=='FrozenLR' or name=='LR02'
                key = (frozen,name)
                if key not in selections:
                    if k==0:
                        picks = [np.empty(0,dtype=int) for _ in ev.windows]
                    else:
                        q = Queue(name,frozen,f,seed,forest)
                        if name=='anomaly' and not f:
                            q.name = 'LR02' if frozen else 'risk'
                        _,picks = ev.run(q,k,delay=24 if frozen else 1)
                    selections[key] = picks
                base = selections[(variant=='FrozenLR',comparator)]
                cumulative = 0
                for h,ids in ev.windows:
                    picked = validate_selection(selections[key][h],ids,min(k,len(ids)))
                    counts = paired(ids[ev.y[ids]==1],base[h],picked)
                    cumulative += counts['net']
                    rows.append(dict(run_id=run_id,variant=variant,policy=name,comparator=comparator,
                                     K=k,hour=h,available=len(ids),reviews=len(picked),
                                     comparator_hits=counts.pop('baseline_hits'),
                                     hits=counts.pop('challenger_hits'),cumulative_net=cumulative,**counts))
    return pd.DataFrame(rows)


def summarize(hourly):
    groups = hourly.groupby(KEYS,sort=False)
    total = groups[COUNTS].sum()
    require(groups.hour.apply(lambda s:list(s)==list(range(24))).all(),'Missing hours')
    require((total.net==total.hits-total.comparator_hits).all()
            and (total.net==total.added-total.displaced).all()
            and (total.net==groups.cumulative_net.last()).all(),'Cumulative mismatch')
    require((hourly.reviews==np.minimum(hourly.K,hourly.available)).all(),'Capacity')
    return total.reset_index()


def crosscheck(hourly, ref, prior, f, seed):
    if f!=Decimal('0.1') or seed!=42:
        return
    for row in hourly.itertuples():
        if row.variant=='Original' and row.policy in POLICIES[:3] and row.K in (10,25,50):
            label = dict(zip(POLICIES[:3],['Risk','Random audit','Disagreement']))[row.policy]
            match = ref[(ref.variant=='Original') & (ref.policy==label) &
                        (ref.budget==row.K) & (ref.hour==row.hour)]
            require(match[['hits','extra','lost']].values.tolist()==[[row.hits,row.added,row.displaced]],
                    'Original hourly mismatch')
        if row.variant=='FrozenLR' and row.K==25 and row.policy in ('disagreement','anomaly'):
            label = 'R30' if row.policy=='disagreement' else 'IF42'
            match = prior[(prior.challenger==label)&(prior.hour==row.hour)]
            cols = ['shared','added','displaced','missed_both']
            require(match[cols].values.tolist()==[[getattr(row,c) for c in cols]],'Phase 05 mismatch')


def chart(hourly):
    page = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
            '<title>Fixed-budget replay</title><style>body{font:16px system-ui;color:#183347;max-width:930px;margin:4% auto;padding:12px}svg{width:100%}figure{margin:12px 0}text{font:14px system-ui}</style>',
            '<h1>Cumulative change in fraud catches</h1><p>Each line shows added minus displaced cases after each evaluation hour. Zero means equal totals. Each panel has its own scale. Day two is exploratory.</p>']
    for (variant,k,comp),g in hourly.groupby(['variant','K','comparator'],sort=False):
        limit = max(1,int(g.cumulative_net.abs().max()))
        page.append(f'<h2>{variant} · {k} reviews/hour · versus {comp}</h2>')
        for name,t in g.groupby('policy',sort=False):
            if name==comp and len(t)!=len(g):
                continue
            values = [0,*t.cumulative_net.tolist()]
            points = ' '.join(f'{50+i*25},{95-v*75/limit}' for i,v in enumerate(values))
            color = '#096b63' if values[-1]>=0 else '#b4421e'
            page.append(f'<figure><figcaption><b>{name}</b> · final {values[-1]:+d}</figcaption>'
                        f'<svg viewBox="0 0 680 210" role="img"><title>Hourly cumulative change {values[1:]}</title>'
                        '<path d="M50 20H650 M50 170H650" stroke="#ccd6db"/><path d="M50 95H650" stroke="#475569"/>'
                        f'<text x="5" y="25">+{limit}</text><text x="5" y="99">0</text><text x="5" y="175">−{limit}</text>'
                        f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>'
                        +''.join(f'<text x="{50+i*25}" y="198" text-anchor="middle">{i} h</text>' for i in range(0,25,6))
                        +'</svg></figure>')
    return '\n'.join(page)+'</html>'


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--k','--K',type=int,nargs='+',default=[10,25,50])
    p.add_argument('--reserve-fraction',type=fraction,default=Decimal('0.1'))
    p.add_argument('--policy',choices=POLICIES,nargs='+',default=POLICIES)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',type=Path,default=ROOT/'runs',help='Parent directory for a new run ID')
    args = p.parse_args(argv)
    if args.seed<0 or min(args.k)<0 or len(set(args.k))!=len(args.k):
        p.error('Use unique nonnegative budgets and a nonnegative seed')
    return args


def main():
    args = parse()
    ref,prior = verify()
    data,info = acquire(ROOT/'data/creditcard.csv',offline=True)
    ev = Evaluator(data)
    del data
    run_id = uuid4().hex
    hourly = compare(ev,run_id,args.k,args.policy,args.reserve_fraction,args.seed)
    totals = summarize(hourly)
    crosscheck(hourly,ref,prior,args.reserve_fraction,args.seed)
    out = args.out/run_id
    out.mkdir(parents=True)
    hourly.to_csv(out/'hourly.csv',index=False)
    totals.to_csv(out/'totals.csv',index=False)
    (out/'cumulative.html').write_text(chart(hourly))
    info.update(run_id=run_id,parent_run_ids=[PARENT,REFERENCE],
                parent_hashes={i:digest(ROOT/'runs'/i/f) for i,f in
                               [(PARENT,'manifest.json'),(REFERENCE,'data_manifest.json')]},
                created_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                machine=platform.machine(),numpy=np.__version__,pandas=pd.__version__,
                config=dict(K=args.k,reserve_fraction=str(args.reserve_fraction),seed=args.seed,
                            policies=args.policy,forest={**FOREST,'seed':args.seed},
                            delay_hours={'ridge':1,'LR02':24},source='Original'),
                code_sha256={f:digest(ROOT/f) for f in ('fixed_budget.py','blindspots.py','baselines.py',
                    'replay.py','experiment.py','grid_v1.json','requirements.lock','provenance.py')},
                outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(run_id,totals[['variant','policy','K','hits','added','displaced','net']].to_string(index=False),sep='\n')


if __name__=='__main__':
    main()
