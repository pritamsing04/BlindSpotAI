"""Phase 07. Offline delayed reviews, day-one calibration and fixed controls."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import platform
from uuid import uuid4

import numpy as np
import pandas as pd

import fixed_budget as fb
from fixed_budget import ROOT, require, paired
from baselines import rank
from provenance import acquire, digest, EXPECTED, SHA
from replay import DAY, HOUR, Evaluator, Ridge, validate_selection

PARENT = 'f7e93bab01b4482bbf521cd3edbac6f9'
MODES = ('risk','fixed','adaptive','adaptive_frozen','fixed_frozen','probe_only')
DELAYS = (1,3,6,24)
BUDGETS = (10,25,50)


@dataclass(frozen=True)
class Rule:
    interval: int
    minimum: int
    threshold_pct: int


# Conservative first in a tie. Predeclared fallback if validation cannot test a gate.
GRID = tuple(Rule(*v) for v in product((3,2),(4,2),(20,10)))
FALLBACK = GRID[0]


def decision(rule: Rule, mode: str, hour: int, m: int, n: int, hits: int):
    require(mode in MODES and 0<=hits<=n, 'Invalid evidence or policy')
    s = m//10
    if not s:
        return 0, 'no_capacity'
    if mode=='risk':
        return 0, 'risk_only'
    if mode.startswith('fixed'):
        return s, 'fixed_reserve'
    if hour % rule.interval == 0:
        return s, 'probe'
    if mode=='probe_only':
        return 0, 'fixed_schedule'
    if n < rule.minimum:
        return 0, 'sparse'
    if hits*100 >= n*rule.threshold_pct:
        return s, 'yield_met'
    return 0, 'below_threshold'


def initialize(ev: Evaluator, ids: np.ndarray) -> Ridge:
    model = Ridge('Risk',42)
    model.update(ids,ev.x[ids],ev.y[ids])
    return model


class Allocation:
    """Receives only current predictors and previously reviewed, released labels."""
    def __init__(self, initial, mode, rule):
        self.model = deepcopy(initial)
        self.mode, self.rule = mode, rule
        self.exclusive = set()
        self.n = self.hits = self.version = 0
        self.trace = sha256()

    def release(self, ids, x, y):
        for i,label in zip(ids,y,strict=True):
            if i in self.exclusive:
                self.exclusive.remove(i)
                self.n += 1
                self.hits += int(label)
        if not self.mode.endswith('_frozen'):
            self.model.update(ids,x,y)
            self.version += 1

    def select(self, hour, ids, x, m):
        slots,reason = decision(self.rule,self.mode,hour,m,self.n,self.hits)
        z = self.model.transform(x)
        a,b = self.model.gram,self.model.rhs
        risk = z @ np.linalg.solve(a,b)
        linear = z[:,:30] @ np.linalg.solve(a[:30,:30],b[:30])
        self.trace.update(risk.tobytes())
        self.trace.update(linear.tobytes())
        full = ids[rank(risk,m)]
        picks = fb.allocate(ids,risk,m,'0.1' if slots else '0','disagreement',alt=linear)
        extra = set(picks)-set(full)
        require(len(extra)<=slots, 'Exclusive count exceeds reserve')
        self.exclusive.update(extra)
        return picks,dict(hour=hour,policy=self.mode,released_count=self.n,released_hits=self.hits,
                          yield_rate=self.hits/self.n if self.n else None,
                          reason=reason,slots=slots,exclusive=len(extra),model_version=self.version,
                          sparse=self.n<self.rule.minimum)


def simulate(ev, windows, initial, mode, rule, k, delay):
    """Same release-before-select clock as Phase 03, including empty hours."""
    require(type(k) is int and k>=0 and (delay is None or type(delay) is int and delay>=1),
            'Invalid capacity or delay')
    policy = Allocation(initial,mode,rule)
    pending,logs,selections = {},[],[]
    for h,ids in windows:
        due = pending.pop(h,None)
        if due is not None:
            policy.release(due.copy(),ev.x[due],ev.y[due])
        m = min(k,len(ids))
        raw,log = policy.select(h,ids.copy(),ev.x[ids],m)
        picks = validate_selection(raw,ids,m)
        if m and delay is not None:
            pending[h+delay] = picks
        selections.append(picks)
        logs.append(dict(**log,K=k,delay=delay))
    return logs,selections,policy.trace.digest()


def calibrate(day):
    require(day.Time.lt(DAY).all() and day.Time.is_monotonic_increasing, 'Day one only')
    ev = Evaluator(day)
    t = day.Time.to_numpy()
    records = []
    for begin,end in ((12,18),(18,24)):
        init = initialize(ev,np.flatnonzero(t<begin*HOUR))
        windows = [(h,np.flatnonzero((t>=(begin+h)*HOUR)&(t<(begin+h+1)*HOUR)))
                   for h in range(end-begin)]
        for i,rule in enumerate(GRID):
            logs,ids,_ = simulate(ev,windows,init,'adaptive',rule,25,1)
            joined = np.concatenate(ids)
            records.append(dict(candidate=i,**asdict(rule),start_hour=begin,end_hour=end,
                                reviews=len(joined),hits=int(ev.y[joined].sum()),
                                eligible_hours=sum(r['reason'] in ('yield_met','below_threshold') for r in logs),
                                enabled_hours=sum(r['reason']=='yield_met' for r in logs)))
    folds = pd.DataFrame(records)
    pooled = folds.groupby('candidate')[['hits','eligible_hours']].sum()
    valid = pooled[pooled.eligible_hours>0]
    if valid.empty:
        return FALLBACK,folds,'predeclared_sparse_fallback'
    return GRID[int(valid.hits.idxmax())],folds,'most_hits_then_grid_order'


def verify_parent():
    fb.verify()
    folder = ROOT/'runs'/PARENT
    m = json.loads((folder/'manifest.json').read_text())
    require(m['run_id']==PARENT and m['counts']==EXPECTED and m['sha256']==SHA
            and m['parent_run_ids']==[fb.PARENT,fb.REFERENCE]
            and m['config']['K']==list(BUDGETS) and m['config']['reserve_fraction']=='0.1'
            and m['config']['seed']==42,'Phase 06 lineage')
    for parent,name in [(fb.PARENT,'manifest.json'),(fb.REFERENCE,'data_manifest.json')]:
        require(digest(ROOT/'runs'/parent/name)==m['parent_hashes'][parent],name)
    for name in ('fixed_budget.py','blindspots.py','baselines.py','replay.py','experiment.py',
                 'grid_v1.json','requirements.lock','provenance.py'):
        require(digest(ROOT/name)==m['code_sha256'][name],name)
    for name in ('hourly.csv','totals.csv','cumulative.html'):
        require(digest(folder/name)==m['outputs'][name],name)
    ref = pd.read_csv(folder/'hourly.csv')
    require(len(ref)==648 and ref.run_id.eq(PARENT).all(),'Phase 06 hourly keys')
    pd.testing.assert_frame_equal(fb.summarize(ref),pd.read_csv(folder/'totals.csv'))
    return folder


def evaluate(ev, rule, run_id):
    init = initialize(ev,ev.train)
    logs,results = [],[]
    for k in BUDGETS:
        no_feedback = {mode:simulate(ev,ev.windows,init,mode,rule,k,None) for mode in MODES}
        for delay in DELAYS:
            match = f'{run_id}-k{k}-d{delay}'
            for mode in MODES:
                decisions,picks,trace = simulate(ev,ev.windows,init,mode,rule,k,delay)
                original,unchanged,initial_trace = no_feedback[mode]
                if mode=='risk':
                    base = picks
                if delay==24:
                    require(trace==initial_trace and all(d['model_version']==0 and
                            d['released_count']==0 for d in decisions),'Unexpected score update')
                    require(all(np.array_equal(l,r) for l,r in zip(picks,unchanged)),
                            'No-feedback picks differ')
                result_id = match+'-'+mode
                for h,ids in ev.windows:
                    keys = dict(run_id=run_id,match_id=match,result_id=result_id)
                    logs.append(dict(**keys,**decisions[h],
                                     changed_reviews=len(set(picks[h])-set(unchanged[h])),
                                     changed_slots=int(decisions[h]['slots']!=original[h]['slots'])))
                    pair = paired(ids[ev.y[ids]==1],base[h],picks[h])
                    results.append(dict(**keys,K=k,delay=delay,policy=mode,hour=h,
                                        available=len(ids),reviews=len(picks[h]),comparator='risk',**pair))
    return pd.DataFrame(logs),pd.DataFrame(results)


def summarize(logs,rows,folder):
    keys = ['run_id','match_id','result_id','K','delay','policy']
    counts = ['available','reviews','positives','baseline_hits','challenger_hits','shared',
              'added','displaced','missed_both','net']
    require(len(rows)==len(logs)==1728 and not rows.duplicated(['result_id','hour']).any()
            and rows.reviews.eq(np.minimum(rows.K,rows.available)).all(),'Review accounting')
    total = rows.groupby(keys,sort=False)[counts].sum()
    evidence = logs.groupby(keys,sort=False).agg(slots=('slots','sum'),exclusive=('exclusive','sum'),
        released_count=('released_count','last'),released_hits=('released_hits','last'),
        sparse_hours=('sparse','sum'),enabled_hours=('reason',lambda s:s.eq('yield_met').sum()),
        changed_reviews=('changed_reviews','sum'),changed_slots=('changed_slots','sum'),
        probes=('reason',lambda s:s.eq('probe').sum()))
    total = total.join(evidence).reset_index()
    require(len(total)==72 and total.positives.eq(211).all() and total.available.eq(140021).all()
            and total.reviews.eq(total.K*24).all(),'Unmatched totals')
    ref = pd.read_csv(folder/'hourly.csv')
    ref = ref[ref.variant=='Original']
    for p,name in [('risk','risk'),('fixed','disagreement')]:
        left = rows[(rows.delay==1)&(rows.policy==p)].rename(columns={'challenger_hits':'hits'})
        cols = ['K','hour','reviews','hits','added','displaced','net']
        def ordered(d):
            return d[cols].sort_values(['K','hour']).reset_index(drop=True)
        pd.testing.assert_frame_equal(ordered(left),ordered(ref[ref.policy==name]))
    return total


def main():
    folder = verify_parent()
    d,info = acquire(ROOT/'data/creditcard.csv',offline=True)
    rule,folds,selection = calibrate(d.iloc[:d.Time.searchsorted(DAY)])
    out = ROOT/'runs'/uuid4().hex
    out.mkdir()
    folds.to_csv(out/'validation.csv',index=False)
    path = out/'decision_config.json'
    cfg = dict(rule=asdict(rule),grid=list(map(asdict,GRID)),selection=selection,
               fallback=asdict(FALLBACK),sparse_action='risk except periodic probes starting at hour 0',
               tie_rule='first in grid among candidates with at least one eligible nonprobe hour',
               validation_budget=25,validation_delay=1,folds=[[12,18],[18,24]],reserve='floor(m/10)',
               frozen_utc=datetime.now(timezone.utc).isoformat(),seed=42)
    path.write_text(json.dumps(cfg,indent=2)+'\n')
    lock = digest(path)
    ev = Evaluator(d)
    del d
    logs,rows = evaluate(ev,rule,out.name)
    total = summarize(logs,rows,folder)
    require(lock==digest(path),'Rule changed')
    for name,data in [('decisions',logs),('hourly',rows),('totals',total)]:
        data.to_csv(out/(name+'.csv'),index=False,na_rep='NA')
    info.update(run_id=out.name,parent_run_ids=[PARENT],parent_manifest_sha256=digest(folder/'manifest.json'),
                created_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                machine=platform.machine(),numpy=np.__version__,pandas=pd.__version__,seed=42,
                config_sha256=lock,budgets=BUDGETS,delays=DELAYS,policies=MODES,
                no_feedback_score_parity=True,phase06_matched_hours=144,
                code_sha256={f:digest(ROOT/f) for f in ('adaptive.py','fixed_budget.py','blindspots.py',
                'baselines.py','experiment.py','replay.py','provenance.py','requirements.lock')},
                outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(out.name,rule,selection,sep='\n')
    print(total.pivot(index=['K','delay'],columns='policy',values='challenger_hits').to_string())
    print(total.query("policy=='adaptive'")[['K','delay','released_count','released_hits','enabled_hours','probes']].to_string(index=False))


if __name__=='__main__':
    main()
