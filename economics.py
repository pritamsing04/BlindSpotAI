"""Observed fraud exposure and hypothetical fixed-budget review economics."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
import json
import platform
from uuid import uuid4

import numpy as np
import pandas as pd

import adaptive as a
import fixed_budget as fb
import stability as s
from provenance import acquire, digest, EXPECTED, SHA
from replay import Evaluator, ROOT, validate_selection

PARENT = 'e2b704721e994a49851e665727ddb57b'
UNIT = 'source_amount'
D = Decimal


def number(value):
    try:
        v = D(str(value))
    except InvalidOperation as exc:
        raise ValueError('Missing or malformed amount') from exc
    fb.require(v.is_finite() and v>=0 and len(v.as_tuple().digits)<=24
               and -24<=v.as_tuple().exponent<=24,'Invalid amount or precision')
    return v


def recovery(value):
    v = number(value)
    fb.require(v<=1,'Recovery must be in [0,1]')
    return v


@dataclass(frozen=True)
class Exposure:
    reviews: int
    total: Decimal
    flagged: Decimal
    unit: str = UNIT


def calculate(exposure: Exposure, cost, rate, unit=UNIT) -> dict:
    """Only aggregate amounts and review counts cross this boundary."""
    fb.require(exposure.unit==unit==UNIT,'Inconsistent units')
    n = exposure.reviews
    total,flagged = number(exposure.total),number(exposure.flagged)
    fb.require(type(n) is int and 0<=n<=10**12 and flagged<=total
               and (n>0 or flagged==0),'Invalid exposure')
    c,r = number(cost),recovery(rate)
    with localcontext() as ctx:
        ctx.prec = 128
        expense = n*c
        gross = flagged*r
        return dict(total_exposure=total,flagged_exposure=flagged,missed_exposure=total-flagged,
                    assumed_cost=c,assumed_recovery=r,review_expense=expense,
                    modeled_recovery=gross,modeled_value=gross-expense,
                    break_even_recovery=expense/flagged if flagged and expense<=flagged else None)


def compare(left: Exposure, right: Exposure, cost, rate, unit=UNIT):
    fb.require(left.reviews==right.reviews and left.total==right.total and left.unit==right.unit,
               'Unequal capacity, population or units')
    result = calculate(left,cost,rate,unit)
    base = calculate(right,cost,rate,unit)
    with localcontext() as ctx:
        ctx.prec = 128
        delta = result['modeled_value']-base['modeled_value']
        fb.require(delta==recovery(rate)*(result['flagged_exposure']-base['flagged_exposure']),
                   'Cost cancellation failure')
        return dict(**result,baseline_flagged=base['flagged_exposure'],
                    baseline_missed=base['missed_exposure'],baseline_value=base['modeled_value'],
                    baseline_break_even=base['break_even_recovery'],difference=delta)


def verify():
    folder = ROOT/'runs'/PARENT
    m = json.loads((folder/'manifest.json').read_text())
    fb.require(m['run_id']==PARENT and m['sha256']==SHA and m['counts']==EXPECTED
               and m['parent_run_ids']==[s.PARENT,fb.REFERENCE] and m['plan']==s.PLAN,'Phase 08 lineage')
    for key,f in [(s.PARENT,'manifest.json'),(fb.REFERENCE,'data_manifest.json')]:
        fb.require(m['parent_hashes'][key]==digest(ROOT/'runs'/key/f),'Parent checksum')
    for name,h in m['code_sha256'].items():
        fb.require(digest(ROOT/name)==h,name)
    for f in ('stability.csv','paired_hours.csv','feedback.csv','seed_totals.csv','policy_spread.csv'):
        fb.require(m['outputs'][f]==digest(folder/f),f)
    frame = s.load_parent()
    comparisons,hours = s.compare(frame)
    pd.testing.assert_frame_equal(comparisons,pd.read_csv(folder/'stability.csv'))
    pd.testing.assert_frame_equal(hours,pd.read_csv(folder/'paired_hours.csv'))
    return frame,comparisons


def measure(ev, selections, k, expected):
    """Match hours before summing labeled exposures. Positions remain local."""
    expected = expected.sort_values('hour')
    fb.require(expected.hour.tolist()==list(range(24)) and len(selections)==24,'Invalid hour keys')
    total = flagged = D(0)
    for (h,ids),picks,row in zip(ev.windows,selections,expected.itertuples(),strict=True):
        picked = validate_selection(picks,ids,min(k,len(ids)))
        fraud = ids[ev.y[ids]==1]
        reviewed = fraud[np.isin(fraud,picked)]
        fb.require((row.hour,row.available,row.reviews,row.positives,row.hits)==
                   (h,len(ids),len(picked),len(fraud),len(reviewed)), 'Hourly replay mismatch')
        total += sum(map(number,ev.x[fraud,-1]),D(0))
        flagged += sum(map(number,ev.x[reviewed,-1]),D(0))
    return Exposure(int(expected.reviews.sum()),total,flagged)


def replay_all(d,frame,comparisons):
    fb.require(d.Amount.notna().all() and np.isfinite(d.Amount).all() and d.Amount.ge(0).all()
               and fb.bs.FEATURES[-1]=='Amount','Missing or invalid source Amount')
    rule = a.Rule(**json.loads((ROOT/'runs'/s.PARENT/'decision_config.json').read_text())['rule'])
    values = {}
    ev = Evaluator(d)
    initial = a.initialize(ev,ev.train)
    for key,g in frame.groupby('result_id'):
        first = g.iloc[0]
        logs,picks,_ = a.simulate(ev,ev.windows,initial,first.policy,rule,int(first.K),int(first.delay))
        actual = pd.DataFrame(logs)
        expected = g.sort_values('hour')[actual.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual.astype({'yield_rate':float}),expected,check_dtype=False)
        values[key] = measure(ev,picks,int(first.K),g)
    for ref in s.reference_frames():
        first = ref.iloc[0]
        if first.variant!='Frozen':
            continue
        for key,g in ref.groupby('result_id'):
            orig = f'{s.PARENT}-k{first.K}-d24-'+g.iloc[0].policy
            mode = 'disagreement' if g.iloc[0].policy=='fixed' else 'risk'
            _,picks = ev.run(fb.Queue(mode,False,fb.fraction('0.1'),42,None),int(first.K),24)
            values[key] = measure(ev,picks,int(first.K),g)
            fb.require(values[key]==values[orig],'Frozen exposure mismatch')
    pairs = comparisons.to_dict('records')
    # Include the non-adaptive Phase 06 policies, preserving each comparator.
    prior = pd.read_csv(ROOT/'runs'/a.PARENT/'hourly.csv')
    forest = fb.bs.IsolationForest(**fb.FOREST)
    forest.fit(ev.x[ev.train[ev.y[ev.train]==0]])
    for (variant,k),group in prior.groupby(['variant','K']):
        base = 'risk' if variant=='Original' else 'LR02'
        prefix = f'{a.PARENT}-{variant}-k{k}-'
        for policy,g in group.groupby('policy'):
            frozen = variant=='FrozenLR' or policy=='LR02'
            delay = 24 if frozen else 1
            q = fb.Queue(policy,frozen,fb.fraction('0.1'),42,forest)
            _,picks = ev.run(q,int(k),delay)
            values[prefix+policy] = measure(ev,picks,int(k),g)
            if policy!=base:
                pairs.append(dict(comparison_id=f'P06-{variant}-k{k}-{policy}-vs-{base}',
                    role='secondary',variant=variant,K=k,delay=delay,challenger=policy,baseline=base,
                    challenger_id=prefix+policy,baseline_id=prefix+base,
                    baseline_hits=int(g.comparator_hits.sum()),challenger_hits=int(g.hits.sum()),
                    positives=int(g.positives.sum()),available=int(g.available.sum()),
                    reviews=int(g.reviews.sum()),net=int(g.net.sum())))
    del ev,initial,forest
    distinct = Evaluator(d.drop_duplicates())
    for ref in s.reference_frames():
        if ref.iloc[0].variant!='Distinct':
            continue
        for key,g in ref.groupby('result_id'):
            k = int(g.iloc[0].K)
            mode = 'disagreement' if g.iloc[0].policy=='fixed' else 'risk'
            _,picks = distinct.run(fb.Queue(mode,False,fb.fraction('0.1'),42,None),k,1)
            values[key] = measure(distinct,picks,k,g)
    return pairs,values


def scenarios(costs,rates):
    return [dict(scenario_id=f'S{i:03}',assumed_cost=c,assumed_recovery=r,unit=UNIT)
            for i,(c,r) in enumerate(((c,r) for c in dict.fromkeys(costs)
                                      for r in dict.fromkeys(rates)),1)]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cost-per-review','--cost',type=number,nargs='+',default=list(map(D,['0','1','2'])))
    p.add_argument('--recoverable-fraction','--recovery',type=recovery,nargs='+',
                   default=list(map(D,['0','0.25','0.5','1'])))
    p.add_argument('--unit',choices=[UNIT],default=UNIT)
    return p.parse_args(argv)


def main():
    args = parse()
    frame,comps = verify()
    data,info = acquire(ROOT/'data/creditcard.csv',offline=True)
    pairs,values = replay_all(data,frame,comps)
    assumptions = scenarios(args.cost_per_review,args.recoverable_fraction)
    run_id = uuid4().hex
    rows = []
    for p in pairs:
        left,right = values[p['challenger_id']],values[p['baseline_id']]
        fb.require(left.reviews==p['reviews'],'Review count mismatch')
        for sc in assumptions:
            metrics = compare(left,right,sc['assumed_cost'],sc['assumed_recovery'],args.unit)
            rows.append(dict(run_id=run_id,comparison_id=p['comparison_id'],role=p['role'],
                    variant=p['variant'],K=p['K'],policy=p['challenger'],baseline=p['baseline'],
                    result_id=p['challenger_id'],baseline_id=p['baseline_id'],delay=p['delay'],
                    baseline_delay=1 if p['comparison_id'].startswith('P06-Original') else p['delay'],
                    scenario_id=sc['scenario_id'],unit=UNIT,available=p['available'],reviews=p['reviews'],
                    positives=p['positives'],hits=p['challenger_hits'],baseline_hits=p['baseline_hits'],
                    **metrics))
    table = pd.DataFrame(rows)
    fb.require(not table.duplicated(['run_id','comparison_id','scenario_id']).any(),'Duplicate keys')
    out = ROOT/'runs'/run_id
    out.mkdir()
    table.to_csv(out/'economics.csv',index=False)
    pd.DataFrame(assumptions).to_csv(out/'assumptions.csv',index=False)
    parents = [a.PARENT,s.PARENT,PARENT]
    info.update(run_id=run_id,parent_run_ids=parents,
                parent_hashes={p:digest(ROOT/'runs'/p/'manifest.json') for p in parents},
                created_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
                machine=platform.machine(),numpy=np.__version__,pandas=pd.__version__,seed=42,
                config=dict(unit=UNIT,costs=list(map(str,args.cost_per_review)),
                            rates=list(map(str,args.recoverable_fraction)),precision=128),
                code_sha256={f:digest(ROOT/f) for f in ('economics.py','stability.py','adaptive.py',
                'fixed_budget.py','blindspots.py','baselines.py','experiment.py','replay.py',
                'provenance.py','requirements.lock')},outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(run_id,len(table),len(pairs))
    print(table[table.role=='primary'][['scenario_id','flagged_exposure','baseline_flagged',
          'total_exposure','modeled_value','difference']].to_string(index=False))


if __name__=='__main__':
    main()
