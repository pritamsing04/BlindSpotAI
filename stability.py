"""Phase 08: matched policy counts, fixed-history omissions and random audit seeds."""
import json
import platform
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd

import adaptive as a
from fixed_budget import ROOT, require, Queue, fraction, REFERENCE
from provenance import acquire, digest, EXPECTED, SHA
from replay import Evaluator

PARENT = 'b520fe7967dc430baad4430907b7bece'
PLAN = json.loads((ROOT/'stability_plan.json').read_text())
JOIN = ['run_id','match_id','result_id','K','delay','policy','hour']
PAIRS = [('fixed','risk'),('adaptive','risk'),('adaptive','fixed'),
         ('adaptive','probe_only'),('adaptive_frozen','adaptive'),
         ('fixed_frozen','fixed'),('fixed_frozen','risk'),
         ('adaptive_frozen','risk'),('probe_only','risk')]


def validate(frame):
    """Verify all keys before comparing any two policy traces."""
    require(not frame.empty and not frame.duplicated(['result_id','hour']).any(),'Duplicate or empty')
    for key,g in frame.groupby('result_id',dropna=False):
        require(sorted(g.hour.tolist())==list(range(24)),'Missing or repeated hour')
        for field in ('run_id','match_id','variant','K','delay','policy'):
            require(g[field].nunique()==1,'Inconsistent '+field)
        r = g.iloc[0]
        expected = f'{r.run_id}-k{r.K}-d{r.delay}'
        if r.variant!='Original':
            expected += '-'+r.variant
        require(r.match_id==expected and key==expected+'-'+r.policy,'Mismatched IDs')
    require(frame.reviews.eq(np.minimum(frame.K,frame.available)).all(),'Review capacity')
    require(frame.hits.between(0,frame[['reviews','positives']].min(axis=1)).all()
            and frame.positives.between(0,frame.available).all(),'Invalid counts')


def paired_hours(left,right):
    for g in (left,right):
        validate(g)
        require(g.result_id.nunique()==1,'Multiple results')
    l,r = [g.sort_values('hour').reset_index(drop=True) for g in (left,right)]
    keys = ['run_id','match_id','variant','K','delay','hour','available','positives','reviews']
    require(l[keys].equals(r[keys]),'Unmatched populations or settings')
    return l.hits.to_numpy()-r.hits.to_numpy()


def sensitivity(delta):
    d = np.asarray(delta)
    require(d.shape==(24,),'Expected 24 hourly differences')
    net = int(d.sum())
    result = dict(net=net,wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()))
    for i,(lo,hi) in enumerate(PLAN['blocks']):
        contribution = int(d[lo:hi].sum())
        result[f'block_{i}'] = contribution
        result[f'omit_{i}'] = net-contribution
    return result


def load_parent():
    prior = a.verify_parent()
    folder = ROOT/'runs'/PARENT
    m = json.loads((folder/'manifest.json').read_text())
    require(m['run_id']==PARENT and m['parent_run_ids']==[a.PARENT]
            and m['parent_manifest_sha256']==digest(prior/'manifest.json')
            and m['sha256']==SHA and m['counts']==EXPECTED and m['seed']==42
            and m['budgets']==list(a.BUDGETS) and m['delays']==list(a.DELAYS)
            and m['policies']==list(a.MODES),'Parent lineage')
    for f,h in m['code_sha256'].items():
        require(digest(ROOT/f)==h,f)
    for f in ('hourly.csv','decisions.csv','validation.csv','totals.csv','decision_config.json'):
        require(digest(folder/f)==m['outputs'][f],f)
    require(m['config_sha256']==digest(folder/'decision_config.json'),'Decision configuration')
    logs,rows = [pd.read_csv(folder/f) for f in ('decisions.csv','hourly.csv')]
    require(len(logs)==len(rows)==1728 and rows.run_id.eq(PARENT).all(),'Parent rows')
    merged = rows.merge(logs,on=JOIN,validate='one_to_one')
    require(len(merged)==len(rows),'Unmatched decisions')
    merged = merged.assign(variant='Original',hits=merged.challenger_hits)
    validate(merged)
    for _,g in merged.groupby('result_id'):
        g = g.sort_values('hour')
        require(g.released_count.eq(g.exclusive.cumsum().shift(int(g.delay.iloc[0]),fill_value=0)).all(),
                'Premature feedback')
    pd.testing.assert_frame_equal(a.summarize(logs,rows,prior),pd.read_csv(folder/'totals.csv'))
    return merged


def reference_frames():
    ref = pd.read_csv(ROOT/'results/hourly.csv')
    for variant,delay in [('Original',1),('Distinct',1),('Frozen',24)]:
        for k in a.BUDGETS:
            part = ref[(ref.variant==variant)&(ref.budget==k)&ref.policy.isin(['Disagreement','Risk'])].copy()
            part = part.rename(columns={'pool':'available','frauds':'positives','budget':'K'})
            part['policy'] = part.policy.map({'Disagreement':'fixed','Risk':'risk'})
            mid = f'{REFERENCE}-k{k}-d{delay}'+('' if variant=='Original' else '-'+variant)
            part = part.assign(run_id=REFERENCE,match_id=mid,delay=delay,result_id=mid+'-'+part.policy)
            validate(part)
            yield part


def compare(frame):
    summaries, hourly = [],[]
    def add(g,challenger,base):
        l,r = [g[g.policy==p].sort_values('hour') for p in (challenger,base)]
        delta = paired_hours(l,r)
        h = l.iloc[0]
        name = f'{h.variant}-k{h.K}-d{h.delay}-{challenger}-vs-{base}'
        meta = dict(comparison_id=name,role='primary' if name==PLAN['primary'] else 'secondary',
                    variant=h.variant,K=h.K,delay=h.delay,challenger=challenger,baseline=base,
                    challenger_id=h.result_id,baseline_id=r.iloc[0].result_id)
        summaries.append(dict(**meta,available=l.available.sum(),positives=l.positives.sum(),
                              reviews=l.reviews.sum(),challenger_hits=l.hits.sum(),
                              baseline_hits=r.hits.sum(),**sensitivity(delta)))
        hourly.extend(dict(comparison_id=name,hour=i,challenger_hits=int(x),baseline_hits=int(y),
                           delta=int(x-y)) for i,(x,y) in enumerate(zip(l.hits,r.hits)))
    for _,g in frame.groupby('match_id'):
        require(set(g.policy)==set(a.MODES),'Missing policy')
        for pair in PAIRS:
            add(g,*pair)
    for ref in reference_frames():
        row = ref.iloc[0]
        if row.variant!='Distinct':
            target = frame[(frame.K==row.K)&(frame.delay==row.delay)&frame.policy.isin(['fixed','risk'])]
            cols = ['policy','hour','available','positives','reviews','hits']
            def ordered(x):
                return x[cols].sort_values(['policy','hour']).reset_index(drop=True)
            pd.testing.assert_frame_equal(ordered(ref),ordered(target))
        if row.variant!='Original':
            add(ref,'fixed','risk')
    summary = pd.DataFrame(summaries)
    require(summary.comparison_id.is_unique and summary.role.eq('primary').sum()==1,'Comparison IDs')
    return summary,pd.DataFrame(hourly)


def random_audit(ev,frame):
    records = []
    for k in a.BUDGETS:
        control = frame[(frame.policy=='risk')&(frame.K==k)&(frame.delay==1)].sort_values('hour')
        for seed in PLAN['seeds']:
            policy = Queue('random',False,fraction(PLAN['reserve_fraction']),seed,None)
            h,_ = ev.run(policy,k,delay=1)
            require(np.array_equal(h[['hour','pool','frauds','reviews']].values,
                                   control[['hour','available','positives','reviews']].values),
                    'Unmatched random hours')
            hit = int(h.hits.sum())
            records.append(dict(variant='Original',K=k,delay=1,seed=seed,
                                baseline_id=control.iloc[0].result_id,reviews=int(h.reviews.sum()),
                                positives=int(h.frauds.sum()),hits=hit,net=hit-int(control.hits.sum())))
    return pd.DataFrame(records)


def spread(records):
    out = []
    for k,g in records.groupby('K'):
        require(len(g)>=30 and g.seed.is_unique and sorted(g.seed)==PLAN['seeds'],'Incomplete seed set')
        x = g.hits
        out.append(dict(K=k,seeds=len(x),mean=x.mean(),sample_sd=x.std(ddof=1),
                        median=x.median(),p05=x.quantile(.05),p95=x.quantile(.95),
                        minimum=x.min(),maximum=x.max(),source='policy randomness only'))
    return pd.DataFrame(out)


def main():
    frame = load_parent()
    results, hourly = compare(frame)
    d,info = acquire(ROOT/'data/creditcard.csv',offline=True)
    ev = Evaluator(d)
    del d
    seeds = random_audit(ev,frame)
    stats = spread(seeds)
    evidence = frame.groupby(['match_id','policy'],sort=False).agg(
        released=('released_count','max'),hits_released=('released_hits','max'),
        sparse_hours=('sparse','sum'),enabled=('reason',lambda x:x.eq('yield_met').sum())).reset_index()
    out = ROOT/'runs'/uuid4().hex
    out.mkdir()
    for name,df in [('stability',results),('paired_hours',hourly),('seed_totals',seeds),
                    ('policy_spread',stats),('feedback',evidence)]:
        df.to_csv(out/(name+'.csv'),index=False)
    info.update(run_id=out.name,created_utc=datetime.now(timezone.utc).isoformat(),
                parent_run_ids=[PARENT,REFERENCE],parent_hashes={
                PARENT:digest(ROOT/'runs'/PARENT/'manifest.json'),
                REFERENCE:digest(ROOT/'runs'/REFERENCE/'data_manifest.json')},
                python=platform.python_version(),machine=platform.machine(),numpy=np.__version__,
                pandas=pd.__version__,plan=PLAN,code_sha256={f:digest(ROOT/f) for f in
                ('stability.py','stability_plan.json','adaptive.py','fixed_budget.py','replay.py',
                 'experiment.py','provenance.py','requirements.lock')},
                outputs={f.name:digest(f) for f in out.iterdir()})
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(out.name,stats.to_string(index=False),sep='\n')


if __name__=='__main__':
    main()
