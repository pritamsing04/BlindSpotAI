"""Aggregate-only investigation reports. No fitting, replay or row access."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal as D
import http.client
import json
import platform
import re
from uuid import uuid4

import numpy as np
import pandas as pd

import economics as ec
from fixed_budget import ROOT, require, REFERENCE
from provenance import digest
from stability import sensitivity

P9 = 'd386c18c1eba4ea1a8a9bf04519f4d4b'
P8, P7, P6 = ec.PARENT, ec.s.PARENT, ec.a.PARENT
PIN = 'c0b0ddaa9fe380ad5a74a830e8d466523cc42bccb81b067f67bf102113def7fc'
DEFAULT = 'Original-k50-d1-fixed-vs-risk'
COUNTS = ('available','positives','reviews','hits','baseline_hits','added','displaced','net')


def one(df, **key):
    mask = pd.Series(True,index=df.index)
    for name,value in key.items():
        mask &= df[name].eq(value)
    require(mask.sum()==1, f'Expected a unique row for {key}')
    return df.loc[mask].iloc[0].to_dict()


def check_counts(r):
    require(all(type(r.get(k)) is int for k in COUNTS),'Non-integer or missing count')
    n,p,m,h,b,a,d,net = (r[k] for k in COUNTS)
    require(0<=p<=n and 0<=m<=n and 0<=h<=min(m,p) and 0<=b<=min(m,p)
            and max(m-h,m-b)<=n-p and 0<=a<=h and 0<=d<=b
            and net==h-b==a-d and b+a<=p and max(a,d)<=n-m,'Contradictory counts')


def aggregate(df,k):
    require(sorted(df.hour.tolist())==list(range(24)), 'Missing or duplicate hour')
    df = df.sort_values('hour')
    for r in df.to_dict('records'):
        check_counts(r)
        require(r['reviews']==min(k,r['available']), 'Capacity mismatch')
        if 'shared' in r:
            require(r['shared']==r['hits']-r['added'] and
                    r['missed_both']==r['positives']-r['baseline_hits']-r['added'],'Partition')
    result = {c:int(df[c].sum()) for c in COUNTS}
    check_counts(result)
    result.update(sensitivity((df.hits-df.baseline_hits).to_numpy()))
    return result


def sources():
    folder = ROOT/'runs'/P9
    require(digest(folder/'manifest.json')==PIN,'Phase 09 manifest mismatch')
    m = json.loads((folder/'manifest.json').read_text())
    require(m['run_id']==P9 and m['parent_run_ids']==[P6,P7,P8],'Phase 09 lineage')
    for parent in (P6,P7,P8):
        require(digest(ROOT/'runs'/parent/'manifest.json')==m['parent_hashes'][parent],parent)
    for f,h in m['outputs'].items():
        require(digest(folder/f)==h,f)
    frame,comparisons = ec.verify()
    return frame,comparisons,pd.read_csv(ROOT/'runs'/P6/'hourly.csv')


def evidence(data,cid):
    frame,comparisons,prior = data
    if cid.startswith('P06-'):
        candidates = prior[prior.policy!=prior.comparator].copy()
        names = ('P06-'+candidates.variant+'-k'+candidates.K.astype(str)+'-'
                 +candidates.policy+'-vs-'+candidates.comparator)
        df = candidates[names==cid].rename(columns={'comparator_hits':'baseline_hits'})
        require(len(df)==24,'Unknown Phase 06 comparison')
        first = df.iloc[0]
        v,k,policy,base = first.variant,int(first.K),first.policy,first.comparator
        delay = 24 if v=='FrozenLR' or policy=='LR02' else 1
        key = dict(variant=v,K=k,policy=policy,comparator=base)
        source = P6
        prefix = f'{P6}-{v}-k{k}-'
        left,right = prefix+policy,prefix+base
        ref = one(pd.read_csv(ROOT/'runs'/P6/'totals.csv'),**key)
        stats = aggregate(df,k)
        require(all(ref['comparator_hits' if c=='baseline_hits' else c]==stats[c] for c in COUNTS),
                'Phase 06 totals conflict')
        stability_source = None
    else:
        ref = one(comparisons,comparison_id=cid)
        v,k,policy,base,delay = (ref[c] for c in ('variant','K','challenger','baseline','delay'))
        require(base=='risk','No paired additions/displacements for this comparator')
        left,right = ref['challenger_id'],ref['baseline_id']
        if v=='Original':
            source = P7
            key = dict(result_id=left)
            df = frame[frame.result_id==left]
            require(df.comparator.eq(base).all(),'Wrong comparator')
        else:
            source = REFERENCE
            key = dict(variant=v,budget=k,policy='Disagreement')
            raw = pd.read_csv(ROOT/'runs'/source/'hourly.csv')
            df = raw[(raw.variant==v)&(raw.budget==k)&(raw.policy=='Disagreement')].rename(
                columns={'pool':'available','frauds':'positives','extra':'added','lost':'displaced'})
            df = df.assign(net=df.added-df.displaced)
            df = df.assign(baseline_hits=df.hits-df.net)
        stats = aggregate(df,k)
        require(all(ref['challenger_hits' if c=='hits' else c]==val for c,val in stats.items() if c not in ('added','displaced')),
                'Stability and paired counts conflict')
        stability_source = dict(run_id=P8,table='stability.csv',key=dict(comparison_id=cid))
    return dict(run_id=source,comparison_id=cid,variant=v,K=k,delay=delay,policy=policy,
                baseline=base,result_id=left,baseline_id=right,**stats,
                source=dict(run_id=source,table='hourly.csv',key=key,hours=[0,23]),
                stability_source=stability_source)


def scenario(r,sid):
    folder = ROOT/'runs'/P9
    def read(name):
        return pd.read_csv(folder/name,dtype=str,keep_default_na=False)
    key = dict(run_id=P9,comparison_id=r['comparison_id'],scenario_id=sid)
    row = one(read('economics.csv'),**key)
    assumptions = one(read('assumptions.csv'),scenario_id=sid)
    require(all(row[c]==val for c,val in assumptions.items()),'Assumptions mismatch')
    for c in ('variant','K','policy','baseline','result_id','baseline_id','delay','available',
              'positives','hits','baseline_hits','reviews'):
        require(row[c]==str(r[c]),'Scenario mismatch '+c)
    base_delay = 1 if r['run_id']==P6 and r['variant']=='Original' else r['delay']
    require(int(row['baseline_delay'])==base_delay,'Baseline delay mismatch')
    def exposure(c):
        return ec.Exposure(r['reviews'],D(row['total_exposure']),D(row[c]),row['unit'])
    expected = ec.compare(exposure('flagged_exposure'),exposure('baseline_flagged'),
                          row['assumed_cost'],row['assumed_recovery'],row['unit'])
    for c,val in expected.items():
        require((row[c]=='' if val is None else D(row[c])==val),'Economics conflict '+c)
    return dict(source=dict(run_id=P9,table='economics.csv',key=key),
                assumptions_source=dict(run_id=P9,table='assumptions.csv',key=dict(scenario_id=sid)),
                **assumptions,**{c:row[c] for c in ('flagged_exposure','baseline_flagged','difference')})


def packet(data,cid,sid=None):
    r = evidence(data,cid)
    k = r['K']
    if r['policy'] in ('fixed','disagreement') and r['baseline']=='risk':
        frozen = evidence(data,f'Frozen-k{k}-d24-fixed-vs-risk')
    elif r['run_id']==P7:
        frozen = evidence(data,f"Original-k{k}-d24-{r['policy']}-vs-risk")
    else:
        frozen = None
    result = dict(primary=r,frozen=frozen,
                  frozen_status='unavailable' if not frozen else
                  'different population' if r['variant']=='Distinct' else
                  'already frozen' if r['delay']==24 else 'verified',
                  feature_contributions='Unavailable. No aggregate explainer output in the verified inputs.')
    if cid==DEFAULT:
        result['distinct'] = evidence(data,'Distinct-k50-d1-fixed-vs-risk')
    if sid is not None:
        result['scenario'] = scenario(r,sid)
    return result


def unique_json(pairs):
    obj = dict(pairs)
    require(len(obj)==len(pairs),'Duplicate JSON fields')
    return obj


def local_choice(model,options):
    conn = http.client.HTTPConnection('127.0.0.1',11434,timeout=5)
    try:
        prompt = 'Return exactly one of these JSON objects. Prefer the direct finding. '+json.dumps(options)
        conn.request('POST','/api/generate',json.dumps(dict(model=model,prompt=prompt,
                     format='json',stream=False,options=dict(seed=42,temperature=0,num_predict=80))),
                     {'Content-Type':'application/json'})
        res = conn.getresponse()
        require(res.status==200,'Model unavailable')
        body = json.loads(res.read(16385),object_pairs_hook=unique_json)
        require(body['done'] is True,'Incomplete response')
        return json.loads(body['response'],object_pairs_hook=unique_json)
    finally:
        conn.close()


def select_sentence(r,model=None):
    outcome = 'win' if r['net']>0 else 'loss' if r['net']<0 else 'tie'
    options = [dict(sentence_id=outcome+'_'+style,evidence_keys=['primary.hits','primary.baseline_hits','primary.net'])
               for style in ('direct','counts')]
    if model:
        try:
            choice = local_choice(model,options)
            require(choice in options,'Unapproved response')
            return choice,'local'
        except (OSError,http.client.HTTPException,KeyError,ValueError,TypeError,RecursionError):
            return options[0],'fallback'
    return options[0],'template'


def ranking(r):
    p = r['policy']
    head = 'frozen logistic regression' if r['baseline']=='LR02' else 'quadratic ridge'
    if p=='LR02':
        return 'Frozen logistic regression ranks the full hour. The reference ridge updates with released reviews.'
    alt = {'random':'random sampling without replacement','anomaly':'Isolation Forest anomaly scores'}.get(
        p,'linear ridge scores')
    rule = 'Fixed reserve slots' if p in ('fixed','fixed_frozen','random','anomaly','disagreement') else (
        'Scheduled probes' if p=='probe_only' else 'Scheduled probes and a released-yield rule')
    frozen = ' Challenger scores stay frozen.' if p.endswith('_frozen') or r['delay']==24 else ''
    return f'The baseline ranks by {head}. {rule} use {alt} to select from the remaining pool.'+frozen


def render(p,choice):
    r = p['primary']
    check_counts(r)
    net = r['net']
    direction = f'{abs(net)} more' if net>0 else f'{abs(net)} fewer'
    finding = (f"The challenger caught {direction} fraud cases than the baseline" if net else
               'Both queues caught the same number of fraud cases')
    if choice['sentence_id'].endswith('_counts'):
        finding = f"Challenger minus baseline was {net:+d} fraud cases"
    label = {'fixed':'Fixed disagreement','risk':'Risk ranking','fixed_frozen':'Frozen disagreement',
             'adaptive':'Adaptive reserve','adaptive_frozen':'Adaptive with frozen scores',
             'probe_only':'Scheduled probes','random':'Random reserve','LR02':'Frozen logistic regression',
             'anomaly':'Anomaly reserve','disagreement':'Linear disagreement'}
    text = ['# Fraud review investigation',f"**{label[r['policy']]} vs {label[r['baseline']]} · {r['variant']} · {r['K']} reviews/hour** [A]",
            f"{finding}. Each queue reviewed {r['reviews']:,} transactions. Of {r['positives']} labeled frauds, "
            f"the challenger caught {r['hits']} and the baseline caught {r['baseline_hits']}. "
            f"The challenger added {r['added']} catches and displaced {r['displaced']}. [A]",
            ranking(r)]
    if not r['reviews'] or not r['positives']:
        text.append('Insufficient reviews or positive cases for a meaningful comparison. [A]')
    omit = [r[f'omit_{i}'] for i in range(4)]
    text.append(f"Across hourly batches the challenger won {r['wins']}, tied {r['ties']} and lost {r['losses']}. "
                f"Omitting each six-hour block from scoring left differences from {min(omit):+d} to {max(omit):+d}. [A]")
    f = p['frozen']
    if p['frozen_status']=='verified':
        check_counts(f)
        require(f['policy']==('fixed' if r['policy']=='disagreement' else r['policy'])
                and r['variant']=='Original' and f['variant'] in ('Frozen','Original'),
                'Frozen policy mismatch')
        require(f['K']==r['K'] and f['delay']==24 and all(f[c]==r[c] for c in
                ('available','positives','reviews','baseline')),'Unmatched frozen evidence')
        line = ('The same three-case advantage occurred with frozen scores.' if f['net']==net==3
                else f"With scores frozen, the difference was {f['net']:+d} cases.")
        text.append(f"{line} The frozen comparison recorded {f['hits']} versus {f['baseline_hits']} catches. [F]")
    else:
        text.append('Frozen comparison status — '+p['frozen_status']+'.')
    if r['comparison_id']==DEFAULT:
        distinct = p['distinct']
        check_counts(distinct)
        require(p['frozen_status']=='verified' and distinct['variant']=='Distinct'
                and distinct['K']==r['K'] and distinct['policy']==r['policy']
                and distinct['baseline']==r['baseline'],'Invalid sensitivity comparison')
        text.append('The frozen result gives no evidence that score updates caused the gain. [A, F]')
        text.append(f"After removing exact repeats, the difference was {distinct['net']:+d} cases. "
                    f"Excluding the final six hours from that analysis left a difference of "
                    f"{distinct['omit_3']:+d}. [D]")
    if 'scenario' in p:
        q = p['scenario']
        text.append(f"Hypothetical scenario {q['scenario_id']} assumes {q['assumed_cost']} source units per review "
                    f"and recovery of {D(q['assumed_recovery'])*100:g}%. Flagged exposure was {q['flagged_exposure']} "
                    f"versus {q['baseline_flagged']} source units. The modeled difference was {q['difference']} "
                    'source units. Actual recovery and prevented losses are unknown. [S]')
    text.append('**Limitation.** This previously examined evaluation day cannot establish future gains. '
                'Block omissions reuse earlier decisions. They do not measure independent days.')
    text.append('**Next action.** Keep the baseline and compare both queues prospectively on independent days at equal capacity.')
    text.extend(['## Evidence',f"[A] Experiment {r['run_id']} · {r['comparison_id']}"])
    for tag,item in [('A',r),('F',f if p['frozen_status']=='verified' else None),('D',p.get('distinct')),('S',p.get('scenario'))]:
        if item:
            for field in ('source','stability_source','assumptions_source'):
                if item.get(field):
                    text.append(f'[{tag}] '+chr(96)+json.dumps(item[field],sort_keys=True)+chr(96))
    return '\n\n'.join(text)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison',default=DEFAULT)
    parser.add_argument('--scenario')
    parser.add_argument('--local-model')
    args = parser.parse_args()
    if args.local_model is not None and not re.fullmatch(r'[A-Za-z0-9_.:-]{1,100}',args.local_model):
        parser.error('Use an installed local model name and optional tag')
    try:
        p = packet(sources(),args.comparison,args.scenario)
        choice,status = select_sentence(p['primary'],args.local_model)
        memo = render(p,choice)
    except (ValueError,KeyError,AssertionError,ArithmeticError,OSError) as exc:
        parser.error(f'Invalid evidence: {exc}')
    out = ROOT/'runs'/uuid4().hex
    out.mkdir()
    p.update(memo_run_id=out.name,selection=choice,generation=status)
    (out/'memo.md').write_text(memo)
    (out/'evidence.json').write_text(json.dumps(p,indent=2,allow_nan=False)+'\n')
    parents = [P6,P7,P8,P9,REFERENCE]
    manifest = dict(run_id=out.name,parent_run_ids=parents,
        parent_hashes={key:digest(ROOT/'runs'/key/('data_manifest.json' if key==REFERENCE else 'manifest.json'))
                       for key in parents},created_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),machine=platform.machine(),numpy=np.__version__,pandas=pd.__version__,
        comparison=args.comparison,generation=status,seed=42 if args.local_model else None,
        code_sha256={f:digest(ROOT/f) for f in ('memo.py','economics.py','stability.py','requirements.lock')},
        outputs={f.name:digest(f) for f in out.iterdir()})
    if args.scenario:
        manifest['scenario_id'] = args.scenario
    if args.local_model:
        manifest['local_model'] = args.local_model
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(out.name,status)


if __name__=='__main__':
    main()
