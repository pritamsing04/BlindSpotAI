"""Build the Phase 11 offline dashboard from verified aggregate records only."""
from datetime import datetime, timezone
from decimal import Decimal
import json
import platform
from uuid import uuid4

import numpy as np
import pandas as pd

import memo
from memo import ROOT, require, digest

P10 = '6df0d9ace3074737b5b1c7595ec87db2'
AUDIT = 'cff8cedc56004b4fb6810557368dd499'
FIELDS = ['available','positives','reviews','baseline_hits','hits','added','displaced']
BUDGETS = (10,25,50)


def validate(panel):
    require(panel['K'] in BUDGETS and len(panel['rows'])==24,'Invalid comparison window')
    for row in panel['rows']:
        require(len(row)==len(FIELDS),'Wrong row width')
        counts = dict(zip(FIELDS,row))
        counts['net'] = counts['added']-counts['displaced']
        memo.check_counts(counts)
        require(counts['reviews']==min(counts['available'],panel['K']),'Unequal capacity')
    for i,key in enumerate(FIELDS):
        require(sum(r[i] for r in panel['rows'])==panel['total'][key], 'Wrong total '+key)
    return panel


def checked_memo(data):
    folder = ROOT/'runs'/P10
    m = json.loads((folder/'manifest.json').read_text())
    require(m['run_id']==P10 and m['comparison']==memo.DEFAULT,'Memo ID')
    for key,h in m['parent_hashes'].items():
        file = 'data_manifest.json' if key==memo.REFERENCE else 'manifest.json'
        require(digest(ROOT/'runs'/key/file)==h,'Memo parent')
    for name in ['memo.md','evidence.json']:
        require(digest(folder/name)==m['outputs'][name],name)
    packet = memo.packet(data,memo.DEFAULT)
    saved = json.loads((folder/'evidence.json').read_text())
    require(saved['memo_run_id']==P10 and all(saved[k]==v for k,v in packet.items()),'Memo packet')
    text = memo.render(packet,memo.select_sentence(packet['primary'])[0])
    require(text==(folder/'memo.md').read_text(),'Memo content')
    return text.split('## Evidence')[0].strip()


def build():
    data = memo.sources()
    text = checked_memo(data)
    ref = pd.read_csv(ROOT/'results/hourly.csv')
    summary = pd.read_csv(ROOT/'results/summary.csv')
    audit = pd.read_csv(ROOT/'runs'/AUDIT/'prevalence.csv')
    require(len(audit)==8 and audit.rows.sum()==284807 and audit.positives.sum()==492
            and audit.exact_repeats.sum()==1081,'Audit totals')
    panels = []
    econ = pd.read_csv(ROOT/'runs'/memo.P9/'economics.csv',dtype=str,keep_default_na=False)
    for group in ('Original','Distinct','Frozen','Adaptive','Logistic'):
        for delay in ([1,3,6,24] if group=='Adaptive' else [24 if group in ('Frozen','Logistic') else 1]):
            for k in BUDGETS:
                if group=='Adaptive':
                    cid = f'Original-k{k}-d{delay}-adaptive-vs-risk'
                    frame = data[0]
                    df = frame[(frame.K==k)&(frame.delay==delay)&(frame.policy=='adaptive')]
                    source = memo.P7
                elif group=='Logistic':
                    cid = f'P06-Original-k{k}-LR02-vs-risk'
                    f = data[2]
                    df = f[(f.variant=='Original')&(f.K==k)&(f.policy=='LR02')].rename(
                        columns={'comparator_hits':'baseline_hits'})
                    source = memo.P6
                else:
                    cid = f'{group}-k{k}-d{delay}-fixed-vs-risk'
                    f = ref[(ref.variant==group)&(ref.budget==k)]
                    def ordered(name):
                        g = f[f.policy==name].sort_values('hour')
                        require(g.hour.tolist()==list(range(24)),'Reference hours')
                        rec = memo.one(summary,variant=group,budget=k,policy=name)
                        for col in ['pool','frauds','reviews','hits','extra','lost']:
                            require(g[col].sum()==rec[col],'Reference total mismatch')
                        return g
                    risk = ordered('Risk')
                    df = ordered('Disagreement').rename(columns={'pool':'available','frauds':'positives',
                        'extra':'added','lost':'displaced'}).copy()
                    require(np.array_equal(df[['available','positives','reviews']].values,
                            risk[['pool','frauds','reviews']].values),'Population mismatch')
                    df['baseline_hits'] = risk.hits.values
                    source = memo.REFERENCE
                stats = memo.evidence(data,cid)
                df = df.sort_values('hour')
                require(df.hour.tolist()==list(range(24)),'Missing hours')
                require(df[FIELDS].notna().all().all() and (df[FIELDS]%1==0).all().all(),'Invalid counts')
                total = {key:stats[key] for key in FIELDS}
                rows = df[FIELDS].values.tolist()
                omitted = [stats[f'omit_{i}'] for i in range(4)]
                require(all(sum(r[4]-r[3] for j,r in enumerate(rows) if j//6!=i)==omitted[i]
                            for i in range(4)),'Sensitivity mismatch')
                scenarios = []
                for sid in econ.loc[econ.comparison_id==cid,'scenario_id']:
                    q = memo.scenario(stats,sid)
                    scenarios.append([sid,q['assumed_cost'],q['assumed_recovery'],q['flagged_exposure'],
                                      q['baseline_flagged'],q['difference']])
                panels.append(validate(dict(group=group,K=k,delay=delay,id=cid,source=source,rows=rows,
                           total=total,omit=omitted,scenarios=scenarios)))
    require(len(set(p['id'] for p in panels))==len(panels)==24,'Duplicate or missing panels')
    return dict(version=1,fields=FIELDS,panels=panels,memo=text,memo_id=P10,
                audit={k:int(audit[k].sum()) for k in ['rows','positives','zero_amounts','exact_repeats']})


def render(bundle):
    encoded = json.dumps(bundle,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return (ROOT/'demo.template').read_text().replace('/*BUNDLE*/',encoded)


def main():
    bundle = build()
    out = ROOT/'runs'/uuid4().hex
    out.mkdir()
    (out/'dashboard.html').write_text(render(bundle))
    parents = [P10,memo.P9,memo.P8,memo.P7,memo.P6,memo.REFERENCE,AUDIT]
    paths = ['results/hourly.csv','results/summary.csv','results/audit.csv',
             f'runs/{P10}/memo.md',f'runs/{P10}/evidence.json',f'runs/{AUDIT}/prevalence.csv',
             f'runs/{memo.P6}/hourly.csv',f'runs/{memo.P7}/hourly.csv',f'runs/{memo.P8}/stability.csv',
             f'runs/{memo.P9}/economics.csv',f'runs/{memo.P9}/assumptions.csv']
    m = dict(run_id=out.name,parent_run_ids=parents,created_utc=datetime.now(timezone.utc).isoformat(),
        parent_hashes={i:digest(ROOT/'runs'/i/('data_manifest.json' if i in [AUDIT,memo.REFERENCE]
                       else 'manifest.json')) for i in parents},input_sha256={p:digest(ROOT/p) for p in paths},
        python=platform.python_version(),machine=platform.machine(),numpy=np.__version__,pandas=pd.__version__,
        config=dict(version=1,budgets=BUDGETS,panels=24,seed=None,reference_seed=42),
        code_sha256={p:digest(ROOT/p) for p in ('demo.py','demo.template','memo.py','requirements.lock')},
        outputs={'dashboard.html':digest(out/'dashboard.html')})
    (out/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    print(out.name)


if __name__=='__main__':
    main()
