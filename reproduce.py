"""Explicit real-data reproduction, with immutable published-in-project anchors."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
from provenance import digest, SHA

ROOT = Path(__file__).resolve().parent
STEPS = [
    ('experiment','bcb74c0dff4b4180885b6655addd15ba','summary.csv hourly.csv audit.csv dashboard.html'),
    ('audit','cff8cedc56004b4fb6810557368dd499','audit_blocks.csv variants.csv overlap.csv prevalence.csv variant_blocks.csv log_amount.csv'),
    ('replay','79280bcc616749ffae920937b4f2097b','hourly.csv'),
    ('baselines','1a90e3b608b64c80a81db6665c708f75','fold_metrics.csv pooled.csv exploratory.csv chosen_model.json'),
    ('blindspots','12140c67d1a0414d85ccef27b7917450','paired_counts.csv miss_bands.csv'),
    ('fixed_budget','f7e93bab01b4482bbf521cd3edbac6f9','hourly.csv totals.csv cumulative.html'),
    ('adaptive','b520fe7967dc430baad4430907b7bece','decisions.csv hourly.csv totals.csv validation.csv decision_config.json'),
    ('stability','e2b704721e994a49851e665727ddb57b','stability.csv paired_hours.csv policy_spread.csv seed_totals.csv feedback.csv'),
    ('economics','d386c18c1eba4ea1a8a9bf04519f4d4b','economics.csv assumptions.csv'),
    ('memo','6df0d9ace3074737b5b1c7595ec87db2','memo.md evidence.json'),
    ('demo','5760e2047cef48868a661010376764df','dashboard.html')
]


def equivalent(actual: Path, expected: Path) -> None:
    def normalize(f):
        if f.suffix=='.csv':
            df = pd.read_csv(f,dtype=str,keep_default_na=False)
            for col in ('run_id','result_id','match_id'):
                if col in df:
                    df[col] = df[col].str.replace(f.parent.name,'RUN',regex=False)
            return df.drop(columns=['fit_seconds','runtime_seconds','peak_mib'],errors='ignore')
        if f.suffix=='.json':
            obj=json.loads(f.read_text())
            return {k:v for k,v in obj.items() if k not in ('run_id','memo_run_id','frozen_utc')}
        return f.read_bytes()
    x,y=normalize(actual),normalize(expected)
    if isinstance(x,pd.DataFrame):
        pd.testing.assert_frame_equal(x,y)
    elif x!=y:
        raise ValueError('Output differs: '+expected.name)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true',required=True)
    parser.parse_args()
    if digest(ROOT/'data/creditcard.csv')!=SHA:
        raise ValueError('Reference input digest mismatch')
    out=ROOT/'runs'/uuid4().hex
    out.mkdir()
    record=dict(run_id=out.name,started=datetime.now(timezone.utc).isoformat(),input_sha256=SHA,
                python=platform.python_version(),machine=platform.machine(),numpy=np.__version__,
                pandas=pd.__version__,seed=42,random_audit_seeds=list(range(30)),steps=[],
                code_sha256={f:digest(ROOT/f) for f in ['reproduce.py','requirements.lock']+
                             [name+'.py' for name,_,_ in STEPS]})
    print('Verification',out.name,flush=True)
    for module,parent,files in STEPS:
        command=[sys.executable,'-W','error',module+'.py']
        if module=='experiment':
            command.append('--offline')
        result=subprocess.run(command,cwd=ROOT,check=True,stdout=subprocess.PIPE,text=True)
        rid=result.stdout.splitlines()[0].split()[0]
        if module=='experiment':
            rid=result.stdout.split()[1].split('/')[-1]
        if len(rid)!=32 or not all(c in '0123456789abcdef' for c in rid):
            raise ValueError('Unexpected run ID for '+module)
        current=ROOT/'runs'/rid
        for f in files.split():
            equivalent(current/f,ROOT/'runs'/parent/f)
        record['steps'].append(dict(module=module,run_id=rid,reference=parent,
            sha256={f:digest(current/f) for f in files.split()}))
        (out/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
        print(module,rid,'matched',flush=True)


if __name__=='__main__':
    main()
