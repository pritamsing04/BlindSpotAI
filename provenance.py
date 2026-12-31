"""Reference-only ingestion. Never repair or sort incoming rows."""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
import hashlib
import http.client
import json
import os
import platform
import shutil
import time
import urllib.request

import numpy as np
import pandas as pd

SOURCE = 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'
SHA = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
COLUMNS = ['Time', *(f'V{i}' for i in range(1, 29)), 'Amount', 'Class']
EXPECTED = dict(rows=284807, positives=492, train_rows=144786,
                train_positives=281, test_rows=140021, test_positives=211)


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate(frame: pd.DataFrame) -> dict:
    if list(frame.columns) != COLUMNS or frame.empty:
        raise ValueError('Expected Time,V1..V28,Amount,Class in source order')
    for name, col in frame.items():
        if col.dtype.kind not in 'iuf' or not np.isfinite(col).all():
            raise ValueError(f'Invalid numeric values in {name}')
    if not frame.Class.isin([0, 1]).all():
        raise ValueError('Nonbinary Class')
    if frame.Amount.min() < 0:
        raise ValueError('Negative Amount')
    if not frame.Time.is_monotonic_increasing or not frame.Time.between(0, 172792).all():
        raise ValueError('Invalid Time range or order')
    train = frame.Time < 86400
    counts = dict(rows=len(frame), positives=int(frame.Class.sum()),
                  train_rows=int(train.sum()), train_positives=int(frame.Class[train].sum()),
                  test_rows=int((~train).sum()), test_positives=int(frame.Class[~train].sum()))
    if counts != EXPECTED:
        raise ValueError(f'Unexpected reference counts {counts}')
    return counts


def inspect_csv(path: Path) -> tuple[pd.DataFrame, dict]:
    sha = digest(path)
    if sha != SHA:
        raise ValueError('SHA-256 mismatch against shipped pin')
    frame = pd.read_csv(path)
    return frame, dict(url=SOURCE, sha256=sha, bytes=path.stat().st_size,
                       retrieved_utc=None, counts=validate(frame))


def acquire(path: Path, offline: bool) -> tuple[pd.DataFrame, dict]:
    if path.exists():
        return inspect_csv(path)
    if offline:
        raise FileNotFoundError('Offline mode requires a cached CSV')
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with urllib.request.urlopen(SOURCE, timeout=30) as response, temp.open('wb') as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            retrieved = datetime.now(timezone.utc).isoformat()
            frame, info = inspect_csv(temp)
            info['retrieved_utc'] = retrieved
            # Atomic same-filesystem publication, fails if another writer won.
            os.link(temp, path)
            return frame, info
        except FileExistsError:
            return inspect_csv(path)
        except (OSError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            temp.unlink(missing_ok=True)
    raise RuntimeError('Download attempts exhausted')


def manifest(root: Path, out: Path, info: dict, offline: bool, mode: str) -> None:
    files = ['experiment.py', 'provenance.py', 'dashboard.py', 'report.template',
             'requirements.lock', 'results/audit.csv', 'results/hourly.csv', 'results/summary.csv']
    info.update(run_id=out.name, parent_run_ids=[], mode=mode, offline=offline,
                created_utc=datetime.now(timezone.utc).isoformat(),
                code_and_reference_sha256={f: digest(root/f) for f in files},
                python=platform.python_version(), machine=platform.machine(),
                numpy=np.__version__, pandas=pd.__version__,
                config=dict(seed=42, budgets=[10,25,50], ridge=100, split=86400,
                            delay_hours=dict(Original=1, Distinct=1, Frozen=24)))
    (out/'data_manifest.json').write_text(json.dumps(info, indent=2)+'\n')


def compare(root: Path, out: Path, counts: dict) -> None:
    checks = {}
    for name in ('summary.csv', 'hourly.csv', 'audit.csv'):
        expected = pd.read_csv(root/'results'/name)
        actual = pd.read_csv(out/name)
        checks[name] = dict(rows=len(actual), matches=expected.equals(actual))
    report = dict(expected=EXPECTED, observed=counts, tables=checks)
    (out/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    if not all(item['matches'] for item in checks.values()):
        raise ValueError('Reference mismatch. See comparison.json')
