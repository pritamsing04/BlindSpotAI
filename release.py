"""Build an offline private snapshot from individually reviewed inputs."""
import argparse
import hashlib
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

import demo

ROOT = Path(__file__).resolve().parent
LOCK = 'a3f21771db96274beff320d746a01f67f3f1f7fd5e05bbf6baf9b9b2a1046b7a'
HTML = 'runs/5760e2047cef48868a661010376764df/dashboard.html'
FILES = set("""
.github/workflows/offline.yml .gitignore README.md RELEASE_NOTES.md
adaptive.py audit.py baselines.py blindspots.py dashboard.py demo.py economics.py
experiment.py fixed_budget.py memo.py offline_tests.py provenance.py release.py
replay.py reproduce.py stability.py test_replay.py aggregate_lock.json
demo.template grid_v1.json report.template requirements.lock requirements.txt
stability_plan.json tests/__init__.py tests/browser_phase_11.js tests/browser_phase_11.py
docs/data_card.md docs/decision.md docs/demo.md docs/reproduction.md docs/model_card.md
docs/release.md docs/portfolio.md docs/full_verification.json docs/test_report.md
""".split())
for phase in range(1,13):
    FILES.update([f'tests/test_phase_{phase:02}.py',f'docs/handoffs/{phase:02}.md'])


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(name: str) -> bytes:
    p = ROOT/name
    if not p.is_relative_to(ROOT) or '..' in p.parts or p.resolve()!=p:
        raise ValueError('Unsafe path or link')
    return p.read_bytes()


def anchors() -> dict:
    data = read('aggregate_lock.json')
    if sha(data)!=LOCK:
        raise ValueError('Unapproved aggregate inventory')
    return json.loads(data)


PRIVATE = re.compile(rb"""(?ix)
 /(?:Users|home)/[a-z0-9_.-]+ | [a-z]:[\\/]Users[\\/]
 | gh[pousr]_[a-z0-9]{25,} | github_pat_\w{30,} | sk-[\w-]{20,}
 | (?:AKIA|ASIA)[A-Z0-9]{16} | -----BEGIN[\x20\w]*PRIVATE\x20KEY-----
 | (?:password|token|api[_-]?key|secret)\s*[:=]\s*['"]?[\w./+-]{8,}
 | bearer\s+[\w.-]{12,}
""")


def inspect(name: str, data: bytes, approved: dict) -> None:
    if name not in FILES and name not in approved:
        raise ValueError('Unapproved file in inventory')
    if name in approved and sha(data)!=approved[name]:
        raise ValueError('Aggregate content changed')
    if PRIVATE.search(data) or b'\0' in data:
        raise ValueError('Potential private content or binary file')
    if name.endswith('.csv'):
        header = data.splitlines()[0].lower().replace(b'"',b'').split(b',')
        if set(header) & {b'time',b'amount',b'position',b'row_id',b'prediction',b'v1'}:
            raise ValueError('Row-level schema')


def git(*args: str) -> bytes:
    return subprocess.check_output(['git',*args],cwd=ROOT)


def scan_git(approved: dict) -> None:
    if not (ROOT/'.git').exists():
        return
    inventories = [git('ls-files','--stage','-z')]
    if subprocess.run(['git','rev-parse','--verify','-q','HEAD'],cwd=ROOT,
                      stdout=subprocess.DEVNULL).returncode==0:
        inventories.append(git('ls-tree','-rz','HEAD'))
    checked = set()
    for inventory in inventories:
        for entry in inventory.split(b'\0')[:-1]:
            meta,path = entry.split(b'\t',1)
            mode,a,b = meta.split()
            oid = b if a==b'blob' else a
            if mode not in (b'100644',b'100755'):
                raise ValueError('Unsupported Git entry')
            if (oid,path) not in checked:
                inspect(path.decode(),git('cat-file','blob',oid.decode()),approved)
                checked.add((oid,path))


def verify() -> dict:
    approved = anchors()
    scan_git(approved)
    snapshot = {}
    for name in sorted(FILES.union(approved)):
        data = read(name)
        inspect(name,data,approved)
        snapshot[name] = data
    if demo.render(demo.build()).encode()!=snapshot[HTML]:
        raise ValueError('Embedded dashboard differs from audited exports')
    if re.search(rb'<(?:script|img|link|iframe)\b[^>]*(?:src|href)\s*=',snapshot[HTML],re.I):
        raise ValueError('External asset')
    return snapshot


def package(out: Path, folder: str, archive: str, files: dict) -> str:
    dest = out/folder
    dest.mkdir()
    with ZipFile(out/archive,'x',compression=ZIP_DEFLATED) as z:
        for name,data in files.items():
            path = dest/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
            z.writestr(name,data)
    with ZipFile(out/archive) as z:
        if z.namelist()!=list(files) or any(z.read(n)!=v for n,v in files.items()):
            raise ValueError('Archive verification failed')
    return sha((out/archive).read_bytes())


def build(snapshot: dict) -> Path:
    out = ROOT/'runs'/uuid4().hex
    out.mkdir(parents=True)
    site = {'index.html':snapshot[HTML],'RELEASE_NOTES.md':snapshot['RELEASE_NOTES.md']}
    packages = {'BlindSpotAI-Phase12.zip':('private',{'BlindSpotAI/'+n:v for n,v in snapshot.items()}),
                'BlindSpotAI-Site.zip':('site',site)}
    record = dict(run_id=out.name,created=datetime.now(timezone.utc).isoformat(),
        parent_run_ids=sorted({n.split('/')[1] for n in snapshot if n.startswith('runs/')} |
                              {json.loads(snapshot['docs/full_verification.json'])['run_id']}),
        version=1,python=platform.python_version(),machine=platform.machine(),
        software={p:version(p) for p in ('numpy','pandas','python-dateutil','tzdata','pytz')},
        config=dict(network=False,seed=None,aggregate_lock=LOCK),
        inputs={n:sha(v) for n,v in snapshot.items()},
        archives={n:package(out,f,n,d) for n,(f,d) in packages.items()})
    (out/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    (out/'Release-Report.md').write_bytes(snapshot['docs/handoffs/12.md']+
        ('\n## Archive verification\n\nRun '+out.name+'\n\n'+
         ''.join('- '+n+' SHA-256 '+v+'\n' for n,v in record['archives'].items())).encode())
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--build',action='store_true')
    args = parser.parse_args()
    files = verify()
    print(len(files),'approved files')
    if args.build:
        print(build(files).relative_to(ROOT))
