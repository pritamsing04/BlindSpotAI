"""Generate a local in-browser regression runner. Open its HTML in a browser."""
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def generate(path):
    html=path.read_text()
    def read(name):
        with (ROOT/'results'/name).open() as f:
            return list(csv.DictReader(f))
    truth=dict(summary=read('summary.csv'),hourly=read('hourly.csv'))
    payload=json.dumps([html,truth]).replace('<',r'\u003c')
    runner=Path(__file__).with_suffix('.js').read_text()
    page='''<!doctype html><meta charset="utf-8"><title>Phase 11 local regression</title>
    <style>body{font:16px system-ui;color:#143740}iframe{border:1px solid #bbb}</style>
    <h1>BlindSpot AI · browser checks</h1><pre id="status">Running…</pre>
    <iframe title="Dashboard under test" height="850"></iframe><script>const [html,truth]='''+payload+';\n'+runner+'</script>'
    path.with_name('browser_test.html').write_text(page)


if __name__=='__main__':
    generate(Path(sys.argv[1]))
