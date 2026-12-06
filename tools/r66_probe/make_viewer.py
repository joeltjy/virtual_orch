"""Embed r66_probe outputs in viewer.html (one self-contained page).

    python3 tools/r66_probe/make_viewer.py OUT.html "label 1=probe1.jsonl" ["label 2=probe2.jsonl" ...]
"""
import json
import pathlib
import sys

here = pathlib.Path(__file__).parent
out, specs = sys.argv[1], sys.argv[2:]
runs = []
for spec in specs:
    label, path = spec.split('=', 1)
    events = [json.loads(l) for l in open(path) if l.strip()]
    runs.append({'label': label, 'events': events})
page = (here / 'viewer.html').read_text().replace('/*DATA*/[]', json.dumps(runs, separators=(',', ':')).replace('</', '<\\/'))
pathlib.Path(out).write_text(page)
print(out, f'{len(page) / 1e6:.1f} MB')
