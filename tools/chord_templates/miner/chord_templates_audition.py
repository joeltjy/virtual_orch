"""Audition MIDI: WAIT chords (k >= 2) from model-2 samples; each chord as the reduction (piano, 1 s), then its matched
orchestration (1 s). python chord_templates_audition.py <bank.json.gz> <samples dir> <out prefix>"""
import collections
import glob
import gzip
import json
import sys

import mido

import chord_orch_match as M

b = M.load_bank(sys.argv[1])
chords = []
for f in sorted(glob.glob(sys.argv[2] + "/sample_*/draws.json.gz")):
    d = json.load(gzip.open(f))
    g = collections.defaultdict(list)
    for t in d["tracks"]:
        if t["kind"] == "rt" and "wait" in t["name"]:
            for n in t["notes"]:
                g[n["draw"]].append(n)
    for ns in g.values():
        ps = sorted({n["pitch"] for n in ns})
        if len(ps) >= 2:
            chords.append((ps, ns[0]["vel"], round(100 * (ns[0]["end"] - ns[0]["start"]))))
sel = chords[::max(1, len(chords) // 24)][:24]
mid = mido.MidiFile(ticks_per_beat=480)
tr = {}
GM = dict(zip(b["local_ids"], b["programs"]))
GM[0] = 0
for j, l in enumerate([0] + b["local_ids"]):
    t = mido.MidiTrack()
    ch = j if j < 9 else j + 1
    t.append(mido.MetaMessage("track_name", name="reduction (piano)" if l == 0 else b["names"][b["local_ids"].index(l)], time=0))
    t.append(mido.Message("program_change", channel=ch, program=GM[l], time=0))
    tr[l] = (t, ch, [])
    mid.tracks.append(t)
st = M.MatchState()
tt = 0.0
lines = []
for n, (ps, v, dc) in enumerate(sel):
    for p in ps:
        tr[0][2].append((tt, tt + 1.0, p))
    tt += 1.3
    notes, ti, dist = M.orchestrate(b, ps, v, dc, seed=n, state=st)
    for l, x in notes:
        tr[l][2].append((tt, tt + 1.0, x))
    tt += 1.7
    lines.append(f"{n:2d} t={tt - 3.0:5.1f}s WAIT chord {ps} vel {v} dur {dc} cs -> template {b['chords'][ti][0]} dist {dist:.1f}: "
                 + ", ".join(f"{b['names'][b['local_ids'].index(l)]} {x}" for l, x in notes))
for l, (t, ch, ns) in tr.items():
    ev = sorted([(a, 1, x) for a, _, x in ns] + [(e, 0, x) for _, e, x in ns])
    last = 0
    for x0, on, x in ev:
        t.append(mido.Message("note_on" if on else "note_off", channel=ch, note=x, velocity=90 if on else 0,
                              time=int(round((x0 - last) * 960))))
        last = x0
mid.save(sys.argv[3] + ".mid")
open(sys.argv[3] + ".txt", "w").write("\n".join(lines) + "\n")
print(len(chords), "WAIT chords (k >= 2);", len(sel), "auditioned")
print("\n".join(lines))
