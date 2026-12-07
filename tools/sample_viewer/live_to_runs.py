#!/usr/bin/env python3
"""Turn a live app oplog into sample-viewer runs (2026-12-01).

    python3 tools/sample_viewer/live_to_runs.py ~/Documents/virtual-orch/Logs/oplogs/oplog_2026-12-01_14-55-32.jsonl.gz \
        [--from 14:55] [--seg 120] [--system v1.4_small] [--out ~/sample_viewer_runs]

Every RUN_START..RUN_STOP in the oplog is cut into --seg second segments (the viewer draws one canvas per lane,
duration x px/s wide, so a 30-minute run in one piece is too wide for the browser); each segment becomes
--out/<stamp>_live_<run>_s<NN>_<from>-<to>s/result.json, listed in the viewer's history. The piano lane is the
pianist's KEY_DOWN / KEY_UP; the rest (RT draws, WAITs, OT notes, live parameters) is server.parse on the segment.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server  # noqa: E402


def runs_of(rows):
    """[(name, first_row_index, last_row_index)] for every RUN_START (to its RUN_STOP or the end of the log)."""
    out, cur = [], None
    for i, r in enumerate(rows):
        if r.get("op") == "RUN_START":
            if cur:
                out.append((cur[0], cur[1], i - 1))
            cur = (r.get("run", f"run{len(out)}"), i)
        elif r.get("op") == "RUN_STOP" and cur:
            out.append((cur[0], cur[1], i))
            cur = None
    if cur:
        out.append((cur[0], cur[1], len(rows) - 1))
    return out


def piano_notes(rows, t0):
    """(start_s, end_s, pitch, vel) from KEY_DOWN / KEY_UP (keyed by the key id k), seconds from t0."""
    down, out = {}, []
    for r in rows:
        if r.get("op") == "KEY_DOWN":
            down[r.get("k")] = (r["t"], r.get("pitch"), r.get("vel", 64))
        elif r.get("op") == "KEY_UP" and r.get("k") in down:
            s, p, v = down.pop(r.get("k"))
            out.append(((s - t0) / 1000.0, (r["t"] - t0) / 1000.0, p, v))
    end = (rows[-1]["t"] - t0) / 1000.0 if rows else 0.0
    out += [((s - t0) / 1000.0, end, p, v) for s, p, v in down.values()]
    return sorted(out)


SEMI = lambda a, b: (a - b) % 12 in (1, 11)  # a semitone apart, by pitch class (so 7ths and 9ths count)


def clash_tracks(res, min_overlap=0.02):
    """Two lanes of clashes (2026-12-02), each a "note" spanning the time both notes sound, at the later note's pitch:
    orchestra-internal (two orchestra notes a semitone apart) and orchestra vs piano (an orchestra note a semitone from a
    sounding piano key whose pitch class the piano isn't also holding; notes Step-in doubled from the keys are skipped)."""
    rt = {n["id"]: n for t in res["tracks"] if t["kind"] == "rt" for n in t["notes"]}

    def who(n):
        src = n.get("src") or ""
        if src.startswith("k"):
            return "your key (Step-in)"
        r = rt.get(src)
        if not r:
            return src or "?"
        return "model 1" if r.get("model") == "m1" else ("model 2 fired" if r.get("wait") else "model 2 free")

    ot = sorted((n | dict(ins=t["name"]) for t in res["tracks"] if t["kind"] == "ot" for n in t["notes"]),
                key=lambda n: n["start"])
    piano = [n for t in res["tracks"] if t["kind"] == "piano" for n in t["notes"]]
    orch, seen = [], set()
    for i, a in enumerate(ot):
        for b in ot[i + 1:]:
            if b["start"] >= a["end"]:
                break
            lo, hi = b["start"], min(a["end"], b["end"])
            if hi - lo < min_overlap or not SEMI(a["pitch"], b["pitch"]):
                continue
            key = (round(lo, 2), a["pitch"], b["pitch"])
            if key in seen:
                continue
            seen.add(key)
            orch.append(dict(id=f"c{len(orch)}", start=round(lo, 3), end=round(hi, 3), pitch=b["pitch"], vel=110,
                             links=[a["id"], b["id"], a.get("src"), b.get("src")],
                             text=f"{server.pname(b['pitch'])} ({who(b)}, {b['ins']}, from {b.get('src')}, on at {b['start']:.2f} s) "
                                  f"against {server.pname(a['pitch'])} ({who(a)}, {a['ins']}, from {a.get('src')}, on at {a['start']:.2f} s): "
                                  f"{'same chord' if b['start'] - a['start'] <= 0.05 else 'new note against a held one'}, "
                                  f"both sounding {lo:.2f}–{hi:.2f} s"))
    vp, seen = [], set()
    for b in ot:
        if (b.get("src") or "").startswith("k"):
            continue
        t = b["start"] + 0.02
        held = [q for q in piano if q["start"] <= t < q["end"]]
        pcs = {q["pitch"] % 12 for q in held}
        if b["pitch"] % 12 in pcs:
            continue
        for q in held:
            lo, hi = b["start"], min(b["end"], q["end"])
            if hi - lo < min_overlap or not SEMI(b["pitch"], q["pitch"]) or (round(lo, 2), b["pitch"] % 12, q["pitch"]) in seen:
                continue
            seen.add((round(lo, 2), b["pitch"] % 12, q["pitch"]))
            vp.append(dict(id=f"cp{len(vp)}", start=round(lo, 3), end=round(hi, 3), pitch=b["pitch"], vel=110,
                           links=[b["id"], b.get("src")],
                           text=f"orchestra {server.pname(b['pitch'])} ({who(b)}, {b['ins']}, from {b.get('src')}, on at {b['start']:.2f} s) "
                                f"against piano {server.pname(q['pitch'])} (held since {q['start']:.2f} s, up at {q['end']:.2f} s)"))
    return [dict(key="clash_orch", name="Clashes inside the orchestra", kind="clash", program=0, notes=orch),
            dict(key="clash_piano", name="Clashes orchestra vs piano", kind="clash", program=0, notes=vp)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oplog")
    ap.add_argument("--seg", type=float, default=120.0, help="segment length, s")
    ap.add_argument("--system", default="", help="label for the viewer (default: from the session log)")
    ap.add_argument("--out", default=os.path.expanduser("~/sample_viewer_runs"))
    a = ap.parse_args()

    rows = server.read_oplog(a.oplog)
    m = re.search(r"(\d{4})-(\d\d)-(\d\d)_(\d\d)-(\d\d)-(\d\d)", os.path.basename(a.oplog))
    session = dt.datetime(*map(int, m.groups())) if m else dt.datetime.now()
    system = a.system
    if not system:  # the last "loaded hybrid_..." in the matching session log
        log = a.oplog.replace("oplogs", "sessions").replace("oplog_", "session_").replace(".jsonl.gz", ".log")
        if os.path.exists(log):
            found = re.findall(r"loaded (hybrid_\w+)", open(log, errors="replace").read())
            system = found[-1] if found else ""
    print(f"{len(rows)} records, system {system or '?'}")
    stamp = session.strftime("%Y%m%d_%H%M%S")
    for name, i0, i1 in runs_of(rows):
        run = rows[i0:i1 + 1]
        t_start, t_end = run[0]["t"], run[-1]["t"]
        wall = session + dt.timedelta(milliseconds=t_start)
        n_seg = int((t_end - t_start) / 1000.0 // a.seg) + 1
        print(f"{name}: starts {wall:%H:%M:%S}, {(t_end - t_start) / 60000:.1f} min, {n_seg} segments")
        for s in range(n_seg):
            lo, hi = t_start + s * a.seg * 1000, min(t_end, t_start + (s + 1) * a.seg * 1000)
            seg = [r for r in run if lo <= r["t"] < hi]
            if not seg:
                continue
            seg.insert(0, dict(t=lo, op="SAMPLE_T0", clock=-1))
            res = server.parse(seg, piano_notes(seg, lo), None, None)
            if not any(t["notes"] for t in res["tracks"]):  # nobody played: skip
                continue
            ot_at = next((i for i, t in enumerate(res["tracks"]) if t["kind"] == "ot"), len(res["tracks"]))
            res["tracks"][ot_at:ot_at] = clash_tracks(res)
            w0 = session + dt.timedelta(milliseconds=lo)
            off0, off1 = int(s * a.seg), int((hi - t_start) / 1000)
            res["request"] = dict(system=system, mode=f"live {name} {w0:%H:%M:%S}",
                                  sample=f"{os.path.basename(a.oplog)} +{off0}-{off1} s")
            rid = f"{stamp}_live_{name}_s{s:02d}_{w0:%H%M%S}_{off0:04d}-{off1:04d}s"
            res["id"] = rid
            d = os.path.join(a.out, rid)
            os.makedirs(d, exist_ok=True)
            json.dump(res, open(os.path.join(d, "result.json"), "w"))
            n = {t["key"]: len(t["notes"]) for t in res["tracks"]}
            print(f"  {rid}: piano {n.get('piano', 0)}, RT {n.get('rt', 0) + n.get('rtwait', 0)}, "
                  f"OT {sum(v for k, v in n.items() if k.startswith('ot'))}, {len(res['rt_draws'])} RT draws, "
                  f"clashes {n.get('clash_orch', 0)} orchestra / {n.get('clash_piano', 0)} vs piano")


if __name__ == "__main__":
    main()
