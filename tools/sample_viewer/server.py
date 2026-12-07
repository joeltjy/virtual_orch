#!/usr/bin/env python3
"""Sample viewer backend (2026-11-26): on every Generate, play a sample into the real app pipeline (RT + OT) with
the chosen version and settings (tools/sample_render, headless, real time) and return its tracks and draws.

    python3 tools/sample_viewer/server.py [--port 8810] [--render build/tools/SampleRender_artefacts/Release/sample_render]
                                          [--models ~/Documents/virtual_orch_models] [--out ~/sample_viewer_runs]

Stdlib only. Open http://localhost:8810/ (or the Desktop copy of sample_viewer.html, pointed at this server; through
ssh: ssh -L 8810:localhost:8810 HOST). One generation runs at a time: it takes as long as the music (the app runs in
real time), plus loading the models.

Samples: samples/maestro_sample_00..09 (10 MAESTRO test clips, 15 s: orchestration/samples/maestro_fixtures_10),
samples/maestro_val_00..19 (20 MAESTRO validation clips, 15 s: make_samples.py) and samples/test_simultaneous
(Joel's 22.5 s waltz pattern). Each run is kept in --out/<stamp>_<system>_<sample>/
(oplog, settings, stdout, result.json).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import http.server
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
APP = os.path.join(REPO, "app")
SAMPLES = os.path.join(HERE, "samples")

SYSTEMS = {  # name -> preset file (app/presets/version<name>.json); kind of model 2
    "v1.1": "informative WAIT (model 1 rt_continuation_latest / model 2 rt_simultaneous_latest)",
    "v1.2": "chord tokens, round 3b (model 1 rt_continuation_latest / model 2 v1.2_simultaneous)",
    "v1.2_r4": "chord tokens, round 4 (model 1 rt_continuation_latest / model 2 v1.2_r4_simultaneous)",
    "v1.3": "event models (model 1 v1.3_continuation / model 2 v1.3_simultaneous)",
    "v1.4": "group tokens (model 1 rt_continuation_chordal / model 2 rt_simultaneous_chordal; groups decoded at the RT)",
    "v1.4_fast": "v1.4 with model 2 in fp16 (rt_simultaneous_chordal_fp16_reexport)",
    "v1.4_small": "v1.4 with the small model 2 in fp16 (rt_simultaneous_chordal_small_fp16)",
    "v1.5": "model 1 cont_r3 (rt_continuation_v15) / model 2 R66 small fp16 (rt_simultaneous_v15_small_fp16)",
    "v1.6": "model 1 v1.4 group tokens + v1.5 sampling + OD/CD / model 2 harmony-first R66 (rt_simultaneous_v16_harmfirst_pdmx_small_fp16)",
}
INSTRUMENTS = {0: "Violin", 1: "Viola", 2: "Cello", 3: "Contrabass", 4: "Tremolo Strings", 5: "Pizzicato Strings",
               6: "String Ensemble", 7: "Flute", 8: "Oboe", 9: "Clarinet", 10: "Bassoon", 11: "Trumpet",
               12: "French Horn", 13: "Trombone", 14: "Tuba", 15: "Piano (orch)", 16: "Timpani", 17: "Snare",
               18: "Guitar", 19: "Choir"}
GM = {0: 40, 1: 41, 2: 42, 3: 43, 4: 44, 5: 45, 6: 48, 7: 73, 8: 68, 9: 71, 10: 70, 11: 56, 12: 60, 13: 57,
      14: 58, 15: 0, 16: 47, 17: 116, 18: 25, 19: 52}
NOTE_NAMES = "C C# D Eb E F F# G Ab A Bb B".split()


def pname(p):
    return f"{NOTE_NAMES[p % 12]}{p // 12 - 1}"


# ---------------------------------------------------------------- MIDI input (a small reader: notes and CC64)

def read_midi(path):
    """[(start_s, end_s, pitch, vel)] and [(t_s, value)] for CC64, every track merged, tempo map applied."""
    data = open(path, "rb").read()
    if data[:4] != b"MThd":
        raise ValueError("not a MIDI file")
    hlen = struct.unpack(">I", data[4:8])[0]
    _, ntrk, div = struct.unpack(">HHH", data[8:14])
    pos = 8 + hlen
    events, tempos = [], [(0, 500000)]
    for _ in range(ntrk):
        if data[pos:pos + 4] != b"MTrk":
            break
        ln = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        p, end, tick, status = pos + 8, pos + 8 + ln, 0, 0
        while p < end:
            v = 0
            while True:
                b = data[p]; p += 1
                v = (v << 7) | (b & 0x7F)
                if b < 0x80:
                    break
            tick += v
            b = data[p]
            if b == 0xFF:
                typ, p = data[p + 1], p + 2
                ml = 0
                while True:
                    c = data[p]; p += 1
                    ml = (ml << 7) | (c & 0x7F)
                    if c < 0x80:
                        break
                if typ == 0x51:
                    tempos.append((tick, int.from_bytes(data[p:p + 3], "big")))
                p += ml
                continue
            if b in (0xF0, 0xF7):
                p += 1
                ml = 0
                while True:
                    c = data[p]; p += 1
                    ml = (ml << 7) | (c & 0x7F)
                    if c < 0x80:
                        break
                p += ml
                continue
            if b & 0x80:
                status, p = b, p + 1
            kind = status & 0xF0
            n = 1 if kind in (0xC0, 0xD0) else 2
            a = data[p:p + n]; p += n
            if kind in (0x80, 0x90):
                events.append((tick, "on" if kind == 0x90 and a[1] > 0 else "off", a[0], a[1]))
            elif kind == 0xB0 and a[0] == 64:
                events.append((tick, "cc", 64, a[1]))
        pos = end
    tempos.sort()

    def sec(t):
        s, last_t, last_tempo = 0.0, 0, 500000
        for tt, tempo in tempos:
            if tt > t:
                break
            s += (tt - last_t) * last_tempo / 1e6 / div
            last_t, last_tempo = tt, tempo
        return s + (t - last_t) * last_tempo / 1e6 / div

    events.sort(key=lambda e: (e[0], 0 if e[1] == "off" else 1))
    notes, pedal, open_ = [], [], {}
    for tick, kind, a, b in events:
        t = sec(tick)
        if kind == "on":
            open_.setdefault(a, []).append((t, b))
        elif kind == "off" and open_.get(a):
            s, v = open_[a].pop(0)
            notes.append((s, t, a, v))
        elif kind == "cc":
            pedal.append((t, b))
    for a, lst in open_.items():
        for s, v in lst:
            notes.append((s, s + 0.5, a, v))
    notes.sort()
    return notes, pedal


def samples():
    out = []
    for d in sorted(os.listdir(SAMPLES)):
        mid = os.path.join(SAMPLES, d, "input.mid")
        if not os.path.exists(mid):
            continue
        info = {}
        pj = os.path.join(SAMPLES, d, "piece.json")
        if os.path.exists(pj):
            info = json.load(open(pj))
        notes, _ = read_midi(mid)
        label = d
        if info.get("composer"):
            label += f"  ({info['composer'].split()[-1]}: {info['title'][:40]} @{info.get('clip_start_s', 0):.0f}s)"
        elif info.get("midi_filename"):
            label += "  (MAESTRO test " + os.path.basename(info["midi_filename"])[:30] + f" @{info.get('clip_start_s', 0):.0f}s)"
        out.append(dict(id=d, label=label, notes=len(notes), seconds=round(max((n[1] for n in notes), default=0), 2)))
    return out


def systems():
    out = []
    for name, what in SYSTEMS.items():
        f = os.path.join(APP, "presets", f"version{name.lstrip('v')}.json")
        if not os.path.exists(f):
            continue
        preset = json.load(open(f))
        cfg_path = os.path.join(APP, preset.get("model", "") + ".json")
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        out.append(dict(name=name, what=what, logitAdjustments=preset.get("logitAdjustments", {}),
                        outputTemperatures=preset.get("outputTemperatures", [0.5, 0.5, 0.5]),
                        orchestrationMode=preset.get("orchestrationMode", "jam"),
                        startDelayMs=cfg.get("startDelayMs", 0 if name == "v1.1" else 3000),
                        onnx=cfg.get("onnx"), silentOnnx=cfg.get("silentOnnx")))
    return out


# ---------------------------------------------------------------- oplog -> tracks and draws

def read_oplog(path):
    rows = []
    try:
        with gzip.open(path, "rt") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except (EOFError, OSError):
        pass
    return rows


def _v14_shapes():
    """v1.4's SHAPE x N table (GroupChord.cpp / groups4.py order): (name, N) by offset 0..327."""
    def inversions(templates):
        inv, out = ["root", "1st", "2nd", "3rd"], []
        for name, tpl in templates:
            for i in range(len(tpl)):
                sh = sorted((x - tpl[i]) % 12 for x in tpl)
                if any(o[1] == sh for o in out):
                    continue  # aug / dim7: one shape each
                out.append((name if name in ("aug", "dim7") else f"{name} {inv[i]}", sh))
        return out
    rows = [("monad", "unison/octave")] + [("dyad", f"+{i}") for i in range(1, 12)]
    rows += [("triad", n) for n, _ in inversions([("maj", [0, 4, 7]), ("min", [0, 3, 7]), ("dim", [0, 3, 6]), ("aug", [0, 4, 8])])]
    rows += [("seventh", n) for n, _ in inversions([("maj7", [0, 4, 7, 11]), ("7", [0, 4, 7, 10]), ("m7", [0, 3, 7, 10]),
                                                    ("m7b5", [0, 3, 6, 10]), ("mMaj7", [0, 3, 7, 11]), ("dim7", [0, 3, 6, 9])])]
    ranges = {"monad": (2, 5), "dyad": (2, 6), "triad": (3, 10), "seventh": (4, 12)}
    out = []
    for kind, name in rows:
        lo, hi = ranges[kind]
        out += [(name, n) for n in range(lo, hi + 1)]
    return out


V14_SHAPES = _v14_shapes()
assert len(V14_SHAPES) == 328, len(V14_SHAPES)


def token_label(tok, field, base, clock0, model, system=None):
    """A readable label for an RT token (absolute ids; the dense layout + each model 2's extra tokens)."""
    if str(system).startswith("v1.4") and model in ("m1", "m2"):
        shape0 = 11768 if model == "m1" else 11911  # m1_v4 / m2_v4: SHAPE x N
        if shape0 <= tok < shape0 + len(V14_SHAPES):
            name, n = V14_SHAPES[tok - shape0]
            return f"{name} x{n}"
    if field == "onset" and tok < 10000:
        cs = base + tok
        return f"t {(cs - clock0) / 100:.2f}s" if clock0 is not None else f"{cs} cs"
    if 10000 <= tok < 11000:
        return f"dur {(tok - 10000) / 100:.2f}s"
    if 11000 <= tok < 11640:
        ins, p = divmod(tok - 11000, 128)
        return ("piano " if ins == 0 else "ON ") + pname(p)
    if 11640 <= tok < 11768:
        return f"vel {tok - 11640}"
    if model == "m1e":
        if 11768 <= tok < 12024:
            ins, p = divmod(tok - 11768, 128)
            return ("piano OFF " if ins == 0 else "OFF ") + pname(p)
        return str(tok)
    if field == "k" and 11868 <= tok < 11876:  # chord-mode K: k pitch classes, + = a leftover item after the block
        return f"K {(tok - 11868) // 2 + 1}{' + leftover' if (tok - 11868) % 2 else ''}"
    if field in ("onset", "count", "k", "late", "chord") or tok >= 11768:
        if model == "m2":  # v1.1 informative WAIT vocab
            if 11768 <= tok < 11868:
                return f"WAIT {(tok - 11768 + 1) * 3} cs"
            if 11868 <= tok < 11878:
                return f"COUNT {tok - 11868 + 1}"
            if tok == 11878:
                return "EXPIRED"
        if 11768 <= tok < 11868:
            return f"WAIT {(tok - 11768 + 1) * 3} cs"
        if 11868 <= tok < 11876:
            return f"K {(tok - 11868) // 2 + 1}{',+1' if (tok - 11868) % 2 else ''}"
        if tok == 11876:
            return "EXPIRED"
        if 11877 <= tok < 11910:
            return f"LATE {(tok - 11877 + 1) * 3} cs"
        if tok == 11910:
            return "DUR?"
        if 11911 <= tok < 14071:
            ci = tok - 11911
            return f"CHORD type {ci // 120} root {NOTE_NAMES[(ci // 10) % 12]} n {ci % 10 + 1}"
        if model == "m2e" and 14071 <= tok < 14328:
            ins, p = divmod(tok - 14071, 128)
            return ("piano OFF " if ins == 0 else "OFF ") + pname(p)
    return str(tok)


def ot_label(field, tok):
    if field == "groups":
        return f"groups {tok + 1:04b}"
    return f"{field} {tok:b}"


def parse(rows, piano, prompt_s=None, system=None):
    """The viewer's result: tracks (piano, RT, one per OT instrument), notes with ids, every draw."""
    t0 = next((r["t"] for r in rows if r.get("op") == "SAMPLE_T0"), rows[0]["t"] if rows else 0.0)
    # clock (cs) at t0: from the records around it (clock = floor(ms / 10) - k while running)
    clock_pairs = [(r["t"], r["clock"]) for r in rows if r.get("clock", -1) >= 0]
    clock0 = None
    if clock_pairs:
        t, c = min(clock_pairs, key=lambda x: abs(x[0] - t0))
        clock0 = c - (t - t0) / 10.0

    def cs_to_s(cs):
        return (cs - clock0) / 100.0 if clock0 is not None else cs / 100.0

    rt_draws, ot_draws, ot_from, rt_notes, waits = {}, {}, {}, [], []
    wait_draws, last_base = [], {}
    for r in rows:
        op = r.get("op")
        if op == "RT_DRAW":
            last_base[r.get("model", "")] = r.get("base", 0)
            model = r.get("model", "")
            fields = []
            for f in r.get("fields", []):
                fields.append(dict(field=f["field"], chosen=f["chosen"], p=f.get("p"), p_model=f.get("p_model"),
                                   label=token_label(f["chosen"], f["field"], r.get("base", 0), clock0, model, system),
                                   forced=f.get("forced", False),
                                   top=[[tk, p, pm, token_label(tk, f["field"], r.get("base", 0), clock0, model, system)]
                                        for tk, p, pm in f.get("top", [])]))
            # v1.4: a SHAPE is relative to the BASS drawn just before it: name it from that bass ("D3 maj root x4")
            bass = next((f["chosen"] for f in r.get("fields", []) if f["field"] == "pitch"), None)
            if str(system).startswith("v1.4") and bass is not None and 11128 <= bass < 11256:
                b = pname(bass - 11128)
                for f in fields:
                    if f["field"] == "shape":
                        if "x" in f["label"]:
                            f["label"] = f"{b} {f['label']}"
                        for row in f["top"]:
                            if " x" in row[3]:
                                row[3] = f"{b} {row[3]}"
            rt_draws[r["r"]] = dict(model=model, t=round((r["t"] - t0) / 1000, 3), source=r.get("source", ""),
                                    context_len=r.get("context_len"), fields=fields)
        elif op == "OT_DRAW":
            steps = [dict(field=f["field"], chosen=f["chosen"], p=f.get("p"), p_model=f.get("p_model"),
                          label=ot_label(f["field"], f["chosen"]),
                          top=[[tk, p, pm, ot_label(f["field"], tk)] for tk, p, pm in f.get("top", [])])
                     for f in r.get("steps", [])]
            ot_draws[r["for"]] = dict(t=round((r["t"] - t0) / 1000, 3), instruments=r.get("instruments"),
                                      combo=r.get("combo"), steps=steps)
        elif op == "OT_NOTE":
            ot_from[r["o"]] = r.get("from")
        elif op == "RT_NOTE":
            rt_notes.append(dict(id=r["r"], start=round(cs_to_s(r["onset"]), 3),
                                 end=round(cs_to_s(r["onset"] + max(1, r.get("dur", 10))), 3),
                                 pitch=r["pitch"], vel=r.get("vel", 64), model=r.get("model", "")))
        elif op == "RT_WAIT":
            waits.append(dict(t=round((r["t"] - t0) / 1000, 3), decision=r.get("decision"), text=r.get("text", ""),
                              at=r.get("at"), a=r.get("a")))
            if r.get("decision") == "wait" and r.get("at") is not None:
                # a WAIT drawn (model 2): its span (the reference onset to its target) and its draws, labelled as the RT
                # draws are (2026-11-29: the sample viewer's WAITs lane); the base of the onset tokens: model 2's last
                base = last_base.get(r.get("model", "m2"), 0)
                fields = [dict(field=f["field"], chosen=f["chosen"], p=f.get("p"), p_model=f.get("p_model"),
                               label=token_label(f["chosen"], f["field"], base, clock0, "m2", system),
                               forced=f.get("forced", False),
                               top=[[tk, pp, pm, token_label(tk, f["field"], base, clock0, "m2", system)]
                                    for tk, pp, pm in f.get("top", [])],
                               full_top=[[tk, pm, token_label(tk, f["field"], base, clock0, "m2", system)]
                                         for tk, pm in f.get("full_top", [])])
                          for f in r.get("fields", [])]
                wait_draws.append(dict(id=f"w{len(wait_draws)}", start=round(cs_to_s(r["at"]), 3),
                                       end=round(cs_to_s(r.get("target", r["at"] + r.get("d", 0))), 3),
                                       pitch=60, vel=64, d=r.get("d"), k=r.get("k"), text=r.get("text", ""),
                                       drawn=round((r["t"] - t0) / 1000, 3), fields=fields, seq=len(waits) - 1))
    # RT_NOTE "model" is empty for some reductions: take the draw's
    for n in rt_notes:
        if not n["model"] and n["id"] in rt_draws:
            n["model"] = rt_draws[n["id"]]["model"]
        n["drawn"] = n["id"] in rt_draws
    # what became of each RT note (2026-11-29): "played" (an orchestra note from it sounded), "cut" (removed before
    # the OT voiced it: a new piano onset or a model switch replaced the drawn-ahead future), "cleared" (voiced, then
    # cleared from the play queue), "after end" (its onset is past the end of the render), or "not voiced"
    run_end_cs = max([r.get("clock", 0) for r in rows] or [0])
    cut_ids, from_of, played_o, dropped_o = set(), {}, set(), set()
    for r in rows:
        op = r.get("op")
        if op == "RT_CUT":
            cut_ids.update(r.get("removed", []))
        elif op == "OT_NOTE":
            from_of.setdefault(r.get("from"), []).append(r.get("o"))
        elif op == "MIDI_OUT" and r.get("kind") == "on" and r.get("o"):
            played_o.add(r["o"])
        elif op == "PLAY_DROP" and r.get("o"):
            dropped_o.add(r["o"])
    for n in rt_notes:
        os_ = from_of.get(n["id"], [])
        if any(o in played_o for o in os_):
            n["fate"] = "played"
        elif n["id"] in cut_ids:
            n["fate"] = "cut"
        elif os_ and all(o in dropped_o for o in os_):
            n["fate"] = "cleared"
        elif n["start"] * 100 > run_end_cs - 100:
            n["fate"] = "after end"
        else:
            n["fate"] = "not voiced"
    # OT: what was played (MIDI_OUT on / off), per instrument
    ot, sounding = {}, {}
    for r in rows:
        if r.get("op") != "MIDI_OUT":
            continue
        t = (r["t"] - t0) / 1000.0
        k = r.get("kind")
        if k == "on" and "instrument" in r:
            sounding.setdefault((r["instrument"], r["pitch"]), []).append((t, r.get("vel", 64), r.get("o")))
        elif k == "off" and "instrument" in r and sounding.get((r["instrument"], r["pitch"])):
            s, v, o = sounding[(r["instrument"], r["pitch"])].pop(0)
            ot.setdefault(r["instrument"], []).append((s, t, r["pitch"], v, o))
        elif k == "clear":
            for (ins, p), lst in sounding.items():
                for s, v, o in lst:
                    ot.setdefault(ins, []).append((s, t, p, v, o))
            sounding = {}
    end = max([r["t"] for r in rows] or [t0]) / 1000.0 - t0 / 1000.0
    for (ins, p), lst in sounding.items():
        for s, v, o in lst:
            ot.setdefault(ins, []).append((s, end, p, v, o))
    tracks = [dict(key="piano", name="Piano (input)", kind="piano", program=0,
                   notes=[dict(start=round(s, 3), end=round(e, 3), pitch=p, vel=v) for s, e, p, v in piano])]
    # free notes vs WAIT-fired notes (2026-11-29): a fired draw is precomputed, or decoded on the spot with no onset field
    # (the block's SDUR / BASS / SHAPE / SVEL); a group's other notes follow the drawn note they came with
    head_wait, head_start = False, None
    for n in rt_notes:
        d = rt_draws.get(n["id"])
        if d is not None:
            head_wait = d.get("source") == "precomputed" or not any(f["field"] == "onset" for f in d.get("fields", []))
            head_start = n["start"]
            n["wait"] = head_wait
        else:
            n["wait"] = head_wait and n["start"] == head_start
    wait_notes = [n for n in rt_notes if n["wait"]]
    if wait_notes:  # simultaneous: two lanes (continuation has no WAITs: one lane)
        tracks.append(dict(key="rt", name="RT free notes", kind="rt", program=0, notes=[n for n in rt_notes if not n["wait"]]))
        tracks.append(dict(key="rtwait", name="RT WAIT notes (fired)", kind="rt", program=0, notes=wait_notes))
    else:
        tracks.append(dict(key="rt", name="RT reduction (free notes)", kind="rt", program=0, notes=rt_notes))
    for ins in sorted(ot):
        notes = [dict(id=o, start=round(s, 3), end=round(e, 3), pitch=p, vel=v, src=ot_from.get(o))
                 for s, e, p, v, o in sorted(ot[ins])]
        tracks.append(dict(key=f"ot{ins}", name=INSTRUMENTS.get(ins, f"instrument {ins}"), kind="ot", instrument=ins,
                           program=GM.get(ins, 0), notes=notes))
    # what became of each WAIT: the first fire / expiry / miss / late after it (before the next WAIT), and the early
    # piano onsets that came in while it was pending
    for w in wait_draws:
        w["outcome"], w["early"] = "pending at the end", 0
        for e in waits[w["seq"] + 1:]:
            if e["decision"] == "wait":
                w["outcome"] = "replaced by the next WAIT (no fire)"
                break
            if e["decision"] == "early":
                w["early"] += 1
            elif e["decision"] in ("fire", "expired", "miss", "late", "short"):
                w["outcome"] = e["decision"]
                break
    if wait_draws:
        tracks.insert(next((i for i, t in enumerate(tracks) if t["kind"] == "ot"), len(tracks)),
                      dict(key="waits", name="WAITs (model 2)", kind="wait", program=0, notes=wait_draws))
    return dict(tracks=tracks, rt_draws=rt_draws, ot_draws=ot_draws, waits=waits, params=live_params(rows, t0),
                duration=round(max([end] + [n["end"] for t in tracks for n in t["notes"]]), 2), prompt_s=prompt_s)


def live_params(rows, t0):
    """The parameters that change while the app runs, as step series [[t (s), value], ...] grouped into lanes:
    TD (target, measured by the RT controller, measured after the OT), the logit-TD gamma per model, the OT's
    tremolo bonus, and the tau / tau' each model drew with (RT_DRAW "taus"; -1 = that bias not applied yet)."""
    series = {}

    def add(group, label, t, v):
        if v is None:
            return
        s = series.setdefault((group, label), [])
        pt = [round((t - t0) / 1000, 3), round(float(v), 4)]
        s.append(pt)

    names = {"m1": "model 1", "m2": "model 2", "m1e": "model 1", "m2e": "model 2"}
    od_v2 = any(r.get("op") == "OD_CTRL" and r.get("v") == 2 for r in rows)  # OD v2: OD per second from OD_CTRL
    for r in rows:
        op = r.get("op")
        if op == "TD_CTRL":
            m = names.get(r.get("model"), r.get("model"))
            if r.get("td"):  # 0 = AUTO: no target
                add("TD", "target", r["t"], r.get("td"))
            if r.get("model") == "m1":
                add("TD", "measured (RT controller)", r["t"], r.get("measured"))
            add("γ (logit TD)", m, r["t"], r.get("gamma"))
            if r.get("why") == "tremolo first":  # gamma held 2 s so the OT's tremolo bonus acts first
                add("γ (logit TD)", f"{m} held: tremolo first", r["t"], r.get("gamma"))
            if r.get("why") == "size first":  # v1.4: gamma held 2 s more so the size bias acts first
                add("γ (logit TD)", f"{m} held: size first", r["t"], r.get("gamma"))
            if "size_bias" in r and r.get("model") == "m1":  # v1.4: one size bias for both models
                add("Size bias (v1.4)", "bonus x (N - 1)", r["t"], r["size_bias"])
                if r.get("size_held"):
                    add("Size bias (v1.4)", "held: tremolo first", r["t"], r["size_bias"])
        elif op == "OD_CTRL" and r.get("v") == 2:
            m = names.get(r.get("model"), r.get("model"))
            if r.get("model") == "m1":
                if r.get("od_target"):
                    add("OD (onsets per s)", "target", r["t"], r["od_target"])
                if (r.get("od") or -1) >= 0:
                    add("OD (onsets per s)", "measured ((n - 1) / span, last 10 in 3 s)", r["t"], r["od"])
                if r.get("guard_left"):
                    add("OD (onsets per s)", "guard on", r["t"], r.get("od_target"))
            add("γ (logit TD)", m, r["t"], r.get("gamma"))
        elif op == "OD_GUARD":
            add("OD guard", "on (1) / off (0)", r["t"], 1 if r.get("on") else 0)
        elif op == "CD_CTRL":
            # v1.4 DensitySplit (Nov 27 2026): TD = OD x CD; OD from this record (the OD controller's window), CD as
            # realised (the window's B x N x T) and as the controller estimates it, and its four levers
            if r.get("od_target") and not od_v2:
                add("OD (onsets per 2 s)", "target", r["t"], r["od_target"])
            if (r.get("od") or -1) >= 0 and not od_v2:
                add("OD (onsets per 2 s)", "measured", r["t"], r["od"])
            if r.get("cd_target"):
                add("CD (events per onset)", "target", r["t"], r["cd_target"])
                if "N_window" in r and r.get("why") not in ("not drawing", "off", "clock stopped", "no reading"):
                    add("CD (events per onset)", "measured (window B x N x T)", r["t"],
                        r.get("B_window", 1.0) * r["N_window"] * r.get("T_window", 1.0))
                    add("CD (events per onset)", "controller's estimate", r["t"], r.get("cd"))
                    add("CD factors (window)", "B items per onset", r["t"], r.get("B_window"))
                    add("CD factors (window)", "N notes per item", r["t"], r.get("N_window"))
                    add("CD factors (window)", "T events per note", r["t"], r.get("T_window"))
            # CD v2 names (alpha size, beta stack, theta tremolo, delta length); older runs: tremolo / size / length
            for k, old_k, label in (("alpha", "size", "α size"), ("beta", "beta", "β stack"), ("theta", "tremolo", "θ tremolo"),
                                    ("delta", "length", "δ length")):
                add("CD levers", label, r["t"], r.get(k, r.get(old_k)))
        elif op == "OT_TD":
            if r.get("td"):
                add("TD", "target", r["t"], r.get("td"))
            if (r.get("measured") or -1) >= 0:
                add("TD", "measured after the OT", r["t"], r.get("measured"))
            add("OT tremolo bonus", "tremolo bias", r["t"], r.get("tremolo_bias"))
        elif op == "RT_DRAW" and isinstance(r.get("taus"), dict):
            m = names.get(r.get("model"), r.get("model"))
            tau = r["taus"]
            for key, group, label in (("pitch_tau", "Pitch τ, τ′", "τ"), ("pitch_tau_prime", "Pitch τ, τ′", "τ′"),
                                      ("dur_tau", "Duration τ, τ′", "τ"), ("dur_tau_prime", "Duration τ, τ′", "τ′"),
                                      ("gap_tau", "Onset-gap τ", "τ")):
                v = tau.get(key, -1)
                if v is not None and v >= 0:
                    add(group, f"{m} {label}", r["t"], v)
            mix = tau.get("mix")
            if isinstance(mix, dict):
                for b, band in enumerate(("below C3", "C3–C5", "C5 and up")):
                    g = f"Register mix: {band}"
                    add(g, "target", r["t"], mix["target"][b])
                    if mix.get("notes", 0) >= 4:  # the controller's minimum: below it the share is not steered yet
                        add(g, f"{m} current (last 16 notes)", r["t"], mix["measured"][b])
                    add("Register mix offsets", f"{m} {band}", r["t"], mix["offset"][b])
    # the target TD: one series (TD_CTRL and OT_TD both report it); keep it sorted
    order = ["TD", "OD (onsets per s)", "OD guard", "OD (onsets per 2 s)", "CD (events per onset)", "CD factors (window)", "CD levers", "γ (logit TD)", "OT tremolo bonus", "Size bias (v1.4)", "Register mix: C5 and up", "Register mix: C3–C5",
             "Register mix: below C3", "Register mix offsets", "Pitch τ, τ′", "Duration τ, τ′", "Onset-gap τ"]
    groups = []
    for g in order:
        lines = [dict(label=l, points=sorted(pts)) for (gg, l), pts in series.items() if gg == g]
        if lines:
            groups.append(dict(name=g, lines=sorted(lines, key=lambda x: x["label"])))
    return groups


# ---------------------------------------------------------------- jobs

class Jobs:
    def __init__(self, a):
        self.a, self.lock, self.jobs, self.busy = a, threading.Lock(), {}, threading.Lock()

    def start(self, req):
        sample = req.get("sample", "")
        if not os.path.exists(os.path.join(SAMPLES, sample, "input.mid")):
            raise ValueError("unknown sample " + sample)
        if req.get("system") not in SYSTEMS:
            raise ValueError("unknown system")
        jid = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{req['system']}_{req.get('mode', 'simultaneous')[:4]}_{sample}"
        job = dict(id=jid, state="queued", log=[], req=req)
        with self.lock:
            self.jobs[jid] = job
        threading.Thread(target=self.run, args=(job,), daemon=True).start()
        return jid

    def run(self, job):
        with self.busy:  # one at a time: the app runs in real time
            job["state"] = "running"
            req, a = job["req"], self.a
            out = os.path.join(a.out, job["id"])
            os.makedirs(out, exist_ok=True)
            settings = req.get("settings", {})
            json.dump(req, open(os.path.join(out, "request.json"), "w"), indent=1)
            json.dump(settings, open(os.path.join(out, "settings.json"), "w"), indent=1)
            mid = os.path.join(SAMPLES, req["sample"], "input.mid")
            mode = req.get("mode", "simultaneous")
            prompt_s = float(req.get("prompt_s", 5.0))
            cmd = [a.render, "--app", APP, "--models", a.models, "--system", req["system"], "--mode", mode,
                   "--input", mid, "--oplog", os.path.join(out, "oplog.jsonl.gz"),
                   "--settings", os.path.join(out, "settings.json"), "--prompt-s", str(prompt_s),
                   "--seconds", str(float(req.get("seconds", 15.0))), "--tail-s", str(float(req.get("tail_s", 3.0)))]
            job["log"].append(" ".join(cmd))
            try:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                with open(os.path.join(out, "stdout.txt"), "w") as log:
                    for line in p.stdout:
                        log.write(line)
                        job["log"].append(line.rstrip())
                p.wait()
                rows = read_oplog(os.path.join(out, "oplog.jsonl.gz"))
                if p.returncode != 0 or not rows:
                    raise RuntimeError(f"sample_render exited {p.returncode}")
                notes, _ = read_midi(mid)
                if mode == "continuation":
                    notes = [(s, min(e, prompt_s), pi, v) for s, e, pi, v in notes if s < prompt_s]
                res = parse(rows, notes, prompt_s, req.get("system"))  # simultaneous: the piano-only lead-in
                res.update(id=job["id"], request=req)
                json.dump(res, open(os.path.join(out, "result.json"), "w"))
                job["result"], job["state"] = res, "done"
            except Exception as e:  # noqa: BLE001 - report anything to the page
                job["log"].append(f"error: {e}")
                job["state"] = "failed"

    def status(self, jid, with_result):
        with self.lock:
            j = self.jobs.get(jid)
        if j is None:
            return None
        out = dict(id=j["id"], state=j["state"], log=j["log"][-12:])
        if with_result and j["state"] == "done":
            out["result"] = j["result"]
        return out

    def history(self):
        runs = []
        if os.path.isdir(self.a.out):
            for d in sorted(os.listdir(self.a.out), reverse=True):
                if os.path.exists(os.path.join(self.a.out, d, "result.json")):
                    runs.append(d)
        return runs[:200]


def handler(jobs):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")  # the Desktop copy is opened from file://
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send(204, b"")

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = urllib.parse.parse_qs(u.query)
            if u.path in ("/", "/index.html", "/sample_viewer.html"):
                return self.send(200, open(os.path.join(HERE, "sample_viewer.html"), "rb").read(), "text/html")
            if u.path == "/api/config":
                return self.send(200, dict(samples=samples(), systems=systems(), instruments=INSTRUMENTS,
                                           gm=GM, render=jobs.a.render, models=jobs.a.models))
            if u.path == "/api/job":
                s = jobs.status(q.get("id", [""])[0], q.get("result", ["0"])[0] == "1")
                return self.send(200 if s else 404, s or dict(error="no such job"))
            if u.path == "/api/history":
                return self.send(200, dict(runs=jobs.history()))
            if u.path == "/api/run":
                d = os.path.basename(q.get("id", [""])[0])
                f = os.path.join(jobs.a.out, d, "result.json")
                return self.send(200, open(f, "rb").read()) if os.path.exists(f) else self.send(404, dict(error="no run"))
            return self.send(404, dict(error="not found"))

        def do_POST(self):
            u = urllib.parse.urlparse(self.path)
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/generate":
                    return self.send(200, dict(id=jobs.start(req)))
            except Exception as e:  # noqa: BLE001
                return self.send(400, dict(error=str(e)))
            return self.send(404, dict(error="not found"))
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8810)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--render", default=os.path.join(REPO, "build/tools/SampleRender_artefacts/Release/sample_render"))
    ap.add_argument("--models", default=os.path.expanduser("~/Documents/virtual_orch_models"))
    ap.add_argument("--out", default=os.path.expanduser("~/sample_viewer_runs"))
    ap.add_argument("--parse", help="parse an existing run dir (oplog.jsonl.gz + request.json) and print a summary")
    a = ap.parse_args()
    if a.parse:
        req = json.load(open(os.path.join(a.parse, "request.json")))
        notes, _ = read_midi(os.path.join(SAMPLES, req["sample"], "input.mid"))
        res = parse(read_oplog(os.path.join(a.parse, "oplog.jsonl.gz")), notes, None, req.get("system"))
        for t in res["tracks"]:
            print(f"{t['name']:24s} {len(t['notes'])} notes")
        print(len(res["rt_draws"]), "RT draws,", len(res["ot_draws"]), "OT draws")
        for g in res["params"]:
            for ln in g["lines"]:
                vs = [v for _, v in ln["points"]]
                print(f"  {g['name']:18s} {ln['label']:28s} {len(vs):4d} points, {min(vs):.3g}..{max(vs):.3g}")
        return
    if not os.path.exists(a.render):
        print(f"warning: no sample_render at {a.render} (build it: cmake --build build --target SampleRender)")
    os.makedirs(a.out, exist_ok=True)
    srv = http.server.ThreadingHTTPServer((a.host, a.port), handler(Jobs(a)))
    print(f"sample viewer: http://localhost:{a.port}/  (runs in {a.out})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
