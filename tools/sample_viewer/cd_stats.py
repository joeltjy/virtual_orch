#!/usr/bin/env python3
"""CD (events per onset) of a sweep, measured independently of the controller (2026-11-27), as od_stats.py does OD.

    python3 tools/sample_viewer/cd_stats.py ~/sample_viewer_runs/td_split_examples5.json [more sweeps ...]

CD(t) = B x N x T over the music before t, in the same window as OD (the 3 s of music ending at t; with fewer than 5
distinct onsets there, the last 5 onsets before t, so a sparse passage still gets a reading):
  - B x N = reduction notes / distinct onsets (RT_NOTE: a group's notes are logged one by one);
  - T = orchestra events / orchestra notes over the OT notes of the same window, by the meter's rule: a plain note is
    1 event if it starts in the window, a tremolo note (instrument 4) 8 events per second of its overlap with it.
Offline every note is orchestrated, so B, N and T describe the same notes (live, T is only known up to playback).
Sampled every 0.25 s of music from 2 s after the continuation starts to its end. Per run: the share of readings
within x1.41 of the target (|log2| <= 0.5), the mean |log2 error|, the median CD, the music time until CD is first
in band, and the longest stretch beyond 4x (or under 1/4x) the target.
"""

import argparse
import bisect
import gzip
import json
import math
import os
import statistics as st

TREMOLO = 4          # OrchestraTdMeter::kTremoloLocalId
PER_CS = 8.0 / 100.0  # tremolo events per cs held
WINDOW = 300
MIN_ONSETS = 5


def cd_at(t, onsets, red_by_onset, ot):
    i = bisect.bisect_right(onsets, t)
    w = [o for o in onsets[:i] if o > t - WINDOW]
    if len(w) < MIN_ONSETS:
        w = onsets[max(0, i - MIN_ONSETS):i]
        if len(w) < MIN_ONSETS:
            return None
    lo, hi = w[0], w[-1]
    bn = sum(red_by_onset[o] for o in w) / len(w)
    events = notes = 0.0
    for onset, dur, trem in ot:
        if trem:
            ov = min(onset + max(dur, 1), hi + 1) - max(onset, lo)
            if ov > 0:
                events += PER_CS * ov
                notes += 1
        elif lo <= onset <= hi:
            events += 1
            notes += 1
    t_factor = events / notes if notes else 1.0
    return bn * t_factor


def score(run_dir, prompt_s, seconds):
    rows = [json.loads(line) for line in gzip.open(os.path.join(run_dir, "oplog.jsonl.gz"), "rt")]
    targets = [r["cd_target"] for r in rows if r.get("op") == "CD_CTRL" and r.get("cd_target")]
    if not targets:
        return None
    target = st.median(targets)
    red_by_onset = {}
    for r in rows:
        if r.get("op") == "RT_NOTE":
            red_by_onset[r["onset"]] = red_by_onset.get(r["onset"], 0) + 1
    onsets = sorted(red_by_onset)
    ot = [(r["onset"], r.get("dur", 1), r.get("instrument") == TREMOLO) for r in rows
          if r.get("op") == "OT_NOTE" and str(r.get("from", "")).startswith("r")]
    start, end = int(prompt_s * 100), int((prompt_s + seconds) * 100)
    times = list(range(start + 200, end + 1, 25))
    cds = [(t, cd_at(t, onsets, red_by_onset, ot)) for t in times]
    have = [(t, v) for t, v in cds if v is not None]
    errs = [abs(math.log2(max(v, 0.05) / target)) for _, v in have]
    first_in = next((t for t, v in have if abs(math.log2(max(v, 0.05) / target)) <= 0.5), None)
    longest = cur = 0
    for _, v in cds:
        cur = cur + 1 if v is not None and (v > 4 * target or v < target / 4) else 0
        longest = max(longest, cur)
    return dict(target=target, in_band=sum(e <= 0.5 for e in errs) / len(errs) if errs else 0.0,
                mae=st.mean(errs) if errs else float("nan"),
                median=st.median(v for _, v in have) if have else float("nan"),
                no_reading=1 - len(have) / len(cds) if cds else 1.0,
                first_in=(first_in - start) / 100 if first_in is not None else None,
                runaway_s=longest * 0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweeps", nargs="+")
    ap.add_argument("--runs", default=os.path.expanduser("~/sample_viewer_runs"))
    a = ap.parse_args()
    for path in a.sweeps:
        sw = json.load(open(os.path.expanduser(path)))
        prompt_s, seconds = sw.get("prompt", 5.0), sw.get("seconds", 25.0)
        print(f"== {os.path.basename(path)}")
        print(f"{'preset':11s} {'TD':>4s} {'sample':18s} | {'CD*':>5s} {'med':>5s} {'in':>4s} {'mae':>5s} {'first':>5s} {'4x s':>5s} {'none':>4s}")
        table = []
        for run in sw["runs"]:
            d = os.path.join(a.runs, run["id"])
            if run.get("state") != "done" or not os.path.exists(os.path.join(d, "oplog.jsonl.gz")):
                continue
            req = os.path.join(d, "request.json")
            if os.path.exists(req):
                r = json.load(open(req))
                prompt_s, seconds = r.get("prompt_s", prompt_s), r.get("seconds", seconds)
            s = score(d, prompt_s, seconds)
            if s is None:
                continue
            s.update(preset=run.get("preset") or "(none)", td=run.get("td"), sample=run.get("sample"))
            table.append(s)
            fi = f"{s['first_in']:5.1f}" if s["first_in"] is not None else "    -"
            print(f"{s['preset']:11s} {str(s['td']):>4s} {s['sample']:18s} | {s['target']:5.1f} {s['median']:5.1f} "
                  f"{s['in_band']:4.0%} {s['mae']:5.2f} {fi} {s['runaway_s']:5.1f} {s['no_reading']:4.0%}")
        if table:
            print(f"SUMMARY ({len(table)} runs): CD in band {st.mean(r['in_band'] for r in table):.0%} · "
                  f"mean |log2 err| {st.mean(r['mae'] for r in table):.2f} · runs >= 60% in band: "
                  f"{sum(1 for r in table if r['in_band'] >= 0.6)} · longest beyond 4x: {max(r['runaway_s'] for r in table):.1f} s")


if __name__ == "__main__":
    main()
