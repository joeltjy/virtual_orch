#!/usr/bin/env python3
"""OD (onsets per second) of an OD-only sweep, measured independently of the controller (2026-11-27).

    python3 tools/sample_viewer/od_stats.py ~/sample_viewer_runs/od_v2test_v2.json [more sweeps ...]

OD as defined with Joel: the distinct onsets of the reduction (RT_NOTE onsets) in the 3 s of music ending at time t,
OD(t) = (n - 1) / (last - first) in seconds with n >= 5; with fewer, n / 3 s (too sparse). Sampled every 0.25 s of music; the in-band
share, the error and the runaway are scored from 6.5 s after the continuation starts (the model gets time to adjust),
the time to the band from 2 s. Per run: the share of readings within x1.41 of the target (|log2| <= 0.5), the
mean |log2 error|, the median OD, the music time until OD is first in band, the longest stretch beyond 4x (or under
1/4x) the target, the guard trips, and the gamma range of model 1.
"""

import argparse
import gzip
import json
import math
import os
import statistics as st


WARMUP_CS = 650  # in-band is scored from 6.5 s into the continuation


def od_at(onsets, t_cs, window=300):
    w = [o for o in onsets if t_cs - window < o <= t_cs]
    if len(w) < 5:  # too sparse: n / 3 s once there is drawn music before the window (as the controller reads it)
        return len(w) * 100.0 / window if any(o <= t_cs - window for o in onsets) else None
    if w[-1] == w[0]:
        return None
    return (len(w) - 1) * 100.0 / (w[-1] - w[0])


def score(run_dir, target, prompt_s, seconds):
    rows = [json.loads(line) for line in gzip.open(os.path.join(run_dir, "oplog.jsonl.gz"), "rt")]
    if not target:  # a TD / preset sweep: the OD target the controller logged (per second)
        target = next((r["od_target"] for r in rows if r.get("op") == "OD_CTRL" and r.get("v") == 2 and r.get("od_target")), 0)
        if not target:
            return None
    onsets = sorted({r["onset"] for r in rows if r.get("op") == "RT_NOTE"})
    start, end = int(prompt_s * 100), int((prompt_s + seconds) * 100)
    times = list(range(start + 200, end + 1, 25))
    ods_all = [(t, od_at(onsets, t)) for t in times]
    # the score starts WARMUP_CS into the continuation (Joel: give the model time to adjust); the time to the band
    # is still from the start
    ods = [(t, v) for t, v in ods_all if t >= start + WARMUP_CS]
    have = [(t, v) for t, v in ods if v is not None]
    errs = [abs(math.log2(max(v, 0.05) / target)) for _, v in have]
    first_in = next((t for t, v in ods_all if v is not None and abs(math.log2(max(v, 0.05) / target)) <= 0.5), None)
    # the longest run of consecutive samples beyond 4x / under 1/4x
    longest = cur = 0
    for _, v in ods:
        cur = cur + 1 if v is not None and (v > 4 * target or v < target / 4) else 0
        longest = max(longest, cur)
    guards = sum(1 for r in rows if r.get("op") == "OD_GUARD" and r.get("on"))
    g1 = [r["gamma"] for r in rows if r.get("op") in ("OD_CTRL", "TD_CTRL") and r.get("model") == "m1" and "gamma" in r]
    return dict(target=target, in_band=sum(e <= 0.5 for e in errs) / len(errs) if errs else 0.0,
                mae=st.mean(errs) if errs else float("nan"),
                median=st.median(v for _, v in have) if have else float("nan"),
                no_reading=1 - len(have) / len(ods) if ods else 1.0,
                first_in=(first_in - start) / 100 if first_in is not None else None,
                runaway_s=longest * 0.25, guards=guards,
                gmin=min(g1) if g1 else 0.0, gmax=max(g1) if g1 else 0.0,
                onsets=sum(1 for o in onsets if start <= o <= end))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweeps", nargs="+")
    ap.add_argument("--runs", default=os.path.expanduser("~/sample_viewer_runs"))
    a = ap.parse_args()
    for path in a.sweeps:
        sw = json.load(open(path))
        print(f"\n== {os.path.basename(path)}")
        print(f"{'sample':18s} {'OD*':>4s} | {'in band':>7s} {'mae':>5s} {'median':>6s} {'no rd':>5s} {'1st in':>6s}"
              f" {'>4x s':>5s} {'guard':>5s} | {'gamma m1':>12s} {'onsets':>6s}")
        tab = []
        for run in sw["runs"]:
            d = os.path.join(a.runs, run["id"])
            if run.get("state") != "done" or not os.path.exists(os.path.join(d, "oplog.jsonl.gz")):
                continue
            req = json.load(open(os.path.join(d, "request.json")))
            r = score(d, run.get("od_target"), req.get("prompt_s", 5), req.get("seconds", 25))
            if r is None:
                continue
            tab.append(r)
            fi = f"{r['first_in']:6.2f}" if r["first_in"] is not None else "   -  "
            print(f"{run['sample']:18s} {r['target']:4g} | {r['in_band']:7.0%} {r['mae']:5.2f} {r['median']:6.2f}"
                  f" {r['no_reading']:5.0%} {fi} {r['runaway_s']:5.2f} {r['guards']:5d} |"
                  f" {r['gmin']:5.1f}..{r['gmax']:5.1f} {r['onsets']:6d}")
        if tab:
            print(f"SUMMARY: in band {st.mean(r['in_band'] for r in tab):.0%} · mae {st.mean(r['mae'] for r in tab):.2f}"
                  f" · longest runaway mean {st.mean(r['runaway_s'] for r in tab):.2f} s"
                  f" · guard trips {sum(r['guards'] for r in tab)}")


if __name__ == "__main__":
    main()
