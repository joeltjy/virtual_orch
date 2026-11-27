#!/usr/bin/env python3
"""OD / CD match per run of a DensitySplit sweep (2026-11-27).

    python3 tools/sample_viewer/split_stats.py ~/sample_viewer_runs/td_split_sweep.json [--from 10]

Per run: OD and CD time-in-band (|log2(measured / target)| <= 0.5, i.e. within x1.41) and mean |log2 error| over
the readings from --from s (after the prompt + settling) to the end, the late medians of B, N, T, and the levers at
the end. The summary line is what the iterations compare.
"""

import argparse
import gzip
import json
import math
import os
import statistics as st


def rows(run_dir):
    out = []
    t0 = None
    for line in gzip.open(os.path.join(run_dir, "oplog.jsonl.gz"), "rt"):
        r = json.loads(line)
        if r.get("op") == "SAMPLE_T0":
            t0 = r["t"]
        if r.get("op") == "CD_CTRL":
            # the realised CD: the window's counted N (iteration 5 logs the model's expected N as "N")
            if "N_window" in r and r.get("N"):
                for k in ("B", "T"):  # iteration 9 logs the expectations as B / T and the counts as *_window
                    if k + "_window" in r:
                        r[k] = r[k + "_window"]
                r["cd"] = r.get("B", 1.0) * r["N_window"] * r.get("T", 1.0)
                r["N"] = r["N_window"]
            out.append(r)
    t0 = t0 if t0 is not None else 0.0
    for r in out:
        r["s"] = (r["t"] - t0) / 1000.0
    return out


def err(v, target):
    return abs(math.log2(max(v, 0.25) / target))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--runs", default=os.path.expanduser("~/sample_viewer_runs"))
    ap.add_argument("--from", dest="t_from", type=float, default=10.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sweep = json.load(open(a.sweep))
    table = []
    for run in sweep["runs"]:
        d = os.path.join(a.runs, run["id"])
        if run.get("state") != "done" or not os.path.exists(os.path.join(d, "oplog.jsonl.gz")):
            continue
        rs = [r for r in rows(d) if r["s"] >= a.t_from]
        od = [(r["od"], r["od_target"]) for r in rs if r.get("od", -1) >= 0 and r.get("od_target")]
        cd = [(r["cd"], r["cd_target"]) for r in rs
              if r.get("why") not in ("not drawing", "off", "clock stopped", "no reading") and r.get("cd_target")]
        td = [(r["ot_td"], r["td"]) for r in rs if r.get("ot_td", -1) >= 0 and r.get("td")]
        if not rs:
            continue
        def band(x):
            return sum(1 for v, t in x if err(v, t) <= 0.5) / len(x) if x else 0.0
        def mae(x):
            return st.mean(err(v, t) for v, t in x) if x else 9.9
        last = rs[-1]
        med = lambda k: st.median(r[k] for r in rs) if rs else float("nan")
        row = dict(id=run["id"], sample=run["sample"], preset=run["preset"], td=run["td"],
                   od_target=last.get("od_target"), cd_target=last.get("cd_target"),
                   od_band=band(od), od_mae=mae(od), od_med=st.median(v for v, _ in od) if od else None,
                   cd_band=band(cd), cd_mae=mae(cd), cd_med=st.median(v for v, _ in cd) if cd else None,
                   td_band=band(td), td_mae=mae(td),
                   B=med("B"), N=med("N"), T=med("T"),
                   trem=last.get("theta", last.get("tremolo")), size=last.get("alpha", last.get("size")), beta=last.get("beta"),
                   at_limit=sum(1 for r in rs if r.get("why") == "all at limit") / len(rs))
        table.append(row)
    print(f"{'preset':11s} {'TD':>4s} {'sample':18s} | {'OD*':>4s} {'ODmed':>6s} {'in':>4s} | {'CD*':>5s} {'CDmed':>6s} {'in':>4s} |"
          f" {'B':>4s} {'N':>4s} {'T':>4s} | {'trem':>5s} {'size':>5s} {'beta':>5s} lim")
    for r in table:
        f = lambda v, w=6, p=1: f"{v:{w}.{p}f}" if isinstance(v, (int, float)) and v is not None else " " * (w - 1) + "-"
        print(f"{r['preset']:11s} {r['td']:>4} {r['sample']:18s} | {r['od_target']:>4} {f(r['od_med'])} {r['od_band']:4.0%} |"
              f" {r['cd_target']:5.1f} {f(r['cd_med'])} {r['cd_band']:4.0%} | {r['B']:4.2f} {r['N']:4.1f} {r['T']:4.1f} |"
              f" {r['trem']:5.2f} {r['size']:5.2f} {r['beta']:5.2f} {r['at_limit']:3.0%}")
    if table:
        n = len(table)
        print(f"\nSUMMARY ({n} runs, from {a.t_from:g} s): OD in band {st.mean(r['od_band'] for r in table):.0%}"
              f" (mean |log2 err| {st.mean(r['od_mae'] for r in table):.2f}) · CD in band {st.mean(r['cd_band'] for r in table):.0%}"
              f" (mae {st.mean(r['cd_mae'] for r in table):.2f}) · TD in band {st.mean(r['td_band'] for r in table):.0%}"
              f" (mae {st.mean(r['td_mae'] for r in table):.2f}) · runs with both OD and CD >= 60% in band:"
              f" {sum(1 for r in table if r['od_band'] >= 0.6 and r['cd_band'] >= 0.6)}")
        by = {}
        for r in table:
            by.setdefault(r["preset"], []).append(r)
        for p, rs in by.items():
            print(f"  {p:11s} OD {st.mean(r['od_band'] for r in rs):4.0%}  CD {st.mean(r['cd_band'] for r in rs):4.0%}")
    if a.json:
        json.dump(table, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
