#!/usr/bin/env python3
"""OD over time for an OD-only sweep: one row per OD target, one column per sample (2026-11-27).

    python3 tools/sample_viewer/od_plot.py SWEEP.json [--out od_examples.png]

Top of each cell: OD measured as defined with Joel (distinct reduction onsets in the 3 s of music ending at t,
(n - 1) / (last - first) with n >= 5, else n / 3 s), the target, and the in-band zone (x1.41 either side); the runaway
guard, if it ran, shaded. Below it: model 1's gamma, on its own axis (never a second y-scale on the OD plot).
"""

import argparse
import gzip
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import od_stats  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES1, SERIES2 = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 (dataviz reference palette)
BAND, GUARD = "#ecebe7", "#f6d9cc"


def logged_target(rows):
    return next((r["od_target"] for r in rows if r.get("op") == "OD_CTRL" and r.get("v") == 2 and r.get("od_target")), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", nargs="?")
    ap.add_argument("--runs", default=os.path.expanduser("~/sample_viewer_runs"))
    ap.add_argument("--out", default="od_examples.png")
    ap.add_argument("--ids", nargs="+", default=None, help="these run ids, in this order, two to a row (any sweep)")
    ap.add_argument("--labels", nargs="+", default=None, help="a title prefix per id (e.g. weak / random)")
    a = ap.parse_args()
    if a.ids:
        runs = []
        for rid in a.ids:
            req = json.load(open(os.path.join(a.runs, rid, "request.json")))
            st = req.get("settings", {})
            runs.append({"id": rid, "sample": req["sample"], "od_target": st.get("odTarget", 0),
                         "preset": st.get("moodPreset") or "", "state": "done"})
        ncols, nrows = 2, (len(runs) + 1) // 2
        place = {r["id"]: (i // 2, i % 2) for i, r in enumerate(runs)}
    else:
        sw = json.load(open(a.sweep))
        runs = [r for r in sw["runs"] if r.get("state") == "done"]
        samples = list(dict.fromkeys(r["sample"] for r in runs))
        targets = sorted({r["od_target"] for r in runs})
        ncols, nrows = len(samples), len(targets)
        place = {r["id"]: (targets.index(r["od_target"]), samples.index(r["sample"])) for r in runs}
    fig = plt.figure(figsize=(6.2 * ncols, 3.4 * nrows), facecolor=SURFACE)
    outer = fig.add_gridspec(nrows, ncols, hspace=0.42, wspace=0.12)
    for k, run in enumerate(runs):
        row, col = place[run["id"]]
        d = os.path.join(a.runs, run["id"])
        req = json.load(open(os.path.join(d, "request.json")))
        rows = [json.loads(line) for line in gzip.open(os.path.join(d, "oplog.jsonl.gz"), "rt")]
        t0 = next(r["t"] for r in rows if r.get("op") == "SAMPLE_T0")
        onsets = sorted({r["onset"] for r in rows if r.get("op") == "RT_NOTE"})
        p0, p1 = int(req["prompt_s"] * 100), int((req["prompt_s"] + req["seconds"]) * 100)
        target = run["od_target"] or logged_target(rows)
        ts, vs = [], []
        for t in range(p0 + 100, p1 + 1, 10):
            v = od_stats.od_at(onsets, t)
            ts.append(t / 100)
            vs.append(v if v is not None else float("nan"))
        sc = od_stats.score(d, target, req["prompt_s"], req["seconds"])
        inner = outer[row, col].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        gx = fig.add_subplot(inner[1], sharex=ax)
        for x in (ax, gx):
            x.set_facecolor(SURFACE)
            for s in ("top", "right"):
                x.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                x.spines[s].set_color(GRID)
            x.tick_params(colors=INK2, labelsize=8)
            x.grid(axis="y", color=GRID, linewidth=0.6)
        ax.axhspan(target / 2 ** 0.5, target * 2 ** 0.5, color=BAND, zorder=0)
        # the guard, in music time: from each trip to the 10th onset after it
        for g in [r for r in rows if r.get("op") == "OD_GUARD" and r.get("on")]:
            later = [o for o in onsets if o > g["onset"]][:10]
            ax.axvspan(g["onset"] / 100, (later[-1] if later else g["onset"]) / 100, color=GUARD, zorder=0)
        ax.axhline(target, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.axvline((p0 + od_stats.WARMUP_CS) / 100, color=GRID, linewidth=1.2)  # scored from here
        ax.plot(ts, vs, color=SERIES1, linewidth=2, solid_capstyle="round")
        ax.set_yscale("log", base=2)
        ax.set_ylim(target / 6, target * 6)
        ax.set_yticks([target / 4, target / 2, target, target * 2, target * 4])
        ax.set_yticklabels([f"{v:g}" for v in (target / 4, target / 2, target, target * 2, target * 4)])
        ax.tick_params(labelbottom=False)
        label = (a.labels[k] + " · ") if a.labels and k < len(a.labels) else ""
        preset = (run.get("preset") or "") + " · " if run.get("preset") else ""
        ax.set_title(f"{label}{preset}{run['sample']} · OD* {target:g}/s · in band {sc['in_band'] * (1 - sc['no_reading']):.0%}",
                     fontsize=9.5, color=INK, loc="left")
        if col == 0:
            ax.set_ylabel("OD (onsets / s)", fontsize=8.5, color=INK2)
        # gamma at the music time it acts from: the draw frontier (newest drawn onset) at the update, not the wall
        # clock (the RT draws ~4 s ahead); before the first draw, the update's wall time
        notes = sorted((r["t"], r["onset"]) for r in rows if r.get("op") == "RT_NOTE")
        def frontier(t):
            f = [o for tt, o in notes if tt <= t]
            return max(f) / 100 if f else (t - t0) / 1000
        g1 = [(frontier(r["t"]), r["gamma"]) for r in rows if r.get("op") == "OD_CTRL" and r.get("model") == "m1"]
        g1.sort()
        if g1:
            gx.step([x for x, _ in g1], [y for _, y in g1], where="post", color=SERIES2, linewidth=1.6)
        gx.axhline(0, color=GRID, linewidth=0.8)
        gx.set_ylim(-7, 21 if max((y for _, y in g1), default=0) > 8 else 9)
        if col == 0:
            gx.set_ylabel("γ (model 1)", fontsize=8.5, color=INK2)
        if row == nrows - 1:
            gx.set_xlabel("music time (s; the continuation starts at the prompt's end)", fontsize=8.5, color=INK2)
        gx.set_xlim(p0 / 100, p1 / 100)
    handles = [plt.Line2D([], [], color=SERIES1, linewidth=2, label="OD measured"),
               plt.Line2D([], [], color=INK2, linewidth=1, linestyle=(0, (4, 3)), label="target"),
               plt.Rectangle((0, 0), 1, 1, color=BAND, label="in band (×1.41)"),
               plt.Rectangle((0, 0), 1, 1, color=GUARD, label="guard on"),
               plt.Line2D([], [], color=GRID, linewidth=1.2, label="scored from"),
               plt.Line2D([], [], color=SERIES2, linewidth=1.6, label="γ, model 1, at its draw frontier (lower panels)")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=8.5, labelcolor=INK2,
               bbox_to_anchor=(0.5, 0.995))
    fig.savefig(a.out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(a.out)


if __name__ == "__main__":
    main()
