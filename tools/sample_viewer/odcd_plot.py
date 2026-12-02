#!/usr/bin/env python3
"""OD, CD and the CD levers over time, one row per run (2026-11-29).

    python3 tools/sample_viewer/odcd_plot.py RUNS.json [--out odcd.png]

RUNS.json: a list of {"id", "name"[, "preset"]} (or a sweep JSON with "runs"). Per run, three panels on music time:
  - OD: onsets per second as od_stats.py measures it, the target, the in-band zone (x1.41);
  - CD: events per onset as realised in the window (B x N x T, the counts) and as the controller estimates it, the
    target and its band;
  - the CD levers alpha (size), beta (stack), theta (tremolo), delta (length).
Controller records are placed at their draw frontier (the newest drawn onset at the update), as od_plot.py does.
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

SURFACE, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#ecebe7"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"  # categorical slots (dataviz reference palette)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_json")
    ap.add_argument("--runs", default=os.path.expanduser("~/sample_viewer_runs"))
    ap.add_argument("--out", default="odcd.png")
    a = ap.parse_args()
    data = json.load(open(a.runs_json))
    runs = data["runs"] if isinstance(data, dict) else data
    runs = [r for r in runs if r.get("state", "done") == "done"]
    fig = plt.figure(figsize=(17, 2.6 * len(runs)), facecolor=SURFACE)
    gs = fig.add_gridspec(len(runs), 3, hspace=0.55, wspace=0.18, width_ratios=[1, 1, 0.8])
    for row, run in enumerate(runs):
        d = os.path.join(a.runs, run["id"])
        req = json.load(open(os.path.join(d, "request.json")))
        rows = [json.loads(line) for line in gzip.open(os.path.join(d, "oplog.jsonl.gz"), "rt")]
        notes = sorted((r["t"], r["onset"]) for r in rows if r.get("op") == "RT_NOTE")
        onsets = sorted({o for _, o in notes})
        frontier_at = {}

        def frontier(t):
            f = [o for tt, o in notes if tt <= t]
            return max(f) / 100 if f else None

        p0, p1 = int(req["prompt_s"] * 100), int((req["prompt_s"] + req["seconds"]) * 100)
        cd = [r for r in rows if r.get("op") == "CD_CTRL" and r.get("cd_target")]
        od_t = next((r.get("od_target") for r in rows if r.get("op") == "OD_CTRL" and r.get("od_target")), None)
        cd_t = cd[-1]["cd_target"] if cd else None
        title = run.get("name", run["id"])
        # OD
        ax = fig.add_subplot(gs[row, 0])
        style(ax)
        if od_t:
            ts = [t / 100 for t in range(p0 + 100, p1 + 1, 10)]
            vs = [od_stats.od_at(onsets, int(t * 100)) for t in ts]
            ax.axhspan(od_t / 2 ** 0.5, od_t * 2 ** 0.5, color=BAND, zorder=0)
            ax.axhline(od_t, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
            ax.plot(ts, [v if v is not None else float("nan") for v in vs], color=S1, linewidth=2)
            ax.set_yscale("log", base=2)
            ax.set_ylim(od_t / 6, od_t * 6)
            ax.set_yticks([od_t / 4, od_t / 2, od_t, od_t * 2, od_t * 4])
            ax.set_yticklabels([f"{v:g}" for v in (od_t / 4, od_t / 2, od_t, od_t * 2, od_t * 4)])
            sc = od_stats.score(d, od_t, req["prompt_s"], req["seconds"])
            ax.set_title(f"{title}\nOD (onsets/s) · target {od_t:g} · in band {sc['in_band'] * (1 - sc['no_reading']):.0%}",
                         fontsize=9, color=INK, loc="left")
        ax.set_xlim(p0 / 100, p1 / 100)
        # CD
        bx = fig.add_subplot(gs[row, 1])
        style(bx)
        if cd and cd_t:
            pts = []
            for r in cd:
                x = frontier(r["t"])
                if x is None or r.get("why") in ("not drawing", "off", "clock stopped", "no reading"):
                    continue
                win = r.get("B_window", 1.0) * r.get("N_window", 1.0) * r.get("T_window", 1.0)
                pts.append((x, win, r.get("cd")))
            bx.axhspan(cd_t / 2 ** 0.5, cd_t * 2 ** 0.5, color=BAND, zorder=0)
            bx.axhline(cd_t, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
            if pts:
                bx.plot([p[0] for p in pts], [max(p[1], 0.25) for p in pts], color=S2, linewidth=2, label="realised (window)")
                bx.plot([p[0] for p in pts], [max(p[2] or 0.25, 0.25) for p in pts], color=S2, linewidth=1, alpha=0.45,
                        linestyle=(0, (2, 2)), label="controller's estimate")
                inb = sum(1 for p in pts if cd_t / 2 ** 0.5 <= p[1] <= cd_t * 2 ** 0.5) / len(pts)
            else:
                inb = 0.0
            bx.set_yscale("log", base=2)
            bx.set_ylim(cd_t / 8, cd_t * 8)
            bx.set_yticks([cd_t / 4, cd_t / 2, cd_t, cd_t * 2, cd_t * 4])
            bx.set_yticklabels([f"{v:.3g}" for v in (cd_t / 4, cd_t / 2, cd_t, cd_t * 2, cd_t * 4)])
            bx.set_title(f"CD (events/onset) · target {cd_t:.3g} · in band {inb:.0%}", fontsize=9, color=INK, loc="left")
        bx.set_xlim(p0 / 100, p1 / 100)
        # levers
        cx = fig.add_subplot(gs[row, 2])
        style(cx)
        for key, color, label in (("alpha", S1, "α size"), ("beta", S2, "β stack"), ("theta", S3, "θ tremolo"),
                                  ("delta", S4, "δ length")):
            pts = [(frontier(r["t"]), r.get(key, 0.0)) for r in cd if frontier(r["t"]) is not None]
            if pts:
                cx.step([p[0] for p in pts], [p[1] for p in pts], where="post", color=color, linewidth=1.6, label=label)
        cx.axhline(0, color=GRID, linewidth=0.8)
        cx.set_ylim(-7, 11)
        cx.set_xlim(p0 / 100, p1 / 100)
        cx.set_title("CD levers", fontsize=9, color=INK, loc="left")
        if row == 0:
            cx.legend(fontsize=7.5, frameon=False, ncol=2, labelcolor=INK2, loc="upper left")
            bx.legend(fontsize=7.5, frameon=False, labelcolor=INK2, loc="upper left")
        if row == len(runs) - 1:
            for x in (ax, bx, cx):
                x.set_xlabel("music time (s)", fontsize=8.5, color=INK2)
    fig.savefig(a.out, dpi=110, bbox_inches="tight", facecolor=SURFACE)
    print(a.out)


if __name__ == "__main__":
    main()
