#!/usr/bin/env python3
"""Draw a TD sweep (td_sweep.py's JSON) as one HTML page: per run, measured TD against the target over time, and
the levers that move it (gamma, the OT's tremolo bonus, v1.4's size bias, option B's slope correction rho).

    python3 tools/sample_viewer/td_sweep_report.py SWEEP.json [--runs ~/sample_viewer_runs] [--out report.html]
"""

from __future__ import annotations

import argparse
import gzip
import html
import json
import math
import os
import struct

# ---------------------------------------------------------------- rhythm (criterion 2)
TOL_FRAC = 0.12   # an onset is on a P cs grid within +/- 12% of P (chance: 24% for every P, so no period is favoured)
MERGE_S = 0.03    # notes within 30 ms are one onset (a chord)
PERIODS = range(6, 151)  # grid periods tried, cs


def merge_onsets(times):
    out = []
    for x in sorted(times):
        if not out or x - out[-1] > MERGE_S:
            out.append(x)
    return out


def grid_fit(onsets):
    """The best pulse grid: (score, period cs, raw share on it). score = share on the grid corrected for chance
    (a grid with tolerance +/- TOL_FRAC x P catches 2 x TOL_FRAC of random onsets): (share - c) / (1 - c).
    Periods up to the median gap only (a pulse no longer than the typical gap: longer ones fit a few onsets by
    luck); on a tie (within 0.02) the longer period wins (a 24 cs pulse also fits a 12 cs grid)."""
    if len(onsets) < 4:
        return None
    cs = [o * 100.0 for o in onsets]
    gaps = sorted(b - a for a, b in zip(cs, cs[1:]))
    top_p = max(PERIODS.start, min(PERIODS.stop - 1, int(round(gaps[len(gaps) // 2] * 1.1))))
    scored = []
    for P in range(PERIODS.start, top_p + 1):
        tol = max(1.0, TOL_FRAC * P)
        res = sorted(x % P for x in cs)
        res2 = res + [r + P for r in res]
        j, k, top = 0, 0, 0
        for i in range(len(res)):
            while res2[j] < res2[i] - tol:
                j += 1
            k = max(k, i)
            while k + 1 < len(res2) and res2[k + 1] <= res2[i] + tol:
                k += 1
            top = max(top, k - j + 1)
        share = min(top, len(res)) / len(res)
        chance = min(1.0, 2 * tol / P)
        scored.append(((share - chance) / (1 - chance) if chance < 1 else 0.0, P, share))
    best = max(s for s, _, _ in scored)
    return max((x for x in scored if x[0] >= best - 0.02), key=lambda x: x[1])


def pulse_clarity(onsets):
    """The onset train's strongest repetition: the peak of its normalised autocorrelation at lags 15..200 cs (a
    2 cs-wide bump per onset)."""
    if len(onsets) < 4:
        return None
    t0, t1 = onsets[0], onsets[-1]
    n = int((t1 - t0) * 100) + 8
    x = [0.0] * n
    for o in onsets:
        c = int((o - t0) * 100) + 3
        for d, w in ((-2, .25), (-1, .6), (0, 1), (1, .6), (2, .25)):
            if 0 <= c + d < n:
                x[c + d] += w
    m = sum(x) / n
    x = [v - m for v in x]
    e = sum(v * v for v in x) or 1.0
    best = 0.0
    for lag in range(15, min(201, n)):
        best = max(best, sum(x[i] * x[i + lag] for i in range(n - lag)) / e)
    return best


def gap_values(onsets, period):
    """How many distinct gaps, in grid units, make up 90% of the gaps."""
    if len(onsets) < 3 or not period:
        return None
    units = {}
    for a, b in zip(onsets, onsets[1:]):
        u = max(1, round((b - a) * 100 / period))
        units[u] = units.get(u, 0) + 1
    total, cum, k = sum(units.values()), 0, 0
    for _, c in sorted(units.items(), key=lambda kv: -kv[1]):
        cum += c
        k += 1
        if cum >= 0.9 * total:
            break
    return k


def sliding_fit(onsets, start, end, win=4.0, step=1.0):
    out = []
    t = start
    while t + win <= end + 1e-6:
        w = [o for o in onsets if t <= o < t + win]
        g = grid_fit(w)
        out.append((t + win, g[0] if g else 0.0))
        t += step
    return out


def piano_prompt_onsets(mid_path, prompt_s):
    """The prompt's piano onsets (s): the note-ons of the MIDI file in its first prompt_s seconds."""
    data = open(mid_path, "rb").read()
    hlen = struct.unpack(">I", data[4:8])[0]
    _, ntrk, div = struct.unpack(">HHH", data[8:14])
    pos, events = 8 + hlen, []
    for _ in range(ntrk):
        ln = struct.unpack(">I", data[pos + 4:pos + 8])[0]
        p, end, tick, status = pos + 8, pos + 8 + ln, 0, 0
        while p < end:
            v = 0
            while True:
                b = data[p]; p += 1; v = (v << 7) | (b & 0x7F)
                if b < 0x80:
                    break
            tick += v
            b = data[p]
            if b == 0xFF:
                typ, p = data[p + 1], p + 2
                v = 0
                while True:
                    c = data[p]; p += 1; v = (v << 7) | (c & 0x7F)
                    if c < 0x80:
                        break
                if typ == 0x51:
                    events.append((tick, "tempo", int.from_bytes(data[p:p + 3], "big")))
                p += v
                continue
            if b in (0xF0, 0xF7):
                p += 1
                v = 0
                while True:
                    c = data[p]; p += 1; v = (v << 7) | (c & 0x7F)
                    if c < 0x80:
                        break
                p += v
                continue
            if b & 0x80:
                status, p = b, p + 1
            hi = status & 0xF0
            n = 1 if hi in (0xC0, 0xD0) else 2
            d = data[p:p + n]; p += n
            if hi == 0x90 and n == 2 and d[1] > 0:
                events.append((tick, "on", 0))
        pos = end
    events.sort(key=lambda e: (e[0], e[1] != "tempo"))
    tempo, last_tick, sec, ons = 500000, 0, 0.0, []
    for tick, kind, val in events:
        sec += (tick - last_tick) * tempo / 1e6 / div
        last_tick = tick
        if kind == "tempo":
            tempo = val
        elif sec < prompt_s:
            ons.append(sec)
    return merge_onsets(ons)

W, H_TD, H_SMALL, PAD_L, PAD_R, PAD_T = 420, 150, 54, 40, 10, 8


def read(run_dir):
    rows = [json.loads(l) for l in gzip.open(os.path.join(run_dir, "oplog.jsonl.gz"), "rt")]
    t0 = next((r["t"] for r in rows if r.get("op") == "SAMPLE_T0"), 0.0)
    # clock (cs) at t0, from the records around it (as server.py): RT note onsets are in clock cs
    pairs = [(r["t"], r["clock"]) for r in rows if r.get("clock", -1) >= 0]
    clock0 = None
    if pairs:
        tt, cc = min(pairs, key=lambda x: abs(x[0] - t0))
        clock0 = cc - (tt - t0) / 10.0
    out = dict(rt=[], ot=[], gamma=[], rho=[], size=[], trem=[], holds=[], target=None, notes=[], onsets=set(), played=[],
               split=False, od=[], od_target=None, cd=[], cd_target=None, B=[], N=[], T=[], beta=[], length=[], switches=[], split_td=[])
    for r in rows:
        t = (r["t"] - t0) / 1000.0
        op = r.get("op")
        if op == "TD_CTRL" and r.get("model") == "m1":
            if r.get("td"):
                out["target"] = r["td"]
            if r.get("why") not in ("not drawing", "TD AUTO", "clock stopped") and r.get("measured_by") != "rt_onsets":
                out["rt"].append((t, r.get("measured", 0.0)))
            out["gamma"].append((t, r.get("gamma", 0.0)))
            if "rho" in r:
                out["rho"].append((t, r["rho"]))
            if "size_bias" in r and r.get("measured_by") != "rt_onsets":
                out["size"].append((t, r["size_bias"]))
            if r.get("why") in ("tremolo first", "size first"):
                out["holds"].append((t, r["why"]))
        elif op == "CD_CTRL":
            out["split"] = True
            if "N_window" in r:  # the realised CD (iterations 5 / 9 log the models' expectations as N / B / T)
                bw, tw = r.get("B_window", r.get("B", 1.0)), r.get("T_window", r.get("T", 1.0))
                r = dict(r, cd=bw * r["N_window"] * tw, N=r["N_window"], B=bw, T=tw)
            out["od_target"] = r.get("od_target") or out["od_target"]
            out["cd_target"] = r.get("cd_target") or out["cd_target"]
            if r.get("td"):
                out["target"] = r["td"]
            if r.get("od", -1) >= 0:
                out["od"].append((t, r["od"]))
            if r.get("why") not in ("not drawing", "off", "clock stopped", "no reading"):
                out["cd"].append((t, r.get("cd", 0.0)))
                for k in ("B", "N", "T"):
                    out[k].append((t, r.get(k, 1.0)))
            if r.get("ot_td", -1) >= 0:
                out["split_td"].append((t, r["ot_td"]))
            out["trem"].append((t, r.get("theta", r.get("tremolo", 0.0))))
            out["size"].append((t, r.get("alpha", r.get("size", 0.0))))
            out["beta"].append((t, r.get("beta", 0.0)))
            out["length"].append((t, r.get("delta", r.get("length", 0.0))))
            if str(r.get("why") or "").startswith("hold"):
                out["switches"].append((t, r["why"]))
        elif op == "OT_TD":
            if r.get("measured", -1) >= 0:
                out["ot"].append((t, r["measured"]))
            if not out["split"]:
                out["trem"].append((t, r.get("tremolo_bias", 0.0)))
        elif op == "RT_NOTE":
            out["onsets"].add(r["onset"])
            if clock0 is not None:
                s = (r["onset"] - clock0) / 100.0
                out["notes"].append((s, s + max(1, r.get("dur", 10)) / 100.0, r["pitch"]))
        elif op == "MIDI_OUT" and r.get("kind") == "on" and "instrument" in r:
            out["played"].append(t)  # the orchestra as heard (after the OT)
    if out["split"]:
        out["rt"] = out["split_td"]  # TD = the OT meter's reading, logged with the CD controller
    return out


def ly(v):  # TD on a log2 axis, 1 .. 256
    return math.log2(max(v, 1.0))


def polyline(points, x, y, cls, step=True):
    if not points:
        return ""
    d = []
    for i, (t, v) in enumerate(points):
        if i and step:
            d.append(f"{x(t):.1f},{y(points[i - 1][1]):.1f}")
        d.append(f"{x(t):.1f},{y(v):.1f}")
    return f'<polyline class="{cls}" points="{" ".join(d)}"/>'


def roll(data, duration, x):
    """The RT track as a piano roll (every reduction note; groups decoded), the prompt shaded."""
    notes = data["notes"]
    if not notes:
        return ""
    lo = min(p for *_, p in notes) - 1
    hi = max(p for *_, p in notes) + 1
    h = 110
    y = lambda p: 6 + (h - 18) * (hi - p) / max(1, hi - lo)
    rowh = max(1.5, (h - 18) / max(1, hi - lo) - 0.3)
    parts = [f'<svg viewBox="0 0 {W} {h}" class="roll">',
             f'<rect class="prompt" x="{x(0)}" y="6" width="{x(5) - x(0):.1f}" height="{h - 18}"/>']
    for c in range((lo // 12 + 1) * 12, hi + 1, 12):
        parts.append(f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(c):.1f}" y2="{y(c):.1f}"/>'
                     f'<text class="ax" x="{PAD_L - 4}" y="{y(c) + 3:.1f}" text-anchor="end">C{c // 12 - 1}</text>')
    for s in range(0, int(duration) + 1, 5):
        parts.append(f'<text class="ax" x="{x(s):.1f}" y="{h - 3}" text-anchor="middle">{s}s</text>')
    for a, b, p in notes:
        if a > duration:
            continue
        parts.append(f'<rect class="note" x="{x(a):.1f}" y="{y(p) - rowh / 2:.1f}" width="{max(1.2, x(min(b, duration)) - x(a)):.1f}" '
                     f'height="{rowh:.1f}" rx="0.8"/>')
    parts.append("</svg>")
    return "".join(parts)


def chart(run, data, duration):
    x = lambda t: PAD_L + (W - PAD_L - PAD_R) * min(max(t, 0.0), duration) / duration
    y_td = lambda v: PAD_T + (H_TD - PAD_T - 16) * (1 - ly(v) / 8.0)
    parts = [roll(data, duration, x), f'<svg viewBox="0 0 {W} {H_TD}" class="td">']
    parts.append(f'<rect class="prompt" x="{x(0)}" y="{PAD_T}" width="{x(5) - x(0):.1f}" height="{H_TD - PAD_T - 16}"/>')
    for lv in (2, 8, 32, 128):
        parts.append(f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y_td(lv):.1f}" y2="{y_td(lv):.1f}"/>'
                     f'<text class="ax" x="{PAD_L - 4}" y="{y_td(lv) + 3:.1f}" text-anchor="end">{lv}</text>')
    for s in range(0, int(duration) + 1, 5):
        parts.append(f'<text class="ax" x="{x(s):.1f}" y="{H_TD - 3}" text-anchor="middle">{s}s</text>')
    if data["target"]:
        parts.append(f'<line class="target" x1="{x(0)}" x2="{x(duration)}" y1="{y_td(data["target"]):.1f}" '
                     f'y2="{y_td(data["target"]):.1f}"/>')
    parts.append(polyline(data["ot"], x, y_td, "ot", step=False))
    parts.append(polyline(data["rt"], x, y_td, "rt", step=False))
    for t, v in data["rt"]:
        parts.append(f'<circle class="rtdot" cx="{x(t):.1f}" cy="{y_td(v):.1f}" r="2"><title>{t:.1f} s: TD {v:.1f}</title></circle>')
    for t, why in data["holds"]:
        parts.append(f'<circle class="{"hold1" if why == "tremolo first" else "hold2"}" cx="{x(t):.1f}" cy="{PAD_T + 4}" r="4">'
                     f'<title>{t:.1f} s: gamma held ({why})</title></circle>')
    parts.append("</svg>")

    def logpanel(series, target, label, cls_list, lo=0, hi=6, hgt=90):
        y = lambda v: 6 + (hgt - 20) * (1 - (min(max(math.log2(max(v, 2 ** lo)), lo), hi) - lo) / (hi - lo))
        p = [f'<svg viewBox="0 0 {W} {hgt}" class="small">',
             f'<rect class="prompt" x="{x(0)}" y="6" width="{x(5) - x(0):.1f}" height="{hgt - 20}"/>',
             f'<text class="lab" x="{PAD_L + 3}" y="15">{label}</text>']
        for e in range(lo, hi + 1, 2):
            p.append(f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(2 ** e):.1f}" y2="{y(2 ** e):.1f}"/>'
                     f'<text class="ax" x="{PAD_L - 4}" y="{y(2 ** e) + 3:.1f}" text-anchor="end">{2 ** e}</text>')
        if target:
            p.append(f'<line class="target" x1="{x(0)}" x2="{x(duration)}" y1="{y(target):.1f}" y2="{y(target):.1f}"/>')
        for sr, c in zip(series, cls_list):
            p.append(polyline(sr, x, y, c, step=False))
        p.append("</svg>")
        return "".join(p)

    def small(series, lo, hi, label, cls_list):
        y = lambda v: 4 + (H_SMALL - 12) * (1 - (min(max(v, lo), hi) - lo) / (hi - lo))
        p = [f'<svg viewBox="0 0 {W} {H_SMALL}" class="small">',
             f'<text class="ax" x="{PAD_L - 4}" y="{y(hi) + 7:.1f}" text-anchor="end">{hi:g}</text>',
             f'<text class="ax" x="{PAD_L - 4}" y="{y(lo):.1f}" text-anchor="end">{lo:g}</text>',
             f'<text class="lab" x="{PAD_L + 3}" y="11">{label}</text>']
        if lo < 0 < hi:
            p.append(f'<line class="grid" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
        for s, c in zip(series, cls_list):
            p.append(polyline(s, x, y, c))
        p.append("</svg>")
        return "".join(p)

    if data["split"]:
        parts.append(logpanel([data["od"]], data["od_target"], f"OD (onsets / 2 s), target {data['od_target']} · γ steers it",
                              ["rt"], lo=0, hi=6))
        parts.append(logpanel([data["B"], data["N"], data["T"], data["cd"]], data["cd_target"],
                              f"CD (events / onset), target {data['cd_target']:g} · thin: B items/onset, N notes/item, T events/note",
                              ["bline", "nline", "tline", "rt"], lo=0, hi=5))
    parts.append(small([data["gamma"]], -6 if data["split"] else -2, math.ceil(max(8, max((v for _, v in data["gamma"]), default=0))), "γ", ["gamma"]))
    if data["split"]:
        sp = small([data["trem"], data["length"], data["size"], data["beta"]], -6, 10,
                   "θ tremolo · δ length · α size · β stack", ["trem", "tline", "size", "beta"])
        dots = "".join(f'<circle class="hold2" cx="{x(t):.1f}" cy="8" r="3"><title>{t:.1f} s: {html.escape(w)}</title></circle>'
                       for t, w in data["switches"])
        parts.append(sp.replace("</svg>", dots + "</svg>"))
    else:
        levers = [data["trem"], data["size"]]
        parts.append(small(levers, 0, 2, "tremolo bonus · size bias (v1.4)", ["trem", "size"]))
    if data.get("fit"):
        parts.append(small([data["fit"]], 0, 1, "rhythm: grid fit, sliding 4 s (dashed: the prompt's)", ["fit"]))
        if data.get("prompt_fit") is not None:
            yv = 4 + (H_SMALL - 12) * (1 - data["prompt_fit"])
            parts[-1] = parts[-1].replace("</svg>", f'<line class="target" x1="{PAD_L}" x2="{W - PAD_R}" y1="{yv:.1f}" y2="{yv:.1f}"/></svg>')
    if data["rho"]:
        parts.append(small([data["rho"]], 0, math.ceil(max(2, max((v for _, v in data["rho"]), default=1))), "ρ (slope correction)",
                           ["rho"]))
    return "".join(parts)


def reach_time(data, cut=5.0, tol=0.5):
    """Seconds after the cut until measured TD is within tol TD steps (log2) of the target and stays: still within it
    at 2 of the next 3 readings (only passing through it on the way does not count), or None."""
    if not data["target"]:
        return None
    pts = [(t, abs(math.log2(max(v, 0.5) / data["target"])) <= tol) for t, v in data["rt"] if t >= cut]
    for i, (t, ok) in enumerate(pts):
        nxt = [o for _, o in pts[i + 1:i + 4]]
        if ok and (sum(nxt) >= min(2, len(nxt))):
            return t - cut
    return None


def reach_series(series, target, cut=5.0, tol=0.5):
    if not target:
        return None
    pts = [(t, abs(math.log2(max(v, 0.25) / target)) <= tol) for t, v in series if t >= cut]
    for i, (t, ok) in enumerate(pts):
        nxt = [o for _, o in pts[i + 1:i + 4]]
        if ok and (sum(nxt) >= min(2, len(nxt))):
            return t - cut
    return None


def late_median(series, target, t_from=12.0):
    if not target:
        return None
    late = sorted(math.log2(max(v, 0.25) / target) for t, v in series if t >= t_from)
    return late[len(late) // 2] if late else None


def summary(data, t_from=12.0):
    """Late in the run (from t_from s): the median of measured / target, in TD steps (log2)."""
    if not data["target"]:
        return None
    late = sorted(math.log2(max(v, 0.5) / data["target"]) for t, v in data["rt"] if t >= t_from)
    return late[len(late) // 2] if late else None


CSS = """
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1d1b;--muted:#77776f;--line:#e2e1dc;--grid:#ecebe6;--prompt:rgba(47,111,222,.07);
--target:#1d1d1b;--rt:#2f6fde;--ot:#9aa4b8;--gamma:#7048e8;--trem:#2f9e44;--size:#e8590c;--rho:#0c8599;--hold1:#2f9e44;--hold2:#e8590c;
--good:#2f9e44;--bad:#c92a2a}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#151514;--panel:#1f1f1d;--ink:#ecebe6;--muted:#9b9a93;--line:#34332f;
--grid:#2a2a27;--prompt:rgba(91,141,239,.10);--target:#ecebe6;--rt:#5b8def;--ot:#5c6475;--gamma:#9775fa;--trem:#51cf66;--size:#ff922b;--rho:#3bc9db;
--hold1:#51cf66;--hold2:#ff922b;--good:#51cf66;--bad:#ff6b6b}}
:root[data-theme="dark"]{--bg:#151514;--panel:#1f1f1d;--ink:#ecebe6;--muted:#9b9a93;--line:#34332f;--grid:#2a2a27;--prompt:rgba(91,141,239,.10);
--target:#ecebe6;--rt:#5b8def;--ot:#5c6475;--gamma:#9775fa;--trem:#51cf66;--size:#ff922b;--rho:#3bc9db;--hold1:#51cf66;--hold2:#ff922b;--good:#51cf66;--bad:#ff6b6b}
*{box-sizing:border-box}body{margin:0;padding:16px;background:var(--bg);color:var(--ink);font:13px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
h1{font-size:17px;margin:0 0 4px}h2{font-size:14px;margin:22px 0 8px}.note{color:var(--muted);font-size:12px;max-width:900px}
.key{display:flex;flex-wrap:wrap;gap:6px 16px;margin:8px 0 4px;font-size:12px;color:var(--muted)}.key i{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle}
.grid-runs{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:12px}
.run{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.run h3{font-size:13px;margin:0 0 2px;display:flex;justify-content:space-between;gap:8px}.run h3 span{font-weight:400;color:var(--muted);font-size:12px}
.run .stat{font-size:12px;color:var(--muted);margin-bottom:2px}.run .stat b.good{color:var(--good)}.run .stat b.bad{color:var(--bad)}
svg{display:block;width:100%;height:auto}svg.td{margin-top:2px}
.grid{stroke:var(--grid);stroke-width:1}.prompt{fill:var(--prompt)}.ax{fill:var(--muted);font-size:9px}.lab{fill:var(--muted);font-size:9px}
.target{stroke:var(--target);stroke-width:1.5;stroke-dasharray:5 4}.rt{fill:none;stroke:var(--rt);stroke-width:2}.rtdot{fill:var(--rt)}
.ot{fill:none;stroke:var(--ot);stroke-width:1.2}.gamma{fill:none;stroke:var(--gamma);stroke-width:1.6}.trem{fill:none;stroke:var(--trem);stroke-width:1.6}
.size{fill:none;stroke:var(--size);stroke-width:1.6}.fit{fill:none;stroke:var(--ink);stroke-width:1.6}.note{fill:var(--gamma);opacity:.85}svg.roll{margin:4px 0 2px}.rho{fill:none;stroke:var(--rho);stroke-width:1.6}.beta{fill:none;stroke:var(--rho);stroke-width:1.6}
.bline{fill:none;stroke:var(--rho);stroke-width:1;opacity:.7}.nline{fill:none;stroke:var(--size);stroke-width:1;opacity:.7}.tline{fill:none;stroke:var(--trem);stroke-width:1;opacity:.7}.hold1{fill:var(--hold1)}.hold2{fill:var(--hold2)}
@media (max-width:420px){.grid-runs{grid-template-columns:1fr}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--runs", default=os.path.expanduser("~/sample_viewer_runs"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sweep = json.load(open(a.sweep))
    out = a.out or os.path.splitext(a.sweep)[0] + ".html"
    duration = 5 + float(sweep.get("seconds", 25))
    cards, rows = [], []
    for r in sweep["runs"]:
        d = os.path.join(a.runs, r["id"])
        if r.get("state") != "done" or not os.path.exists(os.path.join(d, "oplog.jsonl.gz")):
            continue
        data = read(d)
        s = summary(data)
        reach = reach_time(data)
        # criterion 2: the orchestra's rhythm after the cut, against the piano prompt's
        cut = 5.0
        played = merge_onsets([x for x in data["played"] if x >= cut])
        g = grid_fit(played)
        pc = pulse_clarity(played)
        gv = gap_values(played, g[1] if g else None)
        req = json.load(open(os.path.join(d, "request.json")))
        mid = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples", req["sample"], "input.mid")
        pg = grid_fit(piano_prompt_onsets(mid, req.get("prompt_s", 5))) if os.path.exists(mid) else None
        data["fit"] = sliding_fit(played, cut, duration)
        data["prompt_fit"] = pg[0] if pg else None
        clear = g is not None and pg is not None and g[0] >= 0.8 * pg[0]
        rows.append((r, s, reach, clear))
        reach_txt = ('reached: <b class="bad">never</b>' if reach is None else
                     f'reached: <b class="{"good" if reach <= 8 else "bad"}">{reach:.0f} s</b> after the cut')
        stat = reach_txt + " · " + ("late median: no reading" if s is None else (
            f'late median: <b class="{"good" if abs(s) <= 0.5 else "bad"}">{2 ** s:.2f}× target</b> '
            f'({s:+.2f} TD steps)'))
        rhythm = ("rhythm: too few onsets" if g is None else
                  f'rhythm: grid <b class="{"good" if clear else "bad"}">{g[0]:.0%}</b> on {g[1]} cs '
                  f'(prompt {pg[0]:.0%} on {pg[1]} cs)' if pg else f'rhythm: grid {g[0]:.0%} on {g[1]} cs')
        if g is not None:
            rhythm += f" · pulse {pc:.2f} · {gv} gap values · {len(played)} onsets"
        stat += "<br>" + rhythm
        if data["split"]:
            def fmt(name, series, target):
                rr = reach_series(series, target)
                lm = late_median(series, target)
                a_ = ('<b class="bad">never</b>' if rr is None else f'<b class="{"good" if rr <= 8 else "bad"}">{rr:.0f} s</b>')
                b_ = "–" if lm is None else f'<b class="{"good" if abs(lm) <= 0.5 else "bad"}">{2 ** lm:.2f}×</b>'
                return f"{name} reached {a_}, late {b_}"
            stat += "<br>" + fmt("OD", data["od"], data["od_target"]) + " · " + fmt("CD", data["cd"], data["cd_target"])
            r["_od"] = reach_series(data["od"], data["od_target"])
            r["_cd"] = reach_series(data["cd"], data["cd_target"])
        cards.append(f'<div class="run"><h3>{html.escape(r["system"])} · {html.escape(r["preset"])} · TD {r["td"]}'
                     f'<span>{html.escape(r.get("sample", ""))}</span></h3><div class="stat">{stat}</div>'
                     f'{chart(r, data, duration)}</div>')
    within = sum(1 for _, s, _r, _c in rows if s is not None and abs(s) <= 0.5)
    fast = sum(1 for _, _s, reach, _c in rows if reach is not None and reach <= 8)
    clear = sum(1 for *_, c in rows if c)
    both = sum(1 for _, _s, reach, c in rows if c and reach is not None and reach <= 8)
    ok8 = lambda v: v is not None and v <= 8
    od_fast = sum(1 for r, *_ in rows if ok8(r.get("_od")))
    cd_fast = sum(1 for r, *_ in rows if ok8(r.get("_cd")))
    split_note = (f" · split runs: OD reached within 8 s in <b>{od_fast}</b>, CD in <b>{cd_fast}</b>"
                  if any("_od" in r for r, *_ in rows) else "")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TD Sweep</title><style>{CSS}</style></head><body>
<h1>TD sweep: actual vs target</h1>
<div class="note">{len(rows)} runs · continuation (5 s prompt, then {sweep.get('seconds')} s with the piano silent) · TD controller update:
{html.escape(str(sweep.get('tdSlope')))} · <b>{fast} of {len(rows)}</b> reach the target and stay (within ½ TD step, ×1.4, at 2 of the next 3 readings) within 8 s of
the cut (the benchmark: 5–8 s) · <b>{clear} of {len(rows)}</b> have a clear rhythm (grid fit at least 80% of their
prompt's) · <b>{both} of {len(rows)}</b> meet both · {within} of {len(rows)} end within ½ step (late median, from 12 s){split_note}.
TD axis is log2: each gridline is 4×. Rhythm: the orchestra's onsets as played (notes within 30 ms merged); grid fit
= the share of onsets within ±12% of the period of the best pulse grid (6 cs up to the median gap), corrected for chance (24%); pulse = the onset train's
autocorrelation peak; gap values = distinct gaps (in grid units) making up 90% of them.</div>
<div class="key"><span><i style="background:var(--target)"></i>target</span><span><i style="background:var(--rt)"></i>measured (what the controller reads, after the OT)</span>
<span><i style="background:var(--ot)"></i>OT meter</span><span><i style="background:var(--gamma)"></i>γ</span><span><i style="background:var(--trem)"></i>tremolo bonus</span>
<span><i style="background:var(--size)"></i>size bias (α)</span><span><i style="background:var(--rho)"></i>ρ / β / B</span>
<span><i style="background:var(--gamma)"></i>RT notes (the reduction, groups decoded; piano roll on top)</span><span><i style="background:var(--ink)"></i>rhythm grid fit</span><span>● green / orange dot at top: γ held (tremolo first / size first)</span></div>
<div class="grid-runs">{"".join(cards)}</div></body></html>"""
    open(out, "w").write(page)
    print(out)


if __name__ == "__main__":
    main()
