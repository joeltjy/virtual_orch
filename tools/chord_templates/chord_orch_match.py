"""Reference nearest-neighbour chord orchestrator (no model forward pass). Pure Python, no dependencies.

Port this to C++ for the app (see virtual_orch docs/CHORD_TEMPLATES.md). Bank format: chord_templates_v1.json(.gz).

orchestrate(bank, pitches, vel, dur_cs, seed, state) -> (notes, template_index, distance)
    pitches: the WAITed chord's MIDI pitches (any order, k >= 1); vel 1..127; dur_cs the block's duration in cs.
    seed: an int (the app: the block's noteId) -> reproducible draw.
    state: a MatchState (sticky timbre / no-repeat memory across calls), or None.
    notes: list of (local_instrument_id, midi_pitch), deduplicated.
"""
from __future__ import annotations

import bisect
import gzip
import json
import math
from dataclasses import dataclass, field

# ---- parameters (all tunable; the C++ port should expose them in the preset JSON) ----
W_BASS = 1.5          # |delta bass| weight (semitones)
W_TOP = 1.5           # |delta top| weight
W_INNER = 1.0         # |delta| weight per matched inner note
UNMATCHED = 4.0       # per note left without a partner on either side
W_DUR = 1.5           # per duration-bucket step
W_SIZE = 1.0          # per unit of |instruments-per-note - target from velocity|
PREFILTER = (2, 4, 7, 12, 24, 128)  # |delta bass| / |delta top| windows, widened until MIN_CANDIDATES are found
MIN_CANDIDATES = 64
MAX_CANDIDATES = 512  # keep the closest by |delta bass| + |delta top| (ties: lower template index): bounds the work
TOP_M = 8             # draw among the M nearest
TAU = 2.0             # draw weight exp(-distance / TAU)
STICKY = 0.5          # distance bonus for a candidate whose instrument set equals the previous chord's
REPEAT = 3.0          # distance penalty for a template used in the last RECENT draws
RECENT = 4
MAX_K = 8


@dataclass
class MatchState:
    prev_instruments: int = 0  # 13-bit instrument mask of the previous chord's template
    recent: list = field(default_factory=list)


def load_bank(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as fh:
        b = json.load(fh)
    index_bank(b)
    return b


def index_bank(b):
    """per k: chord indices sorted by bass pitch, plus the parallel bass list (for a bisect window)"""
    by_k = {}
    for i, c in enumerate(b["chords"]):
        by_k.setdefault(len(c[0]), []).append(i)
    b["by_k"] = {k: sorted(v, key=lambda i: b["chords"][i][0][0]) for k, v in by_k.items()}
    b["bass_k"] = {k: [b["chords"][i][0][0] for i in v] for k, v in b["by_k"].items()}
    # per chord: mean instruments per note, and the set of instruments used (13-bit mask), precomputed
    b["size"] = [sum(bin(h).count("1") for h in c[2]) / len(c[2]) for c in b["chords"]]
    b["inst"] = [inst_mask(c) for c in b["chords"]]


def inst_mask(c):
    m = 0
    for h in c[2]:
        for pi in range(13):
            if (h >> (3 * pi)) & 7:
                m |= 1 << pi
    return m


def unit_random(seed):
    """splitmix64(seed) -> a double in [0, 1): (z >> 11) * 2^-53. Specified so the C++ port draws identically."""
    z = (int(seed) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z ^= z >> 31
    return (z >> 11) * (1.0 / (1 << 53))


def hits_of(mask, programs=None):
    """39-bit mask -> [(program_index, delta)]"""
    out = []
    b = 0
    while mask:
        if mask & 1:
            out.append((b // 3, b % 3 - 1))
        mask >>= 1
        b += 1
    return out


def dur_bucket(cs, edges):
    for i, e in enumerate(edges):
        if cs < e:
            return i
    return len(edges)


def target_size(vel, bank):
    """velocity -> target instruments per note, by the bank's own quantiles (the data has no dynamics)"""
    q = bank["size_quantiles"]  # instruments-per-note at velocity quantiles 0, .25, .5, .75, 1
    x = max(0.0, min(1.0, (vel - 30) / 90.0)) * 4  # vel 30 -> q0, 120 -> q4
    i = min(3, int(x))
    return q[i] + (q[i + 1] - q[i]) * (x - i)


def align(a, b):
    """order-preserving alignment of sorted pitch lists a (query) and b (candidate).
    bass<->bass and top<->top are forced when both have >= 2 notes; inner notes by DP.
    returns (cost, pairs) with pairs = [(i, j)]"""
    if len(a) == 1 or len(b) == 1:
        # single note: match it to the closest note of the other chord (bass for ties)
        if len(a) == 1:
            j = min(range(len(b)), key=lambda j: (abs(b[j] - a[0]), j))
            return W_BASS * abs(b[j] - a[0]) + UNMATCHED * (len(b) - 1), [(0, j)]
        i = min(range(len(a)), key=lambda i: (abs(a[i] - b[0]), i))
        return W_BASS * abs(a[i] - b[0]) + UNMATCHED * (len(a) - 1), [(i, 0)]
    cost = W_BASS * abs(a[0] - b[0]) + W_TOP * abs(a[-1] - b[-1])
    ai, bi = a[1:-1], b[1:-1]
    n, m = len(ai), len(bi)
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i < n and D[i][j] + UNMATCHED < D[i + 1][j]:
                D[i + 1][j] = D[i][j] + UNMATCHED
            if j < m and D[i][j] + UNMATCHED < D[i][j + 1]:
                D[i][j + 1] = D[i][j] + UNMATCHED
            if i < n and j < m:
                c = D[i][j] + W_INNER * abs(ai[i] - bi[j])
                if c < D[i + 1][j + 1]:
                    D[i + 1][j + 1] = c
    pairs = [(0, 0), (len(a) - 1, len(b) - 1)]
    i, j = n, m
    while i > 0 or j > 0:  # backtrack
        if i > 0 and j > 0 and abs(D[i][j] - (D[i - 1][j - 1] + W_INNER * abs(ai[i - 1] - bi[j - 1]))) < 1e-9:
            pairs.append((i, j))
            i, j = i - 1, j - 1
        elif i > 0 and abs(D[i][j] - (D[i - 1][j] + UNMATCHED)) < 1e-9:
            i -= 1
        else:
            j -= 1
    return cost + D[n][m], sorted(pairs)


def reduce_k(p):
    """more than MAX_K notes: keep bass, top and evenly spaced inner notes"""
    if len(p) <= MAX_K:
        return p
    inner = p[1:-1]
    step = len(inner) / (MAX_K - 2)
    return [p[0]] + [inner[int(i * step)] for i in range(MAX_K - 2)] + [p[-1]]


def candidates(bank, q, d):
    ks = [k for k in (len(q), len(q) - 1, len(q) + 1) if k >= 1]
    for win in PREFILTER:
        out = []
        for k in ks:
            idx, bass = bank["by_k"].get(k, ()), bank["bass_k"].get(k, ())
            for j in range(bisect.bisect_left(bass, q[0] - win), bisect.bisect_right(bass, q[0] + win)):
                c = bank["chords"][idx[j]]
                if abs(c[0][-1] - q[-1]) <= win:
                    out.append(idx[j])
        if len(out) >= MIN_CANDIDATES:
            break
    if len(out) > MAX_CANDIDATES:
        ch = bank["chords"]
        out.sort(key=lambda i: (abs(ch[i][0][0] - q[0]) + abs(ch[i][0][-1] - q[-1]), i))
        out = out[:MAX_CANDIDATES]
    return out


def orchestrate(bank, pitches, vel, dur_cs, seed, state=None):
    q = reduce_k(sorted(set(int(p) for p in pitches)))
    full = sorted(set(int(p) for p in pitches))
    d = dur_bucket(dur_cs, bank["dur_edges_cs"])
    ts = target_size(vel, bank)
    scored = []
    for i in candidates(bank, q, d):
        c = bank["chords"][i]
        cost, pairs = align(q, c[0])
        cost += W_DUR * abs(c[1] - d) + W_SIZE * abs(bank["size"][i] - ts)
        if state is not None:
            if state.prev_instruments and bank["inst"][i] == state.prev_instruments:
                cost -= STICKY
            if i in state.recent:
                cost += REPEAT
        scored.append((cost, i, pairs))
    if not scored:
        return [], -1, float("inf")
    scored.sort(key=lambda x: (x[0], x[1]))
    top = scored[:TOP_M]
    w = [math.exp(-(s[0] - top[0][0]) / TAU) for s in top]
    u = unit_random(seed) * sum(w)
    pick = top[-1]
    for wi, s in zip(w, top):
        u -= wi
        if u <= 0:
            pick = s
            break
    cost, ti, pairs = pick
    c = bank["chords"][ti]
    lo, hi = bank["ranges"]["lo"], bank["ranges"]["hi"]
    local = bank["local_ids"]
    # transfer: query note qi takes candidate note cj's (instrument, octave) hits, moved to qi's pitch
    src = {qi: cj for qi, cj in pairs}
    out = set()
    for p in full:  # every original note (also those dropped by reduce_k): nearest query note's partner
        qi = min(range(len(q)), key=lambda i: abs(q[i] - p))
        if q[qi] != p or qi not in src:  # unmatched / dropped note: nearest matched query note's partner
            qi = min(src, key=lambda i: abs(q[i] - p))
        for pi, delta in hits_of(c[2][src[qi]], None):
            x = p + 12 * delta
            if lo[pi] <= x <= hi[pi]:
                out.add((local[pi], x))
            elif lo[pi] <= p <= hi[pi]:  # the octave doubling leaves the range: play it at the note's pitch
                out.add((local[pi], p))
    if state is not None:
        state.prev_instruments = bank["inst"][ti]
        state.recent = ([ti] + state.recent)[:RECENT]
    return sorted(out), ti, cost
