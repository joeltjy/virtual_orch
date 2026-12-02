"""Select and export the chord template bank; evaluate the matcher on held-out pieces; write example MIDIs.

python chord_templates_export.py <dir with counts_*.pkl> <out dir> [max_chords]
Out: chord_templates_v1.json.gz (the bank), chord_templates_v1_report.txt, examples/*.mid
"""
import collections
import gzip
import json
import math
import os
import pickle
import random
import sys
import time

import chord_orch_match as M

IN, OUT = sys.argv[1], sys.argv[2]
MAX_CHORDS = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
PROGRAMS = [44, 45, 48, 73, 68, 71, 70, 56, 60, 57, 58, 47, 52]
NAMES = ["tremolo strings", "pizzicato strings", "strings (ensemble)", "flute", "oboe", "clarinet", "bassoon",
         "trumpet", "horn", "trombone", "tuba", "timpani", "choir"]
LOCAL = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19]  # virtual_orch InstrumentConstants local ids
LO = [36, 36, 28, 60, 58, 38, 34, 52, 34, 34, 22, 38, 45]  # GeneralMidiPitchRanges.h
HI = [103, 96, 103, 108, 93, 96, 77, 84, 84, 82, 65, 57, 91]
DUR_EDGES = [15, 30, 60, 120]
FAMILY = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3]
os.makedirs(OUT + "/examples", exist_ok=True)
rep = open(OUT + "/chord_templates_v1_report.txt", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    rep.write(s + "\n")


def nh(mask):
    return bin(mask).count("1")


def in_range(c):
    for p, h in zip(c[0], c[2]):
        for pi, d in M.hits_of(h, None):
            if not (LO[pi] <= p + 12 * d <= HI[pi]):
                return False
    return True


t0 = time.time()
train = pickle.load(open(f"{IN}/counts_train_classical.pkl", "rb"))
test = pickle.load(open(f"{IN}/counts_test_classical.pkl", "rb"))
log(f"train unique chords {len(train):,}; test {len(test):,} ({time.time() - t0:.0f}s)")
byk = collections.Counter(len(k[0]) for k in train)
log("train unique by k:", dict(sorted(byk.items())))
for thr in (1, 2, 3, 5):
    log(f"  n_pieces >= {thr}: {sum(1 for v in train.values() if v[0] >= thr):,}")

# ---- selection: n_pieces >= 2 and every hit in the instrument's range; then up to MAX_CHORDS, stratified by
# (k, bass // 6, span bucket) with the bucket's share proportional to sqrt(its occurrence mass), most widespread first.
MINP_SMALL_K = int(os.environ.get("MINP_SMALL_K", "2"))  # n_pieces floor for k <= 3 (k >= 4: any, they are sparse)
pool = [(k, v) for k, v in train.items()
        if (v[0] >= MINP_SMALL_K or len(k[0]) >= 4) and in_range((k[0], k[1], k[2]))]
log(f"pool (n_pieces >= {MINP_SMALL_K} for k <= 3, any for k >= 4; in range): {len(pool):,}")


def bucket(k):
    p = k[0]
    span = p[-1] - p[0]
    return (len(p), p[0] // 6, 0 if span < 7 else 1 if span < 13 else 2 if span < 25 else 3)


B = collections.defaultdict(list)
for k, v in pool:
    B[bucket(k)].append((k, v))
mass = {b: math.sqrt(sum(v[1] for _, v in L)) for b, L in B.items()}
tot = sum(mass.values())
sel = []
for b, L in B.items():
    L.sort(key=lambda kv: (-kv[1][0], -kv[1][1]))
    n = max(1, int(round(MAX_CHORDS * mass[b] / tot)))
    sel += L[:n]
sel.sort(key=lambda kv: (len(kv[0][0]), kv[0][0]))
log(f"selected {len(sel):,} chords in {len(B)} buckets; by k:", dict(sorted(collections.Counter(len(k[0]) for k, _ in sel).items())))

sizes = sorted(nh(h) for k, _ in sel for h in k[2])
cs = [sum(nh(h) for h in k[2]) / len(k[2]) for k, _ in sel]
cs.sort()
q = [cs[int(f * (len(cs) - 1))] for f in (0.05, 0.25, 0.5, 0.75, 0.95)]
log("instruments-per-note per chord, quantiles .05/.25/.5/.75/.95:", [round(x, 2) for x in q])
bank = dict(
    version=1,
    source="symphonynet_iod_20_nodouble_ctx1024/train_classical (SymphonyNet classical scores, reduction -> IOD hits), "
           "chords = reduction notes with onsets within 2 cs; per-piece dedupe; n_pieces >= 2 for k <= 3; mined 2026-11-29",
    programs=PROGRAMS, names=NAMES, local_ids=LOCAL, family=FAMILY,
    ranges=dict(lo=LO, hi=HI),
    dur_edges_cs=DUR_EDGES,
    size_quantiles=q,
    hit_bit="bit = 3 * program_index + (delta + 1); delta in {-1, 0, +1} octaves from the chord note",
    chord_format="[pitches sorted low->high, dur bucket, hit mask per note, n_pieces]",
    chords=[[list(k[0]), k[1], list(k[2]), v[0]] for k, v in sel],
)
with gzip.open(OUT + "/chord_templates_v1.json.gz", "wt") as fh:
    json.dump({kk: vv for kk, vv in bank.items()}, fh, separators=(",", ":"))
log(f"wrote chord_templates_v1.json.gz {os.path.getsize(OUT + '/chord_templates_v1.json.gz') / 1e6:.2f} MB")

# ---- evaluation on held-out pieces (test split): nearest distance and how well the transferred orchestration matches
M.index_bank(bank)
rnd = random.Random(0)
tk = [k for k in test if 1 <= len(k[0]) <= 8]
rnd.shuffle(tk)
per_k = collections.defaultdict(list)
for k in tk:
    if len(per_k[len(k[0])]) < 400:
        per_k[len(k[0])].append(k)
log("\nheld-out evaluation (test-split pieces, up to 400 chords per k; matcher at vel 80, no state):")
log("  k   n   dist med  p90   exact-pitches%   family-set agreement (per note, Jaccard): matched / random same-k")
fam_tot = []
for kk in sorted(per_k):
    D, J, JR, EX = [], [], [], 0
    for k in per_k[kk]:
        dur_cs = [7, 22, 45, 90, 200][k[1]]
        notes, ti, dist = M.orchestrate(bank, list(k[0]), 80, dur_cs, seed=hash(k) & 0xffff)
        if ti < 0:
            continue
        D.append(dist)
        EX += bank["chords"][ti][0] == list(k[0])
        truth = {p: {FAMILY[pi] for pi, _ in M.hits_of(h, None)} for p, h in zip(k[0], k[2])}
        got = collections.defaultdict(set)
        inv = {l: i for i, l in enumerate(LOCAL)}
        for loc, x in notes:
            # attribute an output note to the nearest chord note (octave doublings)
            p = min(k[0], key=lambda pp: (abs((x - pp) % 12 if (x - pp) % 12 <= 6 else 12 - (x - pp) % 12), abs(x - pp)))
            got[p].add(FAMILY[inv[loc]])
        r = bank["chords"][rnd.choice(bank["by_k"][kk])]
        for i, p in enumerate(k[0]):
            a, b = truth[p], got.get(p, set())
            J.append(len(a & b) / max(1, len(a | b)))
            rb = {FAMILY[pi] for pi, _ in M.hits_of(r[2][min(i, len(r[2]) - 1)], None)}
            JR.append(len(a & rb) / max(1, len(a | rb)))
    D.sort()
    log(f"  {kk}  {len(D):3d}   {D[len(D) // 2]:6.1f}  {D[int(len(D) * .9)]:5.1f}   {100 * EX / max(1, len(D)):5.1f}%"
        f"            {sum(J) / len(J):.2f} / {sum(JR) / len(JR):.2f}")

# ---- example MIDIs: 24 held-out chords; for each, the real orchestration then the matched one (1 s each, 0.5 s gap)
try:
    import mido
    mid = mido.MidiFile(ticks_per_beat=480)
    tracks = {}
    for pi, prog in enumerate(PROGRAMS):
        tr = mido.MidiTrack()
        ch = 9 if False else (pi if pi < 9 else pi + 1)
        tr.append(mido.MetaMessage("track_name", name=NAMES[pi], time=0))
        tr.append(mido.Message("program_change", channel=ch, program=prog, time=0))
        tracks[pi] = (tr, ch, [])
        mid.tracks.append(tr)
    ex = [k for kk in (2, 3, 4, 5, 6) for k in per_k[kk][:5]][:24]
    t = 0.0
    lines = []
    for n_ex, k in enumerate(ex):
        notes, ti, dist = M.orchestrate(bank, list(k[0]), 90, 100, seed=n_ex)
        real = [(pi, p + 12 * d) for p, h in zip(k[0], k[2]) for pi, d in M.hits_of(h, None)]
        inv = {l: i for i, l in enumerate(LOCAL)}
        got = [(inv[l], x) for l, x in notes]
        for which, ns in (("real", real), ("matched", got)):
            for pi, x in set(ns):
                tracks[pi][2].append((t, t + 1.0, x))
            t += 1.5
        lines.append(f"  {n_ex:2d} chord {list(k[0])}: real {sorted(set(real))} | matched (dist {dist:.1f}, template "
                     f"{bank['chords'][ti][0]}) {sorted(set(got))}")
    for pi, (tr, ch, ns) in tracks.items():
        ev = []
        for a, b, x in ns:
            ev.append((a, 1, x))
            ev.append((b, 0, x))
        ev.sort()
        last = 0
        for tt, on, x in ev:
            dt = int(round((tt - last) * 960))  # 120 bpm, 480 tpb -> 960 ticks/s
            tr.append(mido.Message("note_on" if on else "note_off", channel=ch, note=x, velocity=90 if on else 0, time=dt))
            last = tt
    mid.save(OUT + "/examples/heldout_real_vs_matched.mid")
    log("\nexamples/heldout_real_vs_matched.mid: each chord's REAL orchestration (1 s), then the MATCHED one (1 s); "
        "program index -> (instrument, pitch):")
    for s in lines:
        log(s)
except Exception as e:  # noqa
    log("example MIDI failed:", repr(e))
log(f"\ndone {time.time() - t0:.0f}s")
