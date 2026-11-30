"""Mine reduction-chord -> orchestration templates from the IOD (instrument x octave delta) corpus.

Input: symphonynet_iod_20_nodouble_ctx1024/{train,test}_classical/instrument_octave_delta_sequences.txt + sample_to_midi.csv.
Each note is 9 tokens: onset (0..9999 cs), dur (10000 + cs), note (11000 + track*128 + pitch), vel (11256 + v; always 127
in SymphonyNet), then the IOD combo: GROUPS (11384 + mask - 1), one token per family present (strings 11399 + m,
woodwind 11911 + m, brass 16007 + m, other 20103 + m), END 20167 padding. SEP 20168 separates packed streams.
A family mask bit b = 3 * instrument_in_family + (delta + 1), delta in {-1, 0, +1} octaves.

Output (pickle): Counter over chords (notes with onsets within GROUP_CS of the first) after a per-piece dedupe:
key = (pitches sorted low->high, dur bucket, per-note 39-bit hit masks), value = [n_pieces, n_occurrences, first piece].
Global hit bit = 3 * program_index + (delta + 1), program_index over IOD_PROGRAMS (13 programs).
Progress to stdout, unbuffered. Resumable per split (skips a split whose partial pickle exists).
"""
import collections
import csv
import os
import pickle
import sys
import time

ROOT = "/data/scratch-oc40/joel/symphonynet_iod_20_nodouble_ctx1024"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/scratch-oc40/joel/overnight/chord_templates"
GROUP_CS = 2
MAX_K = 8
GROUPS0, STR0, WW0, BR0, OT0, END, SEP = 11384, 11399, 11911, 16007, 20103, 20167, 20168
FAMILY = [(STR0, 512, 0), (WW0, 4096, 9), (BR0, 4096, 21), (OT0, 64, 33)]  # (offset, size, global bit offset)
DUR_EDGES = [15, 30, 60, 120]  # cs -> buckets 0..4


def dur_bucket(cs):
    for i, e in enumerate(DUR_EDGES):
        if cs < e:
            return i
    return len(DUR_EDGES)


def note_hits(combo):
    if not (GROUPS0 <= combo[0] < GROUPS0 + 15):
        return 0
    gmask = combo[0] - GROUPS0 + 1
    fams = [i for i in range(4) if gmask & (1 << i)]
    toks = [t for t in combo[1:] if t != END]
    h = 0
    for fi, t in zip(fams, toks):
        off, size, gb = FAMILY[fi]
        m = t - off
        if not (1 <= m < size):
            return 0
        h |= m << gb
    return h


def chords_of_line(toks):
    """yield (pitches, dur bucket, hits) per chord"""
    i, n = 0, len(toks)
    cur = []

    def flush():
        if not cur or len(cur) > MAX_K:
            return None
        if any(h == 0 for _, _, _, h in cur):
            return None
        byp = {}
        for on, du, p, h in cur:  # same pitch twice (other track): merge hits, keep the longer dur
            if p in byp:
                byp[p] = (max(byp[p][0], du), byp[p][1] | h)
            else:
                byp[p] = (du, h)
        ps = sorted(byp)
        durs = sorted(byp[p][0] for p in ps)
        return tuple(ps), dur_bucket(durs[len(durs) // 2]), tuple(byp[p][1] for p in ps)

    while i < n:
        t = toks[i]
        if t == SEP:
            c = flush()
            if c:
                yield c
            cur = []
            i += 1
            continue
        if i + 9 > n or not (0 <= t < 10000):
            i += 1
            continue
        on, du, no = t, toks[i + 1] - 10000, toks[i + 2] - 11000
        if not (0 <= du < 1000 and 0 <= no < 256):
            i += 1
            continue
        h = note_hits(toks[i + 4:i + 9])
        if cur and on - cur[0][0] > GROUP_CS:
            c = flush()
            if c:
                yield c
            cur = []
        cur.append((on, du, no % 128, h))
        i += 9
    # the last chord of a line may be cut by the window: drop it


def main():
    os.makedirs(OUT, exist_ok=True)
    for split in ("train_classical", "test_classical"):
        part = f"{OUT}/counts_{split}.pkl"
        if os.path.exists(part):
            print(f"{split}: exists, skip", flush=True)
            continue
        d = f"{ROOT}/{split}"
        s2m = {}
        with open(f"{d}/sample_to_midi.csv") as fh:
            for r in csv.DictReader(fh):
                s2m[int(r["sample_number"])] = r["midi_filename"]
        counts = {}  # key -> [n_pieces, n_occ, first piece]
        seen_piece = None
        piece_set = set()
        t0 = time.time()
        with open(f"{d}/instrument_octave_delta_sequences.txt") as fh:
            for ln, line in enumerate(fh):
                piece = s2m.get(ln, "?")
                if piece != seen_piece:
                    piece_set = set()
                    seen_piece = piece
                for c in chords_of_line(list(map(int, line.split()))):
                    v = counts.get(c)
                    if v is None:
                        counts[c] = v = [0, 0, piece]
                    v[1] += 1
                    if c not in piece_set:
                        piece_set.add(c)
                        v[0] += 1
                if ln % 10000 == 0:
                    print(f"{split} line {ln} chords {len(counts)} {time.time() - t0:.0f}s", flush=True)
        with open(part + ".tmp", "wb") as fh:
            pickle.dump(counts, fh, protocol=4)
        os.replace(part + ".tmp", part)
        print(f"{split}: {len(counts)} unique chords, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
