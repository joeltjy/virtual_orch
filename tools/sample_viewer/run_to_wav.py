#!/usr/bin/env python3
"""A sample-viewer run to WAV: the piano and the orchestra as heard (2026-11-29).

    python3 tools/sample_viewer/run_to_wav.py RUN_ID [RUN_ID ...] --out DIR [--names a b ...] [--sf2 FILE]

Reads ~/sample_viewer_runs/<id>/result.json (the tracks the viewer shows), writes a type-1 MIDI file with the piano
input and every orchestra instrument on its own channel and GM program (the RT reduction and the WAITs are not sounded,
as in the app), renders it with fluidsynth and normalizes it to a -1 dB peak (ffmpeg). Stdlib only.
"""

import argparse
import json
import os
import struct
import subprocess


def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append(0x80 | (n & 0x7F))
        n >>= 7
    return bytes(reversed(out))


def track_chunk(events):
    """events: (tick, bytes) sorted; returns an MTrk chunk."""
    data, last = b"", 0
    for tick, msg in events:
        data += vlq(tick - last) + msg
        last = tick
    data += vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + data


def write_midi(tracks, path, tpq=480, bpm=120):
    sec = tpq * bpm / 60.0  # ticks per second
    chunks = [track_chunk([(0, b"\xff\x51\x03" + (60000000 // bpm).to_bytes(3, "big"))])]
    channels = [c for c in range(16) if c != 9]
    for i, t in enumerate(tracks):
        ch = channels[i % len(channels)]
        ev = [(0, bytes([0xC0 | ch, t["program"] & 0x7F]))]
        for n in t["notes"]:
            on, off = int(round(n["start"] * sec)), int(round(max(n["end"], n["start"] + 0.02) * sec))
            vel = max(1, min(127, int(n.get("vel", 90))))
            ev.append((on, bytes([0x90 | ch, n["pitch"] & 0x7F, vel])))
            ev.append((off, bytes([0x80 | ch, n["pitch"] & 0x7F, 0])))
        ev.sort(key=lambda e: (e[0], e[1][0] & 0xF0 == 0x90))  # note-offs before note-ons at the same tick
        chunks.append(track_chunk(ev))
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), tpq) + b"".join(chunks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--runs", default=os.path.expanduser("~/sample_viewer_runs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="+", default=None, help="file names (no extension), one per id")
    ap.add_argument("--sf2", default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for i, rid in enumerate(a.ids):
        res = json.load(open(os.path.join(a.runs, rid, "result.json")))
        tracks = [t for t in res["tracks"] if t["kind"] in ("piano", "ot") and t["notes"]]
        name = a.names[i] if a.names and i < len(a.names) else rid
        mid, wav = os.path.join(a.out, name + ".mid"), os.path.join(a.out, name + ".wav")
        write_midi(tracks, mid)
        raw = wav + ".raw.wav"
        subprocess.run(["fluidsynth", "-ni", "-g", "0.3", "-r", "44100", "-F", raw, a.sf2, mid],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # every file to a -1 dB peak (no clipping, comparable levels)
        probe = subprocess.run(["ffmpeg", "-hide_banner", "-i", raw, "-af", "volumedetect", "-f", "null", "-"],
                               capture_output=True, text=True).stderr
        peak = float(probe.split("max_volume:")[1].split("dB")[0]) if "max_volume:" in probe else 0.0
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", raw, "-af", f"volume={-1.0 - peak}dB", wav],
                       check=True)
        os.remove(raw)
        print(wav, f"({len(tracks)} tracks: {', '.join(t['name'] for t in tracks)})")


if __name__ == "__main__":
    main()
