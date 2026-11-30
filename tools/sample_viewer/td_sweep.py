#!/usr/bin/env python3
"""TD sweep (2026-11-26): contrasting pieces x (every mood preset at its own TD + the TD levels no preset has),
continuation, through a running sample viewer server.

    python3 tools/sample_viewer/td_sweep.py [--server http://localhost:8810] [--systems v1.2 v1.4]
                                            [--sample maestro_sample_07] [--seconds 25] [--tdslope estimated]
                                            [--out ~/sample_viewer_runs/td_sweep_<stamp>.json]

Each run keeps its preset's instruments, register and register mix, with the TD forced to the sweep's level
("forceTd"), the version's own preset logit adjustments (the duration bias is off at TD >= 16 in the app), and the
TD controller's update "tdSlope" (estimated = option B). Runs one at a time (the app plays in real time) and
writes the run ids to --out as it goes, so a stopped sweep keeps what it did. td_sweep_report.py draws them.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.request

PRESETS = ["Solemn", "Mysterious", "Tender", "Playful", "Passionate", "Heroic", "Stormy", "Grand"]
LEVELS = [8, 16, 32, 64, 128]
APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app")


def api(server, path, body=None):
    req = urllib.request.Request(server + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8810")
    ap.add_argument("--systems", nargs="+", default=["v1.2", "v1.4"])
    ap.add_argument("--samples", nargs="+", default=["maestro_sample_09", "maestro_val_18", "maestro_val_02"])
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--prompt", type=float, default=5)
    ap.add_argument("--tdslope", default="estimated")
    ap.add_argument("--od", default="kernel", help="OD controller: kernel (default) | v2 | v2fresh | legacy | curve")
    ap.add_argument("--od-targets", nargs="+", type=int, default=None,
                    help="OD only (per second): no preset, TD auto (CD off), these OD targets set directly")
    ap.add_argument("--tremmodel", default="meter", help="CD tremolo model: meter (iteration 12) | note")
    ap.add_argument("--cdweights", default="2,1,1,1", help="CD lever weights W: theta,alpha,beta,delta")
    ap.add_argument("--cdpool", type=int, default=3, help="CD curve pool length (updates); 1 = iteration 9")
    ap.add_argument("--repeat", type=int, default=1, help="runs per configuration")
    ap.add_argument("--out", default=os.path.expanduser(f"~/sample_viewer_runs/td_sweep_{dt.datetime.now():%Y%m%d_%H%M%S}.json"))
    ap.add_argument("--pick", nargs="+", default=None,
                    help="only these runs, as system:sample:preset:td (preset 'none' = all instruments)")
    a = ap.parse_args()
    # every preset at its own TD; every TD level no preset has gets one run without a preset (all instruments)
    mood_td = {}
    for line in open(os.path.join(APP, "include", "VirtualOrch", "MoodPresets.h")):
        line = line.strip()
        if line.startswith('{"') and "RegisterRange" in line:
            name = line.split('"')[1]
            idx = int(line.split("},")[1].split(",")[0])
            mood_td[name] = LEVELS[idx] if idx >= 0 else "auto"
    configs = [(m, mood_td[m]) for m in PRESETS] + [(None, td) for td in LEVELS if td not in mood_td.values()]
    done = {"samples": a.samples, "seconds": a.seconds, "tdSlope": a.tdslope, "configs": configs, "runs": []}
    plan = [(s, smp, m, td) for _ in range(a.repeat) for s in a.systems for smp in a.samples for m, td in configs]
    if a.od_targets:  # OD only: (None, "auto") configs, each with an OD target set directly
        configs = [(None, "auto", od) for od in a.od_targets]
        plan = [(s, smp, m, td, od) for _ in range(a.repeat) for s in a.systems for smp in a.samples for m, td, od in configs]
    else:
        plan = [(s, smp, m, td, 0) for s, smp, m, td in plan]
    if a.pick:
        plan = []
        for p in a.pick:
            s, smp, m, td = p.split(":")
            plan.append((s, smp, None if m == "none" else m, "auto" if td == "auto" else int(td), 0))
    total = len(plan)
    print(f"{total} runs", flush=True)
    n = 0
    for system, sample, mood, td, od_target in plan:
            preset = json.load(open(os.path.join(APP, "presets", f"version{system.lstrip('v')}.json")))
            if True:
                n += 1
                settings = {"logitAdjustments": preset.get("logitAdjustments", {}), "td": td, "tdSlope": a.tdslope,
                            "odController": a.od, "cdPool": a.cdpool, "cdTremoloModel": a.tremmodel, "cdWeights": [float(v) for v in a.cdweights.split(",")],
                            "startDelayMs": 3000, "orchestrationMode": "jam",
                            "outputTemperatures": preset.get("outputTemperatures", [0.5, 0.5, 0.5]),
                            "outerVoicesOutward": True, "oneInstrumentPerOctave": True, "sustainPedal": False}
                if od_target:
                    settings.update(odTarget=od_target)
                if mood:
                    settings.update(moodPreset=mood, presetRegisterMix=True)
                else:
                    settings.update(instruments=[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16])
                req = {"sample": sample, "system": system, "mode": "continuation", "prompt_s": a.prompt,
                       "seconds": a.seconds, "tail_s": 3, "settings": settings}
                t0 = time.time()
                jid = api(a.server, "/api/generate", req)["id"]
                while True:
                    time.sleep(2)
                    st = api(a.server, "/api/job?id=" + jid)
                    if st.get("state") in ("done", "failed"):
                        break
                done["runs"].append({"id": jid, "system": system, "sample": sample, "preset": mood or "(none)", "td": td,
                                     "od_target": od_target, "od_controller": a.od, "state": st.get("state")})
                json.dump(done, open(a.out, "w"), indent=1)
                print(f"[{n}/{total}] {system} {sample} {mood or '(none)':10s} TD {td} OD {od_target or '-'} ({a.od}): {st.get('state')} "
                      f"({time.time() - t0:.0f} s) {jid}", flush=True)
                time.sleep(1.1)  # run ids are stamped to the second
    print("sweep written to", a.out)


if __name__ == "__main__":
    sys.exit(main())
