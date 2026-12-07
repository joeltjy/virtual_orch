# Port notes — Nov 30 2026 (overnight)

You asked for the latest continuation + simultaneous changes to be in virtual-orch by morning. They are in this
checkout's **working tree, uncommitted**. Nothing is committed, `main` still points at 49a94de, nothing is pushed.

## What was done
- All of `~/Desktop/virtual_orch_sample_viewer`'s uncommitted changes were copied here: 34 modified files (applied as
  one patch on the same base 49a94de) plus 20 new files (list: the shared notes folder, `port_20261130_new_files.txt`).
  Every copied file is byte-identical to the worktree's. Left out: build dirs, logs, renders, `__pycache__`, viewer
  example PNG/HTML outputs, `test/source/FullVocabTopProbe.cpp` (marked "not for commit"), and
  `PrecomputeTimingProbe.cpp` (main's untracked copy is identical, left as it was).
- Main's existing untracked files (`build-asan/`, the `*Probe.cpp` files) were not touched.
- One fix that is not in the worktree's patch: `test/source/RegisterTest.cpp` (also applied in the worktree). See Tests.
- `build/` is rebuilt (Release): the app (`build/app/VirtualOrch_artefacts/Release/virtual-orch`), SampleRender,
  OplogReplay and the tests. `build-asan/`'s test binary was rebuilt too, for the diagnosis below.

## Whose changes
**Mine (this session):**
- the OD kernel default;
- the CD controller: the β 5% floor, W_θ = 2, the tremolo ramp (`cdBoost` v4), the 4 s settle time and the cut on the predicted CD;
- WAIT/LATE: the minimum WAIT 4k+4, the LATE cap of 30 cs, lateAnyOnset, and a forced LATE keeping its precompute;
- MoodPresets: Passionate gains Tremolo Strings;
- release on clash, in `OrchestrationTransformer::releaseClashingHeldNotes`;
- the vocsep ensemble on by default in the app (`AppSession::VocsepEnsembleSettings`);
- the sample-viewer tools `odcd_plot.py` and `run_to_wav.py`.

**The other session's ("Convert the Nov 21 logs…", fork 2).** You paused it, and it has not reviewed this port. It declined to take part until you tell it yourself:
- chord templates: `ChordTemplates.*`, the template grouping in `OrchestrationTransformer`, the bank loading in `MainComponent`, `tools/chord_templates/`, `docs/CHORD_TEMPLATES.md`, and their tests;
- the KV-cache rollback (`StreamingKvCache`), the RT output batch (`ReductionTransformer`), and the `RT_PRECOMPUTE` timing logs;
- `CurrentKey.h`.

Chord templates are **on by default in the app** wherever the bank is found. It said you haven't heard the
templates3 WAVs yet, and that switching them off is a one-line default (`chordTemplatesEnabled` in
`OrchestrationTransformer.h`).

The shared files contain both sessions' edits: `GroupTokenEngine.*`, `HybridGroupReductionTransformer.*`,
`OrchestrationTransformer.*` and `tools/sample_render/Main.cpp`.

## Defaults now (app and SampleRender)
SampleRender prints these at start-up. Verified from main's own binary:
- vocsep ensemble: on
- chord templates: on
- model 1 only in piano silences: on
- release on clash: on
- CD boost: v4 (the slow ramp, cap 8)
- CD settle time: 400 cs

The other boost versions are still selectable for A/B with `"cdBoost": "v1" | "v2" | "v3"`. `"releaseOnClash": false`
and `"chordTemplates": false` switch those off.

Left as it was: the preset register mix stays an app toggle, off by default. My renders used it on.

## Tests (main, full suite)
**717 passed, 33 skipped, 7 failed.** All 7 also fail on the untouched 49a94de, which I checked by reverse-applying the
port and rebuilding:
- `ChordTokenEngine.ADecodedBlocksBassIsAlwaysAChordTone`
- `ChordTokenEngine.APianoPitchAtAPlainNoteWritesNothingAndMovesOn`
- `Oct22/LogReplaySessions.reproducesTheRecordedRun/0-3`: identical numbers before and after (e.g. RT 1253, matched 0)
- `TdTokens.iodIdsAndUnknown`: stale since f9febe0 (the TD levels became 8–128, so levels 1 and 2 are no longer valid)

**Fixed:** `RegisterGrid.thePressesAreLoggedInWords` had a heap-use-after-free, found with ASAN. Its `lines` vector is
destroyed before `pads`, and `~Pads` fires the callback into it. That crashed the full suite at `ReplayDriver` and
`Rerun` once tonight's changes moved the heap around. The fix is one line that clears the callback at the end of the
test.

## Smoke runs with main's SampleRender
- Continuation (Grand, maestro_sample_07): runs, with templates on and off.
- Simultaneous (maestro_long_00, auto): runs. 115 RT notes, 9 clash releases, 4 template chords.

## The tremolo boost, where it ended
`cdBoost` v4 (the slow ramp) is the default:
- The first step goes to where the OT's tremolo share starts (2%), then +1 per 4 s settle time while stuck.
- It cuts by 2 when the **predicted** CD is over the band.
- The controller's ordinary step no longer moves θ in this mode. That ordinary step was the hidden cause of every
  earlier overshoot: it kept taking +1 per update until θ reached 10.

On maestro_sample_07 (one run each, chord templates off):

| | Passionate | Grand | Stormy |
|---|---|---|---|
| Highest CD | 45–50 → **14.5** | 44–53 → **24.5** | 17–20 → **11** |
| In band | 30% | 23% | 55% |

The catch: θ only reaches 1–4 within the 20 s, so size and stacking do most of the work, and Grand sits just under its band.

Graphs: `virtual_orch_sample_viewer/renders_20261129/cont8_ramp_odcd.png`, with WAVs in `cont8_ramp/`.

## To keep it
Commit from this checkout. Check the other session's parts with it first.

## To undo it
In this checkout:
1. `git restore .`
2. Remove the new files listed in `port_20261130_new_files.txt`.
3. Rebuild.

The worktree still has everything as it was.
