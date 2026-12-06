# Hybrid v1.5

Hybrid v1.5 (Dec 5 2026) uses the overnight models of Dec 5 in v1.4's structure. Like v1.4 it has two models and switches between them with v1.4's rules. Unlike v1.4 it has **no logit adjustments, no sampling settings and no knobs**: every constant is fixed in code, ported from the Python that made the samples Joel approved.

Selecting it:
- **Preset:** `version1.5`. It loads the model `hybrid_v15` (reduction "Hybrid v1.5") and IodPretrained (`ot_robust.onnx`, the same orchestration model as v1.4).
- **Reduction menu:** item 14.
- **Checkpoint file:** `app/hybrid_v15.json`.
  - `"onnx"` is model 2 and `"silentOnnx"` is model 1.
  - Nothing else in the file is read.

## The models

| | Model 1 (piano silent) | Model 2 (piano playing) |
|---|---|---|
| Training run | continuation `cont_r3` (`/data/scratch-oc40/joel/checkpoints/cont_r3/best_eval_loss`) | simultaneous robust small `sim_runs/r66_v3`; robust medium `r66_v4` when it finishes |
| Export | `rt_continuation_v15.onnx` (`export_onnx_m2.py`, vocab 11768, RoPE) | `rt_simultaneous_v15_small_fp16.onnx` (`overnight/export_r66_onnx.py`, then `overnight/r66_onnx_to_fp16.py`; vocab 55793) |
| Engine | `InformativeWaitEngine` with `continuation` and `melodySplit` | `R66::Engine` (`R66Rules`, `R66Engine`, `R66OnnxModel`) |
| Python it ports | `overnight/cont_sample.py` | `overnight/r66_tok.py`, `overnight/r66_replay.py` |

Both exports were verified against PyTorch on Dec 5 2026. The reports are next to the files in `/data/scratch-oc40/joel/overnight/onnx_v15/`.
- **Model 2:**
  - prefill vs no-cache: differences ≤ 1e-5;
  - a 700-step KV stream: worst logit difference 3.4e-4, argmax always equal;
  - batch 8 vs batch 1: identical.
- **Model 1:**
  - stream: worst difference 1.9e-4;
  - batched: identical.

- **Model 2 in fp16** (Joel, Dec 5 2026; `hybrid_v15.json` loads this one): the same converter as v1.4's small fp16 model 2, with float32 inputs and outputs kept, so the app feeds it exactly like the fp32 file. Against the fp32 ONNX:
  - 600-token prefill: worst logit difference 0.017, total variation of the next-token distribution 0.0017;
  - 300 streamed steps: worst logit difference 0.18, argmax equal on 99.3 % of steps, total variation 0.0016 on average (0.0059 worst);
  - 344 MB instead of 688 MB; on mobile01's x86 CPU no faster (33 vs 31 ms per step). The M-series Mac may differ.
- Robust medium (`r66_v4`) finished with clean val loss 1.905, no better than small (1.898), so it is not exported.

To install, copy `rt_continuation_v15.onnx` and `rt_simultaneous_v15_small_fp16.onnx` into `~/Documents/virtual_orch_models` under these names.

## Model 1: cont_r3, sampled as the viewer's samples

The viewer's samples are at https://claude.ai/artifact/RRPJWbSZKXpWe82H9BGTe8.

**Token layout.** Each note is a quad `[onset][dur][pitch][vel]`. The reduction uses two instruments:
- melody: `11256 + pitch`;
- accompaniment: `11128 + pitch`.

**Order at one onset.** Melody notes come first, ascending, then accompaniment notes, ascending. No melody note may follow an accompaniment note at the same onset. This is `Settings::melodySplit`, which is off by default, so v1.1 is unchanged.

**Sampling.**
- Onset: temperature 1, no min-p.
- Duration, pitch and velocity:
  1. min-p 0.05 on the masked distribution;
  2. then temperature 1;
  3. no top-p.
- Ranges:
  - duration: 5–995 cs;
  - pitch: 21–108;
  - velocity: the 8-step grid.

**App plumbing kept from v1.1.** These are not sampling settings:
- the input modes (Jam / Edit / Accompaniment);
- the polyphony cap's onset bound;
- held keys rewritten at their release;
- the ahead throttle.

**One difference from Python.** Velocity 0 is excluded: the app sends it as a note-off.

## Model 2: R66, the rules of r66_replay.py

The rules are those of `r66_replay.py --mode r64 --no_off 1 --cut_clash 1 --double 1 --topk 8 --topk_search pairs --seventh3 1 --melsemi 1 --nomaj7 1 --pfit 1 --melafter 1` (the current rules summary in `docs/model_specs/reduction_model_training.txt`, Dec 5 2026).

**Stream.** AMT triplets, with these event shapes:
- piano: `[TIME][DUR 10][NOTE 0,p]`;
- melody: `[TIME][DUR][NOTE 40,p]`;
- pedal: `[TIME][DUR][NOTE 42,p]`;
- group: `[TIME][DUR][NOTE 48|49,bass][TIME][SHAPE_N][NOTE,top]`;
- no chord: `[TIME][NO_CHORD][NOTE 48,0]`.

Velocity is a level on each NOTE token. Events are ordered by key: t for the piano, t − 15 cs for the orchestra.

**Draws.**
- TIME: the full distribution.
- Every other draw: nucleus top-p 0.95 after the masks.
- Velocity: the velocity head at the slot before NOTE.
- Masks: Joel's invariants I1–I4 and the lone-note rule.
- Chords (SEVENTH3 + R89 no maj7): 2 pitch classes only inside a triad; 3 a triad or 3 notes of 7 / m7 / half-diminished / diminished 7 / 7sus4; 4 exactly one of those five; maj7, minor-major 7 and augmented maj7 never; 5+ never. Every chord test uses this (masks, piano fit, cut).
- MELSEMI applies.
- No off-onset chords are drawn.

**The live loop.** This is the R74 "honest" loop, driven by the wall clock:
1. The model proposes the next event at a time ≥ max(clock, now).
2. The proposal is decided at its key.
3. A real piano note whose key comes first discards the proposal.
4. A piano guess only moves the clock.
5. An orchestra event must pass the invariant guard; after 4 refusals the clock moves on 1 cs.

**On-onset chords (48).**
- When proposed, the chord is held, together with the model's **top 8 (bass, shape) pairs**:
  - 1 pass gives the top 8 basses;
  - 1 pass per bass gives the shape distribution;
  - the top 8 pairs are kept by p(bass)·p(shape);
  - 1 pass per pair **draws** the top note.
- At the first piano onset group ≥ 10 cs after the chord's key, the engine plays the highest-ranked candidate that fits. A candidate fits when the chord plus every sounding group passes the **piano fit** (R90), at the onset and after each other group ends (R80). Piano fit, with P = the piano pitch classes struck at the onset:
  - P is a chord: P + the orchestra must be one chord;
  - else, if removing one pitch class x makes P a chord: (P − x) + the orchestra must be one chord (any such x);
  - else nothing fits.
- If no candidate fits, the engine doubles the piano's lowest struck note (at most one doubling per onset).
- If even that is refused, nothing plays.
- A held chord is dropped when a piano note comes more than 1 s after its time.

**At a piano onset group.**
- **CUT_CLASH:** if the group has ≥ 2 pitches, any sounding group (either model's) that fails the piano fit ends there. The cut reaches the OT and playback as a length update.
- **Melody after the match (R86):** a melody note drawn within 5 cs of a held chord is not kept, and melody is masked within 5 cs of that chord while it waits. Once the chord is matched (or dropped) at the onset and the context holds it, one melody note is drawn at the onset: TIME fixed, duration drawn without the no-chord marker, NOTE masked to melody. It is kept if it adds no invariant violation.
- **MELSEMI:** a melody note within 5 cs of a group starting there that is a semitone from anything sounding is dropped (if not started) or cut.

**Context.** Above 1000 tokens the engine keeps the last ~600 tokens of whole events and rebases them, as `Stream.reencode`. Changes in the middle of the context (a moved held chord, a cut) re-run from the first changed token.

**Output.**
- Each group is voiced at the RT with `r66_tok.voicing`: bass, top, and N − 2 notes between, with duplicates removed.
- Every note goes to the OT as one stream.
- Velocity is the model's level, then +10 and clamped to 20–127 (`r66_decode.write`). Each note of a chord group of n > 1 voiced notes is then divided by √n (Python's rounding, half to even), minimum 20. Melody, pedal, lone notes and doublings are unchanged.
- **Same-pitch overlaps** (`r66_decode.no_same_pitch_overlap`), in the transformer, over everything it sends (both models, since the output is one stream):
  - a note struck less than 1 cs after a note of the same pitch that already lasts at least as long is not sent;
  - a note struck while the pitch still sounds ends the earlier note there (a length update) and lasts to the later of the two ends.

**Live adaptations.** Python has no wall clock, so these were added. Each is a fixed constant.
- TIME is drawn from max(clock, now), so nothing is proposed in the past.
- A piano group is resolved 10 cs after its first note:
  - 5 cs is the merge window;
  - the other 5 cs allow for input that arrives late.
  - Nothing is drawn while a group is open.
- The rules read only the last 3 s of events. Older events add the same violation count with and without a candidate.
- Model 1's notes are mirrored as groups:
  - accompaniment notes at one onset become one group when they form a chord; otherwise the biggest chord from the bass up, plus lone notes;
  - the group is 48 within 10 cs of a piano onset group, else 49;
  - melody notes are mirrored as melody (40).

**Mirroring the other way.** Model 2's notes reach model 1 as follows:
- chord notes and pedal go in as accompaniment;
- melody goes in as melody.

**Both models keep the past context across switches** (Joel, Dec 5 2026: model 1 → model 2 → model 1):
- Only notes that were actually sent are mirrored, at the length they went out with (a same-pitch merge may lengthen one; a note dropped as already sounding is not mirrored).
- While model 1 only absorbs, a piano onset does not cut model 2's notes from its context (`InformativeWaitEngine::Settings::keepSentWhileAbsorbing`): they were sent and they play. Model 2 sends its orchestra notes up to 15 cs ahead (decided at t − 15 cs), so before this a note landing with the pianist was heard but missing from model 1's context. The piano is still written in onset order.
- A sent note that is later shortened (CUT_CLASH, or a same-pitch merge) is shortened in both contexts: in model 1's (`shortenOrchestraNote`), and in model 2's event that holds it, which then ends when its last note ends (`R66::Engine::shortenEventTo`).
- At a switch only what had not been heard yet goes: model 2 → model 1 drops the notes from now on in both contexts (they are cut from playback too), and model 2's proposal and held chords, which never sounded.

## Presets (Joel, Dec 5 2026)

Presets "should also bias the model", but without the onset / pitch / duration / onset-gap logit adjustments (the LogitAdjustments widget's toggles, which stay off). What a mood preset sets, and what v1.5 does with it:
- **Instruments:** the OT's sets, as before.
- **TD (the preset's level or a TD pad):** model 1's onsets get v1.1's TdController gamma (`InformativeWaitEngine::Settings::tdLevel` / `tdGamma`), ticked every 2 s on the orchestra's density measured after the OT; reset on a stream restart, soft reset (a negative gamma dropped) on a pedal press. Model 2 has no TD, as v1.4's model 2.
- **Pitch bounds (`above` / `below`, via `RegisterRange`, + the polyphony cap's mono floor):** hard bounds on both models. Model 1: `pitchLow` / `pitchHigh`. Model 2 (`R66::Engine::setPitchBounds`): bass, melody, pedal and top note within the bounds (the piano's guesses unbounded), a doubling outside is refused, and a voiced note outside is dropped (as v1.4's `GroupChord`). The shared rules (`R66Rules`) are untouched, so the Python cross-check still holds.
- **OD (`odTarget`):** not used. v1.4 turns it into DensitySplit's onset-gap levers (gap caps and guards), which InformativeWaitEngine does not have; v1.1 ignores it too.
- **Register / register mix:** a preset press resets both (`LaunchpadGrid::applyPreset`), so there is nothing to follow.
- **Mode cut** on a preset press: handled (`consumeModeCut` -> `rewindFrom`).

## A newly enabled instrument is heard (OT, every reduction; Joel, Dec 5 2026)

`NewInstrumentDoubling` (`include/VirtualOrch/NewInstrumentDoubling.h`), called from `OrchestrationTransformer::stepOnce`. The reduction is not touched.
- Trigger: one OT step sees exactly one instrument X added to the user or the model set (a pad press; a preset adding several does not count).
- For up to 4 s: the first OT batch that gives X a note of its own ends it (the music already reaches X's range).
- Until then every batch is doubled onto X: the source is the other instrument whose notes come closest to X's range (kept while it plays); at each of its onsets the note nearest X's range is copied into the closest octave X can play (`GeneralMidiPitchRanges`), with the same onset, length, velocity, voice and reduction note.
- The session log notes each doubling and why it ended. Tests: `test/source/NewInstrumentDoublingTest.cpp` (5 cases, pass on the cluster against minimal Token stand-ins; not yet built with the app).

## Switching

- A pedal release switches to model 1 at once.
- Pedal up and the pianist playing for 1 s switches to model 2.
- On model 2, model 1 takes over only after **1 s with no piano key down** (Joel, Dec 5 2026; v1.4: 0.5 s, or 2 s of predicted silence). The generated notes from then on are cut. A key held for a long time without a note-off is not silence (`pianoSilentForMs` is 0 while any key is down). Model 2's own predicted silence, which used to switch while the pianist held a chord and model 2 wrote nothing, no longer switches. v1.6 has the same rule; v1.4 is unchanged. Test: `HybridV15Switch.AHeldKeyKeepsModel2AndOneSecondWithoutAKeyGoesBack`.
- When model 2 stops, its proposal and held chords are dropped.

## Speed (mobile01 CPU, 4 threads, small model, Dec 5 2026)

- **One model step at 600 rows:** 26 ms. Each proposal takes 3–5 steps.
- **Top-8 search:** 1 + 8 + 8 single steps.
  - ONNX Runtime's CPU batch of 8 took 1.5 s against 26 ms for a single step, so on the CPU the branches run one by one.
  - The batched path is used only with CUDA.
- **Context slide:** re-encoding 600 tokens takes about 1.5 s on the CPU. It happens every ~400 tokens of music.

## Verification

- **`tools/r66_rules_check.cpp` against `overnight/r66_cpp_fixture.py`:**
  - checks the masks (notes, shapes, tops), the violation counts, `adds_violation`, voicings and tokens;
  - covers 360 queries over 30 val windows;
  - result: identical to Python (7802 lines, no difference).
- **`tools/r66_engine_replay.cpp` with `overnight/r66_cpp_replay.py`:**
  - runs the C++ engine with the real ONNX on val windows;
  - compares with the Python replay;
  - checks that no audible chord clash or melody overlap occurs.
- **`tools/r66_bench.cpp`:** ONNX call timings.
- **`tools/r66_rules_check.cpp`, Dec 5 2026 rules (R89 + R90):** also prints the chord test for all 4096 pitch-class sets and the piano fit for each against 48 orchestra sets. Identical to Python (7839 lines).
- **`test/source/R66EngineTest.cpp`:** 7 gtest cases (tables, SEVENTH3 + no maj7, piano fit, voicing, held chord fits,
  clash falls back to doubling, piano note before the key discards). All pass (built with g++ 13 on
  the cluster; not yet built with AppleClang).

### Replay results, 2026-12-05 (small model, mobile01 CPU, 4 threads, shared machine)

| Window | music s | wall s | groups48/min C++ (Python) | melody C++ (Python) | clash cuts | audible bad |
|---|---|---|---|---|---|---|
| Liszt 1 @821 | 16.4 | 82.2 | 193.8 (133.1) | 43 (35) | 0 | 0 |
| Brahms 1/2 @15730 | 17.6 | 36.0 | 81.6 (90.5) | 21 (22) | 4 | 0 |
| Liszt 1 @53134 | 21.5 | 76.5 | 139.6 (165.7) | 26 (36) | 1 | 0 |

Rates differ from Python by sampling only (different random draws); rules hold everywhere.
Speed is the open problem: 2–5× slower than real time here (about 42 ms per model step, and the
top-8 search costs about 0.7 s per held chord). Needs a timing run on the target Mac.
