# Hybrid v1.6

Hybrid v1.6 (Dec 5 2026) pairs **v1.4's group-token continuation model** (model 1, piano silent) with the **harmony-first R66 simultaneous model** (model 2, piano playing). It switches between them with v1.4's rules, except that model 2 → model 1 happens only after 1 s of piano silence with no key down (a held key is not silence); the predicted-silence switch is off (Dec 5 2026, `kSilenceToModel1Ms`). Sampling is fixed in code: there are no knobs, and the only logit adjustments are OD/CD on model 1.

Selecting it:
- **Preset:** `version1.6`. It loads the model `hybrid_v16` (reduction "Hybrid v1.6", menu item 15) and IodPretrained (`ot_robust.onnx`).
  - It is the app's default preset since Dec 6 2026 (before: `version1.4_small`).
- **OT:** chords of 3+ notes are orchestrated from the chord-template bank (v1.4's setup loads it). Since Dec 6 2026 a templated note that continues a vocsep voice plays that voice's instruments instead (`"templateVoices"`, default true; docs/CHORD_TEMPLATES.md).
- **Checkpoint file:** `app/hybrid_v16.json`.
  - `"silentOnnx"` is model 1: `rt_continuation_v16_cont_r5_step1400` (cont_r5, vocab 12,096), with `"model1Melody"` and `"model1Top"` true (see Model 1).
  - `"onnx"` is model 2: `rt_simultaneous_v16_harmfirst_pdmx_small_fp16`, vocab 56,075.
  - `"voicingBank"` decodes model 1's groups: `voicing_bank_cont_v4.json` (the data_v4 bank; `voicing_bank_cont_v4_top_stats.json` beside it).
  - No sampling keys are read.
- **Code:**
  - `HybridGroupReductionTransformer` with `Variant::V16` (v1.4's transformer, so model 1 keeps v1.4's OD/CD controllers);
  - `R66::HarmEngine` (`R66HarmEngine.{h,cpp}`) and `R66H` (`R66Harm.{h,cpp}`) for model 2.
  - v1.4 and v1.5 are unchanged.

## Model 1: cont_r4 / cont_r5 (v1.4 group tokens + melody), v1.5-style sampling, OD/CD

Model 1 follows orchestration `docs/v1.6_continuation_docs.md`. It is **cont_r4** or **cont_r5**: v1.4's group tokens plus a melody instrument, with vocab 12,096. It runs on `GroupTokenEngine` in continuation mode, and the checkpoint JSON says which one it is:

| Model | `"model1Melody"` | `"model1Top"` | `"voicingBank"` |
|---|---|---|---|
| cont_r4 (`rt_continuation_v16_cont_r4_step1400`) | true | false | `voicing_bank_v4.json` |
| **cont_r5** (`rt_continuation_v16_cont_r5_step1400`, current) | true | true | `voicing_bank_cont_v4.json` (the data_v4 bank) |
| v1.4's m1_v4 (`rt_continuation_chordal`) | false | false | `voicing_bank_v4.json` |

**Tokens:**
- Piano `[onset][dur][11000+p][vel]`.
- Melody `[onset][dur][11256+p][vel]`, never grouped.
- A single accompaniment note `[onset][dur][11128+p][vel]`.
- An accompaniment chord `[onset][dur][BASS][SHAPE x N][vel]`.
- cont_r5 adds a TOP: `[BASS][SHAPE x N][TOP = 11128 + highest][vel]`.

**At one onset:**
- piano first, then melody (ascending), then accompaniment items, each above the last bass;
- no melody after an accompaniment item.

**TOP (cont_r5):**
- Masked to the bass-top spans the bank has for that SHAPE x N (`VoicingBankV4::spans`).
- A shape the bank has never seen falls back to its pitch classes up to 3 octaves above the bass.
- Never above 108 or the register.

**Voicing (at the RT):**
- With a TOP: a bank voicing drawn by count among those whose span is exactly bass to top; none: the bass, the top and the shape's other pitch classes filled downward from the top (`VoicingBankV4::decodeTop`).
- Without a TOP: v1.4's bank decode.
- The TOP mask and the downward fill follow the doc's §5.2 / §5.3 text (Dec 6 2026); the pushed `cont_sample.py` has no `--top` yet to check them against.

**Sampling, as `cont_sample.py`:**
- Onset: temperature 1, no min-p, no top-p.
- Duration, pitch / BASS, SHAPE, TOP and velocity: min-p 0.05 on the masked distribution, then temperature 1; no top-p.
- Durations 5–995 cs; at most 12 notes a chord.
- No logit adjustments (the widgets' biases are off).

**OD/CD:** v1.4's DensitySplit levers on model 1 only:
- gamma / gap guards for OD;
- beta (stacking), the size tilt on SHAPE x N and the tremolo ramp for CD.

They are on when the TD is set (a preset or a TD pad), with the preset's OD target.

Dec 6 2026 (Joel, after the 14:21 log, where every preset ran for 20 s and the dense ones clashed on 33-92% of onsets):
- **Accompaniment only.** A melody note is neither an onset nor an item for OD / B / N. Its length is redrawn without
  the length tilt δ (the duration comes before the pitch says melody; the context gets the redrawn length).
- **Reset on a new target.** When the TD, the preset's OD or an OD / CD override changes (a preset, a TD pad, the
  preset's expiry to AUTO), γ, α, β, θ, δ and the OD guard go back to rest (`DENSITY_RESET` in the oplog).
- **δ relaxes when idle.** δ reaches CD only through tremolo; with no tremolo playing it halves per update.
- **Release on clash while model 1 plays.** The OT's release (a held note a semitone from a new one ends there) was
  off for all of v1.6 because model 2 cuts its own clashes; it is now off only while model 2 draws.

**Context:** while model 2 draws, a piano onset no longer cuts model 2's notes from model 1's context (`keepSentWhileAbsorbing`).

## Model 2: the harmony-first R66 model

This is the model of orchestration `docs/v1.6_simultaneous_docs.md` (R100, R101). `R66::HarmEngine` is a copy of v1.5's `R66::Engine`, ported to the new layout, with `r66_replay.py`'s samplingV2 flags (`overnight/samplingV2.args`, f2094c6) fixed:

```
--mode r64 --orch_bias 0 --no_off 1 --cut_clash 1 --melafter 1 --topk 8 --seventh3 1 --melsemi 1 --nomaj7 1 --pfit 1
--double 0 --minp 0.1 --max_groups 1 --pedonset 1 --melreg 2 --meljump 1 --melshift 1 --melstart 1 --melmin 8
--mellegato 30 --melcont 0.5 --melphr 0.5
```

`--meldur` (R103) is off in samplingV2 and not ported.

**Tokens.** As v1.5, except a chord is `[TIME][DUR][HARM prog,h][NOTE prog,bass][SHAPE_N][NOTE prog,top]`.
- HARM ids: 55,793 + h for program 48, 55,933 + h for program 49.
- h is one of 139 harmonies (13 qualities × 12 roots, duplicates dropped, `harm_label.HARMS`' order) or 139 = NONE.
- SIL_ON / SIL_OFF (56,073 / 56,074) exist in the vocabulary but are never written or offered.

**The loop.** v1.5's honest loop, driven by the wall clock:
1. A proposal is made at a time ≥ max(clock, now).
2. It is decided at its key (t − 15 cs for the orchestra).
3. A real piano note keyed first discards it.
4. A piano guess only moves the clock.
5. An orchestra event passes the invariant guard; after 4 refusals the clock moves on 1 cs.

**A chord.**
1. The harmony comes first. The allowed harmonies are those with some pitch class that makes a chord with what sounds; maj7 / mM7 / augM7 are never offered; NONE is allowed.
2. Then the bass inside it.
3. Then SHAPE_N inside it.
4. Then the top note.

**Held on-onset chords (R64 + R100).**
- When proposed, `topk_harm` takes the 8 likeliest harmonies at the HARM slot, renormalized over the allowed ones.
- It draws one voicing inside each: bass, shape, top. That is batched: 4 model calls.
- At the first piano onset group ≥ 10 cs after the key, the first candidate in rank order with **p(harmony) ≥ 0.1** that fits plays. It fits when:
  - the piano fit holds (R90, at the onset and after each other group ends, R80);
  - it adds no invariant break.
- Otherwise nothing plays (no doubling).
- At most **1 group per onset**.
- A held chord is dropped when a piano note comes more than 1 s after its time.

**Melody and pedal.**
- **R86:** a melody at a held chord's onset is drawn after the match.
- **R94:** a pedal only starts on a group onset. One proposed at a held chord's onset is drawn after the match, only if a chord plays (pedal first, then melody).
- **R96:** melody in C4–C7, outside the piano's register (keys down or struck within 5 cs) when a side has an octave of room.
- **R97:** within an octave of the previous melody note when possible.
- **R82 + R99:** no melody start a semitone from the piano, a sounding group or the pedal.
- **R98:** a melody note sounding over a piano onset that now clashes ends there, and its rest moves to the nearest non-clashing pitch (ties: in the sounding harmony first, then upward).
- **R102:** no melody note or piece under 8 cs; lengths are redrawn ≥ 8.
- **R104 (legato 30):** a new melody note that starts 1–30 cs after the last melody note ends, while that note still sounds, holds the last note on to meet it (unless that breaks an invariant). The longer length reaches the OT, the playback and both contexts.
- **R105 (new phrase 0.5):** a melody note with no melody sounding in the last 30 cs needs p(melody) ≥ 0.5 at its slot (summed over the allowed melody notes); otherwise melody is masked there.
  - **A setting (Dec 6 2026):** the threshold is the preset JSON's `"model2MelPhrase"` (default 0.5) and, live, the
    **New phrase** slider in the Reduction Temperature widget (0 = off; 1 = almost no new phrase). It applies to every
    melody model 2 draws: proposals, melodies drawn after a match, and the melodies precomputed with each candidate
    chord. In a replay of the Dec 6 09:52 run it removed the melody from 65% of the candidate chords (1,073 of 1,656).
- **R106 (continuation 0.5):** when the last melody note ends within 15 cs of the clock, the model is offered a melody note at its end (or at clock + 15 cs, the old note held over), kept if p(melody) ≥ 0.5. It is decided at its key like any proposal, so a piano note keyed first discards it; the clock does not move.
- **R98 fix:** the shifted rest also stays within an octave of a melody note already written right after it.

**Cut on clash.** At a piano onset group of ≥ 2 pitches, any sounding group (either model's) that fails the piano fit ends there. The cut reaches the OT, the playback and both contexts. The OT's own clash release is off while v1.6 is active.

**Output.**
- Velocity is the model's level + 10, clamped to 20–127.
- A chord's notes are divided by √n (minimum 20).

## Model 2: speed, onset groups, no pedal (Dec 6 2026)

**Why it was late.** In the Dec 6 09:52 run model 2's notes went out a median 1.1 s after their onset, and its first note came 2.5-4 s after each switch. The GPU was working; the R66 wrapper (`R66::OnnxModel`) copied the whole KV cache GPU -> host -> GPU on every call, once per branch, so a batch of 8 branches at 600 rows took 244-480 ms and a held chord's top-8 search (4 calls) ~1-1.5 s.

**KV on the GPU.** `R66::OnnxModel` now binds `present_*` to device memory and feeds them back as the next `past_*`. A batched call's present is shared by its branches (each `Kv` refers to its branch), so the next batched call over the same branches binds it as it is; any other batch is gathered on the device (`cudaMemcpy2D` from the provider's cudart, as model 1's cache). `cut` copies on the device. `VIRTUAL_ORCH_R66_HOST_KV=1` restores the host path. Same logits as the host path (max difference 0.0 over 1.46 M values).

**Arena.** Handing the CUDA arena's unused memory back after every call cost ~6 ms a call. It is now handed back every 128th call (`VIRTUAL_ORCH_R66_ARENA_SHRINK_EVERY`); GPU memory stayed at 1.1-3.2 GB over a 2-minute replay.

| (RTX 4090 laptop, 600 rows) | before | KV on GPU | + arena kept |
|---|---|---|---|
| one step | 12-20 ms | 9 ms | 3 ms |
| batch of 8 | 244-480 ms | 17 ms | 9 ms |
| held chord's top-8 search (4 calls) | 1,034 ms | 69 ms | 30 ms |

Replaying the 09:52 piano part (95-127 s) through the engine with the real model: the top-8 search step 41-45 ms (9.5 calls), the step that sends a matched chord ~30 ms (7.5 calls), other steps ~5 ms.

**Onset groups.** A group closes once no piano note has arrived for 30 ms since its last one (`HarmEngine::setGroupTiming`, wall clock `msClock`; 15 ms until Dec 6 2026, when a third of Joel's chords had a gap over 15 ms between keys and were split, the first part fitted alone and clashing with the rest; 30 ms keeps 90% whole); a note more than 10 cs after the group's first onset starts a new group. The group's notes join the context when it closes, all at the first note's onset, so the model sees one chord. Before: notes within 5 cs of the first, closed 10 cs after it; each note in the context at its own onset. In the replay a matched chord now goes out a median 50 ms after the piano onset (was 130-140 ms; the replay's clock counts 15 ms as ~20).

**The chord goes out first.** A matched chord is decided by its group with no model call; `HarmEngine::step` now returns it at once, and the context sync (one call, ~3.5 ms) and the next proposal (one call per token, ~3 ms each, plus a top-8 search when the next event is an on-onset chord) run in the following steps. They used to run first, 4-36 ms before the chord left. Replay: matched chords out a median 20 ms after the piano onset (the replay's 10 ms clock), 0 model calls on that path.

**A melody precomputed with each held chord candidate.** The top-8 search goes on past each candidate's top note, batched over the unfinished branches (`HarmEngine::precomputeMelodies`, calls 5-7): the next TIME (this onset or later; a later one ends the branch), then the duration, then the note: a melody note with the model's own probability of one (masked as `drawForced`'s melody, with the candidate chord sounding; R102 redraw), its velocity from the velocity head (`runBranches` now returns it). At the match the chosen candidate's melody goes out with its chord in the same step if it passes the melody mask again with the piano as played and adds no invariant break; refused, it is drawn after the match as before (R86). Stats `melPre` / `melPreRefused` / `melPreNone`.
- Replay (three periods of the 09:52 run): the search went from ~41 to 60-75 ms (13 calls; worst 216 ms). Played with their chord 0 / 0 / 4, refused 3 / 0 / 15. Rare because at one onset the stream orders the orchestra before the piano (chord, melody, then the piano's notes): after a chord the model mostly predicts the piano's notes next, which ends the branch with no melody.

**Why a call costs ~3 ms.** A floor per call whatever the batch or context (1 token or 8 branches, 100 or 900 rows): ONNX Runtime's fixed cost per run (kernel launches per layer, the ops it places on the CPU ("12 Memcpy nodes"), copying 56,075 logits per branch back). Lower needs export changes (CUDA graphs, no CPU ops).

**No pedal.** Model 2's pedal notes are off in v1.6 (`HarmEngine::setPedal`, checkpoint JSON `"model2Pedal"`, default false): a proposal's NOTE slot is masked to the piano, the melody and on-onset chords.

**Model Delay widget** (Add widget -> Model Delay): every note of the last 30 s by how far ahead of the clock it was sent (model 2 green / red, model 1 grey), model 2's step times, the last 10 s's median / worst lead and step times, and whether model 2's KV is on the GPU.

## Mirroring between the two models

- **Model 1 → model 2.**
  - Model 1's notes are decoded into pitches (groups through the voicing bank) and mirrored as v1.5 does: one group per onset when they form one chord, else the biggest chord from the bass up plus lone notes. cont's melody notes go in as R66's melody.
  - Each group gets a harmony (`R66H::labelOf`): of the harmonies containing its pitch classes, the one with the fewest extra pitch classes, then the one rooted on the bass. A single pitch class gets NONE.
- **Model 2 → model 1.**
  - A chord goes in as one v1.4 group when v1.4's shape table has its intervals and N (`GroupChord::offsetOf`), with its highest note as cont_r5's TOP; otherwise note by note.
  - R66's melody goes in as cont's melody (with `model1Melody`); the pedal as accompaniment.
- **Cuts reach both contexts.** A model-2 cut of a mirrored model-1 group shortens model 1's own token and context.
- **Deferred sync.** While model 1 plays, model 2 stores mirrored notes and reads them only once the pianist plays (as v1.5's change of Dec 5), so model 1 never waits for model 2's forward pass.

## Not ported / differences from Python

- **Same-pitch overlaps** (`r66_decode.no_same_pitch_overlap`) are not merged: model 1's groups go out as one chord token, decoded at the OT and playback.
- **The harmony label of a mirrored model-1 group** is a deterministic rule. The training labels (`harm_label.py`) also use evidence from the piano and a Viterbi pass.
- **SIL_ON / SIL_OFF** are never inserted (a live mute could insert them).
