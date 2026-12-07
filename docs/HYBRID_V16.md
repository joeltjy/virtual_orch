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
- **R102:** no melody note or piece under 10 cs (8 until Dec 6 2026, night); lengths are redrawn ≥ 10.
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

## Model 2: melody and mix, live (Dec 6 2026, after the 15:10 and 15:54 logs)

The melody was scattered and sparse (0.7-1.6 notes/s, phrases of 1-5 notes, notes held 1.4-2.2 s with gaps):
- **A new melody note cuts the sounding one** (`HarmEngine::setMelodyCutMin`, `R66H::kMelCutMin` 25 cs). samplingV2
  masks the melody until 5 cs before the sounding note ends. The model draws a note's length before it says melody,
  often 1-2 s, then wants the next note much earlier (the 15:10 replay: 444 of 650 slots with p(melody) >= 0.3 masked
  for this). Now, once the sounding note has played 25 cs, a new one may start and the old one ends at its onset. Its
  tokens keep the length the model wrote (`Event::ctxD`), and the update is `keepContext`: neither model's context
  is re-encoded, only what plays changes. Stats `melCut`. Live only: not in the Python replay.
- **The first melody locks in sooner** (Dec 7 2026, Joel): from each switch into simultaneous mode until model 2's
  first melody note plays, R105 uses "model2FirstMelPhrase" (0.1) instead of "model2MelPhrase"
  (`HarmEngine::armFirstMelody` / `firstMelodyPlayed`; OpLog `M2_FIRST_MELODY` with `after_cs` since the switch).
- **Thresholds 0.3** (samplingV2 0.5): a new phrase (R105, "model2MelPhrase", the "New phrase" slider). A phrase
  continuing at its last note's end (R106, "model2MelCont"): 1.1 = off since Dec 6 2026, night (Joel: sounds better;
  in the 22:54 run 58 of its 67 notes landed 40-150 ms off a piano onset). No slider.
- **The mix is relative to the pianist.** With p the median velocity of the piano's last 64 keys (30 s; 64 before any)
  and v the model's own (r66_decode.write's: level + 10, a chord note / sqrt(n)), a note plays at p + (v - p) x k:
  chords k 1.5 ("model2ChordRel"; 0.7 until Dec 6 2026, night), never above p (Joel: below 1, k pulled a soft chord up
  toward the piano, so "Chord x 0.35" made chords louder), the melody k 1.5 ("model2MelodyRel"), never below p and at
  most 120 ("model2MelodyCap"); the
  pedal at v; the contexts keep v. Live: the widget's "Chord x" / "Melody x". **Model 1 too** (Dec 6 2026, night;
  `mixVelocity`): its melody (cont's melody instrument) by Melody x, never below p; the rest (groups, lone notes) by
  Chord x, never above p; v is model 1's own velocity, which both contexts keep (model 2's mirror of model 1 too). Replaces chords x 0.7 under a melody,
  then x 1.2 (chords played at a median 38 against the piano's 68), and melody + 8.
- **Decisions in the oplog:** `M2_PROBE` (each proposal with when it was computed and how long that took, each onset
  group, each match) and `M2_STEP` (a model 2 step of 20 ms or more). `tools/r66_probe` replays a log with the
  probabilities (`--realtime` adds the model's time to the clock, `--cpu` when the app holds the GPU).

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

- **OD counts the melody again (Dec 6 2026, evening).** Every onset is one for OD; CD (B, N) stays on the accompaniment.
- **Long notes above the melody (Dec 6 2026, model 1).** An accompaniment item whose top (its TOP, else its bass) is
  above the melody line (the latest melody note at or before its onset, within 2 s) ends no later than that melody note,
  and lasts at least the minimum duration. Shortens only, and the context gets the shortened length.
  `Settings::capAboveMelody` (on), counted in `Stats::cappedAboveMelody`. The whole item is cut, its bass included.
  Model 2 and the orchestration model's own voicing are not covered.

### Dec 6 2026 (evening): held keys, orchestra minimum length

- **Held keys count for model 2's harmony.** The 18:45 run played B4 + F#5 over a left hand holding D#3 + A#3 (D#m), 25
  times: Bmaj7. The match check (R80 / R90 `fits`) used only the keys struck in the current 30 ms group, so a right hand
  alternating F#4 / D#4 was all it saw. Now the piano there is the group struck plus every key still down, and an
  off-onset group's harmony must fit the keys down too (`allowedNotes`, pianoFit). The invariant check itself still
  writes piano notes 10 cs long, so its `invariant: true` in M2_PROBE does not see held keys.
- **Orchestra notes sound at least 100 ms** (`OutputPlayback::kMinNoteCs`, every output): a note-off waits until 10 cs
  after the onset, also after a duration update (the OT's clash release, model 2's cuts); a note on a channel and pitch
  already sounding ends the old one, or merges into it when that one started under 10 cs ago (PLAY_MERGE), so an old
  note-off never cuts a fresh note. Before, 4% of the 18:45 run's notes sounded under 40 ms (2.5% at 16:21; an earlier
  19-32% figure was wrong): 77% of those started late and still ended at their planned end, the rest were cut.
- **Model 2's latency (not fixed).** In the 18:45 run a chord proposal (the top-8 search for a held on-onset chord) took a
  median 132 ms, up to 337 ms; model 2 cannot answer a key meanwhile. Matched chords went out a median 50 ms after the
  first key, but 20% after more than 100 ms (up to 350 ms); a quarter of the melody notes were decided after their
  onset (median 80 ms late), and only 19% of melody notes sounded within 30 ms of a piano onset.
  Of the chord search's time (replay on the GPU, 221 searches, 65 ms each) 92% is model calls: 7 in a row (top 8
  harmonies; bass, shape, top note, batched over the 8; then the precomputed melody's time, length and note).
- **Model 2's invariant check never sees the piano**: `violations` counts the orchestra's own rules (each chord a chord,
  no maj7 inside it, at most 2 groups per onset, pedal, melody). The orchestra against the piano is the piano fit, which
  counts every key held (`piano`, from note-on / note-off). Piano events sit in model 2's tokens 10 cs long only because
  its format is onset + length, written at the key-down.

## Dec 6 2026 (night): the 5 cs and 8 grids at every model's input

Joel: every velocity that enters any model's context is on the 8 grid (nearest multiple of 8, 0..120), and every
duration that enters model 1 or IodPretrained is on the 5 cs grid. Model 2's own durations (and its piano notes' 10 cs)
are left as written.
- Model 1 (`GroupTokenEngine::tokens`): piano notes were already `q5` / `q8`; the orchestra items (its own, model 2's
  mirrored, the shortened ones) are now `q5` / `q8` as written too, whatever set them.
- Model 2 (`R66::snapVel`): the piano's velocity at `noteOn` and model 1's mirrored notes' velocity (`mirror`), in
  `HarmEngine` and the v1.5 `Engine`. Before, the level was `v / 8` of the raw velocity (87 -> level 11; now 88 -> 12).
- IodPretrained (`packEncoderWindow`): the model's duration ids on the 5 cs grid; the window keeps the real length for
  the notes it outputs. IodPretrainedTD already snapped both (`quadIds`); TestModel / InstrumentCombinations snap the
  velocity they feed.

**No orchestra note under 100 ms in any model's context** (Joel, Dec 6 2026: short notes in the context feed a spiral
of short draws). The 100 ms floor (`OutputPlayback::kMinNoteCs`) is the playback's only and is never written back.
- Draws: model 1 v1.6 durations 10..995 cs (`minDurationCs` was 5, v1.5's; 38% of the 22:18 run's notes were 5 cs);
  model 2's duration slots from 10 cs, its melody minimum (R102) 10 (was 8).
- Cuts (the OT's clash release, model 2's cuts, same-pitch merges): the note sounds the cut, the context keeps at least
  10 cs (`GroupTokenEngine::kContextMinCs` in `tokens` / `shortenOrchestraNote`, `R66::kContextMinCs` in
  `appendTokens`); IodPretrained(TD) read reduction notes as at least 10 cs. Piano notes stay as played (model 2: its
  10 cs; model 1: the 5 cs grid).
- Playback, 22:18 run: the floor counted from the planned onset, so a note sent late (88 of the 92 notes under 100 ms)
  ended at once; it now counts from the note-on. A note held past its own end only by the floor ends when a note a
  semitone / major 7th / minor 9th from it starts (144 audible clashes were only the floor's, some over the OT's clash
  release). Left: 337 such intervals inside one onset and 155 planned overlaps, all model 1's (it has no no-maj7 rule).

## Dec 6 2026 (night): a held chord's branches are drawn at its key

Joel's design: a chord for onset t is decided at its key (t − 15 cs), so its top-8 search has the 15 cs to the onset.

- **Proposal:** an on-onset chord stops at `[TIME][DUR]` + its HARM slot (3 model calls). A piano note keyed before
  t − 15 discards only that; before, the whole search (drawn at the proposal) went with it.
- **At the key** (`decide`): the 8 branches are drawn from `[TIME][DUR]` (harmony, bass, shape, top, then each branch on
  to a melody note at its onset or the next onset). Nothing goes into the context: no placeholder chord.
- **Held:** nothing is proposed until the match or the drop (no melody, no piano guess, no next chord). Piano notes
  keyed in between go into the context after it and do not touch its branches; an onset less than 10 cs after the key
  does not match it (as before).
- **Match:** unchanged (the first branch with p ≥ 0.1 that fits plays at the onset and goes into the context, with its
  melody). **Drop:** 1 s past its time with no matching onset (the clock; before: a later piano note).
- Probe: a held proposal's `searchMs`.

Replay of the 18:45 run, `r66_probe --realtime` (the clock moves by each step's time; this machine, GPU, no app load):

| | before | the search at the key, top branch in the stream, proposing goes on | **now** (held, nothing proposed) |
|---|---|---|---|
| onsets with a chord (of ~307) | 183 | 157 | 147 |
| matched chord after its onset, p90 / max | 4 / 18 cs | 4 / 17 cs | **3 / 7 cs** |
| model 2 melody notes | 278 | 315 | 116 |
| search | in the proposal | 62 ms (median) | 61 ms (median), 78 ms (p90) |

The cost of the hold: the next onset's chord is only proposed after this one is matched (109 onsets had no chord held,
44 before), and no melody note is proposed while a chord is held. The replay's searches take half the live time (132 ms
median live on Dec 6), so live the latency gain should be larger; not yet heard live.

## Dec 7 2026: playback velocities

Both at the outputs only, after every velocity mix; no model's context and no stored note changes (duration updates
still match by token).
- **n notes at one onset go out at velocity / sqrt(n)** (`OutputPlayback`, Joel: thick chords were loud). In the
  00:34 run velocities were already at the piano's (chords 66-69, piano median 63), but many onsets had 4-8 notes
  across several instruments. Model 2's chord notes were already / sqrt(n) in its own velocity (r66_decode), so they
  are scaled twice.
- **Accompaniment mode** (`AccompanimentMix`, set by `OrchestrationTransformer::setMode`): orchestra note-ons x0.7
  ("accompanimentOrchestraGain"), the piano thru x1.25 ("accompanimentPianoGain", up to 127).
