# Chord templates: orchestrating WAITed chords without a forward pass

**Goal.** When model 2 fires a WAIT block, orchestrate its chord (k notes) at once, without an OT forward pass. The
chord is matched to the closest real chord in a bank mined from orchestral scores. That chord's orchestration (which
instruments play each note, and at which octave) is copied onto the new chord, moved to its pitches. The result is
deterministic for a given seed, it varies from chord to chord, and it costs well under a millisecond in C++.

This document is the porting brief. The Python reference (`tools/chord_templates/chord_orch_match.py`) is the
specification. If this text and the code disagree, the code wins.

## Files (`tools/chord_templates/`)

| file | what |
|---|---|
| `chord_templates_v1.json.gz` | the bank: 215,567 chords, 1.5 MB (gzip JSON) |
| `chord_orch_match.py` | reference matcher (pure Python), the spec for the C++ port |
| `test_vectors.json` | inputs → expected outputs from the reference: 40 stateless cases, plus a 12-chord sequence with state |
| `chord_templates_v1_report.txt` | bank statistics and the held-out evaluation |
| `examples/m2_wait_chords_orchestrated.mid` / `.txt` | audition: 24 WAIT chords from model-2 samples (m2v4_d3, adj, ceiling 0.7). Each plays as a piano chord (1 s), then its orchestration (1 s) |
| `examples/heldout_real_vs_matched.mid` | 24 held-out chords: the real orchestration from the score (1 s), then the matched one (1 s) |
| `miner/` | the scripts that built the bank on the cluster (provenance only; not needed for the port) |

## Where the data comes from

- **Corpus:** `symphonynet_iod_20_nodouble_ctx1024`, the IOD (instrument × octave delta) corpus the OT family is
  trained on. Each reduction note of a SymphonyNet classical score carries the set of (instrument, octave delta) that
  played it in the full score. The delta is −1, 0 or +1 octave from the reduction note.
- **Chord:** reduction notes whose onsets are within 2 cs of the first one, with 1–8 notes.
- **Deduplication:** within each piece; `n_pieces` = the number of pieces the exact chord-plus-orchestration occurs in.
- **Bank contents:**
  - every training-split chord seen in ≥ 2 pieces (for k ≤ 3), or in any piece (for k ≥ 4, which are sparse);
  - only chords whose doublings all lie inside the instrument's range;
  - stratified by (k, bass register, span), up to 300k.
- **Instruments:** 13 instruments, mapped to the app's local ids (`InstrumentConstants.h`):

  | program index | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | instrument | tremolo str. | pizz. str. | strings (ens.) | flute | oboe | clarinet | bassoon | trumpet | horn | trombone | tuba | timpani | choir |
  | GM program | 44 | 45 | 48 | 73 | 68 | 71 | 70 | 56 | 60 | 57 | 58 | 47 | 52 |
  | local id | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 16 | 19 |

  "Strings (ensemble)" is local 6, which the app already routes by pitch to violin, viola, cello or contrabass.
- **No dynamics:** SymphonyNet has none (every velocity is 127). Velocity is therefore used as a "how many instruments"
  knob (step 3 below), not as a key.

## Bank format

```json
{
  "programs": [44, 45, 48, 73, 68, 71, 70, 56, 60, 57, 58, 47, 52],
  "local_ids": [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19],
  "ranges": {"lo": [...13], "hi": [...13]},   // GeneralMidiPitchRanges.h, per program index
  "dur_edges_cs": [15, 30, 60, 120],          // duration bucket = number of edges <= dur
  "size_quantiles": [1.0, 1.0, 1.5, 2.0, 3.75],
  "chords": [[[48, 55, 64, 72], 3, [524288, 65536, 33562624, 33628160], 1], ...]
}
```

- **A chord** is `[pitches sorted low→high, duration bucket 0..4, one hit mask per pitch, n_pieces]`.
- **A hit mask** has 39 bits. Bit `3 * program_index + (delta + 1)` set means that instrument plays `pitch + 12 * delta`.
  The masks fit in a `uint64_t`, and JSON parses them exactly (< 2^53).
- **`size_quantiles`:** the bank's instruments-per-note (per chord, averaged over notes) at quantiles .05 / .25 / .5 /
  .75 / .95.

## Algorithm (exactly as `orchestrate()`)

**Input:** the chord's pitches (k ≥ 1, deduplicated, sorted), velocity, duration in cs, a seed (use the block's
`noteId`), and a per-stream `MatchState`.

**Load-time indexing:** for each k, the chord indices sorted by bass pitch (ties by index), with the bass values in a
parallel array. Precompute for each chord its mean instruments per note (`size`) and its 13-bit instrument-set mask
(`inst`).

### 1. Reduce k

If k > 8, keep the bass, the top and 6 evenly spaced inner notes: `inner[int(i * len(inner) / 6)]`.
All original notes are still orchestrated in step 6.

### 2. Candidates

- Search the k values {k, k−1, k+1} (≥ 1).
- For each window w in (2, 4, 7, 12, 24, 128), collect every chord with |Δbass| ≤ w (by bisect on the bass array) and
  |Δtop| ≤ w.
- Stop at the first window that yields ≥ 64 candidates.
- If there are more than 512, keep the 512 with the smallest |Δbass| + |Δtop| (ties: lower index).

### 3. Distance

For each candidate:

- **Alignment:**
  - **Both chords have ≥ 2 notes:**
    - bass↔bass costs 1.5·|Δ|;
    - top↔top costs 1.5·|Δ|;
    - the inner notes are aligned by an order-preserving DP, where a pair costs 1.0·|Δ| and a skipped note on either
      side costs 4.0.
  - **Either chord has 1 note:**
    - the single note pairs with the other chord's nearest note (ties: lower note), at cost 1.5·|Δ|;
    - every other note costs 4.0.
- **Extra terms:**
  - `+ 1.5 · |duration bucket − candidate's bucket|`
  - `+ 1.0 · |candidate size − target(vel)|`, where target(vel) interpolates `size_quantiles` linearly at
    x = clamp((vel − 30) / 90, 0, 1) · 4. So velocity 30 maps to quantile .05 and velocity 120 to quantile .95.
- **With state:**
  - `− 0.5` if the candidate's `inst` equals the previous chord's (sticky timbre);
  - `+ 3.0` if the candidate is among the last 4 templates used (no exact repeats).
- **DP backtrack order** (matters only on exact ties): prefer a pair, then a skip of the query note, then a skip of
  the candidate note.

### 4. Draw

- Sort by (distance, index) and take the best 8.
- Give each weight `exp(−(d − d_best) / 2.0)`.
- Draw with `u = unit_random(seed) · Σw`, walking the list and subtracting weights until u ≤ 0.
- `unit_random` is splitmix64 of the seed, then `(z >> 11) · 2^−53`, written out in the reference (so C++ draws the
  same).

### 5. Transfer

- Each note of the new chord takes the instruments and octaves of the candidate note it was paired with, moved to its
  own pitch: the instrument plays `pitch + 12·delta`.
- A note without a partner (the chord is larger than the template, or the note was dropped in step 1) takes the
  partner of the nearest paired note.
- If `pitch + 12·delta` is outside the instrument's range, it plays `pitch` instead. If that is also out of range,
  that hit is dropped.
- Output: the set of (local instrument id, pitch), deduplicated.

### 6. Update the state

Set `prev_instruments` to the chosen template's `inst`, and push its index to the front of `recent` (keep 4).

All the constants are at the top of the reference file. Expose them in the preset JSON so they can be tuned without
a rebuild.

## Integration in the app (suggested)

- **Which notes:** WAIT blocks only, at first (free notes keep the OT).
- **Marking WAIT blocks:** `Token` has no "came from a WAIT" flag today. Add one, set in `GroupTokenEngine` when a fired
  block's notes leave as `OutNote`s, and carried through `HybridGroupReductionTransformer` to `Token`. Single-note
  blocks (`[SDUR][PITCH][SVEL]`, k = 1) are WAIT blocks too.
- **Pitches:** the block is a group token (bass + `chordShape`). Decode it with `GroupChord::expand` (voicing bank v4,
  seeded by `noteId`) as the OT input does now, then pass those pitches to the matcher.
- **Output:** the matched notes go where the OT's orchestrated notes go, with the block's onset, duration, velocity and
  `noteId`, and each note's local instrument id. Those block notes are then not sent to the OT.
- **State:** one `MatchState` per session, reset on transport start. If you want the timbre to follow what the OT just
  played, set `prev_instruments` from the OT's recent instruments. Optional.
- **User instrument limits:** the OT respects the user and model instrument sets. Apply the same filter to the
  matcher's candidates: skip templates that use a disabled instrument. Do this before the draw, not after, so a chord
  never loses notes. Not in the reference yet.

## Verifying the port

- Load `test_vectors.json`. For every case, the template index, the distance (to 1e−6) and the note set must match.
- `stateless` cases use no state. The `sequence` cases share one state, in order, and also give `state_after`.
- Floating point: the reference uses doubles. A distance tie broken differently would pick another template; that's
  acceptable if rare, but it should not happen in these vectors.
- Speed target: < 1 ms per chord, including k = 8. Python runs 5–30 ms with up to 512 candidates and a few
  hundred-op DP each.
- Then listen: `examples/m2_wait_chords_orchestrated.mid` is the reference's output on real WAIT chords, through the
  rack.

## Evaluation and caveats

- **Matches are close** (report, held-out pieces):
  - the median distance is 0.1–2.1 for k ≤ 4 and 4.1–9.0 for k = 5–8;
  - 91% of dyads, 51% of triads and 39% of 4-note chords find a template with exactly the same pitches.
- **This is about realism, not reproducing the score.** Per note, the instrument families chosen agree with the real
  score only slightly better than a random same-size template (Jaccard 0.40–0.48 vs 0.38–0.45). In the data, the
  orchestration of a chord depends mostly on context (the piece's instrumentation, the phrase), not on its pitches.
  What the matcher gives is a realistic, playable, range-correct orchestration that fits the register.
- **Strings dominate,** because they do in the scores (most reduction notes come from strings). Winds, brass and
  timpani appear as they do in the data. To get a fuller tutti on accented WAIT chords, raise the velocity → size
  target, or add a family bonus.
- **No dynamics in the data;** velocity only steers the number of instruments.

## Regenerating the bank

On the cluster, in `/data/scratch-oc40/joel/overnight` (orchestration repo `overnight/`):

1. `chord_templates_mine.py`: about 2 min, writes `counts_{train,test}_classical.pkl`.
2. `chord_templates_export.py <counts dir> <out dir> 300000`: selection, the bank, the report and the held-out MIDI.
3. `chord_templates_audition.py <bank> <m2 samples dir> <out prefix>`: the audition MIDI.

The Slurm scripts are `overnight/runs/chord_templates_{mine,export}.slurm`.

## C++ port (2026-11-30)

- **Matcher:** `app/include/VirtualOrch/reduction/ChordTemplates.h`, `app/source/reduction/ChordTemplates.cpp`.
  `test/source/ChordTemplatesTest.cpp` reproduces all 52 vectors (template, distance, notes, state) and runs at
  about 0.2 ms per chord (Release); the bank loads in about 0.15 s. `extend()` transfers a late note from an
  already chosen template (no new draw).
- **Instrument limits:** templates using an instrument outside the OT's list are skipped while the candidates are
  collected (before the draw). The timpani's key rule (root / dominant only, `CurrentKey`) drops timpani hits after
  the draw.
- **Pipeline (RT → OT → playback):** the RT sends plain notes, with no WAIT marking. A step's notes reach the queues
  together (`ReductionTransformer::OutputBatch`). Vocsep still stamps them one by one; before, each stamp delayed the
  next note, so a chord reached the OT one note per step.
- **Grouping is the OT's:** in Jam / Accompaniment, `OrchestrationTransformer::getJamOutputWithTemplates` groups the
  notes it pulls:
  - **Group:** onsets within 2 cs of the group's first note; durations within max(5 cs, 25%) of it.
  - **3+ notes:** orchestrated with `ChordTemplates`, no forward pass. Each note joins the model's input list with the
    template's orchestration as its result (`recordPreOrchestrated`), so later notes are teacher-forced on it and the
    vocsep ensemble can carry its instruments along the voice.
  - **Smaller groups:** go to the model, in onset order.
  - **Late notes:** a note that fits a recent template group (pulled a step later) takes that group's template through
    `extend()`.
  - **Log:** `OT_TEMPLATE`.
- **Settings:**
  - sample_render: `chordTemplates` (default true), `chordTemplatesPath`, `chordTemplateParams` (the reference's
    names, plus `VELOCITY_OFFSET`), `chordTemplateGrouping` {onsetCs 2, durationCs 5, durationRatio 0.25, minNotes 3}.
  - The app (v1.4 model JSON): `chordTemplates` (a path; default `chord_templates_v1.json.gz` in
    virtual_orch_models, then next to the JSON, then the repo's `tools/chord_templates/`) and `chordTemplateParams`.
- **Caveat:** the models' velocities are about 120 (plus 7 for model 2 while the pianist plays), so the velocity →
  size target sits at the top quantile (3.75 instruments per note) for nearly every chord.

## Voices override the template (Dec 6 2026)

A template gives each chord a texture drawn from the bank, with no idea what the voices were playing before. Now the
vocsep voices carry on through templated chords:

- **Order:** the chord's notes are recorded in the model's list with the template's choice as A (as before). Then,
  with the whole chord in the list, each note asks `OrchestrationModel::voiceOverride`.
- **A note that continues a voice** (it has a vocsep voice and an earlier note of that voice, same stream, has a
  result): its B is the voice's ensemble choice, exactly as a model note's: `VocsepEnsemble::computeKeysB` (start from
  the voice's previous B, add what more than 67 % of its last 10 A choices have, drop what fewer than 30 % have; the
  template's choice is one of those votes), then the IOD filters (playable at this pitch with the current
  instruments, the outer-voice octave rule among the notes sounding with it, one instrument per octave). It plays B
  and B is stored, so the voice carries it on.
- **Kept from the template:** a note on a new voice or without a voice, a note whose B comes out the same as the
  template's, and a note whose B has nothing playable (an instrument switched off, out of range), as the model's
  ensemble falls back to A.
- **Cost:** a lookup over the last 10 notes of the voice, no forward pass. Vocsep has already stamped the voices
  before the notes leave the RT.
- **Expected share:** in the Dec 5 22:25 run, 493 of 665 templated notes (74 %) continued a voice.
- **Switch:** `OrchestrationTransformer::templateVoices` (default on), preset / model JSON `"templateVoices"`; it
  needs the vocsep ensemble on (the main window's toggle). Models: `IodPretrained`, `IodPretrainedTD`; others keep
  the template.
- **Log:** `OT_TEMPLATE` gains `voiced`, the note ids that played their voice's choice; `notes` is what played.
- **Test:** `TemplateVoicesTest.cpp`.
