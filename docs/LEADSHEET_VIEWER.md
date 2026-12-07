# Lead-sheet score viewer (C++ port, Dec 5 2026)

The ScoreWidget now draws a live lead sheet: a C++ port of the Python / JS prototype in the orchestration repo (`leadsheet/`: `chords.py`, `algo_a.py`, `app.js`). The old `ScoreView` class is gone. The widget keeps its class name, title and widget type, so MainComponent / WorkspaceCanvas are unchanged.

## Files

- `app/include/VirtualOrch/leadsheet/` and `app/source/leadsheet/`:
  - `PyCompat`: Python's arithmetic (round half to even, numpy's pairwise summation, first-max argmax), checked bit-exact against numpy 1.23 on 25k random arrays.
  - `ChordTracker`: port of `chords.py`.
  - `LeadSheetTracker`: port of `algo_a.py`: `BeatDP2`, `LeadSheetTracker` (= LeadSheetA), `TrackerFeeder` (= run_notes, incremental, a tick every 20 ms).
  - `LeadSheetEngraving`: port of `app.js`: snapshot export, key estimation and the online key timeline, spelling, view state, `chunks()`, `engrave()` (bars, rests, ties, dots, triplets, accidentals, chord symbols, beams, stems, grey heads).
  - `LeadSheetRunner`: runs the tracker on a background thread and publishes snapshots.
- `app/include/VirtualOrch/widgets/ScoreWidget.h`, `app/source/widgets/ScoreWidget.cpp`: rewritten.
- Tests: `test/source/LeadSheetTrackerTest.cpp`, `LeadSheetEngravingTest.cpp`, `LeadSheetRunnerTest.cpp`, the parser `LeadSheetFixtures.h`; golden fixtures in `test/resources/leadsheet/` (see its README).
- `test/source/ScoreLayoutTest.cpp`: the ScoreView render test became `LeadSheetView.rendersASampleFrame` (writes a PNG when `VIRTUAL_ORCH_SCORE_PNG` is set). `PerformanceTextTest.cpp` uses `LeadSheetView` instead of ScoreView.
- No CMake changes (the existing globs pick the files up). Noto Music was already in BinaryData.
- Fixture generators (orchestration repo): `leadsheet/port_fixtures/export_golden.py` (Python -> tracker fixtures), `view_golden.js` (app.js in a node vm with recording VexFlow stubs).

## Ported faithfully

- Adopted settings only: TRACKER 2, FPS 50, SIMPLE 3, MEM 3, BEAT_COST 0.25, CHORD_LAG 4, METER_AFTER 16.
- Tracker: clusters, salience, the skyline with its register rule, BeatDP2 with tempo memory and the simplicity term, grid choice with the keep-the-previous-grid bonus, sounding lengths, chords, meter, `finish`. The prototype's shared look-behind hint (skyline and sounding-length searches) is kept as a quirk.
- Viewer: `newState` (short rests absorbed, grand-staff split: to the bass staff below A3, back above D4; grey heads; pickup bar), key estimation (decided after 30 s, re-checked every 5 s, changed only when another scale fits > 5 % better), spelling and chord respelling, `chunks()`, bar building, chord symbols in two rows.

## Simplified or changed

- Spacing is proportional to time (6.4 staff spaces per beat, nowbar at 72 %); VexFlow's formatter is not ported. A bar line sits 1.6 staff spaces before its downbeat. Very dense 32nds at a bar's end can touch the bar line.
- Drawn by hand in JUCE: Noto Music glyphs for heads, quarter/8th/16th/32nd rests, clefs, accidentals, brace; paths for stems, flags, beams, ties, triplet "3" + bracket, ledger lines, whole/half rests. Beams follow VexFlow's `generateBeams` (quarter-note groups, rests break beams; at least 2 notes). Stem direction: VexFlow's line rule.
- Not ported (off in the adopted settings): the old BeatDP, the tatum Grouper, SKY_CAP, GAMMA, ALPHA_L, TRIP_EXTRA, oracle beats, the GT and old-viewer panels.
- The key uses each note's duration as the reduction reports it at that time (the JS used final durations).
- Feeding: notes reach the tracker 15 cs after their onset at the duration reported then; a later arrival has its onset clamped forward; tracker time 0 is 1 s before the first note.
- Key-signature toggle kept; off = the old rule (C major, sharps or flats from the chord root).
- The widget stores every note it fed (the reduction keeps only its last 256). A cut of already-fed notes drops them and replays the whole run on the worker (the old lead sheet stays up until the replay publishes). A clock jump back > 50 cs or a switch of active reduction: full reset from the last 30 s of notes.

## Look-ahead (Dec 5 2026)

The viewer used only heard notes (fed 15 cs late), and beats commit about 1.7 s after the music, so the lead sheet ran behind the playing. Now the generated notes that have not sounded yet are tracked too:
- The widget hands the runner every generated note past the feed point, up to 5 s past the clock (`kLookAheadCs`), as `LeadSheetRunner::setFuture`. The horizon is the last generated onset, so nothing is tracked into time that has not been generated yet.
- The worker keeps the heard tracker as before. For the look-ahead it copies it (the checkpoint), feeds the future notes into the copy and publishes the copy's run. It rebuilds at once when the future changes, and at most every 100 ms when only the heard run moved on.
- Rollback: a regenerated or cut future note only changes the list, and the next build starts from the heard tracker again. No replay. A cut of already-heard notes still replays the run, as before.
- `buildViewState(..., t, clockCs)`: what the run committed up to its horizon `t` is shown. The nowbar follows the clock and is placed between committed beats when the clock lies inside them. Bars are drawn up to the horizon. Without `clockCs` it is the prototype, unchanged (the golden tests pass).
- Drawing: the nowbar moved from 72 % to 60 % of the strip (`kNowbarAt`) to leave room ahead. Everything past it is faded, since it may still be regenerated.
- Gain: while model 1 plays (it draws up to 5 s ahead), the bars are committed before they are heard. While model 2 plays, it is only ~15 cs ahead (it waits for the piano), so there the tracker's own commit lag remains.
- Tests: `LeadSheetRunner.aLookAheadIsTrackedOnACopyAndRolledBackWhenItGoes`, `LeadSheetView.aLookAheadPlacesTheNowbarBetweenCommittedBeats`, `LeadSheetView.rendersALookAheadFrame` (PNG via `VIRTUAL_ORCH_SCORE_PNG_AHEAD`).

## Steady-timing settings in the app (Dec 5 2026)

Even passages were sometimes written as triplets, or as tuplets that line up with nothing. The beat tracker was tuned on human piano (MAESTRO), so it lets the tempo drift beat to beat. On the models' output, whose timing is steady, the beat slid off the notes' spacing. For example, in the Dec 5 22:04 run the notes stayed 0.10 s apart while the beat wandered from 0.57 s to 0.28 s; at 0.28 s a beat holds 2.8 notes, so even 16ths became triplets. Committed beats are anchors and are never revised, so it lingered.

- `TrackerParams::binaryBeatW` (new, default 0 = the prototype): the beat DP favours beat lengths of 2 or 4 times the most common onset spacing of the last 4 s.
- `liveTrackerParams()`: ALPHA2 10 and MEM 10 (a stiffer tempo; the prototype has 3 and 3), plus `binaryBeatW` 1. `ScoreWidget` builds its runner with these. The tests and fixtures keep the defaults, so the Python cross-checks are unchanged.
- Offline on the Dec 5 op logs (triplet beats whose notes sit on an even 0.10 s grid): the 22:04 long run 21 → 5 (all triplet beats 48 → 31); 22:04 run 3 4 → 0; the 22:25 run and 22:04 run 2 unchanged within a point of off-grid onsets.
- Refreshing the tracker instead (restart after a silence, every 16 s, or when the beat stops dividing the notes evenly) was tested and not kept: wrong triplets 21 → 7–12, but each restart leaves ~1.5 s with no committed beats (13–29 s over a run).
- Test: `LeadSheetTracker.liveSettingsReadEvenNotesAsBinaryBeats` (an even 16th stream: 84 of 84 beats hold 2 or 4 notes; the prototype's settings 75 of 83).

## The look-ahead is finished at its horizon (Dec 6 2026)

The look-ahead still ran behind. In the Dec 6 13:56 run model 1 drew a median 1.44 s ahead of the clock, yet the
last written melody note was a mean 0.64 s behind it. The tracker holds back its last ~1-2 s (COMMIT_S, the salience
and melody lags) waiting for more notes, and on the look-ahead copy that cut took the gain back.

- The copy is now finished at its horizon (`TrackerFeeder::finishAll`, as the end of a piece), and
  `clipToHorizon` drops what lies past the horizon and stamps the rest committed by it. The heard run is unchanged;
  only the faded look-ahead is affected.
- The last beats before the horizon assume silence after it. They are redrawn as generation goes on.
- Replay of the 13:56 run (`lookahead_sim`, 1,219 frames): last melody note −0.64 s → **+0.83 s** vs the clock, last
  committed beat +0.10 → +1.36 s; the worker 2.4 → 5.9 ms per frame.
- While model 2 plays it is only ~15 cs ahead, so the written notes reach about the clock, not past it.

## Shorter lag and spelling by chord (Dec 6 2026)

- **Lag:** `liveTrackerParams()` also sets COMMIT_S 0.5 (0.8) and SAL_LAG 0.3 (0.4). Offline on the Dec 5 op logs a
  note's rhythm is written 1.04-1.16 s after its onset instead of 1.43-1.59 s (plus the 15 cs feed delay in the app).
  Triplet beats over the four runs: 7/4/31/30 -> 7/4/31/29. SAL_LAG 0.2 lost the binary beats on an even 16th stream
  (77 of 84; now 82 of 84), and COMMIT_S 0.4 or less added triplets in one run (31 -> 77).
- **Spelling:** without a key (C major, or before the key is decided) a note's sharp or flat came only from whether
  the chord's name had a flat, so over F an Eb was written D#; in a key, every note outside it took the key's side
  (D# in G major). Now (`ViewState::chordSpelling`, set by the app; the prototype's path is unchanged for the golden
  tests) a note in the key keeps the key's spelling and any other takes the spelling nearest the chord's root on the
  line of fifths (`spellNearRoot`: over F Eb, over B D#, over E G#, over C7 Bb). A chord whose root is outside the
  key keeps its own name (Eb in G major is no longer renamed D#).
- Test: `LeadSheetSpelling.AChromaticNoteIsSpelledNearTheChordsRoot`.

## Verified (cluster, g++ 13.3 -O2, clean under -Wall -Wextra -Wshadow -Wconversion -Wsign-conversion -Wpedantic)

- 23 tests pass.
- Tracker vs Python on 4 fixtures (synthetic, an op-log 60 s, MAESTRO 145 and 150, 45 s each): identical beats (times within 1e-9), grids, melody notes, chords, meter.
- Feeding at 30 Hz with notes 0.2 s early = the offline run.
- View state + engraving vs app.js at 169 clock positions: 0 differences (includes key changes G->D, F, Ab). `chunks()`: 3684 cases, 0 differences. Snapshot export = build_viewer's.
- ASAN + UBSAN clean; TSAN on the runner clean.
- Cost: about 2.5-7 ms of tracker work per second of music; the worst single 33 ms step 2.7-16 ms, hence the background thread. Per frame the message thread rebuilds only the view and engraving of ~8 bars.

## Not verified: check on the build machine

- AppleClang has never compiled these files. Build the app and the tests; run `--gtest_filter='LeadSheet*:ChordTracker*:ScoreLayout*:PerformanceText*'`.
- The drawing was never rendered (only syntax-checked against JUCE). Run `VIRTUAL_ORCH_SCORE_PNG=/tmp/score.png` with `--gtest_filter=LeadSheetView*` and look at: glyph sizes and positions (heads, rests, brace, key-signature flats), flag shape, beam slope, tie side, the triplet "3", chord-symbol rows, the bold time signature, and that "ø7" renders in the UI font.
- In the app: nowbar at 72 %; grey heads before commit, commits lag about 1.7 s; bars "provisional" until the meter is decided (16 beats); the key-signature toggle; a correct rebuild after a mode cut and after a transport rewind.

## Open issues

1. A cut of already-fed notes replays the whole run: about 10-25 s of worker time after an hour, with the stale sheet shown meanwhile. Tracker checkpoints would fix it.
2. Each snapshot copies the full history at every committed beat (about twice a second); grows linearly over a session.
3. The chord decoder's back-pointer history is never trimmed (about 3 MB per hour).
4. With a reduction that shortens notes afterwards (EventReductionTransformer), a note may be released at a provisional length if that runs out before the update arrives.

## Notes still sounding reach the look-ahead with their planned release (Dec 6 2026)

The viewer hands a note's release to the heard tracker only once its end is reached, so in the look-ahead copy every
note sounding at the nowbar had no release and was held to the horizon (up to 5 s). Those long notes outweighed the
generated ones in the melody and chord choice near the nowbar, which were redrawn as the horizon moved. The viewer
now passes each sounding note's planned release (`FutureNote::heldOnly`). Replaying the 22:59 run's Accompaniment
stretch (model 1 3.5-5.5 s ahead), the +-0.5 s at the nowbar differed from what was shown 1 s earlier in 913 of
2,246 frames before and 4 after.

## Chords in the key, sevenths, fast chords, and the modes the viewer is shown in (Dec 6 2026)

- **Key-aware chords** (`chords::emission` with a `KeyContext`; the viewer hands its estimated key to the tracker,
  `LeadSheetRunner::setKey`, whether or not the signature is shown). A chord pays `keyStep` (0.1) per circle-of-fifths
  step from the key to the nearest key whose scale holds it (a major scale, or a harmonic minor counted as its relative
  major, so V and vii°7 of a minor key are in it), `keyUnheard` (0.4) per tone outside the key that is not sounding,
  and a bare diminished triad `keyDim` (0.2). E G in F major: C, not Em (an unheard B) or Edim. Played out-of-key
  notes still win (E G B: Em; A C# E G: A7). The key estimate starts 30 s after the first note; before it, chords are
  named as before.
- **Sevenths**: only a dominant seventh is shown with its 7 (C7); Cmaj7 -> C, Cm7 -> Cm, Cø7 / Cdim7 -> Cdim
  (`triadName`). The tracker still scores the seventh chords.
- **Fast chords** (`chordRateShown`): walking the beats, chord names go off once more than 6 changes fell in the last
  3 s (over 2 a second) and come back once at most 4 did. Only the names: the chords still spell the notes.
- **Modes** (`UserSettings::scoreViewerModes`, the "Show in..." menu on the viewer, saved in settings.xml): Jam /
  Step-in x continuation (model 1) / simultaneous (model 2), and Accompaniment. Default: both continuations and
  Accompaniment. Off, the viewer shows a note instead of the score and keeps tracking.
