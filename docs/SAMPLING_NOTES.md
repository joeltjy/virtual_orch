# Sampling notes: what works best so far

A running list of the sampling settings and rules that have sounded best, most recent first.
Each entry says where it lives and whether it is in the code yet.
Status: **done** = in the code; **chosen** = agreed, not built yet; **trial** = built, still judging.

## Model 1 (continuation) defaults for v1.2 — done (2026-11-26)

| Setting | Value |
|---|---|
| pitch τ / τ′ | 0.2 / 0.2 |
| duration τ / τ′ | 0.1 / 0 |
| onset-gap bias | off |

- Where: `app/presets/version1.2.json` and `version1.2_r4.json`, under `logitAdjustments.hybridV1`.
- Model 1 got its own τ settings for this (`RtLogitAdjustments::hybridV1*Tau*`). Before, it always used the base
  values (duration τ 0.5, τ′ 0), whatever the τ fields said: those are model 2's.
- Branch: `sample_viewer` (not committed yet).

## Simultaneous playing: three modes, no density target — done (2026-11-27)

- **No density target while the piano plays** (Joel). In the app, v1.4's model 2 gets no density levers, whatever
  the TD, OD or CD:
  - TD AUTO, so no γ, size bias, β, length tilt, OD guard or duration taper;
  - the duration bias is gated as at TD AUTO;
  - model 2's TD controller doesn't tick, and the CD controller ignores model 2's statistics;
  - while model 2 plays, the OT's tremolo command is 0 (kept fresh, so the OT's own TD-based tremolo controller
    stays off). It returns to the CD controller's θ when model 1 draws.

  Only model 1 (continuation) is steered by OD/CD. `HybridGroupReductionTransformer::applySettings`, `tickCd`,
  `tickTdControl`.
- **Modes** (the viewer's "Simultaneous mode" selector; `SampleRender` `"simultaneousMode"`):
  - **auto:** no cap.
  - **hybrid:** model 2's free notes are one monophonic line (single notes, C#4 and up, no overlap); its
    WAIT-fired notes are unrestricted (`GroupTokenEngine::Settings::freeMonophonic`,
    `UserSettings::simultaneousHybrid`, fork 2's trial).
  - **monophonic:** the Mono cap (1).

  In the viewer all three also set TD AUTO with no OD/CD. TD, OD and CD are greyed out, and continuation ignores
  the setting. In the app, monophonic is the Mono pad; hybrid is only the `UserSettings` flag so far (no pad or menu
  yet).
- Why: with TD 8 (the old viewer default) v1.4 split it into OD 1/s × CD 4. That gave γ down to −4.5, chords of
  5–11 notes, and TD after the OT up to 54.
- Model 2's ~3 s WAITs ignored the piano onsets inside them, giving 2–3 s silences. The WAIT ceiling of 0.8 from
  49aaa6f (below) is the first fix to try against this.

## v1.4: duration temperature 1.0 / min-p 0 and a WAIT ceiling of 0.8 — done (49aaa6f, 2026-11-27)

- From `origin/hybrid-v14` (cherry-picked): every DUR/SDUR draw of both models samples at
  `durationTemperature` 1.0 / `durationMinP` 0 (`hybrid_v14.json`). At 0.5 / 0.25 the durations collapsed to
  10 cs.
- Model 2's WAIT share at the onset step is capped at `waitCeiling` 0.8. m2v4_d3 WAITs ~90% on dense piano.
- The CD controller's length curve (δ) now predicts durations at the same temperature / min-p.
- The OD/CD tuning in `CD_OD_ITERATIONS.md` was done before this (durations at 0.5 / 0.25), so its in-band numbers
  need a re-check.

## TD controller: γ drops faster when far over the target — trial (2026-11-26)

- Problem: Solemn (TD 2) fell into a repeated 13 cs chord (measured 16); γ could only drop 0.25 per 2 s and
  reached −1.3 after 10 s, so it never came back (run 20261126_152926, maestro_sample_07).
- Rule: when measured ≥ 2× target (error ≤ −1), γ drops by at least 0.5 × |error| and up to 1.0 per update.
  Near the target nothing changes (≤ 0.25 down, ≤ 1.0 up). The floor stays −2.
- Where: `TdController::kFarError / kFarGain / kMaxStepFar`. Branch: `sample_viewer`.
- Effect (two re-runs of the same request): one stayed at 2–3 onsets/s with γ at −2 by 10 s; one had a burst
  of 6–8 onsets/s at 6–10 s that γ pulled back to 0–1 within ~4 s. The −2 floor limits how far it can push:
  the first run sat at 2.3× the target (measured 4.7) with γ at the floor.
- Mirror (same day): when measured ≤ half the target, γ rises by at least 0.5 × error. Both far-off minimum
  steps are scaled by the controller's damping m, so a very sensitive model still settles (TdControllerTest).

## v1.4: TD split into onset density (γ) and chord density (α, β) — trial (2026-11-27)

- Why: in the option B sweep, reaching TD 64–128 by onset rate alone collapsed the gaps to ~6 cs and killed the pulse.
- TD = OD × CD. OD = distinct reduction onsets per 2 s; CD = B × N × T (items per onset × notes per item ×
  events per orchestra note; tremolo counts 8/s, so it sits in α). Tremolo repeats are not onsets.
- γ steers OD alone (option B, its kernel scaled to the OD target; no tremolo-first hold). CD target = TD / OD.
- OD targets (`MoodPresets::Preset::odTarget`): Solemn 4, Mysterious 4, Tender 8, Playful 16, Passionate 8,
  Heroic 6, Stormy 16, Grand 8; no preset: TD / 4 in [2, 16]; never above TD.
- One CD controller (`DensitySplit::CdController`) moves one lever per 2 s update. Too thin: undo negative size,
  then negative β; then tremolo (0..2) → size (−1..1) → β (−2..2). Too dense: undo β, size, tremolo; then β and
  size go negative. A one-update hold when the lever changes. A lever is skipped when it cannot act (tremolo pad off).
- Step: Δx = clamp(0.5 · e / max(ρS, 0.05), ±0.5), e = log2(CD* / CD). S from the model's probabilities:
  β: P(same onset)/ln 2; size: Var(N)/(E[N] ln 2) at the SHAPE draws; tremolo: t(1−t)(m−1)/(T ln 2) from the OT
  meter. ρ is learnt per lever from that lever's own factor (B, N or T), as option B.
- β is a logit bonus on the "another item on this onset" token, replacing LogitTD's chord shift.
- The tremolo lever is commanded by the RT (`DensitySplit::commandTremolo`); the OT obeys it only while fresh (5 s).
- Where: `DensitySplit.h`, `HybridGroupReductionTransformer::tickTdControl`, `GroupTokenEngine` (chordBeta,
  negative size bias, `takeSplitStats`). sample_render setting `"tdSplit"` (default on). Branch: `sample_viewer`.
- Not yet: β and the S estimates in the precomputed WAIT branches; v1.4 still has no register mix (only the
  C4 ± 2.5 octave bass range).

## TD controller option B: learn how far the model's slope is off — trial (2026-11-26)

- Joel: TD = f(γ) is an unknown, changing function; estimate its slope instead of fixed gains.
- Rule: keep the model's predicted slope S; each update compares the observed change of log2(TD) with what the
  last step predicted and learns ρ (smoothed, 0.1–10); step = 0.5 × error ÷ max(ρ·S, 0.2), at most ±1.5. Dead
  zone, tremolo/size-first holds, warm start and γ limits stay; the fixed gain, overshoot rule and far-off rules
  are off. `TdController::estimatedSlope` (the app: off; sample_render: on, setting "tdSlope").
- 5 examples: only v1.4 Passionate (TD 64) settled; elsewhere γ ended at a limit: at −2 the orchestra stayed 2–7×
  over TD 2 / 8 / 16, at +20 Stormy stayed 3× under TD 128. ρ came out 0.35–0.82 (TD moves less than S says).
- Benchmark (Joel): reach the target within ~5–8 s. `tools/sample_viewer/td_sweep.py` runs 3 contrasting pieces
  (maestro_sample_09 sparse/low, maestro_val_18 medium/high, maestro_val_02 dense/wide) × the 8 presets at their
  own TD + the TD levels no preset has; `td_sweep_report.py` draws actual vs target with the time to reach it.

- Full sweep (54 runs, `tools/sample_viewer/td_sweep_full.html`): 19 / 54 reach and stay within ½ TD step in ≤ 8 s
  — all 19 at TD 64 (19 of its 24 runs). TD 8 (Solemn) and 16 (Tender) never do: 1.5–4.9× over, γ at −2. TD 32:
  never in 8 s. TD 128: v1.2 never (0.3–0.5×), v1.4 at 11–21 s (0.5–0.7×). Rhythm (grid fit ≥ 80% of the
  prompt's): 6 / 54, all at TD 8 / 16. At TD 64 / 128 the onsets come every ~6 cs (grid fit 2–11%): density by
  onset rate leaves no pulse. 0 / 54 meet both.

## TD levels 8..128 — done (2026-11-26)

- TD 2 / 4 dropped: with every note one event they are under what one chord makes. The pads are 8, 16, 32, 64,
  128 (the row's last 2 pads unused), default 8. Presets: Solemn 8, Tender 16, Mysterious / Playful / Passionate /
  Heroic 64, Stormy / Grand 128.

## v1.4: tremolo, then size, then γ; pitch bias on chords — trial (2026-11-26)

- Defaults (both models): pitch bias on, τ / τ′ 0.2 / 0.2; duration bias on, τ / τ′ 0.1 / 0; onset gap off.
- Statistics: the pitch bias counts every note of every group (decoded with the voicing bank, a fixed seed per
  group); duration and onset count each group once (one draw each).
- SHAPE draw: the pitch bias of the pitches the shape adds over the drawn bass (mean shift, less the mean over the
  11 intervals, so groups as a whole are not favoured over single notes), plus the size bias.
- Size bias (`TdSizeBias`): every SHAPE × N gets bonus × (N − 1); the bonus rises 0.25 × error per 2 s below the
  target (TD > 4), halves at or above it, max 2, never negative. Above the target only γ acts.
- Order far under the target (measured ≤ half): 0 s tremolo bonus (size and γ held), 2 s size bias (γ held),
  4 s γ; earlier levers keep going; starts again after TD gets back above half the target. The viewer marks
  "held: tremolo first" / "held: size first" on the γ lane and plots the size bias.
- Effect (maestro_sample_07, continuation): Stormy (TD 128) measured 12 → 65 → 72–110 as the steps came in
  (tremolo bonus 0.2–0.6, size 0.25 → 1.0, γ 5 → 6.5). Tender (TD 16, no tremolo) overshot to 44–57 at once,
  so the size bias stayed 0 and γ came down from 2 to −1.9.
- Not yet: the size and shape biases in the precomputed WAIT branches (only live draws).

## TD counts every note — done, needs the TD levels revisited (2026-11-26)

- Rule (Joel): a note is one event, so a chord counts its notes; a tremolo note is one event every 0.125 s while
  it sounds (unchanged). Before, a chord counted once (one onset).
- Where: `OrchestraTdMeter::measureNotes` (after the OT: every instrument's note counts) and the RT's own count in
  the v1.1 / v1.2 / v1.4 hybrids and the legacy anticipated RT. All versions. Branch: `sample_viewer`.
- Effect: the same playing now measures several times higher. Solemn (TD 2, maestro_sample_07): 3–4 onsets/s
  but 10–37 notes/s after the OT, measured 35–118 against the target 2, γ pinned at −2. The presets' TD levels
  were chosen for onsets and are now far below what any chordal texture measures.
- Follow-up (same day): the Launchpad's 7 TD pads are now 2, 4, 8, 16, 32, 64, 128 (were 1..64), and every mood
  preset's TD is about 4× (two steps, at most 128): Solemn 8, Tender 16, Mysterious / Playful / Passionate /
  Heroic 64, Stormy / Grand 128. (Across 25 viewer runs the OT played ~2–9 notes per reduction onset, mostly 4–6.)

## Tremolo first when TD is far under the target — trial (2026-11-26)

- Rule: when measured TD falls to at most half the target (above TD 4) after not being so, γ is held for 2 s
  (one update, logged why "tremolo first") so the OT's tremolo bonus acts first; then γ moves as usual.
  Once per episode. Where: `TdController::kTremoloFirstError / kTremoloFirstMs`. Branch: `sample_viewer`.
- The viewer marks each hold with a dot on the γ lane ("held: tremolo first").
- Effect (Stormy, TD 32, maestro_sample_07, 2 runs): at 6 s measured 4 → hold, tremolo bonus 1.0; by 8 s
  measured 35–45, almost all of it tremolo; then an overshoot to ~50 (1.6× target) that γ brings down only
  0.25 per 2 s (under 2× over, so the slow rule applies) while the tremolo bonus decays.
- Note: this branch still has the fast tremolo bonus (gain 0.5, max 4); `main` has the slower one (0.1, max 2).

## Negative γ stretches every gap — reverted (2026-11-26)

- Why: at γ −2 the onset distribution was unchanged (the model's top gap 45 cs: 41% before, 42% after). The old
  negative kernel only lifted gaps longer than g = 200 cs / TD (100 cs at TD 2), where the model has ~nothing.
- Rule: for γ < 0 the shift is |γ| · ln(c / g), capped at 4g, so the odds of gap c scale by c^|γ|
  (`TdOnsetBias::kernelFor`).
- Effect so far (Solemn, TD 2, 3 + 3 re-runs): still 2–4 onsets/s with γ at −2 in most runs (target 1/s), and
  in some runs a burst was followed by 5–8 s of silence (onsets pushed seconds ahead). Not clearly better than
  the old kernel; keep under review.

## Mood presets: a preset with tremolo strings needs TD 16+ — done (2026-11-26)

- One sounding tremolo note counts 8 onsets a second in the OT's TD meter, i.e. 16 TD units on its own, and the
  RT's TD controller reads that meter. Mysterious (tremolo, clarinet, bassoon) had TD 2: any tremolo put the
  measured TD far over target, so the controller pushed γ to its floor and thinned the reduction out.
- Mysterious is now TD 16 (`MoodPresets.h`, both `main` and `sample_viewer`). Stormy (32) and Grand (64), the
  other presets with tremolo, were already above 16.

## Duration bias only below TD 16 — done (2026-11-26)

- At TD 16, 32 and 64 the duration bias is off for both hybrid models; at TD 1–8 and AUTO it is on (if its
  switch is). Pitch and onset-gap biases are unaffected.
- Where: `RtLogitAdjustments::durationBiasAtTd` (`kDurationBiasBelowTd = 16`), used by the v1.1 and v1.2
  hybrids. v1.3 has no duration bias. Branch: `sample_viewer`.
- Check (maestro_sample_03, model 1): TD 16 has no duration τ in the log; TD 8 has it (0.1–0.37).

## Drop chord notes the model does not want — done (2026-11-26)

- Problem: chords are built bottom-up, each note above the last. Once the line is high, the notes above have
  only a few pitches left under the top limit (C8), and the mask gives those all the probability even when
  the model gave them ~1%. Result: clusters at 104–108 (sample viewer run 20261126_141517, maestro_sample_03).
- Rule: if the pitches still allowed for a stacked chord note hold less than 5% of the model's own pitch
  distribution (raw logits, before the biases), the chord ends there instead of forcing a note in.
- Where: `ForcedChordNote.h`; `Settings::minChordNoteShare` (0.05, 0 = off) in `ChordTokenEngine` (v1.2) and
  `InformativeWaitEngine` (v1.1). Precomputed chord branches don't check it yet. Branch: `sample_viewer`.
- Effect on maestro_sample_03 (same settings): notes at 104–108 went from 28 to 3 and 0 in two re-runs.

## Pitch τ′: a new interval halves it instead of resetting it — trial (2026-11-26)

- Before: any interval new to the 5 s window sent τ′ back to base, so a repeated pattern with small
  variations (−7 +6, with the odd −8) never ramped.
- Now: a new interval takes 10 notes off the ramp (τ′ halves).
- Effect so far is small (draws at base 196/304 → 162/296): τ′ rarely gets past 0.6 before the next new
  interval. A shorter hold (~3 notes) and a faster ramp (double every 5 notes) are the next thing to try.
- Where: `PitchTauScheduler::evaluate`, `app/source/reduction/DensePitchBias.cpp`. Branch: `sample_viewer`.

## Continuation in the sample viewer: model 1 listens during the prompt — done (2026-11-26)

- Model 1 takes the prompt's piano as context but draws nothing until the cut (`setSilentStartDelayMs`), so a
  continuation is a real continuation. Model 2 stays off. (v1.1: model 2 can still play during the prompt.)

## Reduction pitch range: C4 ± 2.5 octaves (F#1–F#6, 30–90) — done on `main`, not committed (2026-11-25)

- `RegisterRange::kRtLow / kRtHigh`; applies in every register, AUTO included.
- Not in the `sample_viewer` branch, which still allows up to C8.

## OT tremolo bonus: slower, no wind-up — done on `main`, not committed (2026-11-25)

- `TremoloBiasController`: gain 0.1 (was 0.5), max 2 (was 4), and it holds while below the target if nothing
  was orchestrated. Fixed TD overshooting to ~100 at TD 16.

## Register mix for the mood presets — done on `main` and `sample_viewer`, option off by default (2026-11-25)

- Shares below C3 / C3–C5 / above C5 steered by logit offsets from the last 16 played notes; a 0 share masks
  its band. Switch: "Presets: register mix" in the Logit adjustments widget.
- Copied into `sample_viewer` on 2026-11-26. The viewer can pick a mood preset ("Preset sets its register mix")
  and plots each band's target and current share, and the offsets.

## Simultaneous model (v1.1 model 2): coarse duration bins + τ′ 0.3 — done, committed (3931ecd)

- The duration bias penalises roughly log-spaced bins instead of 5 cs steps, so a "new" duration has to
  sound different. τ′ 0.3 in the version1.1 / version1.1_fast presets.

## Biases count committed notes only — done, committed (3931ecd)

- Pitch and duration statistics come from notes actually played; precomputed branches are biased by them but
  never counted until committed.
