# CD / OD controller iterations (v1.4)

Goal (Joel, 2026-11-27): measured OD and CD match their targets. Rhythm / grid is secondary.
Rule: changes should be principled (hold for another model); model-specific tweaks are marked **[model-specific]**.

Scoring (`tools/sample_viewer/split_stats.py <sweep.json>`), from 10 s (5 s prompt + 5 s settling) to 30 s:
- *in band* = share of 2 s readings with |log2(measured / target)| ≤ 0.5 (within ×1.41);
- *mae* = mean |log2 error|; "both" = runs with OD and CD each ≥ 60% in band.

Sweep: 3 pieces (maestro_sample_09 sparse/low, maestro_val_18 medium/high, maestro_val_02 dense/wide) × 8 mood
presets at their own TD + TD 32 without a preset = 27 v1.4 continuation runs, 25 s each.

OD targets: Solemn 4, Mysterious 4, Tender 8, Playful 16, Passionate 8, Heroic 6, Stormy 16, Grand 8, none TD/4.

---

## Iteration 1 — the design as agreed (2026-11-27 00:53)

What: γ → OD (option B), CD controller with one lever at a time (tremolo [0,2] → size bias [−1,1] on x·(N−1) →
β [−2,2] on the same-onset token), Δx = clamp(0.5 e / max(ρS, 0.05), ±0.5), hold one update on a lever switch.
Sweep: `~/sample_viewer_runs/td_split_sweep.json`.

Results: **OD in band 47% (mae 0.70) · CD in band 28% (mae 1.58) · TD 24% · both ≥ 60%: 2 / 27.**

| preset | OD | CD |
|---|---|---|
| Solemn | 37% | 70% |
| Mysterious | 23% | 12% |
| Tender | 77% | 63% |
| Playful | 97% | 7% |
| Passionate | 60% | 23% |
| Heroic | 7% | 69% |
| Stormy | 93% | 0% |
| Grand | 17% | 0% |
| none (TD 32) | 13% | 7% |

Diagnosis:
- Playful (CD* 4): N stays 1.0 and B 1.0 with size and β at their caps. In the shape draws the model gives the plain
  note (a velocity token) p ≈ 0.99; min-p 0.25 removes every token whose biased logit is more than ln 4 below the
  peak, so a +1·(N−1) bias never brings a group back in. Same for β on the same-onset token.
- Mysterious (CD* 16): tremolo maxed at 2 gives T 1.6 only.
- So the levers' ranges are too small to beat min-p truncation; the controller saturates by its own caps while the
  factor has not moved. Not model-specific: any confident model + min-p behaves like this.
- OD too high in Grand / none / Solemn val_02 (14–19 against 8 or 4): γ at its −2 floor for 15+ s ("at limit"). The
  RT really draws ~7 onsets/s in bursts 3 s ahead; the −2 floor gives at most +2.8 nats to a gap of 4 target gaps.
- Heroic val_02: OD 0.7 against 6, "not drawing" most of the run (with N ≈ 9 groups); to look into.

## Iteration 2 — levers that can beat min-p, slopes at the draw's temperature, stall skip, γ floor −6 (01:12)

Changes (all principled):
1. Lever ranges: tremolo [0, 6], size [−4, 6], β [−6, 6] (were 2 / ±1 / ±2); max step per update 1.0 (was 0.5).
   Why: with min-p 0.25 a token more than ln 4 below the peak can never be drawn; a confident model (plain note
   p 0.99) needs ~+6 on a group. Holds for any model sampled with min-p.
2. Size bias as a tilt x·log2 N (odds × N^x) instead of x·(N − 1). Why: the control is on log N; x(N−1) at a big x
   jumps straight to 12-note groups, the tilt grows the groups multiplicatively.
3. The predicted slopes include the sampling temperature (the bias is added before dividing by it): β:
   P(same)/temp; size: Cov(N, log2 N)/(temp E[N]). Iteration 1 left that to ρ.
4. Saturation by effect: a lever whose last 3 steps each did < 25% of their predicted change is skipped (in that
   direction) for 5 updates, so the next lever takes over before the range runs out.
5. γ floor −6 when it steers OD (was −2). Safe because the negative kernel's long-gap reward is capped at 4 mean
   gaps (`TdOnsetBias::kNegativeGammaMaxGaps`): the worst case is gaps of 4 target gaps, not the 40–80 s runaway that
   set the −2 floor (Nov 23). The TD path keeps −2.

Sweep: `~/sample_viewer_runs/td_split_iter2.json`.

Results: **OD in band 58% (mae 0.72) · CD in band 32% (mae 1.45) · TD 31% · both ≥ 60%: 7 / 27** (was 2).

| preset | OD | CD |
|---|---|---|
| Solemn | 30% | 62% |
| Mysterious | 30% | 0% |
| Tender | 93% | 50% |
| Playful | 83% | 53% |
| Passionate | 77% | 50% |
| Heroic | 83% | 69% |
| Stormy | 63% | 0% |
| Grand | 40% | 0% |
| none (TD 32) | 20% | 0% |

Diagnosis:
- The presets without tremolo now reach CD (size bias 2–6 makes groups: Passionate / Heroic N 6–9).
- Every preset with the tremolo pad stays at CD ≈ 1–2: the OT drew no tremolo at bonuses 1–5 (Grand: 0 tremolo
  notes until the bonus reached 6 at 30 s) — the same truncation threshold as the groups, in the OT.
- Size, when it got its turn, crept 1.0 per update and never stalled: with the groups truncated the predicted change
  is ~0 (< 0.1), and the stall test was keyed on the prediction. β never got a turn.
- OD 0.7 (near silence) in Mysterious val_18 / val_02 and Solemn val_18: model 1 drew an onset 4+ s ahead and the
  RT waited (Mysterious val_02: 20 s with nothing drawn); Solemn val_18: γ overshot to −4.5 and the gaps grew.

## Iteration 3 — gap cap, stall by displacement, jump to where groups become drawable, tremolo to 10 (01:40)

Changes:
1. No new onset more than 4 target gaps (4 × 200 / OD* cs) after the last one (`Settings::maxGapCs`), the same 4
   gaps as the negative kernel's cap. Principled: the OD target implies the gap scale; it bounds the silence that
   froze γ ("not drawing") for 10–20 s.
2. Stall test by displacement: a step of ≥ 0.25 whose factor moved < max(25% of the prediction, 0.05 log2) is weak;
   3 in a row → skip that lever for 5 updates. Principled.
3. Size reach: at every shape draw the engine computes how much more size bias the best group needs to sit halfway
   into the min-p set ((peak + ln(minP)/2 − logit) / log2 N, min over groups); the controller jumps straight there
   (median over the update's draws) instead of creeping. Principled: derived from the sampler's own truncation rule.
4. Tremolo range 0..10 (was 6). Partly **[model-specific]**: the OT model needed ~6 before any tremolo appeared;
   the stall skip limits the cost when it does not respond.

Sweep: `~/sample_viewer_runs/td_split_iter3.json`.

Results: **OD in band 60% (mae 0.54) · CD in band 39% (mae 1.01) · TD 33% (mae 1.13) · both ≥ 60%: 5 / 27**
(CD error down a third; "both" 7 → 5, within the run-to-run noise of one seed per run).

| preset | OD | CD |
|---|---|---|
| Solemn | 50% | 53% |
| Mysterious | 37% | 43% |
| Tender | 67% | 43% |
| Playful | 97% | 33% |
| Passionate | 33% | 43% |
| Heroic | 67% | 80% |
| Stormy | 100% | 13% |
| Grand | 60% | 20% |
| none (TD 32) | 27% | 17% |

Diagnosis:
- The tremolo presets now get CD 4–14 (Mysterious val_02 100% in band), mostly through size after tremolo stalls.
- A limit cycle on size at low CD targets (Tender val_18, Solemn val_02): CD 1.5 against 2 → reach jump to +4.5 →
  the biggest groups win (N 9, CD 9) → down 1 per update to 0 → plain notes again → jump again. The response of N to
  the size bias is a switch (plain p 0.99 until the tilt is big enough, then large groups); a slope (or a jump to
  "drawable") linearises something that is not linear.

## Iteration 4 — response curves from the model's own logits (02:05)

Change (principled): at every shape draw the engine evaluates E[N] for 49 offsets of the size bias (−6..+6 by 0.25)
on the logits as drawn, under the real sampler (temperature, min-p, top-p: `DensitySplit::samplingProbs`); at every
onset draw with a same-onset option, P(same onset) for 49 offsets of β. The update's mean curves go to the CD
controller, which for size and β picks the offset whose predicted log2 change of the factor (N, or B = 1/(1−p)) is
closest to 0.7 × error / ρ (ρ clamped to [0.3, 3], still learnt from what the factor did), within the lever's range;
if no offset in range is predicted to move the factor, the lever is skipped at once. Tremolo (in the OT, not
instrumented) keeps the Newton step. Holds for any model: no slope, no truncation guess, just the model's logits.

Sweep: `~/sample_viewer_runs/td_split_iter4.json`.

Results: **OD in band 56% (mae 0.50) · CD in band 42% (mae 0.96) · TD 25% · both ≥ 60%: 5 / 27.**

| preset | OD | CD |
|---|---|---|
| Solemn | 60% | 47% |
| Mysterious | 33% | 21% |
| Tender | 37% | 93% |
| Playful | 53% | 43% |
| Passionate | 67% | 50% |
| Heroic | 30% | 67% |
| Stormy | 87% | 30% |
| Grand | 70% | 17% |
| none (TD 32) | 70% | 11% |

Diagnosis:
- Tender's size limit cycle is gone (CD 93%). The curves work where the factor is measured promptly.
- Lag: the RT draws 3–5 s ahead in bursts (then throttles), and the CD window counts items drawn up to several
  seconds before. Solemn sample_09: the window read N 8.7 while the model's current draws (size +3.75) were already
  plain notes (the size curve predicts N ≈ 1 for any lower offset) → "no effect predicted: size", skipped 10 s, β
  useless (B = 1), CD 8–10 against 2 for 10 s.
- Only 1–4 shape draws per update at low OD: the window count is noisy as well as late.
- CD 16 (Mysterious, Grand) peaks ~8–11: size at +6 gives N 8–10; tremolo adds nothing (T 0.8–1.0) because the
  notes are 10 cs long and a 10 cs tremolo note counts 0.8 events, less than a plain note. A capability limit of
  short-note output under the counting rule, not a controller fault.

## Iteration 5 — control the expected N of what is drawn now, immediate handover (02:35)

Changes (principled):
1. In the CD error, N is the model's expected N at this update's shape draws (the size curve at offset 0, ≥ 2 draws),
   not the window's count, which lags 3–5 s behind the draws and counts few items. B and T stay measured (P(same
   onset) exists only at some draws; T is the OT's). The score (split_stats.py) uses the realised window N
   ("N_window"), so the controller is not graded on its own prediction.
2. A lever the curve predicts cannot move its factor is skipped for 2 updates (was 5) and the next lever is tried in
   the same update.

Sweep: `~/sample_viewer_runs/td_split_iter5.json`.

Results: **OD in band 54% (mae 0.60) · CD in band 39% (mae 1.05) · TD 28% · both ≥ 60%: 5 / 27** — the same as
iteration 4 within the noise (one seed per run; sweep-to-sweep differences of ±5 points are noise).

| preset | OD | CD |
|---|---|---|
| Solemn | 47% | 50% |
| Mysterious | 30% | 0% |
| Tender | 17% | 53% |
| Playful | 80% | 43% |
| Passionate | 70% | 40% |
| Heroic | 43% | 77% |
| Stormy | 77% | 33% |
| Grand | 37% | 3% |
| none (TD 32) | 87% | 50% |

Check: the model's expected N is unbiased against the realised window N (mean log2(window / expected) −0.01, sd 0.23
over all 2 s readings), so the feed-forward is sound; it removed the lag but CD's misses are elsewhere (CD 16; B, T).

OD diagnosis (Tender sample_09, iteration 4): OD read 11.3 for 12 s while γ swept +2.9 → −4.7 (S ≈ 0.01). Not lag:
γ does almost nothing. The kernel u(c) = −¼ ln(1 + (c/g)^4) is quartic, flat below the target gap: between an
18 cs gap (OD 11) and the 25 cs target, γ −4.7 is worth ~0.5 nats.

## Iteration 6 — γ as a log-gap tilt, read off the model's own gap curve (03:00)

Change (principled): in split mode γ adds −γ · log2(gap / target gap) to every new onset (odds × gap^−γ: scale-free,
as strong at 18 cs as at 2 s; the 4-target-gap cap bounds the long side). At each onset draw the engine evaluates
E[gap | new onset] for 49 offsets of γ on the logits as drawn (temperature, top-p); OD = 200 / E[gap].
`DensitySplit::OdController` (one γ for both models) picks the offset whose predicted OD change is closest to
0.7 × error / ρ, γ in [−8, 8], the error on the model's predicted OD (feed-forward, as N), ρ learnt from what the
predicted OD did. The TdController (option B, quartic kernel) is not used in split mode.

Sweep: `~/sample_viewer_runs/td_split_iter6.json`.

Results: **OD in band 45% (mae 0.63) · CD in band 33% (mae 1.00) · TD 24% · both ≥ 60%: 1 / 27** — OD worse.

| preset | OD | CD |
|---|---|---|
| Solemn | 67% | 37% |
| Mysterious | 20% | 13% |
| Tender | 50% | 50% |
| Playful | 57% | 30% |
| Passionate | 57% | 40% |
| Heroic | 30% | 70% |
| Stormy | 40% | 23% |
| Grand | 50% | 10% |
| none (TD 32) | 37% | 23% |

Diagnosis:
- The predicted OD is unbiased against the window (mean log2 −0.08) but noisy (sd 0.53; N's was 0.23): at the
  sparse moments there are 3–5 onset draws per update. The model also switches regime on its own (predicted OD
  4 → 22 → 85 in 6 s in Playful sample_09). A 0.7 step on that hunts: Passionate val_18 swung OD 4 ↔ 17 every 4 s.
- The tilt does move the model (unlike the quartic kernel); it is the gain on a noisy estimate that is wrong.
- CD-16 presets: every RT note is 10–15 cs (median 10, p90 10) while most OT notes are tremolo (Grand 318 of 560);
  a 10 cs tremolo note counts 0.8 events, so T stays ≈ 1 however much tremolo there is.
  **[model-specific]** observation: this model's durations at temperature 0.5 / min-p 0.25 collapse to the minimum.

## Iteration 7 — α gets a length lever; γ damped by confidence and a blended reading (03:25)

Changes (principled):
1. α's length: + x · log2(d / 10 cs) on the RT's duration draws (and the precomputed SDUR), range [0, 6], with its own
   response curve (E[d] at each offset, under the sampler). Its factor is T = 1 + t (0.08 d − 1) (t = the OT's
   tremolo share): a tremolo note's events grow with its length, so length is part of α's tremolo. Order up:
   tremolo → length → size → β; down: β → size → length → tremolo. Without tremolo its predicted effect is ~0 and
   the curve skips it.
2. γ (OD): each step scales with draws / (draws + 6); λ 0.7 → 0.5; the error is on the geometric mean of the
   predicted OD and the window OD (one noisy, one late; their errors are roughly independent).

Sweep: `~/sample_viewer_runs/td_split_iter7.json`.

Results: **OD in band 50% (mae 0.63) · CD in band 47% (mae 0.91) · TD 34% (mae 0.98) · both ≥ 60%: 7 / 27** —
the best CD so far.

| preset | OD | CD |
|---|---|---|
| Solemn | 57% | 80% |
| Mysterious | 30% | 33% |
| Tender | 63% | 43% |
| Playful | 63% | 47% |
| Passionate | 67% | 57% |
| Heroic | 20% | 97% |
| Stormy | 60% | 37% |
| Grand | 67% | 10% |
| none (TD 32) | 20% | 20% |

Diagnosis:
- The length lever works: T reaches 2–4.6 in the tremolo presets (was ≈ 1); Mysterious val_02 CD 15.8 / 16.
- Grand val_02: the tremolo bonus crept +1 per update for 20 s (0 → 10) while CD sat at 2–4; length and size never got
  a turn. Its Newton slope is meaningless here: with 10 cs tremolo notes m ≈ 0.8 events per tremolo note, so
  t(1−t)(m−1) < 0 and the slope is floored; every step is the 1.0 cap and never "stalls" (T creeps).
- Lever switches cost a 2 s hold each, also after a lever that had not moved (saturated / predicted useless): the
  tremolo ↔ length ping-pong in several tremolo runs.

## Iteration 8 — a response curve for tremolo from the OT's logits; hold only after a move (03:50)

Changes (principled):
1. The OT records, at every note, the GROUPS mass on groups with strings and, at every strings step, the strings mass
   on masks with a tremolo bit, as functions of the bonus offset (temperature 1, no truncation in the OT: exact for the
   draws). The product of the means is the predicted tremolo share t(Δ); the CD controller picks the tremolo offset
   from T(Δ) = 1 + t(Δ)(m − 1), m = 0.08 × the RT's expected duration (its duration curve) — so tremolo, length,
   size and β are all read off the models' own distributions now. The length lever uses the predicted share too.
2. The hold before the next lever only when the previous lever moved in the last update (the hold is there to let a
   move show; after a lever that did not move it only costs 2 s).

Sweep: `~/sample_viewer_runs/td_split_iter8.json`.

Results: **OD in band 38% (mae 0.77) · CD in band 41% (mae 0.96) · TD 34% · both ≥ 60%: 3 / 27.**

| preset | OD | CD |
|---|---|---|
| Solemn | 27% | 33% |
| Mysterious | 23% | 47% |
| Tender | 23% | 50% |
| Playful | 50% | 47% |
| Passionate | 57% | 90% |
| Heroic | 30% | 57% |
| Stormy | 63% | 10% |
| Grand | 43% | 30% |
| none (TD 32) | 27% | 10% |

Diagnosis: OD fell 50% → 38% although iteration 8 did not touch OD (only CD's tremolo curve and the hold rule).
Either sweep-to-sweep noise is ±10 points or more, or the CD levers feed back into OD (bigger / longer items
change how the RT draws ahead). One seed per configuration cannot tell; the comparisons from here on need repeats.
Across iterations 3–8 OD in band was 60 / 56 / 54 / 45 / 50 / 38% and CD 39 / 42 / 39 / 33 / 47 / 41%.

## A/B — OD by kernel + option B (iteration 3's) vs the log-gap curve (iterations 6–8), 2 seeds each (04:15)

Same build (iteration 8 CD controller), `"odController": "kernel" | "curve"`, every configuration twice (54 runs
each). Sweeps: `~/sample_viewer_runs/td_split_ab_curve.json`, `td_split_ab_kernel.json`.

Results (54 runs each, from 10 s):

| | OD in band | OD mae | CD in band | CD mae | TD in band | both ≥ 60% |
|---|---|---|---|---|---|---|
| curve (log-gap tilt) | 38% | 0.67 | 47% | 0.89 | 38% | 8 / 54 |
| kernel (option B) | **54%** | **0.59** | 43% | 0.91 | 33% | 9 / 54 |

Per preset OD, curve → kernel: Solemn 50→47, Mysterious 18→30, Tender 45→48, Playful 42→83, Passionate 53→72,
Heroic 42→47, Stormy 25→77, Grand 35→33, none 35→45. CD is within noise (47 vs 43).

Decision: **OD goes back to the kernel controller** (`"odController": "kernel"` becomes the sweep default). The log-gap
tilt helped nowhere decisively and lost badly on the fast presets (Playful, Stormy), where the kernel's direct shift of
the gap distribution reaches short gaps that the tilt (a smooth reweighting) cannot pull up through min-p. Principled
reading: a lever shaped like the target statistic (a kernel on gap length) beats a generic tilt under truncation. The
curve controller stays in the code behind the setting.

Also learnt: with 2 seeds the CD figures of identical CD code differ by 4 points between the two sweeps, so a CD
change needs to beat ~±5 points to count.

## Iteration 9 — full feed-forward CD (B, N, T all from the models' expectations) + OD by kernel (04:40)

Motivation (iteration 8, Stormy val_18): length went to +6 at 16 s and the window T did not move yet (the RT draws
3–5 s ahead and the OT reading lags behind that), so the controller read "length does nothing", stacked β +5 on top,
and when both landed T went 1.7 → 16 and B → 4.8: CD 116 against a target of 8. The cause is general: any controller
that closes the loop on a lagging measurement winds up across levers. Iteration 5 already fixed this for N.

Changes (principled — none uses a number tuned to this model):
1. The CD error uses only the expectations at the current draws: N = E[N] from the size curve at the current
   offset, B = 1/(1 − P(same onset)) from the same-onset curve, T = 1 + P(tremolo)(0.08·E[dur] − 1) from the OT
   tremolo curve and the RT duration curve (T = 1 when the tremolo pad is off). Window B / N / T are logged as
   `*_window` and used only for scoring (split_stats.py, the report).
2. Onset draws where stacking is impossible (line mode, β off) count as P(same) = 0 in the same-onset curve, so the
   expectation of B is over all onset draws, not just the stackable ones.
3. OD controller: kernel + option B (the A/B winner), now the default.

Sweep: `~/sample_viewer_runs/td_split_iter9.json` (2 seeds, 54 runs). Tests: 35 / 35 pass.

Results (54 runs, from 10 s): **OD in band 54% (mae 0.56) · CD in band 50% (mae 0.79 — best so far) · TD 35%
(mae 0.92) · both ≥ 60%: 10 / 54.**

| preset | OD | CD |
|---|---|---|
| Solemn | 48% | 75% |
| Mysterious | 32% | 37% |
| Tender | 37% | 52% |
| Playful | 92% | 50% |
| Passionate | 42% | 70% |
| Heroic | 48% | 78% |
| Stormy | 70% | 33% |
| Grand | 58% | 22% |
| none (TD 32) | 62% | 32% |

Diagnosis: the windup is gone, but the expectations are noisy. In the Grand / Stormy traces the expected T jumps
between 1 and 27 from one 2 s update to the next, while the window T moves smoothly. The error flips between +2 and
−0.7 and the levers chase it. Measured over all 54 runs, the mean |log2| error in forecasting the window CD k updates
ahead:

| forecast | k = 1 (2 s) | k = 2 (4 s) |
|---|---|---|
| expectation only | 0.68 | 0.80 |
| window only | 0.58 | 0.90 |
| half and half | **0.54** | **0.76** |

Per factor, the best fixed weight on the expectation differs: B ≈ 0 (the window is best), N ≈ 0.75–1, T ≈ 0.25–0.75
depending on the horizon. So no single constant is right, and it would be model-specific anyway.

## Iteration 10 — each factor an online-fitted blend of expectation and window (05:55)

`FactorBlend` (DensitySplit.h): for each of B, N, T, estimate = w·log(expectation) + (1 − w)·log(window), with w
fitted online by least squares to the window `kHorizon` = 2 updates (4 s) later. It uses a forgetting factor of 0.97
per update and a prior of w = 0.5 worth half an observation, clamped to [0, 1]. Principled: the controller acts on the
best available forecast of what it will be judged on, and the data decides how much each source is worth for each
model.

**[RT-specific]** The horizon of 2 updates matches the RT's 3–5 s draw-ahead; an RT with a different lookahead
should change it.

Logged: `B_exp`, `N_exp`, `T_exp`, `w_B`, `w_N`, `w_T`. B / N / T are now the blends; `*_window` are still the
counts used for scoring. Test: `blendTrustsAGoodExpectationAndDistrustsANoisyOne`. 36 / 36 pass.

Sweep: `~/sample_viewer_runs/td_split_iter10.json` (kernel OD, 2 seeds).

Results (54 runs): **OD 53% (mae 0.58) · CD 41% (mae 0.96) · TD 38% · both ≥ 60%: 8.** Worse than iteration 9 on
CD by 9 points, which is beyond the ±5-point noise.

Per preset CD: Solemn 44, Mysterious 37, Tender 38, Playful 40, Passionate 53, Heroic 78, Stormy 37, Grand 27, none 14.

Diagnosis: the fitted weights at the end of the runs range over the whole of [0, 1] (w_B mean 0.50, w_N 0.63,
w_T 0.56). About 12 updates per run are too few to fit a weight, and mixing the lagging window back in revived the
windup on the low targets (Solemn, Tender). **Reverted** (FactorBlend removed).

Also measured on iteration 9's runs: per lever, the change in its factor one update after a step, against the
prediction. Residual sd: size 0.85, β 1.01, tremolo 1.01, length 1.44 (log2), against a mean |prediction| of
0.55–0.74. With no lever moving, the expectations alone move between updates by sd 0.24 (B), 0.41 (N), 0.59 (T),
from about 9 draws per update. The controller acts on sampling noise about as large as its own steps.

## Iteration 11 — response curves pooled over 3 updates, shifted by the lever moves (06:40)

`CurvePool` (DensitySplit.h): the size, same-onset, duration and tremolo curves are each pooled over the last 3
updates (6 s), weighted by draws. An older curve is re-indexed by the lever's move since it was drawn: the curves are
over offsets from the lever's value at the time, so offset i now is offset i + (x_now − x_then)/0.25 then. B, N and T
(the expectations) and every curve step read the pooled curves.

Principled: about √3 less sampling noise, and no lag on the levers' own effects. The cost is that the musical context
of the older draws is up to 6 s old. **[tunable]** The pool length of 3 updates is a noise/context trade-off, not fit
to this model.

Test: `curvePoolShiftsOlderCurvesByTheLeverMove`; the size-curve test now passes draw counts. 36 / 36 pass.
Sweep: `~/sample_viewer_runs/td_split_iter11.json`.

Results (54 runs): **OD 49% (mae 0.61) · CD 42% (mae 0.87) · TD 39% · both ≥ 60%: 9.**

Per preset CD: Solemn 74, Mysterious 37, Tender 37, Playful 32, Passionate 57, Heroic 67, Stormy 23, Grand 24, none 30.
Per preset OD: Solemn went 48% → 13% with the OD code unchanged.

Diagnosis: inconclusive. The sweep-to-sweep noise is larger than I assumed: with identical OD code, OD in band went
54 → 53 → 49% and Solemn's OD swung by 35 points across sweeps of 6 runs each. Iteration 9's CD of 50% may itself have
been a lucky draw. CD across iterations 8–11 was 47 / 43 (the same code twice) / 50 / 41 / 42.

**Method change:** the comparisons from here on are A/Bs inside one build, using a runtime switch, with 3 seeds (81
runs per arm). That way build differences and the time of night cannot confound them.

## A/B — CD curve pool 1 (iteration 9) vs 3 (iteration 11), 3 seeds each (07:20)

`"cdPool"` setting (`DensitySplit::cdPoolUpdates`), `td_sweep.py --cdpool`. Sweeps: `~/sample_viewer_runs/td_split_pool1.json`, `td_split_pool3.json`.

Results (81 runs per arm, same build):

| | OD in band | OD mae | CD in band | CD mae | TD in band | both ≥ 60% |
|---|---|---|---|---|---|---|
| pool 1 (iteration 9) | 57% | 0.54 | 43% | 0.85 | 38% | 17 / 81 |
| pool 3 (iteration 11) | 58% | 0.52 | 42% | 0.91 | 32% | 11 / 81 |

No difference: the sampling noise of the expectations is not what limits CD. Iteration 9's 50% was a lucky sweep. The
pool stays (default 3, neutral).

**The real CD failure: the expected T is biased.** Mean log2(expectation now ÷ window one update later), per factor,
pool 1:

| preset | B | N | T | realised CD error | the controller's error |
|---|---|---|---|---|---|
| Mysterious | +0.19 | −0.01 | **+0.81** | −1.19 | −0.00 |
| Stormy | −0.00 | +0.04 | **+0.38** | −0.51 | −0.03 |
| Grand | −0.01 | +0.01 | **+0.68** | −1.20 | −0.27 |
| none | −0.01 | +0.02 | **+0.38** | −0.03 | +0.34 |
| others | ≈ 0 | ≈ 0 | 0.00 (no tremolo) | | |

B and N are unbiased. T is overstated 1.3–1.75× wherever tremolo plays, so the controller believes it is on target
(error ≈ 0) while the realised CD sits a factor of 2.3 under (Grand, Mysterious). Example, Grand at 16 s: trem_pred
0.78, while the meter saw 3 tremolo notes out of 16.

Two unit errors in iteration 8's prediction, T = 1 + q(0.08 d − 1):
1. q was P(an input note gets any tremolo strings), but the meter's share is per orchestra note, and an input note is
   voiced by several instruments.
2. The meter counts a plain note once, in the windows after its onset, but counts a tremolo note in every window it
   sounds in (d + W after its onset), at 8/s of its overlap with the window. Over window positions that is not
   1 + q(0.08 d − 1).

## Iteration 12 — the tremolo prediction in the meter's own units (08:20)

1. `expectedT(q, d) = (1 + q(0.08 d − 1)) / (1 + q·d/W)`, with W = 300 cs, derived from the meter's counting rule
   (DensitySplit.h has the derivation). Test `expectedTMatchesTheMeter`: a simulated stream with q ∈ {½, ¼, 1/10} and
   d ∈ {50, 200, 600} cs, read through `OrchestraTdMeter::measureNotes`, matches within 0.1 log2.
2. q per orchestra note: q(Δ) = E[tremolo notes per input note] ÷ (that + plain orchestra notes per input note).
   - The OT strings step now also accumulates E[popcount(mask & 7)] under Δ, i.e. the tremolo notes a mask voices
     (bits 0–2 are the tremolo instrument's three octave placements).
   - Plain orchestra notes per input note are counted as played (`addPlainOrchestraNote` at the meter), on the
     assumption that the bonus moves them little.
3. The expectation and the tremolo and length curve steps all use `expectedT`.

Principled: both are exact consequences of how the meter counts, so they hold for any OT model. Switch
`"cdTremoloModel": "meter" | "note"` (`td_sweep.py --tremmodel`). 76 / 76 tests pass.

A/B, 3 seeds each: `~/sample_viewer_runs/td_split_trem_meter.json` vs `td_split_trem_note.json`.

**Stopped at 09:00 at Joel's request (a new model is coming in).** The meter arm finished 76 of its 81 runs; the
note arm never started.

Meter arm (76 runs): OD 57% (mae 0.51) · **CD 48% (mae 0.79)** · TD 36% · both ≥ 60%: 11.
Per preset CD: Solemn 63, Mysterious 36, Tender 63, Playful 30, Passionate 62, Heroic 84, Stormy 33, Grand 38, none 26.

Against the pool-3 arm, which had the same settings apart from the tremolo model but came from an earlier sweep: CD
42% → 48%, mae 0.91 → 0.79, Grand 24 → 38. That is promising, but it is not a same-build A/B.

Next, once the new model is in: run `--tremmodel meter` vs `note`, and check the T bias again
(the expectation vs the window).

## CD v2 — one rule: a regularised Gauss–Newton step on the predicted CD (designed with Joel, 11:15)

Replaces the CD controller of iterations 1–12: its priority order, stall, skip and hold rules, the slope estimates and
the ρ learning. Those were patches for one-lever-at-a-time coordination.

Levers, renamed (Joel):

| lever | name | acts on | factor |
|---|---|---|---|
| α | size | x · log2 N on the RT's SHAPE×N tokens | N |
| β | stack | bonus on "same onset as the current item" | B |
| θ | tremolo | the OT's bonus on strings / tremolo choices | T |
| δ | length | L · log2(d / 10 cs) on the RT's durations | T (tremolo length) |

The controller acts on the PREDICTED CD, from the models' logits at the current draws, with no window in the error:

  log2 CD(x + d) = log2 B(d_β) + log2 N(d_α) + log2 T(d_θ, d_δ)

- B = 1/(1 − P(same onset)), N = E[N], T = the meter formula on the OT's tremolo share and the RT's E[duration].
- Every curve is pooled over the last 3 updates and shifted by its lever's moves since.

Because log2 CD separates, the predicted change of any joint move is the sum of each lever's own curve. Each update
solves

  minimise (λe − Δlog2 CD(d))² + μ Σₖ wₖ (xₖ + dₖ − rₖ)²

by coordinate passes over each lever's 49 offsets, with |dₖ| ≤ 2 per update and the lever ranges as before.
- e = log2(CD*/CD predicted), clamped to ±2.
- λ = 0.7, μ = 0.01.
- Costs w: α 1, β 1, θ 2, δ 4 (the reduction first). Rest r = 0. Both are settable, as preferences, not fitted to a
  model.

The rule needs no differentiability: curves include min-p's jumps and flat-then-unlock stretches, which a local
derivative would miss. A lever the model can't follow has a flat curve and simply doesn't move. At the target, the
regularisation moves work onto the cheaper levers and releases the dear ones.

The counted B and N (RT window, where α and β act) and T (the OT's newest voiced notes, where θ acts) are logged as
`*_window` / `cd_window` for scoring only.

CD_CTRL fields: `alpha`, `beta`, `theta`, `delta`, `d_*` (this update's moves), `predicted_change`. The viewer lanes,
split_stats.py and the report read the new names, with a fallback to the old ones.

Tests (toy curve plant): reaches its target in ≤ 4 updates without overshoot; uses the cheap levers first; releases the
levers when the target drops; no θ or δ without the tremolo pad; steps bounded per update; holds while not drawing or
with the clock stopped. Cadence (Joel): CD updates with OD v2, every 5 drawn onsets or the 2 s fallback (`tickCd()` at the end of `tickOdV2()`).

### CD v2 smoke tests (11:10–11:45), 4 runs each (Grand, Passionate, Solemn, Mysterious; OD v2 on its 5-onset cadence)

| version | CD in band | CD mae | what happened |
|---|---|---|---|
| asks for 0.7·e, up to ±2 a lever per update | 43% | 0.83 | Grand 100%, but α and β swung ±2 every 5 onsets and chased the context (Passionate α 3.75 → 0 → −2 → 3.25) |
| damped: asks for 0.25·e, up to ±0.5 | 17% | 1.48 | stalled far under target (Grand 4.8 vs 16, Passionate 2.0 vs 8) |
| destination at the full e, then 0.5 of the way, up to ±1 | 39% | **0.75** | no swings; still under target on the high-CD presets (Grand 12.2 vs 16, Mysterious 9.6 vs 16); slow at low OD, where 5 onsets take 2.5 s |

Why the damped version stalled: asking each update for only λe let the pull to rest balance the error early. The
steady-state error grows like μ·w·x/(λ·slope), so cutting λ from 0.7 to 0.25 nearly tripled it. Fix (principled, not
tuned): solve for where to go at the full error, then move a fraction of the way there.

In the destination version the prediction matches the counted CD (Mysterious at 27 s: predicted 14.4, counted 14.7).

θ never moves, correctly: with this model's short durations (about 10 cs), a tremolo note counts 0.08·d < 1 event, so
the meter formula says more tremolo LOWERS CD. Only with δ (longer notes) does tremolo pay, and δ is the dearest lever.
**[model-specific observation]**

4-run smokes are far too noisy to rank versions; a same-build A/B with repeats is needed before tuning λ or the cap.

### CD v2: pull to rest μ 0.01 → 0.001, and a CD in-band metric (12:05)

`tools/sample_viewer/cd_stats.py` mirrors od_stats.py and works offline, independently of the controller. Every 0.25 s
of music from 2 s after the continuation starts, it reads CD(t) in the 3 s ending at t, or over the last 5 onsets
when the window has fewer:
- B × N = reduction notes (RT_NOTE) / distinct onsets;
- T = orchestra events / orchestra notes by the meter's rule, over the same window.

Offline every note has been orchestrated, so all three factors describe the same notes. In band = |log2(CD / CD*)| ≤ 0.5.

Same 5 examples, same build otherwise:

| | Grand | Passionate | Solemn | Mysterious | Heroic | all |
|---|---|---|---|---|---|---|
| μ 0.01 | 43% | 42% | 100% | 34% | 10% | 46% (mae 0.97) |
| μ 0.001 | 49% | 82% | 90% | 12% | 67% | **60% (mae 0.73)**, 3/5 runs ≥ 60% |

Grand's median went 11.0 → 15.6 against its target of 16: the bias from the pull to rest is gone.

Mysterious overshot to 40–90 against 16. The climb is the cause: error +2 for two updates sent α to 5 and β to 4.25
together. Groups then became drawable all at once (the min-p switch), and stacking fed on itself: B rose to 9 while β
was already coming down. The prediction also under-read it (20 vs 34 counted at 11 s), because the curves can't see
that stacking makes more stacking. Open: limit the climb near a switch, e.g. a smaller cap on the error or on β.

**Mysterious accepted as is (Joel, 12:40).** Its palette is tremolo strings, clarinet and bassoon, so the OT voices
about 77% of the notes as tremolo, and T (events per orchestra note) follows note length: 0.9 with short notes, 8–10
with long ones. CD overshoots when the music turns to long notes. θ can't go below 0, and α and β take about 15 s to
compensate. That is a property of the preset, not a controller bug, so it is not to be fixed.

## OD v2 — specified with Joel, tested, and the old kernel kept as γ (Nov 27, 09:30–13:00)

### What is in the build now (default `"odController": "kernel"`)

- **Per-second units.** OD is in onsets per second.
  - The presets' OD halved: Solemn 2, Mysterious 2, Tender 4, Playful 8, Passionate 4, Heroic 3, Stormy 8, Grand 4.
  - The viewer's OD field is per second.
  - With no preset, OD = TD / 8, capped so that CD = TD / (2·OD) ≥ 1, because TD is still per 2 s.
- **OD and CD set directly** (the viewer's OD / CD fields, sample_render `odTarget` / `cdTarget`):
  - both set: they replace the TD and the preset, with TD = 2 × OD × CD;
  - TD auto with OD only: CD is off.
- **γ is the iteration-3 kernel controller** (TdController), unchanged: its kernel, the onsets counted in the 3 s window,
  a 2 s cadence, option B's step, and γ ∈ [−6, 20].
- **Runaway guard** (OdGuard). If OD stays beyond 2× (4× until Dec 6 2026; or under ¼×) the target over 2 s of drawn music without a break,
  the next 10 new onsets may only be drawn at real gaps within [g*/2, 2g*], with g* = 1/OD*. Stacking stays allowed,
  and γ is frozen while the guard is on. It is logged as OD_GUARD.
- **CD** updates every 5 drawn onsets (the CD v2 session's tickCd, hooked at the end of tickOdV2).
- **Logs and tools:**
  - OD_CTRL v2 records drive the viewer's "OD (onsets per s)" lane.
  - `tools/sample_viewer/od_stats.py` scores OD as defined: (n − 1)/span with n ≥ 5 in the 3 s window, else
    n / 3 s. It scores from 6.5 s into the continuation (Joel: give the model time to adjust).
  - `od_plot.py` plots OD over music time with γ at its draw frontier; `--ids` takes any runs.
  - `td_sweep.py --od-targets` runs OD-only sweeps.

### What was tried for γ and lost

All of these were tested OD-only, CD off, on maestro_sample_09 (sparse) and maestro_sample_00 (dense) × OD 2/3/4/8,
one run per cell. Scored as above, the old kernel was in band 67% (re-run: 60%).

| γ rule | in band |
|---|---|
| v2: (n−1)/span of the last 10 onsets, every 5 onsets | 52% (first sweep invalid: CPU contention with the test suite) |
| + too-sparse reading n / 3 s (no reading had held γ when sparse) | 50% |
| + measure only onsets drawn since γ last changed (bursts made 4 steps on one stale window) | 56% |
| + bracketing: the midpoint of the last too-dense / too-sparse γ | 66% |
| + bracket expiry by music time and confirm-by-own-side | 50% |
| old measurement + 2 s cadence, the rest of v2 | 51% |
| + wait a window after each step, persistent-error rule, floor −3 | 37% |

### Lessons

1. **Single runs per cell cannot rank controllers.** The same cell swung 20–70 points between runs of nearly the same
   code. The old kernel itself scored 67% then 60%. Any future OD change needs ≥ 3 seeds per cell.
2. **The OD lever is weak and switch-like.** The model's density follows the musical context; γ moves it late and
   then suddenly. Deep negative γ (≤ −4.5) is mostly windup: in band only a third of the time it was in force.
3. **OD 1 per second cannot be measured** with ≥ 5 onsets in 3 s; the lowest measurable OD is 4/3. It is ignored
   (Joel).
4. **Seen in passing:** the orchestrator voiced a trumpet at F#0 out of range. It is fixed: GROUPS choices with no legal
   voicing are masked, the last fallback is silent, and decoding drops out-of-range notes.

Preset check, CD active, on the kernel default (the CD session's 5 examples): OD in band 51% (Grand 73, Passionate 59,
Solemn 60, Heroic 52, Mysterious 12), up from 29% under the settle / floor −3 rule. Joel: good enough.

### CD v2 as the agreed gradient step; pitch cap and the 5% chord rule in v1.4; capped note count (13:40–14:20)

**The gradient step (Joel's design).** dx = λ e W g / (gᵀWg), λ 0.5, W = 1 for every lever, the step scaled as a whole
so no lever moves more than 1 per update.
- g is each lever's finite difference on its own response curve over ±1.
- A lever at its bound drops out.
- This replaces the coordinate search (11:00–13:20), which was not the gradient direction: the first lever tried
  took all the work, so β stuck at 4.25 in Grand while α corrected.

**Tremolo share floor (Joel).** θ's gradient uses q_eff = max(q, 0.05) for the payoff, with d ln q / dθ read off the
share's own curve. The predicted CD keeps the real q.

**v1.4 never had the pitch cap or the forced-chord rule** (both were added only to the v1.1–v1.3 engines on Nov 26).
v1.4 capped only a group's bass, so groups reached MIDI 127 and onsets held up to 48 notes. Ported:
- GroupChord::expand drops a group's notes above RegisterRange::highPitch(), the bass always stays; the engine's
  context decode does the same;
- an item stacked on the current onset is not drawn when its allowed bass pitches hold < 5% of the model's own
  pitch distribution (raw logits, before mask and bias), and the chord ends there.

**The CD count must use the notes that play.** With the cap on, the controller counted each group at its token N
(both in the window and in the size curve), so it saw CD ≈ 16 in Grand while about 5 played. Now:
- the window counts GroupChord::expand(token).size();
- the size curve counts each shape's notes as decoded on the drawn bass under the cap.
CD_CTRL also logs g_alpha, g_beta, g_theta and g_delta.

5 examples, on this build:

| | Grand | Passionate | Solemn | Mysterious | Heroic | all |
|---|---|---|---|---|---|---|
| gradient + rules, token N | 0% (median 4.8) | 39% | 78% | 12% | 24% | 31% |
| + capped count | 42% (median 17.8) | 35% | 44% | 36% (median 16.2) | 56% | **43%** |

- Highest reduction note 90 (was 127); at most 15 notes on one onset (was 48).
- **Grand now uses tremolo:** 103 of 518 orchestra notes, against 0 before. θ rose to about 1.9, with g_θ 0.03–0.19,
  comparable to α's.
- When an update has no OT draws there is no tremolo curve, so θ and δ hold.

OD (the other session's code) was 31% in band on these runs.

### CD lever weight W_θ = 8 (Joel: Grand should lean on tremolo), same-build A/B, 5 runs per arm (14:45)

`"cdWeights": [θ, α, β, δ]` (sample_render) / `td_sweep.py --cdweights`. Tremolo presets only: Grand ×2, Stormy ×2,
Mysterious.

| | CD in band | mae | Grand tremolo share | Grand α / β median | Grand onsets ≥ 12 notes (max) |
|---|---|---|---|---|---|
| W = 1 | 47% | 0.79 | 21% (val_18), 61% (sample_09) | 6.0 / 5.8 | 23 (29) |
| W_θ = 8 | 34% | 0.95 | 66%, 69% | 3.2 / 3.2 | 18 (19) |

W_θ = 8 does what was asked musically:
- in Grand val_18 tremolo went from 21% to 66% of the orchestra notes;
- stacking and group size halved;
- the biggest onsets shrank (29 → 19 notes).

It tracks CD less well (34% vs 47% in band). Tremolo acts through the OT, and its events accumulate while a note
sounds, so the response is less immediate than the reduction's levers. 5 runs per arm is still too few to separate
that from noise.

**Kept (Joel, 14:55): W_θ = 8 is the default** (`CdController::weight` {8, 1, 1, 1}, `--cdweights` default 8,1,1,1).
θ only moves with the tremolo pad on, so this changes CD only for the presets with tremolo strings (Grand, Stormy,
Mysterious). The sample viewer uses it without any setting.

### Register: per-preset pitch bounds instead of register / register mix (Joel, 15:15)

A preset now sets AUTO (F#1–F#6) plus a "below X" / "above X" mask on every generated note
(`RegisterRange::setPresetBounds`, `MoodPresets` `above` / `below`):

| preset | bound |
|---|---|
| Solemn | below C5 (72) |
| Stormy | below E4 (64) (Joel, 15:30; was C5) |
| Mysterious | below D5 (74) |
| Heroic | below A5 (81) |
| Tender | above C3 (48) |
| Playful | above C4 (60) |
| Passionate, Grand | none |

- In v1.4 the bound masks each item's bass, and GroupChord::expand drops a group's notes above `below`.
- No register value and no register mix any more; a register pad pressed by hand clears the bounds.

Check, 1 run each: 0 notes outside the bound in all 5. Medians: Stormy 61, Solemn 60, Playful 82, Tender 70.5,
Heroic 69. A ceiling does not pull a preset down by itself: Stormy stays around C4 (49–71) under "below C5".

Stormy lowered to below E4 (Joel, 15:30): 1 run, RT median 56 (was 61), range 33–64, 0 notes above 64, CD 43% in band.

## Port to main: model 2 untargeted, 49aaa6f's durations (Nov 27, 15:00–)

- Joel: simultaneous playing has no density target. v1.4's model 2 gets no γ / α / β / δ, no guard and no taper.
  Its TD controller doesn't tick, CD ignores its statistics, and θ is commanded only while model 1 draws (0
  otherwise). OD and CD now steer model 1 (continuation) only.
- 49aaa6f (duration temperature 1.0 / min-p 0, WAIT ceiling 0.8) was cherry-picked on top. The δ curve uses the
  duration draws' temperature. The numbers above were measured at 0.5 / 0.25.

## v1.6 model 1: accompaniment only, reset on a new target, δ relaxes (Dec 6 2026)

From the 14:21 live log (every preset 20 s, piano silent): Passionate's δ went 0.4 → 2.3 in 2 s while θ ramped, θ was
then cut and δ stayed at 1.43 for the rest of the session (its gradient is 0 without tremolo). With α 4–6 carried
over, Passionate again and Heroic drew the longest duration (995 cs) ~96% of the time, 8–9-note groups every ~10 cs,
the melody on one pitch. β cut to −1.6 after the overshoot left one item per onset, and the melody (the first item
at an onset) mostly lost to a group. All model-agnostic:
- OD / B / N count the accompaniment only; melody durations are drawn without δ.
- Every lever and the OD guard reset when the TD, the preset's OD or an override changes.
- δ halves per update while |d log2 CD / dδ| < 1e-3 (no tremolo playing).
- The OT's release on clash is off only while model 2 draws (it was off for all of v1.6).
Not measured yet: needs a live run or renders through the presets.


## v1.6 model 1: the runaway guard trips at 2× (Dec 6 2026)

Problem (oplog 2026-12-06 15:54, two Solemn stretches, model 1): OD 5–7 / s against the target 2, the same as AUTO
(accompaniment 5.0 / 5.3 vs 4.5 / 4.7 onsets / s). The kernel γ reached its floor (−6) within ~6 s and changed nothing:
the logged p of the chosen onset equalled p_model (0.877 vs 0.877). The kernel −¼ ln(1 + (c/g)⁴) is flat well under the
target gap (+0.005 at 12 cs, +0.09 at 25 cs, +1 at 50 cs for γ = −6, OD 2), and cont_r5 put 80–90% on a ~12 cs gap.
The guard needed 8 / s to trip, so it never did.

Change (model-agnostic): `OdGuard::kRunaway` 4 → 2 (the starved side stays at ¼×, `kStarved`). Not yet measured; a
2× trip may also fire on the fast presets' natural spread (their OD is noisier), which would show as OD_GUARD lines.

## v1.6 model 1: the CD step settles after a capped step (Dec 6 2026)

Problem (oplog 2026-12-06 16:21, Solemn and Tender, model 1, the piano nearly silent): the CD lever swung. alpha went
+1 per update (the kMaxStep cap) for 3–4 updates while the predicted CD stayed ~1.5 against 2, then N jumped to ~3.6
(predicted CD 5–7), and alpha swung down to −3 and back up. A capped step is one the curves call weak; pooled curves
lag a lever that unlocks under min-p, so repeated full steps overshoot.

Change (model-agnostic): after a step cut to kMaxStep, no lever moves on in the same direction until `settleCs` (4 s)
of music has been drawn; a move back is never held. CD_CTRL logs `settle_held`, and `why: "settling"` when nothing
moved. OD (the kernel γ, swinging −6 ↔ +8 on the same presets) is unchanged. Not yet measured.

The same day, model 1's accompaniment items above the melody line end with its note (`capAboveMelody`, see
HYBRID_V16.md); that shortens some durations but changes no lever.

## v1.6 model 1: the melody counts for OD again (Dec 6 2026, evening)

The 18:21 log: OD and CD held their targets on the calm presets (Solemn OD 2.7 / 2, CD 2.0–2.5 / 2; Tender 4.5 / 4,
2 / 2), but the melody, out of both, added 2–7 notes / s on top, so the presets still sounded busy. Change: every
onset counts for OD (the melody's included: `ItemRecord::melody`, kept in the records the OD readings use); B and N
stay on the accompaniment (a melody note is never an item, and B is items per accompaniment onset). The melody's
duration still ignores the length lever. Also that day: a pedal press keeps the levers while a density target is set
(the soft reset dropped a negative γ at every press). Not yet measured.
