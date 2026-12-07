#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>
#include <optional>
#include <string>

#include "VirtualOrch/TemporalDensity.h"

/**
 * TD split into onset density and chord density (Nov 27 2026, Joel; Hybrid v1.4):
 *
 *   TD = OD x CD,   CD = B x N x T
 *
 *   OD  distinct reduction onsets per 2 s (TD units; tremolo repeats are not onsets)     <- gamma (TdController)
 *   B   items per onset (an item: a plain note or a SHAPE x N group)                     <- beta
 *   N   notes per item (a plain note 1, a group N)                                       <- alpha: the size bias
 *   T   events per orchestra note (1, or 8 a second for tremolo)                         <- alpha: the tremolo bonus
 *
 * The OD target comes from the mood preset (MoodPresets::Preset::odTarget) or, without one, TD / 4 in [2, 16];
 * never above TD (CD at least 1). CD's target is TD / OD.
 *
 * CdController moves ONE of the three CD levers per update, the first in a fixed order that can still move:
 *   CD too low:  undo a negative size, then a negative beta; then tremolo, size, beta up
 *   CD too high: undo a positive beta, size, tremolo; then beta, size below 0
 * with a hold of one update whenever the lever changes, and a damped Newton step on the lever's own factor:
 *   dx = clamp(lambda e / s, +/- kMaxStep),  e = log2(CD* / CD),  s = max(rho S, kMinSlope)
 * S is the slope d log2(factor) / dx predicted from the model's probabilities, at the draw's temperature (beta:
 * P(same onset) / (temp ln 2); size, a tilt x log2 N on every item size: Cov(N, log2 N) / (temp E[N] ln 2); tremolo:
 * t (1 - t)(m - 1) / (T ln 2)); rho is learnt from what the factor actually did, as TdController's option B. A lever
 * whose steps stop moving its factor (kStallSteps in a row) is skipped for a while: saturation by effect, not only
 * by range.
 */
namespace DensitySplit {

/**
 * Iteration 4 (Nov 27 2026): response curves. At each draw the engine knows the logits, so it can say exactly what the
 * factor's expectation WOULD be for a grid of offsets of the lever, under the real sampler (temperature, min-p, top-p):
 * no linear slope, no guess about truncation. curveDelta(i) is the offset of point i relative to the current value.
 */
inline constexpr int kCurveN = 49;
inline constexpr double kCurveLo = -6.0;
inline constexpr double kCurveStep = 0.25;
inline constexpr int kCurveZero = 24; // curveDelta(kCurveZero) == 0
/** OrchestraTdMeter::kTremoloPerSecond per cs: a tremolo note of d cs is 0.08 d events. */
inline constexpr double OrchestraTdMeterEventsPerCs = 8.0 / 100.0;
inline constexpr double OrchestraTdMeterWindowCs = 300.0; // OrchestraTdMeter::kWindowCs
/**
 * Iteration 12: T in the meter's own units. With q the tremolo share of orchestra notes, d their length (cs) and W the
 * window, a plain note is counted (once) by the windows ending in the W after its onset, a tremolo note (at 8/s of its
 * overlap) by those ending in the d + W after its onset, with a total overlap of d W. Over all window positions:
 *     T = events / notes = (1 + q (0.08 d - 1)) / (1 + q d / W).
 * Off ("cdTremoloModel": "note", iterations 8-11): T = 1 + q (0.08 d - 1) with q per input note.
 */
inline std::atomic<bool> tremoloMeterModel{true};
[[nodiscard]] inline auto expectedT(double q, double durCs) -> double {
    q = std::clamp(q, 0.0, 1.0);
    const double num = 1.0 + q * (OrchestraTdMeterEventsPerCs * durCs - 1.0);
    const double den = tremoloMeterModel.load() ? 1.0 + q * std::max(durCs, 0.0) / OrchestraTdMeterWindowCs : 1.0;
    return std::max(num / den, 0.1);
}
[[nodiscard]] inline constexpr auto curveDelta(int i) -> double { return kCurveLo + kCurveStep * i; }
using Curve = std::array<double, kCurveN>;

/**
 * The sampling probabilities of `logits` (a compact list; -inf = masked) as the engines draw: min-p on the logits
 * (keep l >= peak + ln minP), softmax at the temperature, then the smallest top set whose mass exceeds top-p.
 */
[[nodiscard]] inline auto samplingProbs(const std::vector<double> &logits, double temperature, double minP, double topP)
    -> std::vector<double> {
    std::vector<double> out(logits.size(), 0.0);
    double peak = -1e300;
    for (const double l: logits)
        peak = std::max(peak, l);
    if (peak <= -1e299)
        return out;
    const double cut = minP > 0.0 ? peak + std::log(minP) : -1e300;
    const double t = std::max(temperature, 1e-4);
    std::vector<std::pair<double, size_t>> ps;
    double total = 0.0;
    for (size_t i = 0; i < logits.size(); ++i)
        if (logits[i] > -1e299 && logits[i] >= cut) {
            const double p = std::exp((logits[i] - peak) / t);
            ps.emplace_back(p, i);
            total += p;
        }
    std::sort(ps.begin(), ps.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    double cum = 0.0;
    size_t keep = 0;
    for (; keep < ps.size(); ++keep) {
        if (cum > topP)
            break;
        cum += ps[keep].first / total;
    }
    keep = std::max<size_t>(keep, 1);
    double kept = 0.0;
    for (size_t i = 0; i < keep; ++i)
        kept += ps[i].first;
    for (size_t i = 0; i < keep; ++i)
        out[ps[i].second] = ps[i].first / kept;
    return out;
}

/**
 * Iteration 8: the OT's P(tremolo) over offsets of its tremolo bonus, from its own logits (temperature 1, no
 * truncation in the OT): at every note the share of the GROUPS mass on groups with strings, and at every strings step
 * the share of the strings mass on masks with a tremolo bit, each as a function of the offset (the bonus is added to
 * both). The RT's CD controller takes the mean product: the predicted tremolo share of an orchestra note.
 */
struct TremoloCurves {
    std::mutex mutex;
    Curve groupsSum{};
    int groupsDraws = 0;
    Curve stringsSum{};
    Curve stringsCountSum{}; // iteration 12: E[tremolo notes] at a strings step (popcount of the tremolo bits)
    int stringsDraws = 0;
    int plainNotes = 0;      // iteration 12: the OT's non-tremolo notes since the last take
};
inline auto tremoloCurves() -> TremoloCurves & {
    static TremoloCurves c;
    return c;
}
/** One draw: `with` and `without` are the (exp-)masses of the tokens the bonus does / does not reach, at the current bonus. */
/** withCount (strings): the masses of the tremolo masks times their tremolo notes (iteration 12). */
inline auto addTremoloDraw(bool groups, double with, double without, double withCount = -1.0) -> void {
    if (with <= 0.0 && without <= 0.0)
        return;
    auto &c = tremoloCurves();
    const std::lock_guard<std::mutex> lock(c.mutex);
    if (withCount < 0.0)
        withCount = with;
    for (int i = 0; i < kCurveN; ++i) {
        const double e = std::exp(curveDelta(i));
        const double w = with * e;
        const double p = w + without > 0.0 ? w / (w + without) : 0.0;
        (groups ? c.groupsSum : c.stringsSum)[static_cast<size_t>(i)] += p;
        if (! groups)
            c.stringsCountSum[static_cast<size_t>(i)] += w + without > 0.0 ? withCount * e / (w + without) : 0.0;
    }
    ++(groups ? c.groupsDraws : c.stringsDraws);
}
/** One non-tremolo orchestra note from the model (iteration 12: the denominator of the per-orchestra-note share). */
inline auto addPlainOrchestraNote() -> void {
    auto &c = tremoloCurves();
    const std::lock_guard<std::mutex> lock(c.mutex);
    ++c.plainNotes;
}
/**
 * The predicted tremolo share over offsets of the bonus. Iteration 12 ("meter" model): per orchestra note, as the
 * meter counts it: E[tremolo notes per input note] = P(strings) E[tremolo bits | strings], over that plus the plain
 * orchestra notes per input note (as played; the bonus moves them little). Before: P(any tremolo) per input note.
 */
inline auto takeTremoloCurve() -> std::optional<Curve> {
    auto &c = tremoloCurves();
    const std::lock_guard<std::mutex> lock(c.mutex);
    std::optional<Curve> out;
    if (c.groupsDraws > 0 && c.stringsDraws > 0) {
        Curve r{};
        const double plainPerNote = static_cast<double>(c.plainNotes) / c.groupsDraws;
        for (size_t i = 0; i < r.size(); ++i) {
            const double g = c.groupsSum[i] / c.groupsDraws;
            if (tremoloMeterModel.load()) {
                const double tremPerNote = g * c.stringsCountSum[i] / c.stringsDraws;
                r[i] = tremPerNote + plainPerNote > 0.0 ? tremPerNote / (tremPerNote + plainPerNote) : 0.0;
            } else
                r[i] = g * (c.stringsSum[i] / c.stringsDraws);
        }
        out = r;
    }
    c.groupsSum = {};
    c.stringsSum = {};
    c.stringsCountSum = {};
    c.groupsDraws = c.stringsDraws = 0;
    c.plainNotes = 0;
    return out;
}

/** On for Hybrid v1.4 (sample_render: "tdSplit"). Off: the TD controller of Nov 26 (gamma + size bias + tremolo). */
inline std::atomic<bool> enabled{true};
/** OD by the log-gap curve (OdController, iterations 6-8) or by the TdController kernel + option B (iteration 3; default since the A/B). */
inline std::atomic<bool> odCurve{false};
/** OD v2 (see below): OD in onsets per second, its own measurement, cadence and guard (sample_render "odController": "v2", default). */
inline std::atomic<bool> odV2{true};
/** OD v2 with the old measurement and cadence (the onsets in the 3 s window / 3 s, every 2 s; Joel, Nov 27 2026; default). */
inline std::atomic<bool> odOldMeasure{true};
/**
 * gamma by the iteration-3 kernel controller (TdController: its kernel, its 3 s count, its 2 s cadence and step, in
 * per-2 s units inside), within OD v2's frame (per-second targets, the runaway guard with gamma frozen, CD every 5
 * onsets). Joel, Nov 27 2026: the default; it beat every OD v2 gamma rule tried that day (67% in band against 28-66%,
 * 2 samples x OD 2/3/4/8, scored from 6.5 s). sample_render "odController": "kernel".
 */
inline std::atomic<bool> odKernelGamma{true};
/** The active mood preset's OD target (0: none, derived from TD). */
inline std::atomic<int32_t> presetOd{0};
/**
 * The RT's tremolo lever for the OT (< 0: not commanded; the OT's own TremoloBiasController). The OT obeys it only
 * while it is fresh (kCommandFreshMs since commandStampMs): a v1.4 RT that stopped, or a switch to v1.2, leaves the
 * OT its own controller.
 */
inline std::atomic<float> tremoloCommand{-1.0f};
inline std::atomic<double> commandStampMs{-1.0e12};
inline constexpr double kCommandFreshMs = 5000.0;
inline auto commandTremolo(float bonus, double nowMs) -> void {
    tremoloCommand.store(bonus);
    commandStampMs.store(nowMs);
}
/** The command in force at nowMs (< 0: none). */
[[nodiscard]] inline auto tremoloCommandAt(double nowMs) -> float {
    return nowMs - commandStampMs.load() <= kCommandFreshMs ? tremoloCommand.load() : -1.0f;
}
/** Whether the OT has the tremolo strings (local id 4) on: written by the OT model on every note. */
inline std::atomic<bool> tremoloAvailable{false};

/**
 * OD and CD set directly (sample_render "odTarget" / "cdTarget", Nov 27 2026; 0 = not set). With both set they
 * replace the TD and the preset: TD = OD x CD. With one, the other comes from the TD as before (CD = TD / OD).
 */
inline std::atomic<int32_t> odOverride{0};
inline std::atomic<double> cdOverride{0.0};
/** The TD the split runs at: OD x CD when both are set directly, else the TD as set. */
[[nodiscard]] inline auto effectiveTd(int32_t td) -> int32_t {
    const int32_t od = odOverride.load();
    const double cd = cdOverride.load();
    if (od > 0 && cd > 0.0) // TD per 2 s; OD v2 per second
        return std::max<int32_t>(1, static_cast<int32_t>(std::lround((odV2.load() ? 2.0 : 1.0) * od * cd)));
    return td;
}
/** The CD target at this TD and OD target. */
[[nodiscard]] inline auto cdFor(int32_t td, int32_t od) -> double {
    const double cd = cdOverride.load();
    // OD v2: OD per second, TD per 2 s (until the TD goes per second too): CD = TD / (2 OD)
    return cd > 0.0 ? cd : static_cast<double>(td) / ((odV2.load() ? 2.0 : 1.0) * std::max(1, od));
}

[[nodiscard]] inline auto odFor(int32_t td, int32_t preset) -> int32_t {
    if (odOverride.load() > 0) // set directly, in onsets per second (x 2 for the per-2 s controllers)
        return odV2.load() ? odOverride.load() : 2 * odOverride.load();

    if (td == TemporalDensity::kAuto || td < 1)
        return TemporalDensity::kAuto;
    if (odV2.load()) // onsets per second: the presets' OD is per second; with none, TD / 8 (TD still per 2 s)
        return std::min(preset > 0 ? preset : std::clamp(td / 8, 1, 8), std::max(1, td / 2)); // CD = TD / (2 OD) >= 1
    const int32_t od = preset > 0 ? 2 * preset : std::clamp(td / 4, 2, 16); // per 2 s (the presets' per second x 2)
    return std::min(od, td);
}

/**
 * Iteration 11 (Nov 27 2026): a lever's response curve pooled over the last kUpdates updates. One update's ~9 draws
 * give expectations whose log2 jumps by 0.4-0.6 between updates with no lever moving: sampling noise, larger than a
 * lever's step. Each older curve is shifted by the lever's move since it was drawn (the curves are over offsets from
 * the lever's value at the time), so pooling adds no lag to the lever's own effect; only the musical context is older.
 * Each update weighs by its draws.
 */
inline std::atomic<int> cdPoolUpdates{3}; // sample_render "cdPool": 1 = iteration 9 (this update's draws only)

class CurvePool {
public:
    static constexpr int kUpdates = 3;

    /** Adds this update's curve (drawn at lever value x) and returns the pool at x. */
    auto add(const std::optional<Curve> &curve, int draws, double x) -> std::optional<Curve> {
        if (curve.has_value() && draws > 0) {
            entries[static_cast<size_t>(head)] = Entry{*curve, static_cast<double>(draws), x, true, ++seq};
            head = (head + 1) % kUpdates;
        }
        const int use = std::clamp(cdPoolUpdates.load(), 1, kUpdates);
        Curve out{};
        double weight = 0.0;
        for (const auto &e: entries) {
            if (! e.valid || seq - e.seq >= use)
                continue;
            const int shift = static_cast<int>(std::lround((x - e.x) / kCurveStep));
            for (int i = 0; i < kCurveN; ++i)
                out[static_cast<size_t>(i)] += e.draws * e.curve[static_cast<size_t>(std::clamp(i + shift, 0, kCurveN - 1))];
            weight += e.draws;
        }
        if (weight <= 0.0)
            return std::nullopt;
        for (auto &v: out)
            v /= weight;
        return out;
    }
    [[nodiscard]] auto draws() const -> int {
        double d = 0.0;
        const int use = std::clamp(cdPoolUpdates.load(), 1, kUpdates);
        for (const auto &e: entries)
            d += e.valid && seq - e.seq < use ? e.draws : 0.0;
        return static_cast<int>(d);
    }

private:
    struct Entry { Curve curve{}; double draws = 0.0; double x = 0.0; bool valid = false; int64_t seq = 0; };
    std::array<Entry, kUpdates> entries{};
    int head = 0;
    int64_t seq = 0;
};

/**
 * CD v2 (Nov 27 2026, designed with Joel): a gradient step on the predicted log2 CD over the four CD levers.
 *
 *   alpha = size    x log2 N on the SHAPE x N tokens        -> N (notes per item)
 *   beta  = stack   bonus on "same onset as the current item" -> B (items per onset)
 *   theta = tremolo the OT's bonus on strings / tremolo      -> T (events per orchestra note)
 *   delta = length  L log2(d / 10 cs) on the duration tokens -> T (through how long tremolo notes are)
 *
 * The CD the controller acts on is PREDICTED from the models' own logits at the current draws (the response curves,
 * pooled over the last updates and shifted by each lever's moves since): no measured window enters the error, so no
 * lag (the counted B, N, T are logged for scoring only). log2 CD separates:
 *
 *   log2 CD(x) = log2 B(beta) + log2 N(alpha) + log2 T(theta, delta)
 *
 * Each update moves ALL levers together along the weighted gradient (a damped Gauss-Newton step):
 *
 *   dx = lambda e W g / (g' W g),   e = log2(CD* / CD predicted),   g_k = d log2 CD / d x_k
 *
 * so each lever moves in proportion to how much it moves CD now (g_k) times how much it should be used (W_k), and the
 * step is predicted to close lambda of the error. g_k is read off the lever's own response curve as a finite
 * difference over +-kGradSpan (not the slope at a point: under min-p a lever can be flat and then unlock a token, and
 * the span sees that). A lever at its bound in the direction it would move drops out and the others take its share.
 * The step is scaled down as a whole (direction kept) so no lever moves more than kMaxStep in one update.
 * Iterations before this one (Nov 27, 11:00-13:20) solved a regularised minimisation one lever at a time; that is not
 * the gradient direction (the first lever tried took all the work: beta stuck at 4.25 in Grand while alpha corrected).
 */
class CdController {
public:
    static constexpr double kTickMs = 2000.0;
    static constexpr double kLambda = 0.5;    // the share of the error one update's step is predicted to close
    static constexpr double kMaxStep = 1.0;   // the largest single lever move per update (logit units)
    static constexpr double kMaxError = 2.0;  // log2
    static constexpr double kGradSpan = 1.0;  // the finite difference's half-width on the curves (logit units)
    static constexpr double kMinGain = 1e-4;  // g' W g below this: no lever moves CD, hold
    /**
     * theta's gradient sees the tremolo share as at least this (Joel): its slope is q (1 - q) x ..., about 0 while
     * the OT almost never chooses tremolo, so the step would never try it (Grand: 0 tremolo notes in 711, g_theta
     * ~1/1000 of alpha's). The floor is in the gradient only: the predicted CD (the error) keeps the real share.
     */
    static constexpr double kTremoloShareFloor = 0.05;
    static constexpr int kMinCurveDraws = 2;
    /**
     * The last-resort tremolo boost (Joel, Nov 29-30 2026). For a high CD target (>= kBoostMinTarget) with the tremolo
     * pad on, when the counted CD (the window, what plays) has stayed below the band (target / 1.41) for
     * kBoostAfterUpdates updates in a row:
     *  - the first boost jumps theta to where the OT's own tremolo curve predicts a real share (kBoostShare of its
     *    orchestra notes; the curve reaches +6 from here), and to at least kBoostFirstTheta. theta is a logit bonus, so
     *    doubling a theta near 0 did nothing: Passionate went 0 -> 2 -> 3 with the OT's own share ~0.1% (2 tremolo
     *    notes in 560); about +6 is where that share becomes audible;
     *  - each further boost while still stuck adds kBoostStep;
     *  - theta may not drop below the boost until the counted CD reaches the band.
     * Boosts stop at kBoostMaxTheta (8): the OT's share is ~75% there already, and at 10 the long tremolo notes piled up
     * (Grand, sample_07: CD 40 against 16).
     * The mirror for an overshoot: the counted CD above the band (target x 1.41) for kCutAfterUpdates updates in a row,
     * or above kCutNowRatio x the target once, halves theta (Grand: theta held at 10 while long tremolo notes built CD
     * up to 36 against 16; on sample_07 the 3-update cut came ~4 s late).
     * The counted CD, not the predicted one: in Grand the prediction read 26 while 2-5 played.
     */
    static constexpr double kBoostMinTarget = 8.0;
    static constexpr int kBoostAfterUpdates = 3;
    static constexpr double kBoostShare = 0.3;
    static constexpr double kBoostFirstTheta = 6.0;
    static constexpr double kBoostStep = 2.0;
    /**
     * The sized boost (Joel, Nov 30 2026; cdBoost "v3", the default): each boost moves theta by what the tremolo curve
     * predicts closes the gap between the counted CD and the target (log2(target / counted) in log2 T), instead of
     * the first jump to a 30% tremolo share and +2 after. The 30% jump was 6-8 for presets whose gap needed far less
     * (Grand, Passionate: CD 45-60 against 8-16, seen only 3-5 s later). kBoostMinJump: the least a boost moves.
     */
    static constexpr double kBoostMinJump = 1.0;
    static inline std::atomic<bool> boostSized{false}; // v3 only (cdBoost "v3")
    /**
     * The slow ramp (Joel, Nov 30 2026; cdBoost "v4", the default): tremolo acts on CD 3-5 s late and almost as a
     * switch (near 0 nothing, at 6-8 several times over), so a jump overshoots whatever its size. Instead, while the
     * counted CD is under the band and the prediction (State::measured, which sees a theta change at once) is not over
     * it: the first step after kBoostAfterUpdates to where the OT's tremolo share starts (kRampStartShare; theta is
     * a logit bonus, near 0 a step does nothing), then +kRampStep once each settle time has passed. A cut of
     * kRampCut as soon as the prediction is over the band for cutAfterUpdates updates, whatever the counted CD says
     * (it lags), or the counted CD is above cutNowRatio x the target.
     */
    static constexpr double kRampStep = 1.0;
    static constexpr double kRampCut = 2.0;
    static constexpr double kRampStartShare = 0.02;
    static inline std::atomic<bool> boostRamp{true};
    static constexpr double kBoostMaxTheta = 8.0;
    static constexpr int kCutAfterUpdates = 2;
    static constexpr double kCutNowRatio = 2.0;
    // the boost's cap and cut as set per run (SampleRender "cdBoost": "v2" = the constants above, the default; "v1" =
    // Nov 30 morning's: cap 10, cut after 3 updates, no immediate cut), for A/B renders on one binary
    static inline std::atomic<double> boostMaxTheta{kBoostMaxTheta};
    static inline std::atomic<int> cutAfterUpdates{kCutAfterUpdates};
    static inline std::atomic<double> cutNowRatio{kCutNowRatio};
    /**
     * The settle time (Joel, Nov 30 2026): after a boost or a cut, kSettleCs of music (the draw frontier) with no further
     * boost or cut, and the stuck / over counts start afresh after it. Tremolo notes are long and the counted CD is a
     * 3 s window, so the counted CD takes ~4-5 s to show a theta change; judged sooner, a boost looked still stuck
     * (boost again -> overshoot) and a cut still over (cut again -> collapse -> boost), as Stormy swung 2 <-> 16. The
     * ordinary per-update step still runs (it judges by the curves, which see a theta change at once). Without a music
     * time (Input::musicCs unset) there is no settle time.
     */
    static constexpr int32_t kSettleCs = 400;
    static inline std::atomic<int32_t> settleCs{kSettleCs};
    /**
     * The overshoot cut on the predicted CD (Joel, Nov 30 2026): the cut judges the controller's own CD at the drawing
     * levers (State::measured, from the curves) instead of the counted window, which lags it by ~3 s (Passionate: the
     * prediction passed 32 at 15 s, the counted CD at 17.5 s; Grand 32 at 15 s, counted 90 at 19 s). Only while the
     * counted CD is not under the band (where the prediction misled: Grand read 26 while 2-5 played), and through the
     * settle time (the prediction sees a theta change at once). The counted CD's immediate cut (above kCutNowRatio x)
     * stays. false (cdBoost v1) = the counted CD only.
     */
    static inline std::atomic<bool> cutOnPredicted{true};

    enum Lever { Tremolo = 0, Size = 1, Beta = 2, Length = 3, None = -1 }; // theta, alpha, beta, delta
    /** A lever whose |d log2 CD / dx| is under this has no effect on CD (delta with no tremolo playing): it relaxes. */
    static constexpr double kIdleGrad = 1e-3;
    [[nodiscard]] static auto leverName(int lever) -> const char * {
        return lever == Tremolo ? "theta" : lever == Size ? "alpha" : lever == Beta ? "beta" : lever == Length ? "delta" : "none";
    }
    /** Lever ranges (min-p: a model sure of a plain note needs ~+6 before a group is drawable at all). */
    static constexpr std::array<double, 4> kMin{{0.0, -4.0, -6.0, 0.0}};
    static constexpr std::array<double, 4> kMax{{10.0, 6.0, 6.0, 6.0}};
    /**
     * W (theta, alpha, beta, delta): how much each lever should be used; larger = more. Tremolo 8 (Joel, Nov 27 2026,
     * A/B on Grand / Stormy / Mysterious): with the tremolo strings on, tremolo takes the larger share of a correction
     * (Grand: 66% of the orchestra notes tremolo instead of 21%, stacking and group size halved, the biggest onsets
     * 29 -> 19 notes). theta only moves with the tremolo pad on, so the other presets are unchanged.
     */
    static inline std::array<std::atomic<double>, 4> weight{{2.0, 1.0, 1.0, 1.0}}; // W_theta 8 -> 2 (Joel, Nov 29 2026)

    struct Input {
        double target = 0.0;            // CD*; <= 0: off
        std::optional<double> b, n, t;  // the counted window values (B, N at the RT, T at the OT): logged, not used
        std::optional<Curve> sizeCurve; // E[N] over alpha offsets
        std::optional<Curve> sameCurve; // P(same onset) over beta offsets
        int shapeDraws = 0, onsetDraws = 0;
        std::optional<Curve> durCurve;     // E[duration] (cs) over delta offsets
        std::optional<Curve> tremoloCurve; // the OT's tremolo share per orchestra note over theta offsets
        bool tremoloAvailable = false;
        bool drew = true;
        bool clockRunning = true;
        std::optional<int32_t> musicCs; // the draw frontier (music time, cs): the settle time runs on it
    };

    struct State {
        double target = 0.0;
        double measured = 0.0;   // CD predicted at the current levers: B N T below
        double windowCd = 0.0;   // the counted B N T (scoring)
        double measuredN = 1.0, measuredB = 1.0, measuredT = 1.0; // counted
        double error = 0.0;
        std::array<double, 4> x{{0.0, 0.0, 0.0, 0.0}};      // theta, alpha, beta, delta
        std::array<double, 4> factor{{1.0, 1.0, 1.0, 1.0}}; // predicted T, N, B, T
        std::array<double, 4> step{{0.0, 0.0, 0.0, 0.0}};   // this update's move per lever
        std::array<double, 4> grad{{0.0, 0.0, 0.0, 0.0}};   // d log2 CD / d x per lever (the curves' finite difference)
        double predictedChange = 0.0; // log2 CD the move is predicted to give
        double thetaFloor = 0.0;      // the tremolo boost: theta stays at least this while the counted CD is under the band
        int stuckUpdates = 0;         // updates in a row with the counted CD under the band
        int overUpdates = 0;          // ... and over it
        int boosts = 0;               // boosts since the counted CD was last in the band
        int cutCooldown = 0;          // updates before another cut may come (the counted CD lags the cut)
        int predOverUpdates = 0;      // updates in a row with the predicted CD over the band
        std::optional<int32_t> settleUntilCs; // no boost or cut before this music time (the last one's settle time)
        std::optional<int32_t> pushUntilCs;   // a capped step's settle time: no lever moves on in its direction before it
        std::array<int, 4> pushDir{{0, 0, 0, 0}}; // the capped step's direction per lever (+1 / -1 / 0)
        bool pushHeld = false;                // a move was held back by it this update (logged)
        int active = None;            // the lever that moved most (for the viewer)
        std::string why = "off";
    };

    auto tick(const Input &raw) -> const State & {
        Input in = raw;
        state.step = {0.0, 0.0, 0.0, 0.0};
        state.predictedChange = 0.0;
        state.active = None;
        state.target = in.target;
        if (in.target <= 0.0) {
            for (auto &x: state.x) // off: back to rest, halfway per update
                x = std::abs(x * 0.5) < 1e-3 ? 0.0 : x * 0.5;
            state.why = "off";
            return state;
        }
        if (! in.clockRunning)
            return hold("clock stopped");
        if (! in.drew)
            return hold("not drawing");
        state.measuredN = in.n.value_or(1.0);
        state.measuredB = in.b.value_or(1.0);
        state.measuredT = in.t.value_or(1.0);
        state.windowCd = state.measuredB * state.measuredN * state.measuredT;

        // the curves, pooled over the last updates (CurvePool), at the current lever values
        in.sizeCurve = poolSize.add(raw.sizeCurve, raw.shapeDraws, state.x[Size]);
        in.sameCurve = poolSame.add(raw.sameCurve, raw.onsetDraws, state.x[Beta]);
        in.durCurve = poolDur.add(raw.durCurve, std::max(raw.shapeDraws, 1), state.x[Length]);
        in.tremoloCurve = poolTremolo.add(raw.tremoloCurve, 1, state.x[Tremolo]);
        const bool haveN = in.sizeCurve.has_value() && poolSize.draws() >= kMinCurveDraws;
        const bool haveB = in.sameCurve.has_value() && poolSame.draws() >= kMinCurveDraws;
        const bool haveT = in.tremoloAvailable && in.tremoloCurve.has_value() && in.durCurve.has_value();
        if (! haveN && ! haveB)
            return hold("no curves yet");

        // each factor at an offset index of its lever(s); the current value at kCurveZero
        const auto at = [](const Curve &c, int i) { return c[static_cast<size_t>(i)]; };
        const auto logB = [&](int i) {
            return haveB ? std::log2(1.0 / std::max(1.0 - at(*in.sameCurve, i), 1e-3)) : std::log2(state.measuredB);
        };
        const auto logN = [&](int i) { return haveN ? std::log2(std::max(at(*in.sizeCurve, i), 1.0)) : std::log2(state.measuredN); };
        const auto logT = [&](int iTheta, int iDelta) {
            return haveT ? std::log2(expectedT(at(*in.tremoloCurve, iTheta), at(*in.durCurve, iDelta))) : 0.0;
        };
        const auto logCd = [&](const std::array<int, 4> &i) { return logB(i[Beta]) + logN(i[Size]) + logT(i[Tremolo], i[Length]); };

        const std::array<int, 4> zero{{kCurveZero, kCurveZero, kCurveZero, kCurveZero}};
        const double now = logCd(zero);
        state.factor = {std::exp2(logT(kCurveZero, kCurveZero)), std::exp2(logN(kCurveZero)), std::exp2(logB(kCurveZero)),
                        std::exp2(logT(kCurveZero, kCurveZero))};
        state.measured = std::exp2(now);
        state.error = std::clamp(std::log2(in.target / std::max(state.measured, 0.1)), -kMaxError, kMaxError);
        // which levers can move: a lever with no curve (or no tremolo pad) stays where it is
        // the slow ramp (v4): theta is the ramp's and the cut's alone. The ordinary step, on a weak tremolo gradient, always
        // took its full +1 per update (0 -> 10 in ~8 updates once the ramp had put theta where the curve rises: the
        // overshoot of every boost version); alpha, beta and delta keep the ordinary step
        const bool thetaStep = haveT && (! boostRamp.load() || ! in.tremoloAvailable || in.target < kBoostMinTarget);
        const std::array<bool, 4> movable{{thetaStep, haveN, haveB, haveT}};
        const int span = static_cast<int>(std::lround(kGradSpan / kCurveStep));
        // g_k: the finite difference of log2 CD over +-kGradSpan of lever k on its curve, within its range
        for (int k = 0; k < 4; ++k) {
            const auto K = static_cast<size_t>(k);
            state.grad[K] = 0.0;
            if (! movable[K])
                continue;
            const int up = std::min(span, static_cast<int>(std::floor((kMax[K] - state.x[K]) / kCurveStep + 1e-9)));
            const int down = std::min(span, static_cast<int>(std::floor((state.x[K] - kMin[K]) / kCurveStep + 1e-9)));
            if (up + down <= 0)
                continue;
            auto hi = zero, lo = zero;
            hi[K] = kCurveZero + up;
            lo[K] = kCurveZero - down;
            state.grad[K] = (logCd(hi) - logCd(lo)) / (kCurveStep * (up + down));
            if (k == Tremolo && haveT) {
                // the tremolo share floor: d log2 T / d theta = (d ln T / d q at q_eff) q_eff (d ln q / d theta) / ln 2,
                // with q_eff = max(q, floor) and d ln q / d theta from the share's own curve (about 1-2 even when q is tiny)
                const double q0 = std::clamp(at(*in.tremoloCurve, kCurveZero), 0.0, 1.0);
                if (q0 < kTremoloShareFloor) {
                    const double qh = std::max(at(*in.tremoloCurve, hi[K]), 1e-12), ql = std::max(at(*in.tremoloCurve, lo[K]), 1e-12);
                    const double dlnq = (std::log(qh) - std::log(ql)) / (kCurveStep * (up + down));
                    const double q = kTremoloShareFloor;
                    const double dur = at(*in.durCurve, kCurveZero);
                    const double m = OrchestraTdMeterEventsPerCs * dur;
                    const double r = tremoloMeterModel.load() ? std::max(dur, 0.0) / OrchestraTdMeterWindowCs : 0.0;
                    const double dlnTdq = (m - 1.0) / (1.0 + q * (m - 1.0)) - r / (1.0 + q * r);
                    state.grad[K] = dlnTdq * q * dlnq / std::log(2.0);
                }
            }
        }
        // the weighted Gauss-Newton step; a lever at its bound in the direction it would move drops out
        std::array<bool, 4> use = movable;
        std::array<double, 4> d{{0.0, 0.0, 0.0, 0.0}};
        for (int round = 0; round < 4; ++round) {
            double gain = 0.0;
            for (int k = 0; k < 4; ++k)
                if (use[static_cast<size_t>(k)])
                    gain += weight[static_cast<size_t>(k)].load() * state.grad[static_cast<size_t>(k)] * state.grad[static_cast<size_t>(k)];
            if (gain < kMinGain) {
                d = {0.0, 0.0, 0.0, 0.0};
                break;
            }
            bool dropped = false;
            for (int k = 0; k < 4; ++k) {
                const auto K = static_cast<size_t>(k);
                d[K] = use[K] ? kLambda * state.error * weight[K].load() * state.grad[K] / gain : 0.0;
                if (use[K] && ((d[K] > 0.0 && state.x[K] >= kMax[K] - 1e-9) || (d[K] < 0.0 && state.x[K] <= kMin[K] + 1e-9))) {
                    use[K] = false;
                    dropped = true;
                }
            }
            if (! dropped)
                break;
        }
        // the capped step's settle time (Joel, Dec 6 2026): a step cut to kMaxStep is one the curves call weak (they
        // ask for more than a full step), and pooled curves lag a lever that unlocks under min-p. On Solemn / Tender
        // (16:21 log) alpha went +1 per update for 3-4 updates while the predicted CD stayed ~1.5, then N jumped to
        // ~3.6 (CD 5-7 against 2) and alpha swung back to -3. So after a capped step no lever moves on in the same
        // direction until settleCs of music has been drawn at it; a move back (an overshoot) is never held.
        state.pushHeld = false;
        const bool pushing = in.musicCs.has_value() && state.pushUntilCs.has_value() && *in.musicCs < *state.pushUntilCs;
        if (! pushing)
            state.pushDir = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k) {
            const auto K = static_cast<size_t>(k);
            if (pushing && state.pushDir[K] != 0 && d[K] * state.pushDir[K] > 0.0) {
                d[K] = 0.0;
                state.pushHeld = true;
            }
        }
        // at most kMaxStep for any lever: the step scaled as a whole (its direction kept)
        double largest = 0.0;
        for (const double v: d)
            largest = std::max(largest, std::abs(v));
        const double scale = largest > kMaxStep ? kMaxStep / largest : 1.0;
        if (scale < 1.0 && in.musicCs.has_value() && settleCs.load() > 0) {
            state.pushUntilCs = *in.musicCs + settleCs.load();
            for (int k = 0; k < 4; ++k) {
                const auto K = static_cast<size_t>(k);
                state.pushDir[K] = d[K] > 0.0 ? 1 : d[K] < 0.0 ? -1 : 0;
            }
        }
        double biggest = 0.0;
        double predicted = 0.0;
        for (int k = 0; k < 4; ++k) {
            const auto K = static_cast<size_t>(k);
            const double before = state.x[K];
            state.x[K] = std::clamp(state.x[K] + d[K] * scale, kMin[K], kMax[K]);
            state.step[K] = state.x[K] - before;
            predicted += state.grad[K] * state.step[K];
            if (std::abs(state.step[K]) > biggest + 1e-9) {
                biggest = std::abs(state.step[K]);
                state.active = k;
            }
        }
        // delta back to rest when it moves CD no more (Joel, Dec 6 2026). delta tilts every duration but reaches CD only
        // through tremolo (a longer tremolo note is more events); with no tremolo playing (none available, or a share
        // whose curve is flat) its gradient is 0, the step above leaves it where it is, and every note stays long: the
        // 14:21 log's Passionate, delta 2.3 while tremolo ramped, then 1.43 for the rest of the session after the
        // tremolo was cut, every group and the melody at the longest duration. Halfway per update, as when CD is off.
        if (std::abs(state.grad[Length]) < kIdleGrad && state.x[Length] != 0.0) {
            const double before = state.x[Length];
            state.x[Length] = std::abs(before * 0.5) < 1e-3 ? 0.0 : before * 0.5;
            state.step[Length] = state.x[Length] - before;
        }
        state.predictedChange = predicted;
        state.why = state.active == None ? (state.pushHeld ? "settling" : std::abs(state.error) > 1e-9 ? "no lever moves CD" : "on target") : "";

        // the last-resort tremolo boost, on the counted CD
        const bool windowKnown = in.b.has_value() && in.n.has_value() && in.t.has_value() && state.windowCd > 0.0;
        const bool underBand = windowKnown && state.windowCd < in.target / std::sqrt(2.0);
        const bool overBand = windowKnown && state.windowCd > in.target * std::sqrt(2.0);
        if (state.cutCooldown > 0)
            --state.cutCooldown;
        if (underBand && ! boostRamp.load())
            state.predOverUpdates = 0; // the predicted cut waits for the counted CD to reach the band (v2 / v3)
        const bool settling = in.musicCs.has_value() && state.settleUntilCs.has_value() && *in.musicCs < *state.settleUntilCs;
        const auto settleFromNow = [&] {
            if (in.musicCs.has_value() && settleCs.load() > 0)
                state.settleUntilCs = *in.musicCs + settleCs.load();
        };
        if (! in.tremoloAvailable || in.target < kBoostMinTarget || ! windowKnown) {
            state.stuckUpdates = state.overUpdates = state.boosts = state.predOverUpdates = 0;
            state.thetaFloor = 0.0;
            state.settleUntilCs.reset();
        } else if (boostRamp.load()) {
            // the slow ramp (v4): see kRampStep
            const bool predOver = state.measured > in.target * std::sqrt(2.0);
            state.predOverUpdates = predOver ? state.predOverUpdates + 1 : 0;
            // stuck: the counted CD under the band, the prediction not over it (more tremolo is not on its way), and
            // the last move heard (outside its settle time)
            state.stuckUpdates = underBand && ! predOver && ! settling ? state.stuckUpdates + 1 : 0;
            if (! underBand)
                state.thetaFloor = 0.0; // reached the band: theta is the step's again
            const int cutAfter = cutAfterUpdates.load();
            const bool farOver = overBand && state.windowCd > in.target * cutNowRatio.load();
            const bool firstRamp = state.boosts == 0;
            if (state.x[Tremolo] > 0.0 && state.cutCooldown == 0 && (state.predOverUpdates >= cutAfter || farOver)) {
                const double before = state.x[Tremolo];
                state.x[Tremolo] = std::max(0.0, before - kRampCut);
                state.step[Tremolo] += state.x[Tremolo] - before;
                state.active = Tremolo;
                state.predOverUpdates = state.stuckUpdates = 0;
                state.cutCooldown = cutAfter;
                state.thetaFloor = 0.0;
                settleFromNow();
                state.why = "tremolo cut (over the band)";
            } else if (state.stuckUpdates >= (firstRamp ? kBoostAfterUpdates : 1)) {
                const double before = state.x[Tremolo];
                double to = before + kRampStep;
                if (firstRamp && in.tremoloCurve.has_value()) {
                    // the first step skips the curve's dead zone: to where the OT's tremolo share starts (kRampStartShare)
                    for (int i = kCurveZero; i < kCurveN; ++i)
                        if ((*in.tremoloCurve)[static_cast<size_t>(i)] >= kRampStartShare) {
                            to = std::max(to, before + curveDelta(i));
                            break;
                        }
                }
                to = std::min({kMax[Tremolo], boostMaxTheta.load(), std::max(to, before)});
                state.stuckUpdates = 0;
                if (to > before + 1e-9) {
                    ++state.boosts;
                    state.thetaFloor = to;
                    state.x[Tremolo] = to;
                    state.step[Tremolo] += to - before;
                    state.active = Tremolo;
                    settleFromNow();
                    state.why = firstRamp ? "tremolo ramp (stuck under the band)" : "tremolo ramp again (still under)";
                }
            }
            if (! underBand && ! predOver)
                state.boosts = 0; // in the band: a later stuck stretch starts with the first step again
        } else if (settling || ! underBand) {
            // over / in the band, or the last boost / cut not heard yet (the counted CD is not judged then; its
            // counts start afresh after it)
            state.stuckUpdates = 0;
            if (! underBand) {
                state.boosts = 0;
                state.thetaFloor = 0.0; // reached the band: theta is the step's again
            }
            const int cutAfter = cutAfterUpdates.load();
            const bool predicted = cutOnPredicted.load();
            const bool predOver = predicted && ! underBand && state.measured > in.target * std::sqrt(2.0);
            state.predOverUpdates = predOver ? state.predOverUpdates + 1 : 0;
            bool cut = false;
            if (settling) {
                state.overUpdates = 0;
                cut = predOver && state.predOverUpdates >= cutAfter && state.cutCooldown == 0;
            } else {
                const bool farOver = state.windowCd > in.target * cutNowRatio.load() && state.cutCooldown == 0;
                state.overUpdates = overBand ? state.overUpdates + 1 : 0;
                const bool countedCut = ! predicted && overBand && state.overUpdates >= cutAfter;
                const bool predictedCut = predOver && state.predOverUpdates >= cutAfter && state.cutCooldown == 0;
                cut = countedCut || predictedCut || (overBand && farOver);
            }
            if (cut && state.x[Tremolo] > 0.0) {
                const double before = state.x[Tremolo];
                state.x[Tremolo] = 0.5 * before;
                state.step[Tremolo] += state.x[Tremolo] - before;
                state.active = Tremolo;
                state.overUpdates = state.predOverUpdates = 0;
                state.cutCooldown = cutAfter;
                state.thetaFloor = 0.0;
                settleFromNow();
                state.why = "tremolo cut (over the band)";
            }
        } else if (++state.stuckUpdates >= kBoostAfterUpdates) {
            state.overUpdates = 0;
            const double before = state.x[Tremolo];
            double boosted = before + kBoostStep;
            if (boostSized.load() && haveT) {
                // sized (Joel, Nov 30 2026): the theta whose predicted change in T closes the counted gap,
                // log2(target / counted), on the tremolo curve (its reach, +6, if the gap is wider); at least
                // kBoostMinJump so a flat curve still moves
                const double gap = std::log2(in.target / std::max(state.windowCd, 0.1));
                const double t0 = logT(kCurveZero, kCurveZero);
                int iTo = kCurveN - 1;
                for (int i = kCurveZero; i < kCurveN; ++i)
                    if (logT(i, kCurveZero) - t0 >= gap) {
                        iTo = i;
                        break;
                    }
                boosted = before + std::max(kBoostMinJump, curveDelta(iTo));
            } else if (state.boosts == 0) {
                // the first: where the OT's curve gives a real tremolo share (its reach, +6, if none does), at least kBoostFirstTheta
                double fromCurve = before + curveDelta(kCurveN - 1);
                if (in.tremoloCurve.has_value())
                    for (int i = kCurveZero; i < kCurveN; ++i)
                        if ((*in.tremoloCurve)[static_cast<size_t>(i)] >= kBoostShare) {
                            fromCurve = before + curveDelta(i);
                            break;
                        }
                boosted = std::max(kBoostFirstTheta, fromCurve);
            }
            boosted = std::min({kMax[Tremolo], boostMaxTheta.load(), std::max(boosted, before)});
            ++state.boosts;
            state.thetaFloor = boosted;
            state.stuckUpdates = 0;
            if (boosted > before + 1e-9) {
                state.x[Tremolo] = boosted;
                state.step[Tremolo] += boosted - before;
                state.active = Tremolo;
                settleFromNow();
                state.why = state.boosts == 1 ? "tremolo boost (stuck under the band)" : "tremolo boost again (still under)";
            }
        }
        if (state.thetaFloor > state.x[Tremolo]) { // the boost holds while the counted CD is still under the band
            state.step[Tremolo] += state.thetaFloor - state.x[Tremolo];
            state.x[Tremolo] = state.thetaFloor;
        }
        return state;
    }

    [[nodiscard]] auto current() const -> const State & { return state; }
    auto reset() -> void { *this = CdController{}; }

private:
    auto hold(const char *why) -> const State & {
        state.why = why;
        return state;
    }

    State state;
    CurvePool poolSize, poolSame, poolDur, poolTremolo;
};

/**
 * Iteration 6 (Nov 27 2026): gamma for OD as a log-gap tilt read off the model's own response curve. At each onset draw
 * the engine adds -gamma x log2(gap / target gap) to every new onset (odds x gap^-gamma, scale-free: the kernel of
 * TdOnsetBias is quartic and nearly flat below the target gap, where it barely moved a model that wanted 18 cs gaps
 * at a 25 cs target), then evaluates E[gap | new onset] for the offsets curveDelta(i). OD = 200 / E[gap].
 */
class OdController {
public:
    static constexpr double kMinGamma = -8.0, kMaxGamma = 8.0;
    static constexpr double kLambda = 0.5, kDeadZone = 0.2, kMaxError = 2.0; // iteration 7: lambda 0.7 -> 0.5
    static constexpr double kRhoAlpha = 0.3, kRhoMin = 0.3, kRhoMax = 3.0, kRhoMinPredicted = 0.1;
    static constexpr int kMinDraws = 2;
    /** Iteration 7: a step's share grows with the draws behind the curve, draws / (draws + kConfidenceDraws). */
    static constexpr double kConfidenceDraws = 6.0;

    struct Input {
        int32_t target = 0;                 // OD*; <= 0: off
        std::optional<double> measured;     // the window's OD
        std::optional<Curve> gapCurve;      // E[gap | new onset] (cs) over the offsets
        int draws = 0;
        bool clockRunning = true;
    };
    struct State {
        double gamma = 0.0;
        double target = 0.0;
        double predicted = 0.0; // the model's OD at the current gamma (200 / E[gap])
        double measured = 0.0;
        double error = 0.0;
        double step = 0.0;
        double expected = 0.0;  // the step's predicted change of log2 OD
        double observed = 0.0;
        double rho = 1.0;
        std::string why = "off";
    };

    auto tick(const Input &in) -> const State & {
        state.step = state.expected = state.observed = 0.0;
        state.target = in.target;
        state.measured = in.measured.value_or(0.0);
        if (in.target <= 0) {
            state.why = "off";
            last = 0.0;
            return state;
        }
        if (! in.clockRunning) {
            state.why = "clock stopped";
            last = 0.0;
            return state;
        }
        if (! in.gapCurve.has_value() || in.draws < kMinDraws) {
            state.why = "not drawing";
            last = 0.0;
            return state;
        }
        const auto odAt = [&](int i) { return 200.0 / std::max((*in.gapCurve)[static_cast<size_t>(i)], 1.0); };
        const double od0 = odAt(kCurveZero);
        state.predicted = od0;
        if (last > 0.0) {
            state.observed = std::log2(od0 / last);
            if (std::abs(lastExpected) >= kRhoMinPredicted && state.observed * lastExpected > 0.0) {
                const double r = std::clamp(state.observed / lastExpected, kRhoMin, kRhoMax);
                state.rho = std::exp((1.0 - kRhoAlpha) * std::log(state.rho) + kRhoAlpha * std::log(r));
            }
        }
        last = od0;
        lastExpected = 0.0;
        // iteration 7: the geometric mean of the model's prediction (noisy at few draws) and the window (late)
        const double odBlend = in.measured.has_value() && *in.measured > 0.0 ? std::sqrt(od0 * *in.measured) : od0;
        state.error = std::clamp(std::log2(in.target / odBlend), -kMaxError, kMaxError);
        if (std::abs(state.error) < kDeadZone) {
            state.why = "dead zone";
            return state;
        }
        const double confidence = in.draws / (in.draws + kConfidenceDraws);
        const double want = kLambda * confidence * state.error / state.rho;
        int best = kCurveZero;
        double bestDiff = std::abs(want);
        for (int i = 0; i < kCurveN; ++i) {
            const double d = curveDelta(i);
            if (state.gamma + d < kMinGamma - 1e-9 || state.gamma + d > kMaxGamma + 1e-9)
                continue;
            const double diff = std::abs(std::log2(odAt(i) / od0) - want);
            if (diff < bestDiff - 1e-6 || (std::abs(diff - bestDiff) <= 1e-6 && std::abs(d) < std::abs(curveDelta(best)))) {
                best = i;
                bestDiff = diff;
            }
        }
        state.step = curveDelta(best);
        state.gamma += state.step;
        state.expected = std::log2(odAt(best) / od0);
        lastExpected = state.expected;
        state.why = best == kCurveZero ? "no effect predicted" : "";
        return state;
    }

    [[nodiscard]] auto current() const -> const State & { return state; }
    auto reset() -> void { *this = OdController{}; }

private:
    State state;
    double last = 0.0;
    double lastExpected = 0.0;
};


// ------------------------------------------------------------------------------------------------ OD v2
/*
 * OD v2 (Nov 27 2026, specified with Joel). OD is in onsets per SECOND.
 *  - Measured over the reduction's drawn onsets (distinct onset times, so stacked items count once): of those in
 *    the 3 s ending at the newest drawn onset, the last (at most) 10; OD = (n - 1) / (last - first), in s. A reading
 *    needs at least 5 onsets.
 *  - Default since Nov 27 2026 (odOldMeasure, Joel): gamma measured and updated as the iteration-3 kernel did, the
 *    distinct onsets in the 3 s ending at the newest drawn onset over 3 s, every 2 s; what follows on the cadence and
 *    the evidence is the "v2fresh" alternative (CD keeps the 5-onset cadence either way).
 *  - Updated every 5 new drawn onsets (both models together), or after 2 s of wall clock with fewer. Each update is
 *    measured on the onsets drawn since gamma last changed (Joel, Nov 27 2026: the RT draws in bursts, and four updates
 *    in 0.5 s on the same window each stepped on evidence from before the step); with fewer than 5 such onsets (the
 *    2 s fallback), on the 3 s window, which reads a too-sparse stretch as n / 3 s.
 *  - gamma as before (the kernel, one gamma per model; option B's damped step on the estimated sensitivity), on the
 *    real gap over the target gap g* = 100 / OD* cs. At the target gamma holds.
 *  - Runaway guard: OD beyond 4x (or under 1/4x) the target over 2 s of drawn music without a break: the next 10 new
 *    onsets may only be drawn at gaps in [g* / 2, 2 g*] (stacking onto an onset stays allowed); gamma (and rho) frozen.
 */
inline constexpr int kOdUpdateOnsets = 5;
inline constexpr double kOdUpdateFallbackMs = 2000.0;
inline constexpr int kOdMinOnsets = 5;
inline constexpr int kOdMaxOnsets = 10;
inline constexpr int32_t kOdWindowCs = 300;

[[nodiscard]] inline auto targetGapCs(double odPerSecond) -> double { return odPerSecond > 0.0 ? 100.0 / odPerSecond : 0.0; }

struct OdReading {
    double od = 0.0;     // onsets per second
    int n = 0;           // the onsets it is over
    bool sparse = false; // fewer than kOdMinOnsets in a full window: n / 3 s (at most 4 / 3 per second)
};
/**
 * OD from distinct drawn onsets in ascending order (the newest last). With fewer than 5 onsets in the 3 s, the
 * reading is n / 3 s (Joel, Nov 27 2026: too sparse must still read as too sparse, so gamma can push up), but only
 * once the drawn music reaches back past the window's start: before that (the start of a continuation) no reading.
 */
[[nodiscard]] inline auto measureOd(const std::vector<int32_t> &onsets) -> std::optional<OdReading> {
    if (onsets.empty())
        return std::nullopt;
    const int32_t newest = onsets.back();
    std::vector<int32_t> w;
    int inWindow = 0;
    bool full = false; // an onset at or before the window's start: the window is all drawn music
    for (auto it = onsets.rbegin(); it != onsets.rend(); ++it) {
        if (*it <= newest - kOdWindowCs) {
            full = true;
            break;
        }
        ++inWindow;
        if (static_cast<int>(w.size()) < kOdMaxOnsets)
            w.push_back(*it);
    }
    if (inWindow < kOdMinOnsets) {
        if (! full)
            return std::nullopt;
        return OdReading{static_cast<double>(inWindow) * 100.0 / kOdWindowCs, inWindow, true};
    }
    const int32_t span = w.front() - w.back(); // newest - oldest
    if (span <= 0)
        return std::nullopt;
    return OdReading{(static_cast<double>(w.size()) - 1.0) * 100.0 / span, static_cast<int>(w.size()), false};
}

/** The runaway guard's state, stepped at every new drawn onset. */
class OdGuard {
public:
    /**
     * Trips above kRunaway x the target, or under 1 / kStarved x. Dec 6 2026 (Joel): kRunaway 4 -> 2. With v1.6's
     * model 1 on Solemn (OD 2) the kernel gamma sat at its floor with no effect (the kernel is flat at the model's
     * 12 cs gaps) and OD stayed at 5-7 / s, under the old 8 / s trip, for the whole preset.
     */
    static constexpr double kRunaway = 2.0, kStarved = 4.0;
    static constexpr int32_t kHoldCs = 200;
    static constexpr int kGuardOnsets = 10;
    static constexpr double kLoGaps = 0.5, kHiGaps = 2.0;

    /** A new onset was drawn (with the reading after it, if any). Returns true when the guard trips at it. */
    auto onOnset(int32_t onsetCs, std::optional<double> od, double target) -> bool {
        if (left > 0) {
            --left; // drawn under the guard
            side = 0;
            return false;
        }
        const int now = ! od.has_value() || target <= 0.0 ? 0 : *od > kRunaway * target ? 1 : *od < target / kStarved ? -1 : 0;
        if (now == 0) {
            side = 0;
            return false;
        }
        if (now != side) {
            side = now;
            sinceCs = onsetCs;
            return false;
        }
        if (onsetCs - sinceCs >= kHoldCs) {
            left = kGuardOnsets;
            tripSide = side;
            side = 0;
            return true;
        }
        return false;
    }
    [[nodiscard]] auto active() const -> bool { return left > 0; }
    [[nodiscard]] auto onsetsLeft() const -> int { return left; }
    [[nodiscard]] auto lastSide() const -> int { return tripSide; }
    auto reset() -> void { *this = OdGuard{}; }

private:
    int left = 0;
    int side = 0;
    int tripSide = 0;
    int32_t sinceCs = 0;
};

/** The guard's gap range for the engines: [lo, hi] cs, or {0, 0} when off. */
inline std::atomic<int32_t> guardGapLoCs{0}, guardGapHiCs{0};

/** gamma for one model (OD v2): option B's update on OD in onsets per second. */
class OdGammaController {
public:
    static constexpr double kLambda = 0.5, kMaxStep = 1.5, kMinSlope = 0.2, kMaxError = 2.0;
    /**
     * Nov 27 2026 (Joel): the floor -6 -> -3. Negative gamma's bonus grows until 4 target gaps; at -6 that is ~8 logits
     * toward the longest gap allowed (OD / 4), and over 45 runs the time at gamma <= -4.5 was in band a third of the
     * time: it was reached by windup (steps on a window that had not caught up), not because the target needed it.
     */
    static constexpr double kMinGamma = -3.0, kMaxGamma = 20.0;
    /**
     * Nov 27 2026 (Joel): after a step, wait until a full window of music has been drawn at the new gamma (the window
     * still holds onsets drawn at the old one: stepping on it wound gamma up to the floor); and an error on the same
     * side twice running, at least kPersistentError, is acted on inside the dead zone (it is not counting noise).
     */
    static constexpr int32_t kSettleCs = kOdWindowCs;
    static constexpr double kPersistentError = 0.25;
    static constexpr double kRhoAlpha = 0.3, kRhoMin = 0.1, kRhoMax = 10.0, kRhoMinPredicted = 0.1;
    static constexpr double kSmoothing = 0.3;
    /**
     * Bracketing (Nov 27 2026): OD rises with gamma, so a gamma that read too dense is an upper bound on the target
     * gamma and one that read too sparse a lower bound. With both, the next gamma is their midpoint (bisection), not a
     * step: the model's response is switch-like under truncation (dense at -4.5, then sparse at -6), and steps of 1.5
     * overshot into sparse, then crept back 1.5 per update. The bracket follows the music: a bound is confirmed only
     * by a reading on its own side, and one unconfirmed for kBracketCs of drawn music (two windows) is forgotten (by
     * updates, a sparse stretch updating every 2 s kept a stale one for 16 s); one the other side contradicts (too
     * dense at or below the sparse bound, or the reverse) is dropped. A real cliff in the response gets readings on
     * both sides and keeps its bracket; a stale bound gets none.
     */
    static constexpr int32_t kBracketCs = 2 * kOdWindowCs;

    struct Input {
        double target = 0.0;                 // OD*, onsets per second; <= 0: off
        std::optional<OdReading> reading;
        std::optional<double> sensitivity;   // d log2 OD / d gamma, mean over the draws since the last update
        bool clockRunning = true;
        bool waiting = false;
        bool guard = false;
        int32_t frontierCs = 0;              // the newest drawn onset (music time), for the bracket's age
    };
    struct State {
        double gamma = 0.0, target = 0.0, measured = 0.0, error = 0.0, step = 0.0;
        double sensitivity = 0.0, slope = 0.0, rho = 1.0, predicted = 0.0, observed = 0.0;
        int n = 0;
        std::optional<double> denseAt, sparseAt; // the bracket: gamma read too dense / too sparse
        std::string why = "off";
    };

    /**
     * The warm start for a new target: log2(OD* / 2), 0 at OD* <= 2 (the per-2 s warm start log2(level / 4) of
     * Nov 25 2026 in onsets per second). [model-specific: calibrated offline on model 1]
     */
    [[nodiscard]] static auto startGamma(double target) -> double { return target > 2.0 ? std::log2(target / 2.0) : 0.0; }

    auto tick(const Input &in) -> const State & {
        state.step = state.predicted = state.observed = 0.0;
        if (in.target != state.target) {
            state.target = in.target;
            state.gamma = in.target > 0.0 ? startGamma(in.target) : 0.0;
            lastMeasured = lastPredicted = 0.0;
            state.denseAt.reset();
            state.sparseAt.reset();
            lastStepCs = INT32_MIN;
            lastSign = 0;
        }
        state.measured = in.reading.has_value() ? in.reading->od : 0.0;
        state.n = in.reading.has_value() ? in.reading->n : 0;
        if (in.sensitivity.has_value())
            state.sensitivity = haveS ? (1.0 - kSmoothing) * state.sensitivity + kSmoothing * *in.sensitivity : *in.sensitivity;
        haveS = haveS || in.sensitivity.has_value();
        const auto hold = [&](const char *why) -> const State & {
            state.why = why;
            lastMeasured = lastPredicted = 0.0; // nothing to learn across a pause or the guard
            return state;
        };
        if (in.target <= 0.0)
            return hold("off");
        if (! in.clockRunning)
            return hold("clock stopped");
        if (in.guard)
            return hold("guard");
        if (in.waiting)
            return hold("waiting");
        if (! in.sensitivity.has_value())
            return hold("not drawing");
        if (! in.reading.has_value())
            return hold("no reading");
        if (lastStepCs != INT32_MIN && in.frontierCs - lastStepCs < kSettleCs) {
            state.why = "settling"; // the window still holds onsets drawn before the last step
            return state;
        }
        const double measured = in.reading->od;
        state.observed = lastMeasured > 0.0 ? std::log2(measured / lastMeasured) : 0.0;
        if (std::abs(lastPredicted) >= kRhoMinPredicted && lastMeasured > 0.0 && state.observed * lastPredicted > 0.0) {
            const double r = std::clamp(state.observed / lastPredicted, kRhoMin, kRhoMax);
            state.rho = std::exp((1.0 - kRhoAlpha) * std::log(state.rho) + kRhoAlpha * std::log(r));
        }
        lastMeasured = measured;
        lastPredicted = 0.0;
        state.error = std::clamp(std::log2(in.target / measured), -kMaxError, kMaxError);
        state.slope = std::max(state.rho * state.sensitivity, kMinSlope);
        // the reading's noise: the mean of n - 1 gaps (a sparse reading is a bound, not a mean: no dead zone); an
        // error on the same side as the last reading, at least kPersistentError, is not noise
        const int sign = state.error < 0.0 ? -1 : 1;
        const bool persistent = sign == lastSign && std::abs(state.error) >= kPersistentError;
        lastSign = sign;
        if (! in.reading->sparse && ! persistent && std::abs(state.error) < 1.0 / std::sqrt(std::max(1, state.n - 1))) {
            state.why = "dead zone";
            return state;
        }
        // the bracket: this gamma read too dense (an upper bound) or too sparse (a lower bound)
        if (state.denseAt.has_value() && in.frontierCs - denseSetCs > kBracketCs)
            state.denseAt.reset();
        if (state.sparseAt.has_value() && in.frontierCs - sparseSetCs > kBracketCs)
            state.sparseAt.reset();
        if (state.error < 0.0) {
            if (! state.denseAt.has_value() || state.gamma < *state.denseAt)
                state.denseAt = state.gamma;
            denseSetCs = in.frontierCs;
            if (state.sparseAt.has_value() && *state.sparseAt >= state.gamma)
                state.sparseAt.reset(); // contradicted: the music changed
        } else {
            if (! state.sparseAt.has_value() || state.gamma > *state.sparseAt)
                state.sparseAt = state.gamma;
            sparseSetCs = in.frontierCs;
            if (state.denseAt.has_value() && *state.denseAt <= state.gamma)
                state.denseAt.reset();
        }
        if ((state.gamma >= kMaxGamma && state.error > 0) || (state.gamma <= kMinGamma && state.error < 0)) {
            state.why = "at limit";
            return state;
        }
        double next = 0.0;
        if (state.denseAt.has_value() && state.sparseAt.has_value()) {
            next = 0.5 * (*state.denseAt + *state.sparseAt); // bisection
            state.why = "bracket";
        } else {
            next = std::clamp(state.gamma + std::clamp(kLambda * state.error / state.slope, -kMaxStep, kMaxStep),
                              kMinGamma, kMaxGamma);
            state.why = "";
        }
        state.step = next - state.gamma;
        state.predicted = state.slope * state.step;
        lastPredicted = state.predicted;
        state.gamma = next;
        if (std::abs(state.step) > 1e-9)
            lastStepCs = in.frontierCs;
        return state;
    }
    [[nodiscard]] auto current() const -> const State & { return state; }
    auto reset() -> void { *this = OdGammaController{}; }

private:
    State state;
    bool haveS = false;
    double lastMeasured = 0.0, lastPredicted = 0.0;
    int32_t denseSetCs = 0, sparseSetCs = 0;
    int32_t lastStepCs = INT32_MIN;
    int lastSign = 0;
};

} // namespace DensitySplit
