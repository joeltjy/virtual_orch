#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

#include "VirtualOrch/TemporalDensity.h"

/**
 * Dynamic LogitTD: steers one reduction model's LogitTD strength gamma so the orchestra's
 * measured temporal density follows the TD chosen on the Launchpad. One controller per model
 * (Hybrid: v1 and W), each updated only while its model draws.
 *
 * Every tick (kTickMs):
 *   e     = clamp(log2(target / measured), -kMaxError, kMaxError)       (TD steps)
 *   gamma = gamma + clamp(K e, -kMaxStep, kMaxStepUp),   or, far over the target (e <= -1),
 *   gamma = gamma - min(kMaxStepFar, max(-K e, kFarGain m |e|)),   and far under it (e >= 1)
 *   gamma = gamma + min(kMaxStepUp, max(K e, kFarGain m e)),
 *            K = (kTickMs / kTauMs) / max(S, kMinSensitivity) x N / (N + kNoiseN) x m
 *
 *  - measured: the orchestra's notes in the 3 s ending at its newest generated note, in TD units
 *    (events per 2 s, every note one event, a chord its notes, Nov 26 2026; at least one counted, so silence is a
 *    finite error).
 *  - S: the model's sensitivity d log2(density) / d gamma, the mean over its onset draws in the
 *    tick (TdOnsetBias::sensitivity), smoothed.
 *  - N = 1.5 x target: the onsets expected in 3 s at the target. Counting noise is about 1 / sqrt(N),
 *    so K shrinks by N / (N + 4) and errors below 1 / sqrt(N) (the dead zone) leave gamma alone.
 *  - m: every kCheckTicks updates, halved if the error changed sign at any update since the
 *    last check (overshoot), x 1.5 (up to kMaxM) if it kept its sign and shrank by less than a
 *    quarter (too slow).
 *  - gamma stays in [kMinGamma, kMaxGamma] and does not integrate further into a limit.
 *  - Frozen (gamma kept, not updated) at TD AUTO, while the clock is stopped, while the model
 *    waits (W2/W3 WAIT), and in a tick in which it drew nothing. A new target resets m.
 *  - A new TD level starts from startGamma(level) (warm start), not from wherever gamma was.
 *  - reset() on a stream restart: back to startGamma(target). A pedal press only softReset()s: a NEGATIVE gamma
 *    learnt before is dropped (frozen, it would otherwise stay until the model draws enough to undo it), a positive
 *    one is kept. Until Nov 25 2026 every pedal press reset gamma to 0, and with the pianist pedalling every 2-5 s
 *    the controller never got past ~5 (TD stayed ~4 at TD 16 / 32 / 64).
 */
class TdController {
public:
    /**
     * gamma changes at most once per tick. At 250 ms it moved 4 times within one 3 s
     * measurement window, each time reading mostly notes drawn with an older gamma, and ran
     * from +1.5 to -3 in 0.8 s (Nov 23 2026). 2 s lets most of the window reflect the last step.
     */
    static constexpr double kTickMs = 2000.0;
    static constexpr double kTauMs = 20000.0; // gain per update kTickMs / kTauMs = 0.1, as before
    /** The largest DECREASE of gamma in one update (thinning out stays slow: the Nov 23 burst, below). */
    static constexpr double kMaxStep = 0.25;
    /**
     * Far over the target (measured at least 2x the target, error <= kFarError), gamma drops faster (Nov 26 2026):
     * by at least kFarGain x |error| and up to kMaxStepFar per update. At 0.25 per 2 s a model that fell into a
     * repeated 13 cs chord at TD 2 (measured 16) took 10 s to get gamma to -1.3 (sample viewer, Solemn).
     * The mirror far UNDER the target (error >= 1): gamma rises by at least kFarGain x error. With the stronger
     * negative gamma (TdOnsetBias::kernelFor) a burst was pulled back, then the model sat near silent for 5-8 s
     * while gamma crept up from -2 by ~0.03 an update.
     */
    static constexpr double kFarError = -1.0;
    /**
     * Tremolo first (Nov 26 2026): when the orchestra falls far UNDER the target (measured at most half of it,
     * error >= kTremoloFirstError) after not being so, gamma is held for kTremoloFirstMs (one update) so the OT's
     * tremolo bonus (TremoloBiasController, which rises whenever the measured TD is below the target) acts
     * first; then gamma moves as usual. Only above TD 4, where the tremolo bonus works. Logged as why
     * "tremolo first".
     */
    static constexpr double kTremoloFirstError = 1.0;
    static constexpr double kTremoloFirstMs = 2000.0;
    static constexpr double kFarGain = 0.5;
    static constexpr double kMaxStepFar = 1.0;
    /**
     * The largest INCREASE of gamma in one update. At 0.25 per 2 s, TD 16 (gamma ~2-5 for model 1 in the Nov 25 2026
     * sweep) took 16-40 s of uninterrupted drawing; the pedal reset it every few seconds.
     */
    static constexpr double kMaxStepUp = 1.0;
    /**
     * Warm start: startGamma(level) = kStartGammaPerStep x log2(level / 4), 0 at TD <= 4. Offline (Nov 25 2026, model 1
     * continuing its own orchestration with a fixed gamma): TD 16 gamma 2 -> 25, TD 64 gamma 2 -> 39 onsets per 2 s;
     * model 1 live (sparser context) needs more, so 1 per TD step above 4 is a cautious start the controller refines.
     */
    static constexpr double kStartGammaPerStep = 1.0;
    [[nodiscard]] static auto startGamma(int32_t target) -> double {
        return target > 4 ? kStartGammaPerStep * std::log2(static_cast<double>(target) / 4.0) : 0.0;
    }
    /** A low sensitivity estimate (as in a dense burst) must not inflate K: S is taken as at least this. */
    static constexpr double kMinSensitivity = 0.2;
    static constexpr double kNoiseN = 4.0;
    static constexpr double kMaxError = 2.0;
    /**
     * Negative gamma thins a busy model out by favouring longer gaps. Below about -2 one dense
     * burst drove v1 to onsets 40-80 s ahead (Nov 23 2026), and the controller, frozen while
     * nothing is drawn, took minutes to come back.
     */
    static constexpr double kMinGamma = -2.0;
    static constexpr double kMaxGamma = 20.0;
    static constexpr int kCheckTicks = static_cast<int>(kTauMs / kTickMs);
    static constexpr double kMaxM = 2.0;
    static constexpr double kMinM = 0.125;
    static constexpr double kSmoothing = 0.3; // weight of a new tick's sensitivity
    static constexpr int32_t kWindowCs = 300;  // measured over 3 s
    /** The floor of the measured density: one onset in the window, in TD units. */
    static constexpr double kMinMeasured = 200.0 / kWindowCs;

    struct Input {
        int32_t target = TemporalDensity::kAuto; // the Launchpad's TD
        std::optional<double> measured;          // TD units; empty = no notes in the window
        std::optional<double> sensitivity;       // this tick's mean S; empty = the model drew nothing
        bool clockRunning = true;
        bool waiting = false;
    };

    struct State {
        int32_t target = TemporalDensity::kAuto;
        double measured = 0.0;
        double error = 0.0;
        double gamma = 0.0;
        double k = 0.0;           // the K of the last update (0 while frozen)
        double sensitivity = 0.0; // smoothed S
        double m = 1.0;
        bool frozen = true;
        std::string why = "TD AUTO"; // why it is frozen, or "dead zone" / "at limit" / ""
        // option B (estimated slope): the learnt correction rho and the slope rho x S the last step used
        double rho = 1.0;
        double slope = 0.0;
        double predicted = 0.0; // the step's predicted change of log2(TD)
        double observed = 0.0;  // the last update's observed change of log2(TD)
    };

    /**
     * Option B (Nov 26 2026, Joel): TD = f(gamma) is an unknown, changing function; instead of a fixed gain on the
     * model's predicted slope S, learn how far off S is. Every update compares the change of log2(measured TD)
     * since the last one with what the last step predicted (slope x step) and keeps
     *   rho = exp((1 - kRhoAlpha) ln rho + kRhoAlpha ln clamp(observed / predicted, kRhoMin, kRhoMax))
     * (only when the step predicted at least kRhoMinPredicted and the signs agree: otherwise noise), then takes a
     * damped Newton step on the estimated slope rho x S:
     *   step = clamp(kLambda x error / max(rho x S, kMinSensitivity), +/- kMaxStepEstimated)
     * The dead zone, the tremolo-first holds, the warm start and the gamma limits stay; the fixed gain, the
     * overshoot rule (m) and the far-off rules are not used.
     */
    static inline std::atomic<bool> estimatedSlope{false}; // off here (tests, replay); the app (MainComponent) and sample_render turn it on
    static constexpr double kLambda = 0.5;
    static constexpr double kRhoAlpha = 0.3;
    static constexpr double kRhoMin = 0.1;
    static constexpr double kRhoMax = 10.0;
    static constexpr double kRhoMinPredicted = 0.1;
    static constexpr double kMaxStepEstimated = 1.5;

    /** The density measured from a count of events (notes) in the window, in events per 2 s. */
    [[nodiscard]] static auto measure(int onsetsInWindow) -> double {
        return static_cast<double>(onsetsInWindow) * 200.0 / static_cast<double>(kWindowCs);
    }

    auto tick(const Input &in) -> const State & {
        if (in.target != state.target) {
            // a new TD level (not a return from AUTO to the same level) starts from its warm-start gamma
            if (in.target != TemporalDensity::kAuto && in.target >= 1 && in.target != lastLevel) {
                state.gamma = startGamma(in.target);
                lastLevel = in.target;
            }
            state.m = 1.0;
            checkCount = 0;
            lastCheckError.reset();
            lastUpdateError.reset();
            signChanged = false;
            wasFarUnder = false;
            tremoloFirstTicks = 0;
        }
        state.target = in.target;
        state.measured = in.measured.value_or(0.0);
        if (in.sensitivity.has_value())
            state.sensitivity = haveSensitivity ? (1.0 - kSmoothing) * state.sensitivity + kSmoothing * *in.sensitivity
                                                : *in.sensitivity;
        haveSensitivity = haveSensitivity || in.sensitivity.has_value();
        state.k = 0.0;
        const auto freeze = [&](const char *why) -> const State & {
            state.frozen = true;
            state.why = why;
            lastPredicted = 0.0; // nothing to learn from the next reading
            return state;
        };
        if (in.target == TemporalDensity::kAuto || in.target < 1)
            return freeze("TD AUTO");
        const double target = static_cast<double>(in.target);
        state.error = std::clamp(std::log2(target / std::max(state.measured, kMinMeasured)), -kMaxError, kMaxError);
        if (! in.clockRunning)
            return freeze("clock stopped");
        if (in.waiting)
            return freeze("waiting");
        if (! in.sensitivity.has_value())
            return freeze("not drawing");
        const bool farUnder = in.target > 4 && state.error >= kTremoloFirstError;
        if (farUnder && ! wasFarUnder)
            tremoloFirstTicks = farUnderHoldTicks;
        wasFarUnder = farUnder;
        if (tremoloFirstTicks > 0) {
            // the first held update lets the tremolo bonus act; further ones (v1.4: 2) the size bias
            const bool first = tremoloFirstTicks == farUnderHoldTicks;
            --tremoloFirstTicks;
            return freeze(first ? "tremolo first" : "size first");
        }
        state.frozen = false;

        const double n = 1.5 * target;
        if (estimatedSlope.load(std::memory_order_relaxed))
            return tickEstimated(n);
        if (std::abs(state.error) < 1.0 / std::sqrt(n)) {
            state.why = "dead zone";
            return state;
        }
        state.k = (kTickMs / kTauMs) / std::max(state.sensitivity, kMinSensitivity) * n / (n + kNoiseN) * state.m;
        double step = std::clamp(state.k * state.error, -kMaxStep, kMaxStepUp);
        // far from the target: at least kFarGain x |e|, scaled by m like K, so the overshoot rule can still damp it
        if (state.error <= kFarError)
            step = -std::min(kMaxStepFar, std::max(-state.k * state.error, kFarGain * state.m * -state.error));
        else if (state.error >= -kFarError) // far under (measured at most half the target): the mirror, up to kMaxStepUp
            step = std::min(kMaxStepUp, std::max(state.k * state.error, kFarGain * state.m * state.error));
        const double next = state.gamma + step;
        if ((state.gamma >= kMaxGamma && state.error > 0) || (state.gamma <= minGamma && state.error < 0)) {
            state.why = "at limit"; // no further into the limit
        } else {
            state.gamma = std::clamp(next, minGamma, kMaxGamma);
            state.why = "";
        }

        if (lastUpdateError.has_value() && (state.error > 0) != (*lastUpdateError > 0))
            signChanged = true;
        lastUpdateError = state.error;
        if (++checkCount >= kCheckTicks) {
            checkCount = 0;
            if (lastCheckError.has_value()) {
                if (signChanged)
                    state.m = std::max(kMinM, state.m * 0.5);
                else if (std::abs(state.error) > 0.75 * std::abs(*lastCheckError))
                    state.m = std::min(kMaxM, state.m * 1.5);
            }
            lastCheckError = state.error;
            signChanged = false;
        }
        return state;
    }

    [[nodiscard]] auto current() const -> const State & { return state; }

    /** Option B's update (after the freezes and the holds): learn rho, then a damped Newton step. */
    auto tickEstimated(double n) -> const State & {
        const double measured = std::max(state.measured, kMinMeasured);
        state.observed = lastMeasured > 0.0 ? std::log2(measured / lastMeasured) : 0.0;
        if (std::abs(lastPredicted) >= kRhoMinPredicted && lastMeasured > 0.0 && state.observed * lastPredicted > 0.0) {
            const double r = std::clamp(state.observed / lastPredicted, kRhoMin, kRhoMax);
            state.rho = std::exp((1.0 - kRhoAlpha) * std::log(state.rho) + kRhoAlpha * std::log(r));
        }
        lastMeasured = measured;
        lastPredicted = 0.0;
        state.slope = std::max(state.rho * state.sensitivity, kMinSensitivity);
        state.k = kLambda / state.slope;
        state.predicted = 0.0;
        if (std::abs(state.error) < 1.0 / std::sqrt(n)) {
            state.why = "dead zone";
            return state;
        }
        const double step = std::clamp(kLambda * state.error / state.slope, -kMaxStepEstimated, kMaxStepEstimated);
        if ((state.gamma >= kMaxGamma && state.error > 0) || (state.gamma <= minGamma && state.error < 0)) {
            state.why = "at limit";
            return state;
        }
        const double next = std::clamp(state.gamma + step, minGamma, kMaxGamma);
        lastPredicted = state.slope * (next - state.gamma); // what this step should do to log2(TD)
        state.predicted = lastPredicted;
        state.gamma = next;
        state.why = "";
        return state;
    }

    /**
     * How many updates gamma is held when TD falls far under the target (tremolo first): 1 (kTremoloFirstMs; v1.1 /
     * v1.2), or 2 for Hybrid v1.4 (Nov 26 2026): tremolo first, then the size bias, then gamma.
     */
    auto setFarUnderHoldTicks(int ticks) -> void { farUnderHoldTicks = std::max(0, ticks); }

    /**
     * The gamma floor (default kMinGamma). DensitySplit (v1.4, Nov 27 2026, CD_OD iteration 2): gamma steers OD only and
     * the negative kernel is capped at TdOnsetBias::kNegativeGammaMaxGaps mean gaps, so the worst a deep negative gamma
     * does is gaps of 4 target gaps (1 s at OD 8): the floor goes to kMinGammaSplit.
     */
    static constexpr double kMinGammaSplit = -6.0;
    auto setMinGamma(double floor) -> void { minGamma = std::min(0.0, floor); }

    /** Back to the target's warm-start gamma (0 at TD <= 4 / AUTO) and m 1, as at launch (a restart). Keeps the target. */
    auto reset() -> void {
        const int32_t target = state.target;
        const int hold = farUnderHoldTicks;
        const double floor = minGamma;
        *this = TdController{};
        farUnderHoldTicks = hold;
        minGamma = floor;
        state.target = target;
        if (target != TemporalDensity::kAuto && target >= 1) {
            state.gamma = startGamma(target);
            lastLevel = target;
        }
    }

    /** A pedal press: a negative gamma goes back to the warm start; a higher one is kept. m back to 1. */
    auto softReset() -> void {
        const double floor = state.target != TemporalDensity::kAuto && state.target >= 1 ? startGamma(state.target) : 0.0;
        state.gamma = std::max(state.gamma < 0.0 ? floor : state.gamma, floor);
        state.m = 1.0;
        checkCount = 0;
        lastCheckError.reset();
        lastUpdateError.reset();
        signChanged = false;
    }

private:
    State state;
    bool haveSensitivity = false;
    int checkCount = 0;
    std::optional<double> lastCheckError;
    std::optional<double> lastUpdateError;
    bool signChanged = false;
    bool wasFarUnder = false;   // the last active update was far under the target (tremolo first)
    int tremoloFirstTicks = 0;  // updates left to hold gamma for the tremolo bonus
    double lastMeasured = 0.0;  // option B: the reading at the last update
    double lastPredicted = 0.0; // option B: the last step's predicted change of log2(TD) (0: none to learn from)
    int farUnderHoldTicks = static_cast<int>(kTremoloFirstMs / kTickMs); // 1; v1.4: 2
    double minGamma = kMinGamma;
    int32_t lastLevel = TemporalDensity::kAuto; // the last TD level warm-started (AUTO and back keeps gamma)
};
