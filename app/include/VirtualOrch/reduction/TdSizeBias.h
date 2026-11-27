#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

#include "VirtualOrch/TemporalDensity.h"

/**
 * Hybrid v1.4's second TD lever (Nov 26 2026): a logit bonus for bigger groups (GroupTokenEngine::Settings::sizeBias,
 * x (N - 1) on every SHAPE x N token). Ticked with the TD controllers (every 2 s), on the same reading:
 *   bonus += kGain x clamp(log2(target / measured), -2, 2)   (below the target, above TD 4)
 *   bonus *= kDecay                                          (at or above the target, AUTO, TD <= 4, no reading)
 * capped at kMax, never negative. When TD first falls far under the target (measured at most half of it) the bonus is
 * held for one update so the OT's tremolo bonus acts first (the order: tremolo, size, gamma; TdController holds gamma
 * for two updates in v1.4). Above the target it only decays: gamma alone thins out.
 */
class TdSizeBias {
public:
    static constexpr double kGain = 0.25;
    static constexpr double kDecay = 0.5;
    static constexpr double kMax = 2.0;
    static constexpr double kFarUnderError = 1.0;

    struct State {
        double bonus = 0.0;
        double error = 0.0;
        bool held = false; // this update: tremolo first
    };

    auto tick(int32_t target, std::optional<double> measured) -> const State & {
        state.held = false;
        if (target == TemporalDensity::kAuto || target <= 4 || ! measured.has_value()) {
            wasFarUnder = false;
            state.error = 0.0;
            decay();
            return state;
        }
        state.error = std::clamp(std::log2(static_cast<double>(target) / std::max(*measured, 0.1)), -2.0, 2.0);
        const bool farUnder = state.error >= kFarUnderError;
        const bool entering = farUnder && ! wasFarUnder;
        wasFarUnder = farUnder;
        if (state.error <= 0.0) {
            decay();
        } else if (entering) {
            state.held = true; // tremolo first
        } else {
            state.bonus = std::min(kMax, state.bonus + kGain * state.error);
        }
        return state;
    }

    [[nodiscard]] auto current() const -> const State & { return state; }
    auto reset() -> void { *this = TdSizeBias{}; }

private:
    auto decay() -> void {
        state.bonus *= kDecay;
        if (state.bonus < 1e-3)
            state.bonus = 0.0;
    }

    State state;
    bool wasFarUnder = false;
};
