#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

/**
 * Accompaniment mode's balance (Joel, Dec 7 2026): everything generated goes out quieter and the piano louder. Applied
 * at the outputs only (OutputPlayback's note-ons, MidiInputProcess's piano thru), after every velocity mix; no model's
 * context sees it. Active while the OT is in Accompaniment mode (OrchestrationTransformer::setMode). Gains from the
 * checkpoint JSON "accompanimentOrchestraGain" (0.7) / "accompanimentPianoGain" (1.25).
 */
namespace AccompanimentMix {

inline std::atomic<bool> active{false};
inline std::atomic<float> orchestraGain{0.7f};
inline std::atomic<float> pianoGain{1.25f};

[[nodiscard]] inline auto scaled(int32_t velocity, float gain) -> int32_t {
    if (velocity <= 0)
        return velocity; // a note-off stays one
    return std::clamp(static_cast<int32_t>(std::lround(static_cast<double>(velocity) * static_cast<double>(gain))), 1, 127);
}

/** An orchestra note-on's velocity as it goes out. */
[[nodiscard]] inline auto orchestra(int32_t velocity) -> int32_t {
    return active.load(std::memory_order_relaxed) ? scaled(velocity, orchestraGain.load(std::memory_order_relaxed)) : velocity;
}

/** A piano note-on's velocity as it is passed through. */
[[nodiscard]] inline auto piano(int32_t velocity) -> int32_t {
    return active.load(std::memory_order_relaxed) ? scaled(velocity, pianoGain.load(std::memory_order_relaxed)) : velocity;
}

} // namespace AccompanimentMix
