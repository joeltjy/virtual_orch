#pragma once

#include <atomic>
#include <cstdint>

/**
 * The key the RT estimates from the last ~8 s of piano + orchestra notes (GroupTokenEngine::keyWeights,
 * ChordTheory::estimateKey), published for the orchestration model (Nov 29 2026). -1 = unknown (no RT that estimates
 * it, or nothing played yet): rules that need the key are off.
 */
namespace CurrentKey {

/** tonic (0-11) + 12 if minor, or -1. */
inline std::atomic<int32_t> value{-1};
/** The timpani rule: timpani only on the key's root or dominant (sample_render "timpaniRootDominant"). */
inline std::atomic<bool> timpaniRootDominant{true};

inline auto set(int32_t tonic, bool minor) -> void { value.store(((tonic % 12) + 12) % 12 + (minor ? 12 : 0)); }
inline auto clear() -> void { value.store(-1); }

/** Whether the timpani may play this pitch: its pitch class is the key's root or dominant (always, with no key). */
[[nodiscard]] inline auto timpaniAllowed(int32_t pitch) -> bool {
    const int32_t k = value.load();
    if (k < 0 || ! timpaniRootDominant.load())
        return true;
    const int32_t tonic = k % 12;
    const int32_t pc = ((pitch % 12) + 12) % 12;
    return pc == tonic || pc == (tonic + 7) % 12;
}

} // namespace CurrentKey
