#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>

class TemporalDensity {
public:
    static constexpr int32_t kAuto = 0;
    /**
     * The Launchpad's TD pads (Nov 26 2026: 8..128 on the first 5 of the row; was 1..64 on 7). With every note one
     * event (after the OT) TD 2 / 4 are under what a single chord makes: at gamma's floor the orchestra stayed 2-7x
     * over them.
     */
    static constexpr std::array<int32_t, 5> kLevels{{8, 16, 32, 64, 128}};
    /** The manual level AUTO falls back to, and the start for tests / replay (the app starts on AUTO, Nov 30 2026). */
    static constexpr int32_t kDefault = 8;

    [[nodiscard]] static auto get() -> int32_t {
        return value.load(std::memory_order_relaxed);
    }

    [[nodiscard]] static auto isAuto() -> bool {
        return get() == kAuto;
    }

    [[nodiscard]] static auto isValid(int32_t candidate) -> bool {
        return candidate == kAuto
               || std::find(kLevels.begin(), kLevels.end(), candidate) != kLevels.end();
    }

private:
    friend class LaunchpadGrid;

    static auto set(int32_t newValue) -> void {
        if (isValid(newValue))
            value.store(newValue, std::memory_order_relaxed);
    }

    static inline std::atomic<int32_t> value{kDefault};
};
