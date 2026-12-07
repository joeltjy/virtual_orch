#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "VirtualOrch/LaunchpadLighting.h"
#include "VirtualOrch/RegisterMix.h"
#include "VirtualOrch/RegisterRange.h"

/**
 * Mood presets: the Launchpad's bottom row (LaunchpadGrid::kPresetRow), calm → intense
 * left to right, coloured blue → red. A press sets the instruments of the side the pads
 * control in the current mode (yours in Edit, the model's in Jam / Accompaniment), plus
 * temporal density and register.
 *
 * Edit this table to change the presets. Local instrument ids (AppSession kInstrumentPads):
 *   4 tremolo, 5 pizzicato, 6 string ensemble,
 *   7 flute, 8 oboe, 9 clarinet, 10 bassoon,
 *   11 trumpet, 12 horn, 13 trombone, 14 tuba, 16 timpani
 * tdLevelIndex indexes TemporalDensity::kLevels {8, 16, 32, 64, 128}; -1 = AUTO. Nov 26 2026: every TD
 * about 4x (two steps, at most 128), as every note now counts (the OT plays ~4-6 notes per reduction onset).
 * registerMix: the shares of the reduction's notes below C3 / C3 to C5 / above C5 the RegisterMix controller steers
 * toward (empty = none). Which of the two a preset press sets is an option (RegisterMix::Target::presetsUseMix):
 * off (the default) registerValue as before; on, AUTO (C4 +/- 2.5 octaves) and the mix (a hard LOW / MEDIUM / HIGH
 * range would leave some bands empty). A share of 0 masks that band.
 */
namespace MoodPresets {

struct Preset {
    const char *name;
    uint8_t colour; // LaunchpadLighting palette, full brightness
    std::vector<int32_t> instruments;
    int tdLevelIndex;  // -1 = AUTO
    int32_t registerValue; // RegisterRange::kAuto / kLow / kMedium / kHigh
    std::optional<RegisterMix::Mix> registerMix; // below C3, C3-C5, above C5
    /** Onsets per second (DensitySplit OD v2, Nov 27 2026; until then per 2 s, these x 2). 0 = from the TD. */
    int32_t odTarget = 0;
    /** The preset's pitch bounds (MIDI, 0 = none; Nov 27 2026): every reduction note at or above `above`, at or
     *  below `below` (a group's notes above `below` are dropped), within C4 +/- 2.5 octaves. They replace the register
     *  and the register mix. */
    int32_t above = 0;
    int32_t below = 0;
};

inline constexpr int kCount = 8;

[[nodiscard]] inline auto all() -> const std::array<Preset, kCount> & {
    using namespace LaunchpadLighting;
    static const std::array<Preset, kCount> presets{{
        //                                                         register mix: below C3, C3-C5, above C5
        {"Solemn", kBlue, {6, 10, 12, 13, 14}, 0, RegisterRange::kLow, RegisterMix::Mix{0.45f, 0.50f, 0.05f}, 2, 0, 60}, // below C4 (Dec 6 2026; was C5)
        {"Mysterious", kPurple, {4, 9, 10}, 3, RegisterRange::kLow, RegisterMix::Mix{0.35f, 0.45f, 0.20f}, 2, 0, 74},
        {"Tender", kSky, {6, 9, 12}, 1, RegisterRange::kAuto, RegisterMix::Mix{0.10f, 0.70f, 0.20f}, 4, 48, 0},
        {"Playful", kLime, {5, 7, 8, 10}, 3, RegisterRange::kHigh, RegisterMix::Mix{0.05f, 0.45f, 0.50f}, 8, 60, 0},
        {"Passionate", kPink, {4, 6, 8, 9, 12, 13}, 3, RegisterRange::kAuto, RegisterMix::Mix{0.20f, 0.55f, 0.25f}, 4, 0, 0},
        {"Heroic", kOrange, {6, 11, 12, 13, 16}, 3, RegisterRange::kMedium, RegisterMix::Mix{0.25f, 0.55f, 0.20f}, 3, 0, 81},
        {"Stormy", kRed, {4, 11, 13, 14, 16}, 4, RegisterRange::kLow, RegisterMix::Mix{0.45f, 0.35f, 0.20f}, 8, 0, 64}, // below E4
        {"Grand", kWhite, {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16}, 4, RegisterRange::kAuto,
         RegisterMix::Mix{0.30f, 0.40f, 0.30f}, 4, 0, 0},
    }};
    return presets;
}

[[nodiscard]] inline auto contains(const Preset &preset, int32_t localId) -> bool {
    for (const auto id: preset.instruments)
        if (id == localId)
            return true;
    return false;
}

} // namespace MoodPresets
