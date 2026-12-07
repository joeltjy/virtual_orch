#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "VirtualOrch/GeneralMidiPitchRanges.h"
#include "VirtualOrch/InstrumentConstants.h"

/**
 * Sound check (Dec 6 2026, Joel): every output channel in turn, each note of its instrument's allowed range
 * (GeneralMidiPitchRanges) from the lowest to the highest, so a silent channel or a missing patch shows. The front
 * page's "Sweep channels" button plays it through the current output (OutputProcessor::send).
 */
namespace ChannelSweep {

struct Channel {
    int32_t channel; // 1-based MIDI channel
    int32_t localId; // the local instrument routed there (sent as that instrument)
    const char *name;
    int32_t low, high; // allowed pitches, inclusive
};

[[nodiscard]] inline auto instrumentName(int32_t localId) -> const char * {
    static constexpr const char *kNames[] = {"violin",  "viola",   "cello",   "contrabass", "tremolo", "pizz",  "string ens",
                                             "flute",   "oboe",    "clarinet", "bassoon",   "trumpet", "horn",  "trombone",
                                             "tuba",    "piano",   "timpani", "snare",      "guitar",  "choir"};
    return localId >= 0 && localId < 20 ? kNames[localId] : "?";
}

/** One entry per routed channel, in channel order (1..16). */
[[nodiscard]] inline auto plan() -> std::vector<Channel> {
    std::vector<Channel> out;
    for (int32_t id = 0; id < static_cast<int32_t>(InstrumentConstants::kLocalInstrumentOutputChannels.size()); ++id) {
        const auto ch = InstrumentConstants::kLocalInstrumentOutputChannels[static_cast<size_t>(id)];
        const auto gm = InstrumentConstants::gmIdForLocalInstrumentId(id);
        if (ch == InstrumentConstants::kNoOutputChannel || ! gm.has_value())
            continue;
        const auto r = GeneralMidiPitchRanges::pitchRangeForId(*gm);
        if (r.high < r.low)
            continue;
        out.push_back({ch, id, instrumentName(id), r.low, r.high});
    }
    std::sort(out.begin(), out.end(), [](const Channel &a, const Channel &b) { return a.channel < b.channel; });
    return out;
}

/** Steps through the plan: each call to next() gives the note to play (and the one to release), or none at the end. */
class Runner {
public:
    struct Step {
        bool on = false; // a note to start
        Channel channel{};
        int32_t pitch = 0;
        bool off = false; // a note to stop first
        int32_t offLocalId = 0, offPitch = 0;
    };

    Runner() : channels(plan()) {}

    [[nodiscard]] auto done() const -> bool { return ci >= channels.size(); }

    /** The next step. A channel ends with a rest (one step, its last note released) before the next begins. */
    auto next() -> Step {
        Step s;
        if (sounding) {
            s.off = true;
            s.offLocalId = soundingLocalId;
            s.offPitch = soundingPitch;
            sounding = false;
        }
        if (done())
            return s;
        const auto &c = channels[ci];
        if (pitch < 0)
            pitch = c.low;
        if (pitch > c.high) { // the rest after the channel's top note
            ++ci;
            pitch = -1;
            return s;
        }
        s.on = true;
        s.channel = c;
        s.pitch = pitch;
        sounding = true;
        soundingLocalId = c.localId;
        soundingPitch = pitch;
        ++pitch;
        return s;
    }

    /** The note still sounding, to release on stop. */
    auto release() -> Step {
        Step s;
        if (sounding) {
            s.off = true;
            s.offLocalId = soundingLocalId;
            s.offPitch = soundingPitch;
            sounding = false;
        }
        ci = channels.size();
        return s;
    }

    [[nodiscard]] auto current() const -> const Channel * { return done() ? nullptr : &channels[ci]; }
    [[nodiscard]] auto channelCount() const -> size_t { return channels.size(); }
    [[nodiscard]] auto channelIndex() const -> size_t { return ci; }

private:
    std::vector<Channel> channels;
    size_t ci = 0;
    int32_t pitch = -1;
    bool sounding = false;
    int32_t soundingLocalId = 0, soundingPitch = 0;
};

} // namespace ChannelSweep
