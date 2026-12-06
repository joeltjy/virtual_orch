#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "VirtualOrch/GeneralMidiPitchRanges.h"
#include "VirtualOrch/InstrumentConstants.h"
#include "VirtualOrch/MusicToken.h"
#include "VirtualOrch/orchestration-models/OrchestrationModel.h"

/**
 * A newly enabled instrument has to be heard (Joel, Dec 5 2026). OT-level only: the reduction is not touched.
 *
 * When one step of the OT sees exactly one instrument X added to the user or the model set (a single pad press; a
 * preset that adds several does not count), it watches X for kWatchMs:
 *   - the first OT batch that gives X a note of its own ends the watch (the music already reaches X's range);
 *   - until then, every batch's notes are doubled onto X: the other instrument whose notes are closest to X's range is
 *     the source, and at each of its onsets the note nearest X's range is copied into the closest octave X can play
 *     (same onset, length, velocity, voice and reduction note);
 *   - after kWatchMs the doubling stops.
 */
class NewInstrumentDoubling {
public:
    static constexpr double kWatchMs = 4000.0;

    struct Range {
        int32_t low = 0, high = 127;
    };

    /** Called every OT step with both instrument sets. */
    auto onInstrumentSets(const std::set<int32_t> &user, const std::set<int32_t> &model, double nowMs) -> void {
        const auto added = [](const std::set<int32_t> &before, const std::set<int32_t> &after) {
            std::vector<int32_t> out;
            for (const int32_t id: after)
                if (before.count(id) == 0)
                    out.push_back(id);
            return out;
        };
        if (seen) {
            const auto u = added(lastUser, user), m = added(lastModel, model);
            if (u.size() + m.size() == 1) {
                watched = u.empty() ? m.front() : u.front();
                untilMs = nowMs + kWatchMs;
                source.reset();
                doubledCount = 0;
            }
        }
        if (watched.has_value() && user.count(*watched) == 0 && model.count(*watched) == 0)
            watched.reset(); // switched off again
        lastUser = user;
        lastModel = model;
        seen = true;
    }

    /** Adds the doubled notes to one OT batch. Returns how many were added. */
    auto process(std::vector<OrchestrationNote> &notes, double nowMs) -> int {
        if (! watched.has_value())
            return 0;
        if (nowMs > untilMs) {
            stop(Stop::Timeout);
            return 0;
        }
        const int32_t x = *watched;
        std::vector<const OrchestrationNote *> playable;
        for (const auto &n: notes) {
            if (! isNote(n))
                continue;
            if (n.localInstrumentId == x) {
                stop(Stop::OwnNotes);
                return 0;
            }
            playable.push_back(&n);
        }
        if (playable.empty())
            return 0;
        const Range r = rangeOf(x);
        // the source: the instrument whose notes come closest to X's range (kept while it keeps playing)
        std::map<int32_t, int32_t> nearest;
        for (const auto *n: playable) {
            const int32_t d = distance(n->token.getPitch(), r);
            const auto it = nearest.find(n->localInstrumentId);
            if (it == nearest.end() || d < it->second)
                nearest[n->localInstrumentId] = d;
        }
        if (! source.has_value() || nearest.count(*source) == 0) {
            source.reset();
            for (const auto &[id, d]: nearest)
                if (! source.has_value() || d < nearest[*source])
                    source = id;
        }
        // one note per onset of the source: the one nearest X's range
        std::map<int32_t, const OrchestrationNote *> perOnset;
        for (const auto *n: playable) {
            if (n->localInstrumentId != *source)
                continue;
            auto &best = perOnset[n->token.time];
            if (best == nullptr || distance(n->token.getPitch(), r) < distance(best->token.getPitch(), r))
                best = n;
        }
        int added = 0;
        std::vector<OrchestrationNote> extra;
        for (const auto &[time, n]: perOnset) {
            const auto pitch = intoRange(n->token.getPitch(), r);
            if (! pitch.has_value())
                continue;
            OrchestrationNote d = *n;
            const int32_t field = (n->token.note - static_cast<int32_t>(Vocab::NoteOffset)) / Config::MaxPitch;
            const int32_t instrumentField = field == n->localInstrumentId ? x : field;
            d.token.note = static_cast<int32_t>(Vocab::NoteOffset) + Config::MaxPitch * instrumentField + *pitch;
            d.localInstrumentId = x;
            d.outputId = -1;
            extra.push_back(d);
            ++added;
        }
        notes.insert(notes.end(), extra.begin(), extra.end());
        doubledCount += added;
        return added;
    }

    enum class Stop { None, OwnNotes, Timeout };
    /** The last reason a watch ended (read and cleared by the caller, for the session log). */
    auto takeStop() -> Stop {
        const Stop s = lastStop;
        lastStop = Stop::None;
        return s;
    }
    [[nodiscard]] auto watchedInstrument() const -> std::optional<int32_t> { return watched; }
    [[nodiscard]] auto doubled() const -> int { return doubledCount; }

    static auto rangeOf(int32_t localId) -> Range {
        const auto gm = InstrumentConstants::gmIdForLocalInstrumentId(localId);
        if (! gm.has_value())
            return {};
        const auto pr = GeneralMidiPitchRanges::pitchRangeForId(*gm);
        return {pr.low, pr.high};
    }
    static auto distance(int32_t pitch, Range r) -> int32_t {
        return pitch < r.low ? r.low - pitch : pitch > r.high ? pitch - r.high : 0;
    }
    /** The octave of `pitch` inside the range that is closest to it (nullopt if the range holds no octave of it). */
    static auto intoRange(int32_t pitch, Range r) -> std::optional<int32_t> {
        std::optional<int32_t> best;
        for (int32_t q = pitch % 12; q <= 127; q += 12)
            if (q >= r.low && q <= r.high && (! best.has_value() || std::abs(q - pitch) < std::abs(*best - pitch)))
                best = q;
        return best;
    }

private:
    static auto isNote(const OrchestrationNote &n) -> bool {
        return n.token.note >= static_cast<int32_t>(Vocab::NoteOffset) && n.token.note < static_cast<int32_t>(Vocab::Rest);
    }
    auto stop(Stop why) -> void {
        watched.reset();
        source.reset();
        lastStop = why;
    }

    bool seen = false;
    std::set<int32_t> lastUser, lastModel;
    std::optional<int32_t> watched;
    std::optional<int32_t> source;
    double untilMs = 0;
    int doubledCount = 0;
    Stop lastStop = Stop::None;
};
