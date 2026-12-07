#pragma once

#include <algorithm>
#include <climits>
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
 * A newly enabled instrument group has to be heard (Joel, Dec 5 2026; groups since Launchpad layout 6). OT-level only:
 * the reduction is not touched.
 *
 * When one step of the OT sees instruments added to the user or the model set that all belong to one family (strings
 * 0-6, woodwinds 7-10, brass 11-14, other 15-19: a single instrument pad, or a Woodwinds / Brass group pad; an ALL press
 * or a preset that adds several families does not count), it watches those instruments for kWatchMs. At least one of
 * them must play:
 *   - the first OT batch that gives any of them a note of its own ends the watch;
 *   - until then, every batch's notes are doubled onto ONE of them, the target: the watched instrument whose range the
 *     batch's notes come closest to (whichever fits; kept while it stays on). The other instrument whose notes are
 *     closest to the target's range is the source, and at each of its onsets the note nearest the target's range is
 *     copied into the closest octave the target can play (same onset, length, velocity, voice and reduction note);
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
            auto all = added(lastUser, user);
            for (const int32_t id: added(lastModel, model))
                if (std::find(all.begin(), all.end(), id) == all.end())
                    all.push_back(id);
            std::sort(all.begin(), all.end());
            const bool oneFamily = ! all.empty() && std::all_of(all.begin(), all.end(), [&](int32_t id) {
                return familyOf(id) == familyOf(all.front());
            });
            if (oneFamily) {
                watched = all;
                untilMs = nowMs + kWatchMs;
                source.reset();
                target.reset();
                doubledCount = 0;
            }
        }
        if (! watched.empty()) { // members switched off again leave the watch
            std::erase_if(watched, [&](int32_t id) { return user.count(id) == 0 && model.count(id) == 0; });
            if (target.has_value() && std::find(watched.begin(), watched.end(), *target) == watched.end()) {
                target.reset();
                source.reset();
            }
        }
        lastUser = user;
        lastModel = model;
        seen = true;
    }

    /** Adds the doubled notes to one OT batch. Returns how many were added. */
    auto process(std::vector<OrchestrationNote> &notes, double nowMs) -> int {
        if (watched.empty())
            return 0;
        if (nowMs > untilMs) {
            stop(Stop::Timeout);
            return 0;
        }
        std::vector<const OrchestrationNote *> playable;
        for (const auto &n: notes) {
            if (! isNote(n))
                continue;
            if (std::find(watched.begin(), watched.end(), n.localInstrumentId) != watched.end()) {
                stop(Stop::OwnNotes); // one of the group plays already
                return 0;
            }
            playable.push_back(&n);
        }
        if (playable.empty())
            return 0;
        if (! target.has_value()) { // the member whose range the notes come closest to (ties: the lowest id)
            int32_t bestD = INT32_MAX;
            for (const int32_t id: watched) {
                const Range rr = rangeOf(id);
                int32_t d = INT32_MAX;
                for (const auto *n: playable)
                    d = std::min(d, distance(n->token.getPitch(), rr));
                if (d < bestD) {
                    bestD = d;
                    target = id;
                }
            }
        }
        const int32_t x = *target;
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
    /** The instrument being doubled onto (once chosen), else the first watched one; nullopt when not watching. */
    [[nodiscard]] auto watchedInstrument() const -> std::optional<int32_t> {
        if (watched.empty())
            return std::nullopt;
        return target.has_value() ? *target : watched.front();
    }
    [[nodiscard]] auto watchedInstruments() const -> const std::vector<int32_t> & { return watched; }
    /** strings 0-6, woodwinds 7-10, brass 11-14, other 15-19 (InstrumentConstants). */
    static auto familyOf(int32_t localId) -> int {
        return localId <= 6 ? 0 : localId <= 10 ? 1 : localId <= 14 ? 2 : 3;
    }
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
        watched.clear();
        target.reset();
        source.reset();
        lastStop = why;
    }

    bool seen = false;
    std::set<int32_t> lastUser, lastModel;
    std::vector<int32_t> watched; // the instruments just added (one family)
    std::optional<int32_t> target; // the one being doubled onto
    std::optional<int32_t> source;
    double untilMs = 0;
    int doubledCount = 0;
    Stop lastStop = Stop::None;
};
