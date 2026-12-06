#pragma once

#include "VirtualOrch/reduction/R66Engine.h"
#include "VirtualOrch/reduction/R66Harm.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <algorithm>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace R66 {

/**
 * Hybrid v1.6's model 2, live: R66::Engine (v1.5) ported to the harmony-first model (R66Harm.h; orchestration
 * docs/v1.6_simultaneous_docs.md) and r66_replay.py's samplingV1 flags, fixed in code:
 *   - the same honest loop: a proposal at >= max(clock, now), decided at its key; a real piano note keyed first discards
 *     it; a piano guess moves the clock; an orchestra event passes the invariant guard (4 refusals: clock + 1 cs);
 *   - a chord is [HARM][bass][SHAPE_N][top]: the harmony first (harmonies allowed with what sounds, no maj7 types),
 *     then bass, shape and top inside it;
 *   - an on-onset chord (48) is held with topk_harm's candidates: the top 8 harmonies of the HARM slot (renormalized
 *     over the allowed ones), one voicing drawn inside each. At the first piano onset group >= 10 cs after its key the
 *     first candidate with p(harmony) >= 0.1 that fits (R80 + R90) and adds no invariant break plays; else nothing (no
 *     doubling). At most 1 group per onset. A held chord is dropped when a piano note comes more than 1 s after its time;
 *   - the pedal only starts on a group onset (proposed near a held chord: drawn after it is matched, R94); the melody
 *     at a held chord's onset is drawn after the match (R86); the melody in C4..C7, outside the piano's register when
 *     there is an octave of room (R96), within an octave of the last when possible (R97), no start a semitone from the
 *     piano / groups / pedal (R82, R99), its rest moved off a later clash (R98), at least 8 cs (R102);
 *   - at a piano onset group of >= 2 pitches, sounding groups that clash with it are cut there (CUT_CLASH).
 * Mirrored notes of model 1 join the context as v1.5's (one group per onset when it is one chord, else the biggest
 * chord + lone notes), each group labelled with the harmony that contains it (R66H::labelOf).
 */
class HarmEngine {
public:
    static constexpr int32_t kTopK = 8;
    static constexpr double kTopP = 0.95;
    static constexpr int32_t kSlideTokens = 1000; // re-encode above this
    static constexpr int32_t kKeepTokens = 600;   // ... keeping the last ~600 tokens of whole events
    static constexpr int32_t kMaxGuard = 4;

    struct Note {
        int64_t eventId = 0;
        Kind kind = Kind::Chord;
        int32_t onsetCs = 0;
        int32_t durationCs = 0;
        int32_t pitch = 60;
        int32_t velocity = 64;
        bool fallback = false;
        int32_t groupSize = 1; // notes in its chord group's voicing (r66_decode: chord velocity / sqrt(size))
    };
    /** A note already out gets a new length (cut); <= 0: it never sounds (dropped before its onset). */
    struct Update {
        int64_t eventId = 0;
        int32_t onsetCs = 0;
        int32_t durationCs = 0;
        std::vector<int32_t> external; // a mirrored event: the other model's note ids (Engine::mirror)
    };
    struct Out {
        std::vector<Note> notes;
        std::vector<Update> updates;
    };
    struct Stats {
        int proposals = 0, rejects = 0, clockAdvances = 0, guard = 0, held = 0, soundedHeld = 0, dropNoCandidate = 0,
            dropNoOnset = 0, doubled = 0, doubleRefused = 0, cutClash = 0, melSemiDrop = 0, melSemiCut = 0, melDeferred = 0, melAfter = 0, melAfterNone = 0,
            reencodes = 0, slides = 0;
        int dropMinP = 0;       // held chords whose fitting candidates were all under p(harmony) 0.1
        int pedDeferred = 0, pedAfter = 0, pedAfterNone = 0; // R94
        int melShift = 0, melShiftCut = 0, melShortKeep = 0, melMinRedrawn = 0; // R98, R102
        int melLegato = 0, melPhrMasked = 0, melCont = 0, melContNone = 0;  // R104, R105, R106
        // the melody precomputed with each held chord candidate (Dec 6 2026): played with its chord, refused at the
        // match (the rules with the real piano; drawn after the match instead), or none (the branch's next event was
        // at a later onset, or not a melody note)
        int melPre = 0, melPreRefused = 0, melPreNone = 0;
        double modelMs = 0, topkMs = 0;
        std::vector<int> topkRank;
    };

    auto setModel(Model *m) -> void { model = m; }
    auto setSeed(uint64_t seed) -> void { rng.seed(seed); }
    /** Pedal notes (program 42) offered (Joel, Dec 6 2026: off in the app for now: melody and chords only). Off, a
     *  proposal's NOTE slot is masked to the piano, the melody and on-onset chords; nothing waits for a pedal (R94). */
    auto setPedal(bool on) -> void { pedalOn = on; }
    /** R105's threshold (--melphr, default 0.5): a melody note that starts a new phrase (no melody sounding in the last
     *  30 cs) needs p(melody) >= this at its slot. 0 = off; above 1 = no new phrase ever starts. Dec 6 2026: a setting. */
    auto setMelPhrase(double p) -> void { melPhr = p; }
    [[nodiscard]] auto melPhrase() const -> double { return melPhr; }
    /**
     * Piano onset groups (Joel, Dec 6 2026): a group closes once no new piano note has arrived for quietMs (30) since
     * its last one, so a chord played together is decided 30 ms after its last note (Joel's playing, Dec 6: keys of
     * one chord a median 6 ms apart; 15 ms kept 66% of chords whole, 30 ms keeps 90%; separate onsets were never
     * closer than 84 ms. A split chord's first part is fitted alone and clashes with the rest); a note more than spanCs
     * (10) after the group's first onset starts a new group (a fast run is not one endless group). The group's notes
     * join the context when it closes, all at its first note's onset. Before: notes within 5 cs of the first, closed 10
     * cs after it (a chord's orchestra ~100 ms after the first key), each note in the context at its own onset.
     */
    auto setGroupTiming(double quietMs, int32_t spanCs) -> void {
        groupQuietMs = quietMs;
        groupSpanCs = spanCs;
    }
    /** Wall clock in ms for the quiet window (the app: the hi-res timer); unset: the engine's cs clock x 10 (tests). */
    std::function<double()> msClock;
    /** Debug (unset in the app): one line per precomputed melody decision and per matched chord's melody. */
    std::function<void(const std::string &)> trace;
    /** Viewer (unset in the app; tools/r66_probe): one JSON object per decision: each proposal with its probabilities
     *  and what became of it, each piano onset group, each held chord's match (every candidate, p, fit), each
     *  precomputed melody and each melody drawn after a match or as a continuation. */
    std::function<void(const std::string &)> probe;
    [[nodiscard]] auto pedal() const -> bool { return pedalOn; }
    /** The mood preset's pitch bounds (RegisterRange; v1.4's clampToRegister): the orchestra's bass, melody, pedal
     *  and top notes stay within [low, high]; a doubling outside is refused. The piano's guesses are not bounded. */
    auto setPitchBounds(int32_t low, int32_t high) -> void {
        pitchLo = std::clamp(low, 21, 108);
        pitchHi = std::clamp(high, pitchLo, 108);
    }
    auto reset(int32_t nowCs) -> void;
    /** A melody is playing at t: a melody note (model 2's, or model 1's mirrored melody) sounds at t or ended at most
     *  gapCs before it (the transformer's mix: chords are only turned down under a melody). */
    [[nodiscard]] auto melodyAround(int32_t t, int32_t gapCs) const -> bool;
    /** Piano input (absolute cs). */
    auto noteOn(int32_t onsetCs, int32_t pitch, int32_t velocity) -> void;
    auto noteOff(int32_t onsetCs, int32_t pitch, int32_t durationCs) -> void;
    /** Model 1's notes (they join at their onset once it is complete); externalId comes back in Update::external. */
    auto mirror(int32_t onsetCs, int32_t durationCs, int32_t pitch, int32_t velocity, bool melody, int32_t externalId = -1) -> void;
    /** Active: input, held chords, one proposal / decision. */
    auto step(int32_t nowCs) -> Out;
    /**
     * Not drawing: input and mirrored notes go into the context; nothing is proposed. syncModel false (Dec 5 2026):
     * the events are only stored and the model reads them at the next sync (one batch, ~125 ms for 600 tokens on the
     * GPU), so model 1 does not wait for model 2's forward pass after every chord.
     */
    auto absorb(int32_t nowCs, bool syncModel = true) -> Out;
    /** Stop drawing: the pending proposal and held chords go. */
    auto interrupt() -> void;
    /** Every orchestra event from cutCs on leaves the context (both models' notes). */
    auto dropGeneratedFrom(int32_t cutCs) -> void;
    /** The mirrored event made from the other model's note externalId (Engine::mirror); -1 if none. */
    [[nodiscard]] auto eventOfExternal(int32_t externalId) const -> int64_t;
    /** The other model's note ids a mirrored event was made from (empty: not mirrored, or gone). */
    [[nodiscard]] auto externalsOf(int64_t eventId) const -> std::vector<int32_t>;
    /**
     * A sent event was shortened after it was sent (the transformer's same-pitch merge): it now ends at endCs, as a
     * CUT_CLASH cut does (the duration changes in place). Only shortens. Returns true if the event was changed.
     */
    auto shortenEventTo(int64_t eventId, int32_t endCs) -> bool;

    [[nodiscard]] auto stats() const -> const Stats & { return st; }
    [[nodiscard]] auto clock() const -> int32_t { return lastKey; }
    [[nodiscard]] auto contextTokens() const -> size_t { return fedIds.size(); }
    [[nodiscard]] auto heldCount() const -> size_t { return held.size(); }
    /** Every event of the context (tests). */
    [[nodiscard]] auto contextEvents() const -> std::vector<Event>;
    std::string lastError;

    /** A proposal (tests drive these). */
    struct Proposal {
        std::optional<Event> e;      // empty: nothing allowed at the drawn time
        std::vector<Event> top;      // on-onset chords: the ranked candidates
        std::vector<double> topP;
        std::vector<std::optional<Event>> topMel; // each candidate's melody at its onset, decoded with it (batched)
        int64_t contOf = -1; // R106: a melody continuation of this melody event (decided at its key, no clock move)
        std::string info;    // probe only: the proposal's probabilities (JSON members)
    };

private:
    struct PianoNote {
        int32_t on = 0, off = INT32_MAX, pitch = 0;
    };
    struct Held {
        Event e;
        int32_t genKey = 0;
        std::vector<Event> top;
        std::vector<double> topP; // each candidate's p(harmony) (R85: >= kMinP to play)
        std::vector<std::optional<Event>> topMel; // each candidate's precomputed melody (Proposal::topMel)
        bool melWanted = false; // R86: a melody drawn for its onset waits for the match
        bool pedWanted = false; // R94: a pedal drawn for its onset waits for the match
    };
    /** probe: one proposal's record (its info + what became of it) */
    auto probeProposal(const Proposal &p, const char *outcome) -> void;
    int32_t probeNow = 0;
    std::string lastForcedInfo; // probe: drawForced's slot
    struct Group {
        int32_t t = 0;
        std::vector<int32_t> pitches;
        std::vector<Event> notes; // the piano events, into the context at t when the group closes
        double lastMs = 0;        // when its last note arrived
    };
    struct MirrorNote {
        int32_t on, dur, pitch, vel;
        bool melody;
        int32_t ext;
    };

    auto addEvent(Event e, bool inContext) -> int64_t;
    auto find(int64_t id) -> Event *;
    auto removeEvent(int64_t id) -> void;
    auto orchestra(bool excludeHeld) const -> Events;
    auto window(int32_t t) const -> Events;
    auto syncContext(int32_t nowCs) -> bool;
    auto desiredTokens(std::vector<int64_t> &ids, std::vector<int64_t> &vels) const -> void;
    auto takeInput(int32_t nowCs, Out &out) -> void;
    auto pianoArrived(const Event &piano, double arrivedMs, Out &out) -> void;
    auto resolveGroup(const Group &g, Out &out) -> void;
    auto flushMirrored(int32_t nowCs, bool all) -> void;
    auto propose(int32_t nowCs) -> Proposal;
    auto topkHarm(const Event &e) -> std::pair<std::vector<Event>, std::vector<double>>;
    std::vector<std::optional<Event>> lastTopMel; // topkHarm: its candidates' melodies (aligned with its candidates)
    /** topkHarm's calls 5-7: each candidate's branch decoded on (batched) to a melody note at its onset, or none. */
    auto precomputeMelodies(const Event &e, const std::vector<Event> &cands, const std::vector<Kv> &p4,
                            const std::vector<int32_t> &topTok) -> std::vector<std::optional<Event>>;
    /** R66H::allowedNotes with this engine's keys and holds. */
    auto notesAllowed(const Events &ev, int32_t t, int32_t lastKeyCs, const std::vector<int32_t> &progs) const -> std::vector<int32_t>;
    /** An event drawn at a fixed onset tp (r66_replay sample_event(force_t=tp, force_prog=prog)): melody (R86) or pedal (R94). */
    auto drawAfter(int32_t tp, int32_t prog, Out &out) -> bool;
    /** sample_event(force_t=tp, force_prog=prog, min_pmel): the event (no guard); nullopt if nothing / p(melody) < minPMel. */
    auto drawForced(int32_t tp, int32_t prog, double minPMel) -> std::optional<Event>;
    /** R105: melody notes leave `notes` when one would start a new phrase at t and p(melody) < 0.5. */
    auto phraseMask(std::vector<int32_t> notes, const std::vector<float> &logits, int32_t t) -> std::vector<int32_t>;
    /** R104: a melody note e about to be added holds the previous, still-sounding melody note over to meet it. */
    auto legatoExtend(const Event &e, Out &out) -> bool;
    /** R106: the last melody note ends soon with nothing after it: a continuation at its end becomes the proposal. */
    auto tryContinuation() -> bool;
    auto decideContinuation(Out &out) -> void;
    std::set<int64_t> contTried; // R106 CONT_TRIED
    std::vector<int32_t> pedHold;      // R94 PED_HOLD: times of held chords whose pedal waits
    std::optional<int32_t> pedAfterAt; // R94: an onset whose pedal is drawn once the context has the matched chord
    auto decide(Out &out) -> void;
    auto unhold(int32_t t) -> void;
    auto withoutHeldMelody(std::vector<int32_t> notes, int32_t t) const -> std::vector<int32_t>;
    auto emit(const Event &e, Out &out) -> void;
    auto nucleus(const std::vector<float> &logits, const std::vector<int32_t> &allowed, double topp) -> int32_t;
    auto runModel(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> &vels, Kv &present,
                  std::vector<float> &logits, std::vector<float> &velLogits) -> bool;

    Model *model = nullptr;
    std::mt19937_64 rng{0};
    std::map<int64_t, Event> all; // every event (insertion order = id order), pruned to the recent past
    std::vector<int64_t> ctx;     // the model's context (stream order)
    int32_t off = 0;
    int64_t nextId = 1;
    // the KV over fedIds (fedIds[0] = AUTOREGRESS) and the logits after its last token
    Kv kv;
    std::vector<int64_t> fedIds, fedVels;
    std::vector<float> lastLogits, lastVel;
    int32_t lastKey = 0;
    int32_t refused = 0;
    bool pedalOn = true;
    double melPhr = R66H::kMelPhr;
    bool resolving = false; // step (drawing) vs absorb: only a drawing model 2 resolves held chords / cuts
    std::vector<PianoNote> piano;           // for MELSEMI's keys still down
    std::vector<Event> pianoQueue;          // arrived, not yet in the context
    std::vector<double> pianoArrivedMs;     // pianoQueue's arrival times (msClock)
    double groupQuietMs = 30.0;
    int32_t groupSpanCs = 10;
    std::optional<Group> openGroup;          // the piano onset group being collected
    std::vector<Held> held;
    int32_t pitchLo = 21, pitchHi = 108;
    auto bounded(std::vector<int32_t> noteIds) const -> std::vector<int32_t>;
    std::vector<int32_t> melHold;           // R86 MEL_HOLD: times of held chords whose melody waits (melody masked +-5 cs)
    std::optional<int32_t> melAfterAt;      // R86: an onset whose melody is drawn once the context has the matched chord
    std::optional<Proposal> pending;         // decided at its key
    std::vector<MirrorNote> mirrored;
    std::vector<int32_t> groupTimes;         // recent piano onset groups (mirrored 48 / 49)
    Stats st;
};

} // namespace R66
