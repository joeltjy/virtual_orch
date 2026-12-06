#pragma once

#include "VirtualOrch/reduction/R66Rules.h"

#include <cstdint>
#include <map>
#include <memory>
#include <algorithm>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace R66 {

/**
 * KV rows of one sequence, laid out [layer][head][row][dim] (batch 1): on the host in key / value, or held by the
 * model in `handle` (the ONNX model keeps its output tensors there, so a step's present feeds the next step without a
 * copy; key / value are then empty).
 */
struct Kv {
    std::vector<float> key;
    std::vector<float> value;
    int32_t rows = 0;
    std::shared_ptr<void> handle;
};

/**
 * The R66 network (overnight/export_r66_onnx.py): token ids + velocity levels on top of a KV cache -> the logits of
 * the last position (vocab 55793) and its velocity head (16 levels, read at the slot before a NOTE).
 */
class Model {
public:
    virtual ~Model() = default;
    [[nodiscard]] virtual auto layers() const -> int32_t = 0;
    [[nodiscard]] virtual auto heads() const -> int32_t = 0;
    [[nodiscard]] virtual auto headDim() const -> int32_t = 0;
    [[nodiscard]] virtual auto vocabSize() const -> int32_t = 0;
    /** The longest context (learned positions: 1024 rows). */
    [[nodiscard]] virtual auto maxRows() const -> int32_t { return 1024; }
    virtual auto run(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> &vels, Kv &present,
                     std::vector<float> &logits, std::vector<float> &velLogits) -> bool = 0;
    /**
     * Branches with their own pasts (same rows), the same number of tokens each: the logits of each branch's last
     * token; `presents` (may be null) each branch's KV; `velLogits` (may be null) each branch's velocity head. Default:
     * one run per branch; the ONNX model batches them.
     */
    virtual auto runBranches(const std::vector<const Kv *> &pasts, const std::vector<std::vector<int64_t>> &ids,
                             const std::vector<std::vector<int64_t>> &vels, std::vector<Kv> *presents,
                             std::vector<std::vector<float>> &logits,
                             std::vector<std::vector<float>> *velLogits = nullptr) -> bool;
    /** Keep the first `rows` rows (default: the host layout, cutRows). */
    virtual auto cut(Kv &kv, int32_t rows) -> void;
    std::string lastError;
};

/** Keep the first `rows` rows of every (layer, head) block. */
auto cutRows(Kv &kv, const Model &m, int32_t rows) -> void;

/**
 * Hybrid v1.5's model 2, live: r66_replay.replay (R74 honest loop) driven by the wall clock, with the v1.5 flags fixed
 * (r64 holds, NO_OFF, CUT_CLASH, DOUBLE, top-8 (bass, shape) pairs with the top note drawn, SEVENTH3, MELSEMI). No
 * temperature, no logit adjustment: nucleus top-p 0.95 after the masks (TIME: the full distribution).
 *
 *   - The model proposes the next event at a time >= max(clock, now). It is decided at its key (t for a piano guess,
 *     t - 15 cs for the orchestra): a real piano note whose key comes first discards it. A piano guess only moves the
 *     clock; an orchestra event passes the invariant guard (4 refusals move the clock 1 cs) and is written.
 *   - An on-onset chord (48) is held, with the model's top 8 (bass, shape) pairs and a top note drawn for each,
 *     computed when it is proposed (from the same state). At the first piano onset group >= 10 cs after its key it
 *     plays the highest-ranked candidate that fits the piano and every sounding group (R80), else the piano's lowest
 *     struck note doubled (one per onset), else nothing. A held chord is dropped when a piano note comes more than
 *     1 s after its time.
 *   - At a piano onset group of >= 2 pitches, sounding groups that clash with it are cut there (CUT_CLASH); a melody
 *     note within 5 cs of a group starting there that is a semitone from anything sounding is dropped (not started)
 *     or cut (MELSEMI).
 * A piano group is complete (and resolved) 5 cs after its first note. Mirrored notes of model 1 join the context:
 * its melody as melody (40), its accompaniment at one onset as one group (48 within 10 cs of a piano onset group,
 * else 49), split into the biggest chord + lone notes when it is not one chord.
 */
class Engine {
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
        double modelMs = 0, topkMs = 0;
        std::vector<int> topkRank;
    };

    auto setModel(Model *m) -> void { model = m; }
    auto setSeed(uint64_t seed) -> void { rng.seed(seed); }
    /** The mood preset's pitch bounds (RegisterRange; v1.4's clampToRegister): the orchestra's bass, melody, pedal
     *  and top notes stay within [low, high]; a doubling outside is refused. The piano's guesses are not bounded. */
    auto setPitchBounds(int32_t low, int32_t high) -> void {
        pitchLo = std::clamp(low, 21, 108);
        pitchHi = std::clamp(high, pitchLo, 108);
    }
    auto reset(int32_t nowCs) -> void;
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
    };

private:
    struct PianoNote {
        int32_t on = 0, off = INT32_MAX, pitch = 0;
    };
    struct Held {
        Event e;
        int32_t genKey = 0;
        std::vector<Event> top;
        bool melWanted = false; // R86: a melody drawn for its onset waits for the match
    };
    struct Group {
        int32_t t = 0;
        std::vector<int32_t> pitches;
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
    auto pianoArrived(const Event &piano, Out &out) -> void;
    auto resolveGroup(const Group &g, Out &out) -> void;
    auto flushMirrored(int32_t nowCs, bool all) -> void;
    auto propose(int32_t nowCs) -> Proposal;
    auto topkPairs(const Event &e) -> std::pair<std::vector<Event>, std::vector<double>>;
    auto decide(Out &out) -> void;
    auto drawMelodyAfter(int32_t tp, Out &out) -> void; // R86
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
    bool resolving = false; // step (drawing) vs absorb: only a drawing model 2 resolves held chords / cuts
    std::vector<PianoNote> piano;           // for MELSEMI's keys still down
    std::vector<Event> pianoQueue;          // arrived, not yet in the context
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
