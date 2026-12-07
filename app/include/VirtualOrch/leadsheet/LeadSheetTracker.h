#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "VirtualOrch/leadsheet/ChordTracker.h"

/**
 * Algorithm A of the lead sheet (no JUCE): a port of orchestration/leadsheet/algo_a.py with the adopted
 * settings (TRACKER 2 = BeatDP2, FPS 50, SIMPLE 3, MEM 3, BEAT_COST 0.25; see leadsheet/DECISIONS.md).
 *
 * Online and deterministic: note on / note off / advance in seconds; every decision uses only what has been
 * heard, plus a fixed delay, and is never revised.
 *  1. Onset clusters: notes within CLUSTER_S (40 ms) of a cluster's first onset are one event.
 *  2. Beats (BeatDP2): a second-order DP over (beat frame, interval) at 50 frames/s on a salience envelope
 *     (velocity, relative lowness, length known SAL_LAG after the onset, chord size), with tempo drift,
 *     tempo memory, a tempo prior around 0.6 s, a per-beat cost and a rhythm-simplicity term. Beats
 *     COMMIT_S behind the final frames are committed and become anchors.
 *  3. Skyline: a cluster's top note is melody unless a higher key is still held SKY_LAG after its onset, or
 *     it lies more than SKY_JUMP below the melody of the last SKY_WIN s.
 *  4. Rhythm: when beat k+1 is committed, the onsets of beat k are quantized to the grid (1 2 3 4 6 8 per
 *     beat) with the least weighted error + complexity cost (keeping the previous grid is a little cheaper).
 *  5. Chords: chords::emission over two half-beat units per beat on "sounding" lengths (a released key sounds
 *     until the next onset within FILL_R semitones, at most FILL_CAP beats), OnlineViterbi with lag 4.
 *  6. Meter: 3 or 4 beats per bar and the downbeat, from chord changes and salient onsets on the beats,
 *     decided once after METER_AFTER beats and then kept.
 *
 * Not ported (off in the adopted settings): the v1 BeatDP tracker, the tatum Grouper (TRACKER 3), the
 * pedal-aware skyline (SKY_CAP 0), the local-tempo term (GAMMA 0), the tempo-jump knee (ALPHA_L 0),
 * TRIP_EXTRA 0 and oracle beats.
 */
namespace leadsheet {

struct TrackerParams {
    double clusterS = 0.04;
    double pMin = 0.28, pMax = 1.4, priorP = 0.6;
    double beatCost = 0.25, alpha2 = 3.0, beta = 0.2, mem = 3.0;
    int memN = 8;
    int fps = 50;
    double simple = 3.0;
    double commitS = 0.8;
    double inductS = 3.0;
    double tempoWin = 8.0; // window of the running mean salience
    double lowWin = 3.0;
    int fillR = 7;
    double fillCap = 1.0;
    double salLag = 0.4, salVel = 0.5, salLow = 0.8, salDur = 0.7, salN = 0.2;
    double skyLag = 0.15, skyWin = 0.8;
    int skyJump = 16;
    int chordLag = 4;
    double gridKeep = 0.01;
    int meterAfter = 16;
    /**
     * Binary beats (Dec 5 2026, off in the prototype's settings): the DP favours beat lengths of 2 or 4 times the most
     * common onset spacing of the last 4 s, weight binaryBeatW x log2(ratio)^2 (the nearer of the two). Even notes are
     * then read as 8ths / 16ths, not as triplets of a beat that holds about 3 of them.
     */
    double binaryBeatW = 0.0;
};

/**
 * The live viewer's settings (Dec 5 2026): the prototype was tuned on human piano (MAESTRO), whose tempo drifts, so
 * its beats may drift beat to beat. The app's viewer reads the models' output, whose timing is steady: a stiffer
 * tempo (ALPHA2 10, MEM 10) and binary beats (weight 1) keep the beat on the notes' spacing. Offline on the
 * Dec 5 op logs: triplets on an even note grid 21 -> 5 in the run that had them, the other runs unchanged.
 * Dec 6 2026: COMMIT_S 0.5 and SAL_LAG 0.3, so the lead sheet trails the music by ~1.1 s, not ~1.6 s.
 */
[[nodiscard]] inline auto liveTrackerParams() -> TrackerParams {
    TrackerParams p;
    p.alpha2 = 10.0;
    p.mem = 10.0;
    p.binaryBeatW = 1.0;
    // Shorter lag (Dec 6 2026): beats commit 0.5 s behind the final frames (0.8) and a note's length counts after
    // 0.3 s (0.4). A note's rhythm is written ~1.1 s after its onset instead of ~1.5 s; on the Dec 5 op logs the
    // triplet beats stay as they were (7/4/31/30 -> 7/4/31/29). SAL_LAG 0.2 lost the binary beats (even 16ths: 77 of
    // 84), COMMIT_S 0.4 or less added triplets in one run (31 -> 77).
    p.commitS = 0.5;
    p.salLag = 0.3;
    return p;
}

/** BeatDP2: the online second-order DP beat tracker. */
class BeatDP2 {
public:
    explicit BeatDP2(const TrackerParams &p = {});

    /** An onset cluster at t (s) with its salience. */
    auto addOnset(double t, double salience) -> void;
    /** Frames up to tFinal are final; returns the newly committed beat times (s). */
    auto update(double tFinal) -> std::vector<double>;

    static constexpr int kRing = 4096; // frames (82 s at 50 fps)

private:
    auto row(int f, double *outC, int32_t *outBack, double *outEma) -> void;
    auto awkward(int f, double *out) -> void;
    auto compute(int f0, int f1) -> void;
    [[nodiscard]] static auto slot(int f) -> size_t { return static_cast<size_t>(((f % kRing) + kRing) % kRing); }

    TrackerParams P;
    int fps;
    int onTol;
    std::vector<std::pair<int, double>> kern;
    std::vector<int> taus;
    std::vector<double> logTaus;
    int T;
    std::vector<double> pen;   // [tau][tau'] T x T
    std::vector<double> prior; // [tau]
    std::vector<double> O;     // kRing
    std::vector<double> C;     // kRing x T
    std::vector<int32_t> back; // kRing x T
    std::vector<double> ema;   // kRing x T
    int done = 0;
    bool hasAnchor = false;
    int anchorF = 0, anchorK = 0;
    double meanSal = 0.0;
    std::deque<std::pair<double, double>> sals;
    std::vector<int> onF;
    std::vector<double> onS;
    // TR_GRID_COST in the prototype's dict order
    static constexpr int kGrids[6] = {1, 2, 4, 3, 8, 6};
    static constexpr double kGridCost[6] = {0.0, 0.02, 0.06, 0.15, 0.2, 0.2};
    std::vector<double> scratchRow, scratchAwk;
    double tatumF = 0.0; // binaryBeatW: the most common onset spacing of the last 4 s (frames; 0 = none)
};

/** A committed melody (skyline) note: at beat + num / den of the tracked beats. */
struct MelodyNote {
    int64_t id = 0;
    int pitch = 60;
    int beat = 0;
    int num = 0;
    int den = 1;
    double tCommit = 0.0;
    double on = 0.0;
};

struct ChordCommit {
    int unit = 0;      // half-beat unit index (beat = unit / 2)
    double start = 0.0;
    double end = 0.0;
    int state = 0;
    double tCommit = 0.0;
};

struct Meter {
    int beatsPerBar = 4;
    int downbeat = 0; // index of a beat that starts a bar
    double tCommit = 0.0;
};

/** LeadSheetA: the online lead-sheet tracker. Ids are the caller's note ids (unique per run). */
class LeadSheetTracker {
public:
    explicit LeadSheetTracker(const TrackerParams &p = {});

    auto noteOn(double t, int64_t id, int pitch, int velocity) -> void;
    auto noteOff(double t, int64_t id) -> void;
    /** The key the chords are named in from now on (none: the prototype's choice; Dec 6 2026). */
    auto setKey(std::optional<chords::KeyContext> key) -> void { chordKey = key; }
    auto advance(double t) -> void;
    /** End of input: advance 5 s past t and flush the chord decoder (as the prototype's finish). */
    auto finish(double t) -> void;

    struct NoteState {
        double on = 0.0;
        std::optional<double> off;
        int pitch = 60;
        int velocity = 80;
    };

    [[nodiscard]] auto beats() const -> const std::vector<double> & { return beatTimes; }
    [[nodiscard]] auto beatCommits() const -> const std::vector<double> & { return beatCommit; }
    [[nodiscard]] auto grids() const -> const std::vector<int> & { return gridSizes; }
    [[nodiscard]] auto melody() const -> const std::vector<MelodyNote> & { return melodyNotes; }
    [[nodiscard]] auto chordCommits() const -> const std::vector<ChordCommit> & { return chordList; }
    [[nodiscard]] auto meter() const -> const std::optional<Meter> & { return meterValue; }
    [[nodiscard]] auto note(int64_t id) const -> const NoteState *;
    [[nodiscard]] auto now() const -> double { return nowS; }

private:
    struct Cluster {
        double t = 0.0;
        std::vector<int64_t> ids;
        bool decided = false;
        std::optional<int64_t> sky;
        double sal = 0.0;
        bool fed = false;
    };

    auto closeOpen() -> void;
    [[nodiscard]] auto salience(const Cluster &c, double t) const -> double;
    auto decideSky(Cluster &c) -> void;
    auto onBeatCommitted(double t) -> void;
    [[nodiscard]] auto sounding(double lo, double hi, double t, double beatLen) -> std::vector<chords::SoundingNote>;
    [[nodiscard]] auto orderFrom(double lo) -> size_t;
    [[nodiscard]] auto slotOwner(double tc, int k) const -> bool;
    [[nodiscard]] auto slotTime(int beat, int num, int den) const -> double;
    [[nodiscard]] auto grid(const std::vector<double> &pos, const std::vector<double> &wts) const -> int;
    auto decideMeter(double t) -> void;
    [[nodiscard]] auto noteRef(int64_t id) -> NoteState & { return notes.at(id); }
    [[nodiscard]] auto noteRef(int64_t id) const -> const NoteState & { return notes.at(id); }

    TrackerParams P;
    double nowS = 0.0;
    std::unordered_map<int64_t, NoteState> notes;
    std::vector<Cluster> clusters;
    std::optional<Cluster> open;
    BeatDP2 tracker;
    std::vector<double> beatTimes, beatCommit;
    std::vector<int> gridSizes;
    std::vector<MelodyNote> melodyNotes;
    std::vector<int64_t> skyIds;
    chords::OnlineViterbi vit;
    std::optional<chords::KeyContext> chordKey;
    struct Unit {
        double start, end;
        bool onBeat, empty;
    };
    std::vector<Unit> units;
    std::vector<ChordCommit> chordList;
    std::optional<Meter> meterValue;
    size_t fedCount = 0;
    size_t undecided = 0; // clusters before this index are decided
    std::vector<int64_t> order; // note ids in onset order
    std::unordered_map<int64_t, size_t> pos;
    size_t loHint = 0;
};

/**
 * Feeds a LeadSheetTracker as the prototype's run_notes does: note events in time order (note-offs first at
 * equal times, then in the order given), and advance() on a 20 ms grid between them. Online: hand over note
 * ons / offs (their times may lie ahead of the clock), then advanceTo(now) processes everything up to now.
 * An event handed over with a time before what was already processed is clamped to it (it arrived late).
 */
class TrackerFeeder {
public:
    explicit TrackerFeeder(const TrackerParams &p = {}) : tracker(p) {}

    auto noteOn(int64_t id, double on, int pitch, int velocity) -> void;
    /** The release; as run_notes, never earlier than 10 ms after the onset. */
    auto noteOff(int64_t id, double off) -> void;
    /** The chord key from t on (in time order with the notes). */
    auto setKey(double t, std::optional<chords::KeyContext> key) -> void;
    /** Both at once (the notes of a finished performance). */
    auto addNote(int64_t id, double on, double off, int pitch, int velocity) -> void {
        noteOn(id, on, pitch, velocity);
        noteOff(id, off);
    }
    /** Process events and 20 ms ticks up to `now` (s). */
    auto advanceTo(double now) -> void;
    /** Everything handed over, then finish (as run_notes): for tests and offline use. */
    auto finishAll() -> void;

    [[nodiscard]] auto get() const -> const LeadSheetTracker & { return tracker; }

private:
    struct Event {
        double t;
        int kind; // 0 = off, 1 = on, 2 = key (pitch: tonic or -1, velocity: minor)
        int64_t seq;
        int64_t id;
        int pitch;
        int velocity;
        auto operator<(const Event &o) const -> bool {
            if (t != o.t)
                return t < o.t;
            if (kind != o.kind)
                return kind < o.kind;
            return seq < o.seq;
        }
    };
    auto fire(const Event &e) -> void;
    [[nodiscard]] auto clampLate(double t) const -> double;

    LeadSheetTracker tracker;
    std::set<Event> pending;
    std::unordered_map<int64_t, double> onsets; // for the 10 ms minimum length
    int64_t seq = 0;
    double tk = 0.0;           // the 20 ms grid position (accumulated as the prototype does)
    double lastEvent = -1e300; // time of the last event fired
};

} // namespace leadsheet
