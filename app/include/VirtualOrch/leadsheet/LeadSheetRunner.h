#pragma once

#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "VirtualOrch/leadsheet/LeadSheetEngraving.h"
#include "VirtualOrch/leadsheet/LeadSheetTracker.h"

/**
 * Runs the lead-sheet tracker on a background thread (no JUCE). The beat tracker's work per step is uneven:
 * a commit recomputes up to ~1 s of DP frames (measured up to ~3 ms on a cluster CPU), and a rebuild after a
 * cut or a clock jump replays the whole history. The UI thread hands over note ons / offs and the clock and
 * reads the latest published Snapshot; it never waits for the tracker.
 *
 * Look-ahead (Dec 5 2026): the notes the reduction generated but that have not sounded yet can be handed over
 * with setFuture. The worker then publishes a speculative run: a copy of the heard tracker (the checkpoint) fed the
 * future notes up to the horizon. Whenever the future changes (a regenerated note, a cut, a new length) the copy is
 * rebuilt from the heard tracker, so a rollback never replays the run. The heard tracker never sees future notes.
 */
namespace leadsheet {

/** A look-ahead copy finished at its horizon: beats, melody and chords past it dropped, the rest committed by it. */
[[nodiscard]] auto clipToHorizon(Snapshot s, double horizonS) -> Snapshot;

class LeadSheetRunner {
public:
    /** params: the tracker's settings (the prototype's by default; the app's viewer uses liveTrackerParams()). */
    explicit LeadSheetRunner(const TrackerParams &params = {});
    ~LeadSheetRunner();
    LeadSheetRunner(const LeadSheetRunner &) = delete;
    auto operator=(const LeadSheetRunner &) -> LeadSheetRunner & = delete;

    /** Start over (a cut or a clock jump back): the tracker is rebuilt from what is handed over next. */
    auto reset() -> void;
    auto noteOn(int64_t id, double onS, int pitch, int velocity) -> void;
    auto noteOff(int64_t id, double offS) -> void;
    auto advanceTo(double nowS) -> void;
    /** The chord key from tS on (none: chords named without a key). */
    auto setKey(double tS, std::optional<chords::KeyContext> key) -> void;

    /**
     * A generated note that has not been handed over as heard yet (seconds, as noteOn / noteOff). heldOnly: a note
     * already handed over and still sounding; the look-ahead only takes its planned release (off), which the heard
     * tracker gets once it is reached. Without it the look-ahead held such notes to its horizon (Dec 6 2026).
     */
    struct FutureNote {
        int64_t id = 0;
        double on = 0.0, off = 0.0;
        int pitch = 60;
        int velocity = 64;
        bool heldOnly = false;
    };
    /**
     * The look-ahead: replaces the future notes (empty: none). horizonS = how far the generation is known (the
     * speculative run is tracked up to there, not into time nothing has been generated for yet).
     */
    auto setFuture(std::vector<FutureNote> notes, double horizonS) -> void;
    /**
     * The tracker time (s) the latest snapshot covers: the heard run's clock, or the horizon of a speculative run.
     * Show what it committed up to here.
     */
    [[nodiscard]] auto snapshotHorizon() const -> double;
    /** snapshot() and snapshotHorizon() together (one lock, so they belong to the same publish). */
    [[nodiscard]] auto snapshotWithHorizon() const -> std::pair<std::shared_ptr<const Snapshot>, double>;
    /** Speculative runs built (tests). */
    [[nodiscard]] auto speculativeRuns() const -> int;

    /**
     * The latest published output (none before the first). After a reset the previous run stays visible
     * until the new one publishes (a replay of a long session takes a few seconds).
     */
    [[nodiscard]] auto snapshot() const -> std::shared_ptr<const Snapshot>;
    /** The latest snapshot belongs to the run since the last reset. */
    [[nodiscard]] auto isCurrent() const -> bool;
    /** Wait until every command handed over so far is processed (tests). */
    auto waitIdle() -> void;

private:
    struct Command {
        enum class Kind { Reset, On, Off, Advance, Key } kind;
        int64_t id = 0;
        double t = 0.0;
        int pitch = 0;
        int velocity = 0;
    };
    auto push(const Command &c) -> void;
    auto loop() -> void;

    TrackerParams params; // before the worker starts
    mutable std::mutex mutex;
    std::condition_variable wake, idle;
    std::vector<Command> queue;
    bool busy = false;
    bool quit = false;
    uint64_t generation = 0; // reset count (UI side)
    std::shared_ptr<const Snapshot> published;
    uint64_t publishedGeneration = 0;
    double publishedHorizon = 0.0;
    std::shared_ptr<const std::vector<FutureNote>> future; // the latest look-ahead (UI side)
    double futureHorizon = 0.0;
    uint64_t futureSeq = 0;
    uint64_t futureDone = 0; // the futureSeq the worker has taken (waitIdle)
    int specRuns = 0;
    std::thread worker;
};

} // namespace leadsheet
