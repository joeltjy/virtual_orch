#pragma once

#include <JuceHeader.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <memory>
#include <vector>

#include "Clock.h"
#include "Fifo.h"
#include "MusicToken.h"
#include "OSCBufferOutputProcessor.h"
#include "OrchestrationTransformer.h"
#include "OutputProcessor.h"
#include "PedalClear.h"
#include "orchestration-models/OrchestrationModel.h"

/** Which model stream OutputPlayback schedules to MIDI (keyboard thru is independent). */
enum class PlaybackSource : uint8_t {
    Orchestration = 0, // OT instruments (default)
    Reduction = 1,     // RT debug monitor → ch 16
};

namespace PerformanceActivity {
class ActivityLog;
}

/** One NoteOn that OutputPlayback successfully routed (has a MIDI channel). */
struct PlaybackNoteOnRecord {
    int32_t time = 0; // clock time in 1/100s when sent (debug / lag)
    int32_t onsetCs = 0; // token musical onset (1/100s); UI + duration-update matching
    int32_t durationCs = 0; // real duration in centiseconds
    int32_t pitch = 0;
    int32_t velocity = 0; // MIDI 0–127
    int32_t localInstrumentId = 0;
    int32_t channel = 0; // 1-based MIDI channel
    int32_t keyId = -1; // Token::keyId of the keyboard note it came from (-1 = none)
};

/**
 * Timed NoteOn/Off → OutputProcessor from OT and/or RT output FIFOs
 * (selected by PlaybackSource). Keyboard thru bypasses this thread.
 */
class OutputPlayback : public juce::Thread {
public:
    OutputPlayback(Clock &clock,
                   OrchestrationTransformer &orchestrationTransformer,
                   std::unique_ptr<OutputProcessor> &outputProcessor,
                   std::unique_ptr<OSCBufferOutputProcessor> &bufferOutputProcessor,
                   int32_t &visualizationBufferSize,
                   std::atomic<PlaybackSource> &playbackSourceIn);

    ~OutputPlayback() override;

    void run() override;

    /**
     * One pass of the playback loop at the current clock time (the thread calls it in a loop).
     * The offline simulator calls beginSteps() once, then stepOnce() itself, with no thread.
     */
    auto beginSteps() -> void;
    auto stepOnce() -> void;

    std::atomic<bool> playLateNotes{false};

    /** Bound by the generation-status ProgressBar. */
    double progress = 0.0;

    void resetProgress() { progress = 0.0; }

    /**
     * Sustain-pedal presses (clock time in cs), pushed by the MIDI thread. Applied at the top
     * of every playback tick, so the clear does not wait for the reduction or orchestration
     * threads. See PedalClear.h for the rule.
     */
    CircularFifo<int32_t> pedalClearRequests;
    /**
     * Leaving Accompaniment at this clock time (cs): drop every queued (not yet started) note,
     * then drop late arrivals until the reduction's cut marker passes. Sounding notes finish.
     */
    CircularFifo<int32_t> modeCutRequests;

    /** Optional: true when reduction generation is stopped (manual or overflow). */
    std::function<bool()> isReductionPaused;

    /**
     * Active reduction's outputTokenQueue (not OT reductionIncoming).
     * Set by AppSession::bindActiveMusicBackend; always drained each tick.
     */
    CircularFifo<Token> *reductionOutputQueue = nullptr;

    /**
     * Snapshot of reduction outputHistory for seeding Out: RT after a source switch
     * (FIFO tokens were discarded while Out: OT was selected).
     */
    std::function<std::vector<Token>()> getReductionOutputHistory;

    /**
     * The hybrids (Nov 30 2026): true while model 2 (the piano playing) draws, false while model 1 (the piano
     * silent) does; empty for a non-hybrid backend. On every change (and the first time it is known) the playback
     * sends CC kModelSwitchCc = 127 (model 2) / 0 (model 1) on every orchestra channel (1-15), so the DAW can map it,
     * e.g. to BBC SO's Tightness. Set by AppSession::bindActiveMusicBackend (setSimultaneousModelActive).
     */
    static constexpr int32_t kModelSwitchCc = 17;
    /**
     * The shortest an orchestra note sounds (Joel, Dec 6 2026: 100 ms), counted from its note-on (a late one too). Its
     * note-off waits until then (also after a duration update: the OT's clash release, model 2's cuts), unless a note a
     * semitone / major 7th from it starts once it is past its own end; a note starting on a channel and pitch already
     * sounding either ends the old one (it had this long) or, when the old one started under this long ago, is merged
     * into it, so a note-off never cuts a fresh note. The models' contexts have the same floor (kContextMinCs).
     */
    static constexpr int32_t kMinNoteCs = 10;
    /** A hybrid's simultaneous model (model 2) is drawing now; false for a model without one. */
    [[nodiscard]] auto isSimultaneousModelActive() -> bool {
        const juce::SpinLock::ScopedLockType lock(modelSwitchLock);
        return simultaneousModelActive != nullptr && simultaneousModelActive();
    }
    auto setSimultaneousModelActive(std::function<bool()> provider) -> void {
        const juce::SpinLock::ScopedLockType lock(modelSwitchLock);
        simultaneousModelActive = std::move(provider);
    }

    /** Every routed note-on is reported here (seating plan / group bars); set by AppSession. */
    PerformanceActivity::ActivityLog *activityLog = nullptr;

    [[nodiscard]] auto getNoteOnHistory() const -> std::vector<PlaybackNoteOnRecord>;

    /** Only the records still reaching cutoffCs; used by the UI so refresh cost stays bounded. */
    [[nodiscard]] auto getNoteOnHistorySince(int32_t cutoffCs) const
        -> std::vector<PlaybackNoteOnRecord>;

    auto clearNoteOnHistory() -> void;

private:
    enum TokenNoteType {
        TokenNoteOn,
        TokenNoteOff
    };

    bool handleNoteForOutput(const OrchestrationNote &note, TokenNoteType tokenEventType,
                             bool reductionMonitor = false);

    auto recordNoteOn(const OrchestrationNote &note, int32_t channel) -> void;

    /** Apply note-off duration correction to already-recorded NoteOns. */
    auto updateNoteOnHistoryDuration(const Token &oldNote, const Token &newNote) -> void;

    Clock &clock;
    OrchestrationTransformer &orchestrationTransformer;
    std::unique_ptr<OutputProcessor> &outputProcessor;
    std::unique_ptr<OSCBufferOutputProcessor> &bufferOutputProcessor;
    int32_t &visualizationBufferSize;
    std::atomic<PlaybackSource> &playbackSource;

    struct StepState;
    std::unique_ptr<StepState> state;
    juce::SpinLock modelSwitchLock;
    std::function<bool()> simultaneousModelActive;
    std::optional<bool> lastModel2Active; // what the last CC17 said

    mutable juce::CriticalSection noteOnHistoryLock;
    std::vector<PlaybackNoteOnRecord> noteOnHistory;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(OutputPlayback)
};
