#pragma once

#include <JuceHeader.h>

#include <atomic>
#include <mutex>
#include <string>
#include <optional>
#include <functional>
#include <memory>
#include <vector>

#include "VirtualOrch/BiasSettings.h"
#include "VirtualOrch/DurationLogitSnapshot.h"
#include "VirtualOrch/Fifo.h"
#include "VirtualOrch/Clock.h"
#include "VirtualOrch/ModelSamplingAlert.h"
#include "VirtualOrch/MusicToken.h"
#include "VirtualOrch/OrchLoopProfile.h"
#include "VirtualOrch/ui/ModelConfigurationComponent.h"

class VoiceSeparation;

enum class MusicModelArch : uint8_t {
    Amt,
    DenseV1,
    DenseV2,
    /** Piano + piano-reduction (2 instruments): see ReductionTransformerPianoReduction. */
    DensePianoReduction,
    /** Anticipation-style piano -> reduction (RoPE + KV): TwoInstrumentAnticipatedReductionTransformer. */
    DenseAnticipatedPiano,
    /** mb melody first, then double-anticipation reduction: MelodyFirstReductionTransformer. */
    DenseMelodyFirst,
    /** W2/W3 with the WAIT token: TwoInstrumentAnticipatedReductionTransformer::Variant::Wait. */
    DenseAnticipatedWait,
    /** HybridTransformer (v1 silent / W2-W3 playing): Variant::Hybrid. */
    DenseHybrid,
    /** Informative WAIT (overnight model 2): InformativeWaitReductionTransformer. */
    DenseInformativeWait,
    /** Hybrid v1.1 (model 1 silent / informative WAIT playing): HybridInformativeWaitReductionTransformer. */
    DenseHybridInformativeWait,
    /** Hybrid v1.3 (event-tokenized model 1 / model 2): HybridEventReductionTransformer. */
    DenseHybridEvent,
    /** Hybrid v1.2 (model 1 silent / chord-token model 2 playing): HybridChordTokenReductionTransformer. */
    DenseHybridChordToken,
    /** Hybrid v1.4 (group tokens: m1_v4 silent / m2_v4 playing): HybridGroupReductionTransformer. */
    DenseHybridGroup,
    /** Hybrid v1.5 (cont_r3 silent / R66 simultaneous playing): HybridV15ReductionTransformer. */
    DenseHybridV15,
    /** Hybrid v1.6 (v1.4 group tokens, v1.5 sampling + R66 rules, OD/CD): HybridGroupReductionTransformer::Variant::V16. */
    DenseHybridV16
};

[[nodiscard]] inline auto isDenseMusicArch(MusicModelArch arch) -> bool {
    return arch == MusicModelArch::DenseV1 || arch == MusicModelArch::DenseV2
        || arch == MusicModelArch::DensePianoReduction
        || arch == MusicModelArch::DenseAnticipatedPiano
        || arch == MusicModelArch::DenseMelodyFirst
        || arch == MusicModelArch::DenseAnticipatedWait || arch == MusicModelArch::DenseHybrid
        || arch == MusicModelArch::DenseInformativeWait || arch == MusicModelArch::DenseHybridInformativeWait
        || arch == MusicModelArch::DenseHybridEvent || arch == MusicModelArch::DenseHybridChordToken
        || arch == MusicModelArch::DenseHybridGroup || arch == MusicModelArch::DenseHybridV15
        || arch == MusicModelArch::DenseHybridV16;
}

/**
 * Shared base for MusicTransformer (AMT) and dense ReductionTransformerV1/V2/PianoReduction.
 */
class ReductionTransformer : public juce::Thread {
public:
    /**
     * Set while the offline simulator steps this transformer itself (no thread runs then).
     * Code that asks "is generation running?" uses isRunningOrSimulated().
     */
    std::atomic<bool> steppedBySimulator{false};
    /**
     * Replay: when set and it returns true for an output token, the token is not sent now; the
     * replay sends it later with deliverOutputToken (the time the recorded model took to draw it).
     */
    std::function<bool(const Token &)> holdOutput;
    /** Send an output token now: note id, voice, the RT log line, the queues and the history. */
    auto deliverOutputToken(const Token &token) -> void;
    /** What a generated note's delivery starts: the ahead throttle when it is too far ahead. */
    auto afterOutputDelivered(const Token &token) -> void {
        if (isGeneratedTooFarAhead(token.time))
            startAheadThrottle();
    }
    /** The last pushOutputToken was held by holdOutput. */
    bool lastOutputHeld = false;
    [[nodiscard]] auto isRunningOrSimulated() const -> bool {
        return isThreadRunning() || steppedBySimulator.load();
    }

    ReductionTransformer(const juce::String &threadName, ModelConfig &modelConfigIn);

    ~ReductionTransformer() override = default;

    [[nodiscard]] virtual auto isModelLoaded() const -> bool = 0;

    CircularFifo<Token> inputTokenQueue;
    CircularFifo<Token> inputConditioningQueue;
    CircularFifo<Token> outputTokenQueue;
    CircularFifo<TokenUpdate> updatesFromFilter;

    CircularFifo<Token> *orchestrationReductionIncoming = nullptr;
    CircularFifo<TokenUpdate> *orchestrationUpdatesIncoming = nullptr;

    /** Where vocsep re-stamps of already-sent notes go (the OT's restampsIncoming). */
    CircularFifo<VoiceRestamp> *orchestrationRestampsIncoming = nullptr;

    [[nodiscard]] auto getInputData() const -> std::vector<int32_t> { return inputData; }

    [[nodiscard]] auto getCurrentTime() const -> int32_t { return currentTime; }

    /** Called on the message thread whenever inputData changes. */
    std::function<void(std::vector<int32_t>)> onInputDataChanged;

    juce::Atomic<bool> directInputBlock = false;

    /**
     * Manual pause (Launchpad CC105 / Mode widget / pedal CC64 up). Stops all
     * reduction generation. Independent of overflowPause — clearing overflow never clears this.
     */
    juce::Atomic<bool> generationPause{false};

    /** Set manual generation pause and sync LEDs/UI when the value changes. */
    /** Every generated note is played at most this long (5 s), whatever the model drew. */
    static constexpr int32_t kMaxNoteDurationCs = 500;

    auto setGenerationPause(bool paused, const char *reason = "") -> void;

    /**
     * Sustain-pedal press at clock time `pedalTimeCs` (MIDI thread). The reduction thread turns
     * it into a ClearQueue token stamped with that time (see PedalClear.h), once per press,
     * also when generation was already paused. Call before setGenerationPause(true).
     */
    auto requestPedalClear(int32_t pedalTimeCs) -> void {
        pedalClearTimeCs.store(pedalTimeCs, std::memory_order_release);
    }

    /**
     * Pedal / pause interrupted the live bias clocks. Dense V2 / Piano Reduction
     * override to snap τ schedules back to base so the first note after resume
     * is not hit with a silence-aged ramp.
     */
    virtual auto onGenerationPauseChanged(bool /*paused*/) -> void {}

    /** Soft pause while generated output is too far ahead of the clock. */
    juce::Atomic<bool> overflowPause{false};

    /** True when either pause flag blocks model generation. */
    [[nodiscard]] auto isGenerationStopped() const -> bool {
        return generationPause.get() || overflowPause.get();
    }

    /**
     * True when live MIDI notes in inputData still carry the provisional hold duration
     * (inputDuration). Generation should wait until note-offs snap them — e.g. after
     * sustain pedal up while held notes are still unresolved.
     */
    [[nodiscard]] auto hasUnresolvedProvisionalInputNotes() const -> bool;

    /**
     * How long the piano has been silent (set by AppSession: 0 while a key is down, else ms since
     * the last release). Empty = unknown, treated as silent.
     */
    std::function<int64_t()> pianoSilentForMs;

    /** Whether the logit biases apply to the next note (BiasSettings: on/off, and the piano gate). */
    [[nodiscard]] auto biasesActiveNow() const -> bool {
        return BiasSettings::allowsNow(pianoSilentForMs ? pianoSilentForMs() : INT64_MAX);
    }

    /** Accompaniment mode: at most this many generated notes sound at once (0 = no cap). */
    auto setMaxPolyphony(int32_t cap) -> void { maxPolyphony.store(cap); }
    [[nodiscard]] auto getMaxPolyphony() const -> int32_t { return maxPolyphony.load(); }

    /**
     * Accompaniment mode: live input is added to the context without rewinding the generated
     * notes after it, and without the input-triggered ClearQueue. Set on every mode change.
     */
    auto setKeepQueueOnInput(bool keep) -> void {
        keepQueueOnInput.store(keep, std::memory_order_relaxed);
    }
    [[nodiscard]] auto keepsQueueOnInput() const -> bool {
        return keepQueueOnInput.load(std::memory_order_relaxed);
    }

    /**
     * Edit mode: live input cuts only the generated notes kEditCutAheadCs (2 s) or more ahead;
     * the next 2 s play on (T3'', W2/W3, Hybrid). Set on every mode change.
     */
    static constexpr int32_t kEditCutAheadCs = 200;
    auto setEditMode(bool on) -> void { editMode.store(on, std::memory_order_relaxed); }
    [[nodiscard]] auto isEditMode() const -> bool { return editMode.load(std::memory_order_relaxed); }

    /**
     * Leaving Accompaniment at clock time `timeCs` (message / MIDI thread): the reduction thread
     * drops its generated notes from that time on and sends the cut marker downstream
     * (a PedalClear ClearQueue token, which ends OutputPlayback's drop window).
     */
    auto requestModeCut(int32_t timeCs, std::string reason = {}) -> void {
        {
            const std::lock_guard<std::mutex> lock(modeCutReasonMutex);
            modeCutReason = std::move(reason);
        }
        modeCutTimeCs.store(timeCs, std::memory_order_release);
    }

    /** Most recent threadRun iteration duration in milliseconds. */
    [[nodiscard]] auto getLastThreadLoopMs() const -> float {
        return lastThreadLoopMs.load(std::memory_order_relaxed);
    }

    [[nodiscard]] auto getLastThreadLoopMsMax() const -> float {
        return lastThreadLoopMsMax.load(std::memory_order_relaxed);
    }

    /** Last busy reduction iteration + running max (Mode widget). */
    [[nodiscard]] auto getLastReductionProfile() const -> ReductionLoopProfile;

    /** Wall clock for ahead-of-realtime throttle (set by AppSession). */
    Clock *clock = nullptr;

    /** Invoked on the message thread when generationPause changes (LED / UI sync). */
    std::function<void()> onPausedChanged;

    /** Set by AppSession; used to surface ORT / sampling failures in the Mode widget. */
    ModelSamplingAlert *samplingAlert = nullptr;

    /** Optional online vocsep; stamps Token.voiceId inside pushOutputToken when loaded. */
    VoiceSeparation *voiceSeparation = nullptr;

    /** Latest dense duration-field logits (post-mask) for the Duration Logits UI. */
    [[nodiscard]] auto getDurationLogitSnapshot() const -> DurationLogitSnapshot;

    auto reportSamplingError(const juce::String &detail) -> void {
        if (samplingAlert != nullptr)
            samplingAlert->report("Reduction", detail);
    }

    /** Append-only copy of tokens pushed to outputTokenQueue (Step 4 UI). */
    [[nodiscard]] auto getOutputHistory() const -> std::vector<Token>;
    /** Generated notes (not markers) in the output history with onset exactly onsetCs. */
    [[nodiscard]] auto generatedNotesAtOnset(int32_t onsetCs) const -> int32_t;
    /** A backward clock jump larger than this restarts the stream-based reductions. */
    static constexpr int32_t kClockJumpBackCs = 50;
    /**
     * True when `nowCs` is more than kClockJumpBackCs before the last time this was called
     * (transport / MTC rewound, a restart); remembers nowCs. Reset with forgetClock().
     */
    [[nodiscard]] auto clockJumpedBack(int32_t nowCs) -> bool {
        const bool jumped = lastNowCs != INT32_MIN && nowCs < lastNowCs - kClockJumpBackCs;
        lastNowCs = nowCs;
        return jumped;
    }
    auto forgetClock() -> void { lastNowCs = INT32_MIN; }

    /** Remove the output-history tokens with onset >= cutCs (they were cut from playback). */
    /** Drop the generated notes from cutCs on; the operation log gets RT_CUT with `reason`. */
    auto dropOutputHistoryFrom(int32_t cutCs, const std::string &reason = {}) -> void;
    /** Operation log: which model drew note `noteId` ("" = this transformer has one model). */
    [[nodiscard]] virtual auto modelOfNote(int32_t /*noteId*/) -> std::string { return {}; }
    /** True when a generated note (not a marker) in the output history has onset >= fromCs. */
    [[nodiscard]] auto hasGeneratedFrom(int32_t fromCs) const -> bool;

    /** Only the tokens still reaching cutoffCs; used by the UI so refresh cost stays bounded. */
    [[nodiscard]] auto getOutputHistorySince(int32_t cutoffCs) const -> std::vector<Token>;

    auto clearOutputHistory() -> void;

    /**
     * Drop any in-flight ahead throttle. Must clear overflowPause together with the deadline:
     * zeroing only the deadline leaves isGenerationStopped() stuck true across stop/restart.
     */
    auto resetAheadThrottle() -> void;

protected:
    [[nodiscard]] auto isGeneratedTooFarAhead(int32_t generatedTime) const -> bool;

    /** Soft-pause for modelConfig.outputAheadThrottleSeconds; paused path drains input. */
    auto startAheadThrottle() -> void;

    /** Clear overflowPause when ahead-throttle window ends (does not touch generationPause). */
    auto finishAheadThrottleIfDue() -> void;

    auto notifyPausedChanged() -> void;

    /** Subclasses: ints per note in `inputData` (AMT 3, dense 4). */
    [[nodiscard]] virtual auto inputEventWidth() const -> size_t { return 3; }

    auto notifyInputDataChanged() -> void;

    auto clearInputTokenQueue() -> void;

    auto clearInputConditioningQueue() -> void;

    auto clearOutputTokenQueue() -> void;

    auto clearUpdatesFromFilter() -> void;

    /** Push to outputTokenQueue and outputHistory. */
    auto pushOutputToken(const Token &token) -> void;

    /**
     * Sympathetic Orchestra tempo: stretch a just-generated note by the warp factor about the
     * clock now (Sympathetic::warpNote), before it enters the model context (inputData) and the
     * output. No-op while the gesture layer is off or warp == 1. Floor: currentTime.
     */
    auto applySympatheticWarp(Token &token) const -> void;
    auto applySympatheticWarp(int32_t &onsetCs, int32_t &durationCs) const -> void;

    /**
     * Output batch (Nov 30 2026): between begin and end, delivered notes are stamped (vocsep) and kept in the output
     * history one by one as before, but reach the playback and OT queues together at the end, so the OT pulls a
     * step's notes (a chord) at once instead of one per vocsep call. Nested batches join the outer one.
     */
    auto beginOutputBatch() -> void {
        if (outputBatchDepth.fetch_add(1) == 0)
            outputBatchThread.store(juce::Thread::getCurrentThreadId());
    }
    auto endOutputBatch() -> void;
    struct OutputBatch {
        ReductionTransformer &rt;
        explicit OutputBatch(ReductionTransformer &r) : rt(r) { rt.beginOutputBatch(); }
        ~OutputBatch() { rt.endOutputBatch(); }
        OutputBatch(const OutputBatch &) = delete;
        auto operator=(const OutputBatch &) -> OutputBatch & = delete;
    };

    /**
     * Earliest onset the next generated note may have: currentTime, raised by the accompaniment
     * polyphony cap (generated notes still sounding at currentTime, see PolyphonyCap.h).
     */
    [[nodiscard]] auto onsetLowerBoundCs() const -> int32_t;

    /**
     * Vocsep changed the voice of the output-history note at `historyIndex`: rewrite it in
     * outputHistory and tell the orchestration side, which got that note earlier.
     */
    auto forwardRestamp(size_t historyIndex, int32_t newVoiceId) -> void;

    std::atomic<int32_t> nextNoteId{0};

    /**
     * On generationPause false→true, emit ClearQueue at clock now + 1 s so pending
     * playback onsets beyond the grace window are dropped (soft stop).
     */
    auto maybeEmitGenerationPauseSoftStopClear() -> void;

    /**
     * Reduction thread: a pending mode cut, if any (consumed). Drops outputHistory notes from
     * the cut time on and pushes the cut marker; the caller rewinds its own context.
     */
    [[nodiscard]] auto consumeModeCut() -> std::optional<int32_t>;

    /**
     * Drop the events of the strided inputData (inputEventWidth()) whose onset is at or after
     * `timeCs` (the generated notes ahead of the clock; live input is never ahead), and move
     * currentTime back to `timeCs`.
     */
    auto rewindInputDataFrom(int32_t timeCs) -> void;

    /**
     * Held keys (AMT, V1, V2, Piano Reduction). A key still down when the input flushes arrives
     * with the placeholder length (inputDuration). It is written into the context with the
     * MEDIAN length of the notes in the kHeldWindowCs before its onset that are within an
     * octave of it (fallback: all notes in that window, then inputDuration), and generation
     * goes on. Its note-off later replaces that length, longer or shorter.
     *
     * The note-off must find the same context entry although its length is no longer the
     * placeholder: each held key is remembered with its keyId and exactly the time, note token
     * and duration token written for it, and the first context entry with those three values
     * is the live key (it is written before anything generated at that onset).
     */
    struct HeldKey {
        int32_t keyId = -1;
        int32_t onsetCs = 0;
        int32_t rawPitch = 0;
        int32_t noteToken = 0;
        int32_t durationToken = 0;
    };
    static constexpr int32_t kHeldWindowCs = 1000;
    static constexpr int32_t kHeldPitchRange = 12;
    /** Held keys older than this are forgotten (e.g. a bass hold that never gets a note-off). */
    static constexpr int32_t kHeldForgetCs = 6000;

    /** Live input still held: Direct input with the placeholder length. */
    [[nodiscard]] auto isHeldInput(const Token &token) const -> bool;

    /** Median length (cs) for a held key at `onsetCs` / `pitch`, from the current context. */
    [[nodiscard]] auto provisionalLengthCs(int32_t onsetCs, int32_t pitch) const -> int32_t;

    /** Call right after writing a held key's event (the last event of inputData). */
    auto rememberHeldKey(const Token &token) -> void;

    /**
     * If `update` is the note-off of a remembered held key, give its entry in `history` (the
     * context as Tokens, in context order) the real length and forget the key; returns true.
     * Otherwise returns false and the caller matches the update by its fields as before.
     */
    auto resolveHeldKey(std::vector<Token> &history, const TokenUpdate &update) -> bool;

    [[nodiscard]] auto heldKeysForTest() const -> const std::vector<HeldKey> & { return heldKeys; }

    /** Remove the `width`-wide events of `strided` whose onset (first field) is >= timeCs. */
    static auto eraseStridedFrom(std::vector<int32_t> &strided, size_t width, int32_t timeCs)
        -> void;

    /** Log first generated onset after generationPause clears (diagnose pedal-up lag). */
    auto logGeneratedTokenIfResumed(int32_t onset) -> void;

    auto recordThreadLoopMs(double loopStartHiResMs) -> void;

    auto resetLoopTiming() -> void;

    auto resetReductionProfile() -> void;
    auto publishBusyReductionProfile(ReductionLoopStepMs step) -> void;

    /** Copy duration-band logits from a full vocab score vector (post-mask). */
    auto publishDurationLogits(const std::vector<float> &scores, int32_t sampledDurToken) -> void;

    ModelConfig &modelConfig;
    std::vector<int32_t> inputData;
    int32_t currentTime = 0;
    std::atomic<int32_t> maxPolyphony{0};

    /** Edge detect for maybeEmitGenerationPauseSoftStopClear (reset on thread start). */
    bool wasGenerationPaused = false;

    /** Set on pause→run; cleared after the next successful generate is logged. */
    std::atomic<bool> logFirstTokenAfterResume{false};

    /** Pending pedal press (cs), -1 when none; consumed by maybeEmitGenerationPauseSoftStopClear. */
    std::atomic<int32_t> pedalClearTimeCs{-1};
    int32_t lastNowCs = INT32_MIN; // clockJumpedBack

    std::atomic<bool> keepQueueOnInput{false};
    std::atomic<bool> editMode{false};
    std::vector<HeldKey> heldKeys; // reduction thread only
    /** Pending mode cut (cs), -1 when none; consumed by consumeModeCut. */
    std::atomic<int32_t> modeCutTimeCs{-1};
    std::mutex modeCutReasonMutex;
    std::string modeCutReason;

protected:
    /** Why the last mode cut was requested (operation log). */
    [[nodiscard]] auto lastModeCutReason() -> std::string {
        const std::lock_guard<std::mutex> lock(modeCutReasonMutex);
        return modeCutReason;
    }

    uint32_t aheadThrottleUntilMs = 0;
    std::atomic<float> lastThreadLoopMs{0.0f};
    std::atomic<float> lastThreadLoopMsMax{0.0f};

    /**
     * Guards against queueing one prompt refresh per generated note: generation emits far
     * faster than the message thread can redraw, so bursts must collapse into one refresh
     * instead of backing up the message queue. Shared so a late callback outliving `this`
     * is still safe.
     */
    std::shared_ptr<std::atomic<bool>> inputDataNotifyPending =
        std::make_shared<std::atomic<bool>>(false);

    ReductionLoopStepMs loopAccum;
    mutable juce::CriticalSection reductionProfileLock;
    ReductionLoopProfile reductionProfile;

    mutable juce::CriticalSection outputHistoryLock;
    std::vector<Token> outputHistory;

    mutable juce::CriticalSection durationLogitLock;
    DurationLogitSnapshot durationLogitSnapshot;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ReductionTransformer)
private:
    std::atomic<int> outputBatchDepth{0};
    std::atomic<juce::Thread::ThreadID> outputBatchThread{nullptr}; // only its deliveries are deferred
    std::vector<Token> outputBatch; // delivered during a batch, queued at its end (that thread only)
};
