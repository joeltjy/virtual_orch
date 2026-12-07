#pragma once

#include <JuceHeader.h>

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "Fifo.h"
#include "VirtualOrch/Clock.h"
#include "VirtualOrch/HoldBackQueue.h"
#include "VirtualOrch/NewInstrumentDoubling.h"
#include "VirtualOrch/InstrumentLogitSnapshot.h"
#include "VirtualOrch/MusicTransformer.h"
#include "VirtualOrch/OctaveDeltaTracker.h"
#include "VirtualOrch/OrchestrationBalanceTracker.h"
#include "VirtualOrch/OrchLoopProfile.h"
#include "VirtualOrch/AccompanimentMix.h"
#include "VirtualOrch/OrchestraTdMeter.h"
#include "VirtualOrch/orchestration-models/OrchestrationModel.h"
#include "VirtualOrch/reduction/ChordTemplates.h"
#include "VirtualOrch/vocsep/VoiceSeparation.h"

enum class OrchestrationMode : uint8_t {
    Edit,
    Jam,
    /** Jam plus the polyphony cap; live input never clears the queue or rewinds the model. */
    Accompaniment
};

/** Jam and Accompaniment orchestrate the reduction stream with user + model instruments. */
[[nodiscard]] inline auto isJamLike(OrchestrationMode mode) -> bool {
    return mode == OrchestrationMode::Jam || mode == OrchestrationMode::Accompaniment;
}

enum class InstrumentUpdateTarget : uint8_t {
    User,
    Model
};

struct InstrumentUpdate {
    int32_t localInstrumentId = 0;
    InstrumentUpdateTarget target = InstrumentUpdateTarget::User;
    uint8_t state = 0; // 0 = clear, 1 = set
};

struct OrchestrationDebugSnapshot {
    std::vector<Token> midiHistory;
    std::vector<Token> midiPending;
    std::vector<Token> conditioningHistory;
    std::vector<Token> conditioningPending;
    std::vector<Token> reductionHistory;
    std::vector<Token> reductionPending;
    std::vector<OrchestrationNote> outputHistory;
    std::set<int32_t> userInstruments;
    std::set<int32_t> modelInstruments;
};

class OrchestrationTransformer : public juce::Thread {
public:
    static constexpr size_t CONDITIONING_SIGNAL_DIM = 64;
    static constexpr int32_t kNumInstruments = 128;
    using ConditioningSignal = std::array<float, CONDITIONING_SIGNAL_DIM>;

    OrchestrationTransformer();

    void run() override {
        threadInit();
        threadRun();
        threadStop();
    }

    void threadInit();
    void threadRun();

    /**
     * The thread's loop as two calls: beginSteps() resets everything (what a Start does), each
     * stepOnce() is one pass (drain, hold-back, model, output). The offline simulator calls them
     * itself, with no thread.
     */
    auto beginSteps() -> void;
    auto stepOnce() -> void;

    /**
     * Replay: when set and it returns true for an output note, the note is not sent now; the
     * replay sends it later with deliverOutputNote (when the recorded model had finished).
     */
    std::function<bool(const OrchestrationNote &)> holdOutput;
    /** Send an output note now: released length, the OT log line, the queue and the history. */
    auto deliverOutputNote(const OrchestrationNote &note) -> void;
    void threadStop();

    CircularFifo<Token> midiInputIncoming;
    CircularFifo<Token> conditioningIncoming;
    CircularFifo<Token> reductionIncoming;
    CircularFifo<OrchestrationNote> outputTokenQueue;
    CircularFifo<InstrumentUpdate> instrumentUpdates;
    CircularFifo<TokenUpdate> updatesIncoming;

    /** Vocsep re-stamps of notes the reduction already sent (see VoiceRestamp). */
    CircularFifo<VoiceRestamp> restampsIncoming;

    /**
     * App clock (set by AppSession). Reduction notes are held back un-orchestrated until their
     * onset is within holdBackWindowCs of it (see HoldBackQueue.h). Without a clock every note
     * is orchestrated on arrival, as before.
     */
    Clock *clock = nullptr;

    /**
     * Edit mode: the user's piano notes get vocsep voice ids too (their own instance, voices and
     * history, apart from the reduction's), so the user instruments follow voices like the
     * model instruments do. nullptr / unloaded: user notes have no voice, as before.
     */
    VoiceSeparation *inputVoiceSeparation = nullptr;
    /** Note ids given to stamped user notes (far above the reduction's, so re-stamps never clash). */
    static constexpr int32_t kInputNoteIdBase = 1 << 30;
    /** Edit: stamp the voices of a batch of user notes (OT thread; exposed for tests). */
    auto stampInputVoices(std::vector<Token> &midiBatch) -> void;
    [[nodiscard]] auto inputVocsepHistoryForTest() const -> const std::vector<Token> & { return inputVocsepHistory; }
    std::atomic<int32_t> holdBackWindowCs{HoldBackQueue::kDefaultWindowCs};

    /**
     * Chord templates (Nov 30 2026, docs/CHORD_TEMPLATES.md): in Jam / Accompaniment, the reduction notes the OT pulls
     * are grouped by onset and duration; a group of at least minNotes (3) is orchestrated from the template bank instead
     * of the model (no forward pass, the instruments limited as the model's are) and joins the model's context with
     * that orchestration. Smaller groups go to the model. The RT sends plain notes: the grouping is the OT's.
     * nullptr or disabled: every note goes to the model, as before.
     */
    auto setChordTemplates(std::shared_ptr<const ChordTemplates> bank) -> void;
    std::atomic<bool> chordTemplatesEnabled{true};
    /**
     * Chord templates + vocsep (Dec 6 2026): a templated chord note that continues a vocsep voice plays the voice's
     * ensemble choice (OrchestrationModel::voiceOverride); new voices keep the template's. Preset "templateVoices".
     */
    std::atomic<bool> templateVoices{true};

    struct TemplateGrouping {
        int32_t onsetCs = 2;      // onsets within this of the group's first note (the bank's chords: within 2 cs)
        int32_t durationCs = 5;   // durations within max(durationCs, durationRatio x the first note's) of it
        double durationRatio = 0.25;
        int32_t minNotes = 3;     // smaller groups go to the model (Joel, Nov 30 2026: chords of 3+ notes only)
        int32_t recentGroups = 16; // groups kept for notes that arrive after their group (late notes join it)
    };
    auto setTemplateGrouping(const TemplateGrouping &g) -> void;
    /** The notes in groups of similar onset and duration, in onset order (exposed for tests). */
    [[nodiscard]] static auto groupForTemplates(const std::vector<Token> &notes, const TemplateGrouping &g)
        -> std::vector<std::vector<Token>>;
    [[nodiscard]] static auto similarForTemplates(const Token &a, const Token &first, const TemplateGrouping &g) -> bool;
    /** Reduction notes currently waiting for their turn (debug). */
    [[nodiscard]] auto heldCount() const -> size_t { return heldCountValue.load(); }
    /** Duration/content corrections for notes already pushed to OutputPlayback. */
    CircularFifo<TokenUpdate> outputDurationUpdates;

    /** Latest processed orchestra note. */
    int32_t currentOTTime = 0;

    [[nodiscard]] auto getCurrentOTTime() const -> int32_t { return currentOTTime; }

    /** Local instrument ids used by Edit/Jam and ActiveInstruments UI. */
    std::set<int32_t> userInstruments;
    std::set<int32_t> modelInstruments;

    /**
     * Apply one Launchpad pad/side update immediately (MIDI thread safe).
     * Prefer this over waiting for the OT loop — ONNX can block applyInstrumentUpdates
     * for hundreds of ms.
     */
    auto applyOneInstrumentUpdate(const InstrumentUpdate &update) -> void;

    /** Drain instrumentUpdates FIFO into applyOneInstrumentUpdate. */
    auto applyInstrumentUpdates() -> void;

    /** Replace both sets under lock (generation-start resync from Launchpad). */
    auto replaceInstrumentSets(std::set<int32_t> user, std::set<int32_t> model) -> void;

    /** Optional: rebuild user/model sets from Launchpad effective pads at thread start. */
    std::function<void()> rebuildInstrumentsFromPads;

    [[nodiscard]] auto getMode() const -> OrchestrationMode {
        return static_cast<OrchestrationMode>(modeStorage.get());
    }

    auto setMode(OrchestrationMode newMode) -> void {
        modeStorage.set(static_cast<int>(newMode));
        AccompanimentMix::active.store(newMode == OrchestrationMode::Accompaniment); // the outputs' balance
    }

    /** Soft pause (manual / Launchpad): drain/history/ClearQueue continue; skip getOutput. */
    juce::Atomic<bool> paused{false};

    /**
     * When true, IC family-combo logits get the proportion diversity bias
     * (settings toggle; default on).
     */
    juce::Atomic<bool> proportionBiasEnabled{true};

    OrchestrationBalanceTracker userBalance;
    OrchestrationBalanceTracker modelBalance;
    OctaveDeltaTracker octaveDeltaTracker;

    /** Latest post-bias singleton logits (model stream preferred in Edit). */
    [[nodiscard]] auto getInstrumentLogitSnapshot() const -> InstrumentLogitSnapshot;

    [[nodiscard]] auto getOctaveDeltaSnapshot() const -> OctaveDeltaSnapshot {
        return octaveDeltaTracker.snapshot();
    }

    /** Most recent threadRun iteration duration in milliseconds. */
    [[nodiscard]] auto getLastThreadLoopMs() const -> float {
        return lastThreadLoopMs.load(std::memory_order_relaxed);
    }

    /** Last busy OT iteration + running max (Mode widget). */
    [[nodiscard]] auto getLastOrchProfile() const -> OrchLoopProfile;

    /** Written by OrchestrationModel::getOutput during the current OT iteration. */
    OrchLoopStepMs getOutputAccum;

    OrchestrationModel *orchestrationModel = nullptr;

    /**
     * The orchestra's TD after the OT (Nov 25 2026): the model-orchestrated notes as they will sound, tremolo
     * counted at 8 events a second (OrchestraTdMeter). Empty when there is no note, or the newest is older than the
     * 3 s before now has nothing starting or sounding (paused, silent). The Hybrid RT's TdController reads it instead of its own count.
     */
    [[nodiscard]] auto orchestraTd() const -> std::optional<OrchestraTdMeter::Reading>;
    /** The tremolo bonus the OT gives the model now (TremoloBiasController). */
    [[nodiscard]] auto getTremoloBias() const -> float { return tremoloBiasValue.load(); }

    [[nodiscard]] auto getMidiInputHistory() const -> const std::vector<Token> & {
        return midiInputHistory;
    }

    [[nodiscard]] auto getConditioningHistory() const -> const std::vector<Token> & {
        return conditioningHistory;
    }

    [[nodiscard]] auto getReductionHistory() const -> const std::vector<Token> & {
        return reductionHistory;
    }

    static auto drainIncoming(CircularFifo<Token> &incoming) -> std::vector<Token>;
    static auto appendToHistory(std::vector<Token> &history, const std::vector<Token> &batch) -> void;
    static auto tokenWithInstrument(Token token, int32_t instrument) -> Token;
    static auto sortTokensByTimeThenDuration(std::vector<Token> &tokens) -> void;

    /** Move ClearQueue tokens out of `tokens` into returned list (order preserved). */
    static auto extractClearQueueTokens(std::vector<Token> &tokens) -> std::vector<Token>;

    /**
     * Cluster note onsets within 30 ms (3 cs) and set each cluster to the mean
     * onset, rounded to the 10 ms (1 cs) grid. Non-note / control tokens unchanged.
     * Mutates `tokens` in place (order preserved).
     */
    static auto snapNearbyOnsets(std::vector<Token> &tokens) -> void;

    /** Drain updatesIncoming; patch midiInputHistory and conditioningHistory. */
    auto applyTokenUpdates() -> void;

    auto publishDebugSnapshot(OrchestrationDebugSnapshot snapshot) -> void;

    [[nodiscard]] auto getDebugSnapshot() const -> OrchestrationDebugSnapshot;

    /** Snapshot with every history trimmed to what reaches cutoffCs (UI refresh path). */
    [[nodiscard]] auto getDebugSnapshotSince(int32_t cutoffCs) const -> OrchestrationDebugSnapshot;

    /**
     * Release on clash (Joel, Nov 30 2026): when an orchestra note starts, every earlier model note still sounding a
     * semitone from it (interval class 1: m2 / M7 / m9) ends at its onset, as players leave a held note when the harmony
     * moves. In the OT, on its own output (no RT involved): a duration update to playback and the TD meter, and a cap
     * so the reduction note's later OFF cannot lengthen it again. Grand (Nov 30): 88 of 110 semitone clashes were a new
     * chord against long tremolo chords still sounding. SampleRender "releaseOnClash" (default true).
     */
    static inline std::atomic<bool> releaseOnClash{true};
    /**
     * Hybrid v1.6's model 2 cuts clashes in the RT (R66's CUT_CLASH): the release above is off while it draws. Model 1
     * cuts none, so the release stays on while it does (Joel, Dec 6 2026: with the release off for all of v1.6, the
     * continuation's held notes rang through every new chord: 74-92% of Passionate's onsets had a semitone clash).
     * Set by AppSession::bindActiveMusicBackend; empty = the release always applies.
     */
    auto setRtCutsClashes(std::function<bool()> provider) -> void {
        const juce::SpinLock::ScopedLockType lock(rtCutsClashesLock);
        rtCutsClashes = std::move(provider);
    }
    [[nodiscard]] auto rtCutsClashesNow() const -> bool {
        const juce::SpinLock::ScopedLockType lock(rtCutsClashesLock);
        return rtCutsClashes ? rtCutsClashes() : false;
    }

private:
    std::function<bool()> rtCutsClashes;
    mutable juce::SpinLock rtCutsClashesLock;
    juce::Atomic<int> modeStorage{static_cast<int>(OrchestrationMode::Jam)};
    std::atomic<float> lastThreadLoopMs{0.0f};

    mutable juce::CriticalSection orchProfileLock;
    OrchLoopProfile orchProfile;

    auto resetOrchProfile() -> void;
    auto publishBusyOrchProfile(OrchLoopStepMs step) -> void;

    std::vector<Token> midiInputHistory;
    std::vector<Token> inputVocsepHistory; // the user notes vocsep has seen (Edit)
    /**
     * Real lengths of released keys (keyId, duration token), newest last. A short key's note-off
     * can arrive before the notes orchestrated from it exist; they take the length when pushed.
     */
    std::vector<std::pair<int32_t, int32_t>> releasedKeyLengths;
    static constexpr size_t kReleasedKeysKept = 256;
    auto rememberReleasedKey(const TokenUpdate &update) -> void;
    [[nodiscard]] auto releasedLengthOf(int32_t keyId) const -> std::optional<int32_t>;
    int32_t nextInputNoteId = kInputNoteIdBase;
    std::vector<Token> conditioningHistory;
    std::vector<Token> reductionHistory;
    std::vector<OrchestrationNote> outputHistory;
    /** Release on clash: the notes cut short, (source note, instrument, pitch, onset) -> the capped length (cs). */
    std::map<std::tuple<int32_t, int, int32_t, int32_t>, int32_t> releasedOnClash;
    auto releaseClashingHeldNotes(const OrchestrationNote &incoming) -> void;

    OrchestraTdMeter tdMeter;
    NewInstrumentDoubling newInstrumentDoubling; // a single newly enabled instrument is heard (OT thread only)
    TremoloBiasController tremoloBias;
    /** Notes delivered since the last tremolo tick (OT thread): the bonus grows only after notes were drawn. */
    std::atomic<int> notesSinceTremoloTick{0}; // deliverOutputNote may also run on a replay thread
    double lastTremoloTickMs = -1.0;
    std::atomic<float> tremoloBiasValue{0.0f};
    /** Every TremoloBiasController::kTickMs: the bonus from the TD target and tdMeter, handed to the model. */
    auto tickTremoloBias() -> void;

    mutable juce::CriticalSection debugSnapshotLock;
    OrchestrationDebugSnapshot debugSnapshot;

    mutable juce::CriticalSection instrumentLogitLock;
    InstrumentLogitSnapshot instrumentLogitSnapshot;

    auto clearDebugSnapshot() -> void;

    auto publishInstrumentLogits(InstrumentLogitSnapshot snapshot) -> void;

    mutable juce::CriticalSection instrumentsLock;

    [[nodiscard]] auto copyInstrumentLists() const
        -> std::pair<std::vector<int32_t>, std::vector<int32_t>>;

    auto getConditioningSignal(const std::vector<Token> &midiInput,
                               const std::vector<Token> &conditioning) -> ConditioningSignal;

    auto getEditOrchestrationOutput(const std::vector<Token> &midiInput,
                                    const std::vector<Token> &reductionInput,
                                    const std::vector<int32_t> &userInstruments,
                                    const std::vector<int32_t> &modelInstruments,
                                    const ConditioningSignal &signal)
        -> std::pair<std::vector<OrchestrationNote>, std::vector<OrchestrationNote>>;

    auto getJamOrchestrationOutput(const std::vector<Token> &orchestrationInput,
                                   const std::vector<int32_t> &orchestrationInstruments,
                                   const ConditioningSignal &signal) -> std::vector<OrchestrationNote>;

    auto packSortAndPushOutput(const std::vector<OrchestrationNote> &notes) -> void;

    juce::SpinLock chordTemplatesLock;
    std::shared_ptr<const ChordTemplates> chordTemplates;
    ChordTemplates::State chordTemplateState;
    TemplateGrouping templateGrouping; // OT thread (set before start)
    struct TemplateGroup {
        Token first;                    // its first note (onset, duration)
        std::vector<int> pitches;       // every pitch orchestrated so far
        ChordTemplates::Result result;  // the template and the alignment late notes are transferred with
    };
    std::vector<TemplateGroup> recentTemplateGroups; // newest last
    /** Jam / Accompaniment: the model's notes, with the groups orchestrated from the templates, in onset order. */
    auto getJamOutputWithTemplates(const std::vector<Token> &orchestrationInput,
                                   const std::vector<int32_t> &orchestrationInstruments,
                                   const ConditioningSignal &signal, const std::vector<Token> &clears)
        -> std::vector<OrchestrationNote>;
    /** One group from the templates: a new draw, or, if it belongs to a recent group, that group's template. */
    auto orchestrateGroup(const ChordTemplates &bank, std::vector<Token> group,
                          const std::vector<int32_t> &orchestrationInstruments) -> std::vector<OrchestrationNote>;

    /** Push one note to outputTokenQueue and append to outputHistory together. */
    auto pushOutputNote(const OrchestrationNote &note) -> void;

    auto clearOutputNotes() -> void;

    auto clearMidiInputIncoming() -> void {
        Token t{};
        while (midiInputIncoming.pull(t)) {
        }
    }

    auto clearConditioningIncoming() -> void {
        Token t{};
        while (conditioningIncoming.pull(t)) {
        }
    }

    auto clearReductionIncoming() -> void {
        Token t{};
        while (reductionIncoming.pull(t)) {
        }
    }

    auto clearInstrumentUpdates() -> void {
        InstrumentUpdate u{};
        while (instrumentUpdates.pull(u)) {
        }
    }

    auto clearRestampsIncoming() -> void {
        VoiceRestamp r{};
        while (restampsIncoming.pull(r)) {
        }
    }

    /**
     * Drain restampsIncoming: patch the voiceId of the batch just drained (a re-stamp can
     * arrive together with the note it changes), of reductionHistory, and of the model's own
     * note list. Runs on the OT thread, before the model sees the batch.
     */
    auto applyVoiceRestamps(std::vector<Token> &reductionBatch) -> void;

    HoldBackQueue holdBack;
    std::atomic<size_t> heldCountValue{0};

    auto clearUpdatesIncoming() -> void {
        TokenUpdate u{};
        while (updatesIncoming.pull(u)) {
        }
    }

    auto clearOutputDurationUpdates() -> void {
        TokenUpdate u{};
        while (outputDurationUpdates.pull(u)) {
        }
    }

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(OrchestrationTransformer)
};
