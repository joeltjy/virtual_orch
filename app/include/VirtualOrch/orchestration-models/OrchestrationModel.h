#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "VirtualOrch/ModelSamplingAlert.h"
#include "VirtualOrch/MusicTransformer.h"
#include "VirtualOrch/OctaveDeltaTracker.h"
#include "VirtualOrch/OrchestrationBalanceTracker.h"
#include "VirtualOrch/OrchLoopProfile.h"
#include "VirtualOrch/InstrumentLogitSnapshot.h"

struct OrchestrationNote {
    Token token;
    int32_t velocity = 0;
    int32_t localInstrumentId = 0;
    int32_t sourceNoteId = -1; // the reduction note (r) it orchestrates; user notes carry token.keyId
    int64_t outputId = -1;     // operation log `o` id, assigned when the note leaves the OT
    int32_t holdUntilCs = -1;  // playback only: sound at least until this clock time (OutputPlayback::kMinNoteCs)
    int32_t startedCs = -1;    // playback only: the clock time its note-on went out (later than token.time when late)
};

/**
 * Base class for orchestration models (non-threaded computation only).
 */
class OrchestrationModel {
public:
    static constexpr size_t CONDITIONING_SIGNAL_DIM = 64;
    using ConditioningSignal = std::array<float, CONDITIONING_SIGNAL_DIM>;

    virtual ~OrchestrationModel() = default;

    [[nodiscard]] virtual auto getName() const -> std::string = 0;

    [[nodiscard]] virtual auto tokenHistory() const -> const std::vector<OrchestrationNote> & = 0;

    /**
     * @param balance  When non-null, record per-note instrument proportions after decode.
     * @param bias     When non-null and bias->apply, adjust family-combo logits before sample.
     */
    [[nodiscard]] virtual auto getOutput(
        const std::vector<Token> &incomingTokens,
        const std::vector<int32_t> &instruments,
        const ConditioningSignal &conditioningSignal,
        OrchestrationBalanceTracker *balance = nullptr,
        const OrchestrationBalanceTracker::BiasView *bias = nullptr)
        -> std::vector<OrchestrationNote> = 0;

    int32_t maxContextLength = 256;
    std::vector<int32_t> tokenHistorySequence;

    // ---- Input-note list + vocsep ensemble (shared by every orchestration model) ----

    /** Which call a batch of incoming notes belongs to (the OT sets it before getOutput). */
    enum class InputStream : int32_t {
        User = 0,      // the user's MIDI notes (Edit mode, user instruments)
        Reduction = 1, // notes from the reduction transformer
    };

    /** Kept per incoming note: what the model chose (A) and the voice-smoothed choice (B). */
    struct InputNote {
        Token token;
        InputStream stream = InputStream::Reduction;
        bool hasResult = false;
        /** Model-neutral keys (sorted, unique) of the raw choice A and the effective choice B. */
        std::vector<int32_t> keysA;
        std::vector<int32_t> keysB;
        /** Model-specific encoding of A and B (e.g. combo tokens), owned by the model. */
        std::vector<int32_t> dataA;
        std::vector<int32_t> dataB;
    };

    /** Same cap as the reduction transformers' output history (NoteWindow::maxHistoryNotes). */
    static constexpr size_t kInputNoteCap = 256;
    static constexpr float kEnsembleAddPDefault = 0.67f;
    static constexpr float kEnsembleRemovePDefault = 0.3f;

    /**
     * Forget everything the model remembers about the performance so far (its note list, its
     * history, per-model windows). Called when the orchestration thread (re)starts, so a Start
     * or a force restart begins from a clean slate. Subclasses clear their own state and call
     * this base version.
     */
    virtual auto resetState() -> void {
        inputNotes.clear();
        tokenHistorySequence.clear();
    }

    /** Models that can smooth their per-note choice over a voice return true. */
    [[nodiscard]] virtual auto supportsVocsepEnsemble() const -> bool { return false; }

    /**
     * TD lever (Nov 25 2026): a logit bonus for tremolo strings, set every 2 s by the OrchestrationTransformer from the
     * orchestra's measured TD (OrchestraTdMeter, TremoloBiasController). Models without tremolo ignore it.
     */
    virtual auto setTremoloBias(float bonus) -> void { (void) bonus; }

    auto setVocsepEnsembleEnabled(bool enabled) -> void { ensembleEnabled.store(enabled); }
    [[nodiscard]] auto getVocsepEnsembleEnabled() const -> bool { return ensembleEnabled.load(); }
    auto setVocsepEnsembleAddP(float p) -> void { ensembleAddP.store(p); }
    [[nodiscard]] auto getVocsepEnsembleAddP() const -> float { return ensembleAddP.load(); }
    auto setVocsepEnsembleRemoveP(float p) -> void { ensembleRemoveP.store(p); }
    [[nodiscard]] auto getVocsepEnsembleRemoveP() const -> float { return ensembleRemoveP.load(); }

    /** Written by the OT thread before each getOutput call (like the sinks below). */
    InputStream currentStream = InputStream::Reduction;

    [[nodiscard]] auto getInputNotes() const -> const std::vector<InputNote> & { return inputNotes; }

    /**
     * Chord templates (Nov 30 2026): a reduction note orchestrated outside the model (a fired WAIT block, from
     * ChordTemplates). It joins the input-note list with that orchestration as its result, so later notes are
     * conditioned on it (teacher-forced) and the vocsep ensemble carries its instruments along the voice.
     * gmDelta: the (GM program, octave delta) pairs that play it. Models without combos just record the note.
     */
    virtual auto recordPreOrchestrated(const Token &token, const std::vector<std::pair<int32_t, int32_t>> &gmDelta) -> void {
        (void) gmDelta;
        recordWithResult(token, {}, {});
    }

    /**
     * Chord templates + vocsep (Dec 6 2026, docs/CHORD_TEMPLATES.md): a templated note (recorded with
     * recordPreOrchestrated) that continues a voice takes that voice's ensemble choice instead of the template's.
     * Returns the (local instrument id, pitch) pairs that play it, and stores that choice as the note's B; nullopt
     * keeps the template's (the ensemble off, no voice, a new voice, or the same choice). Call once the whole chord
     * is recorded, so the outer-voice rule sees all of it.
     */
    [[nodiscard]] virtual auto voiceOverride(int32_t noteId, const std::vector<int32_t> &instruments)
        -> std::optional<std::vector<std::pair<int32_t, int32_t>>> {
        (void) noteId;
        (void) instruments;
        return std::nullopt;
    }

    /** Vocsep re-stamped an earlier note: update its voiceId in the list (OT thread). */
    auto applyVoiceRestamp(int32_t noteId, int32_t newVoiceId) -> void;

    /** Set by AppSession; used to surface ORT / sampling failures in the Mode widget. */
    ModelSamplingAlert *samplingAlert = nullptr;

    /** Accumulator for getOutput step timings; OT resets each iteration. */
    OrchLoopStepMs *getOutputTimings = nullptr;

    /**
     * Optional sink for post-bias singleton instrument logits (debug bar chart).
     * Written by InstrumentCombinations after masking/bias, before sample.
     */
    InstrumentLogitSnapshot *instrumentLogitSink = nullptr;

    /** Optional sink for IOD octave-Δ counts (debug bars). Written by IodPretrained decode. */
    OctaveDeltaTracker *octaveDeltaSink = nullptr;

protected:
    /**
     * Append the sounding notes of `incoming` (tagged with currentStream) to inputNotes and
     * trim to kInputNoteCap. Call first thing in getOutput, like the reductions call
     * pushOutputToken. Returns the index of the first note appended by this call (after the
     * trim). With gapClearCs > 0 the whole list is dropped when a note starts more than that
     * many cs after the last one; `cleared` is then set.
     */
    auto recordIncoming(const std::vector<Token> &incoming,
                        int32_t gapClearCs = 0,
                        bool *cleared = nullptr) -> size_t;

    /** Append one note with its result already decided (keys = model-neutral pairs, data = the model's encoding);
     * empty keys and data: recorded without a result. */
    auto recordWithResult(const Token &token, std::vector<int32_t> keys, std::vector<int32_t> data,
                          int32_t gapClearCs = 0) -> void;

    /** The sounding notes of `tokens` (drops ClearQueue, rests, bar separators). */
    [[nodiscard]] static auto soundingNotes(const std::vector<Token> &tokens) -> std::vector<Token>;

    /** voiceOverride: the note's index when the ensemble is on, it has a result and a voice, and an earlier note
     * of that voice (same stream) has a result. */
    [[nodiscard]] auto continuingVoiceNote(int32_t noteId) const -> std::optional<size_t>;

    /** B keys for inputNotes[idx] (its keysA must be set) with the current Add P / Remove P. */
    [[nodiscard]] auto ensembleKeysB(size_t idx) const -> std::vector<int32_t>;

    std::vector<InputNote> inputNotes;

    auto reportSamplingError(const juce::String &detail) -> void {
        if (samplingAlert != nullptr)
            samplingAlert->report(juce::String(getName()), detail);
    }

private:
    std::atomic<bool> ensembleEnabled{false};
    std::atomic<float> ensembleAddP{kEnsembleAddPDefault};
    std::atomic<float> ensembleRemoveP{kEnsembleRemovePDefault};
};
