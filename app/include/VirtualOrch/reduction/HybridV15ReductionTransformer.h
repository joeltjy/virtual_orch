#pragma once

#include <JuceHeader.h>

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "VirtualOrch/MusicToken.h"
#include "VirtualOrch/reduction/InformativeWaitEngine.h"
#include "VirtualOrch/reduction/R66Engine.h"
#include "VirtualOrch/reduction/ReductionTransformer.h"
#include "VirtualOrch/reduction/StreamingKvCache.h"
#include "VirtualOrch/reduction/TdController.h"

/**
 * HYBRID v1.5 (2026-12-05, docs/HYBRID_V15.md): v1.4's structure (two models, v1.4's switching rules) with the
 * overnight models of Dec 5 and no logit adjustment, sampling parameter or knob:
 *   - model 1 (piano silent): the continuation model cont_r3 (rt_continuation_v15.onnx, vocab 11768, melody +
 *     accompaniment instruments), InformativeWaitEngine with continuation + melodySplit, sampled as
 *     overnight/cont_sample.py made the viewer's samples: onset at temperature 1; duration, pitch, velocity with
 *     min-p 0.05 on the masked distribution, then temperature 1; no top-p;
 *   - model 2 (piano playing): the simultaneous R66 model (rt_simultaneous_v15*.onnx, vocab 55793), R66::Engine:
 *     r66_replay.py's rules ported as fixed constants (r64 holds, top-8 (bass, shape) pairs, cut on clash, piano
 *     doubling, SEVENTH3, MELSEMI, no off-onset chords).
 * Every piano note goes to both; each model's notes are mirrored into the other's context (model 1's notes at an
 * onset as one group for model 2; model 2's groups as accompaniment notes and its melody as melody for model 1).
 * Groups are voiced at the RT (r66_tok.voicing) and every note goes to the OT (IodPretrained) as one stream.
 * Switching (v1.4 / v1.1, unchanged): pedal release -> model 1 at once; pedal up and the pianist playing for 1 s ->
 * model 2; on model 2, the pianist silent 0.5 s or 2 s of predicted silence -> the generated notes from now go and
 * model 1 takes over. Model 2's notes go out at r66_replay.write_midi's velocity (+10, 20..127).
 */
class HybridV15ReductionTransformer : public ReductionTransformer {
public:
    static constexpr int64_t kPlayToWaitMs = 1000;
    static constexpr int64_t kStopMs = 500;
    /** Model 2 -> model 1 (Joel, Dec 5 2026): only after this long with no piano key down (a held key is not silence). */
    static constexpr int64_t kSilenceToModel1Ms = 1000;
    static constexpr int32_t kPredictedSilenceCs = 200;

    enum class Reason { Start, PedalReleased, Playing, Stopped, PredictedSilence, Accompaniment };

    explicit HybridV15ReductionTransformer(ModelConfig &modelConfig);

    [[nodiscard]] auto hasSilentSide() const -> bool { return true; }
    [[nodiscard]] auto usesWaitMinPlay() const -> bool { return false; }

    void run() override {
        threadInit();
        threadRun();
        threadStop();
    }
    void threadInit() {}
    void threadRun();
    void threadStop() {}

    /** Model 1 (cont_r3, vocab 11768) and model 2 (R66, vocab 55793). */
    auto init(const char *silentModelPath, const char *simultaneousModelPath) -> bool;
    /** Tests: other models (owned). */
    auto initWithModels(std::unique_ptr<StreamingKv::Backend> silent, std::unique_ptr<R66::Model> simultaneous) -> void;
    std::string lastInitError;
    [[nodiscard]] auto label() const -> const char * { return "Hybrid v1.5"; }

    [[nodiscard]] auto isModelLoaded() const -> bool override { return silentBackend != nullptr && simModel != nullptr; }
    [[nodiscard]] auto inputEventWidth() const -> size_t override { return 4; }
    [[nodiscard]] auto modelOfNote(int32_t noteId) -> std::string override;

    [[nodiscard]] auto usesSilentModel() const -> bool { return silentActive.load(); }
    [[nodiscard]] auto reason() const -> Reason { return reasonValue.load(); }
    /** ms the pianist has been playing (-1 = not playing): the Active Model widget's progress to model 2. */
    [[nodiscard]] auto playingForMs() const -> int64_t { return playingForValue.load(); }
    /** Model 2's counters (the Active Model widget). */
    [[nodiscard]] auto simultaneousStats() const -> R66::Engine::Stats;

    /** Clock / wall clock (tests replace them). */
    std::function<int32_t()> nowCsProvider;
    std::function<int64_t()> wallMsProvider;
    /** The mood preset's / pad's temporal density (TemporalDensity; AUTO = no target), as v1.1. */
    std::function<int32_t()> tdValueProvider;
    /** The orchestra's TD measured after the OT (OrchestrationTransformer::orchestraTd), as v1.1. */
    std::function<std::optional<double>()> measuredTdProvider;
    /** One loop iteration without waiting (tests). True when notes were produced. */
    auto stepOnce() -> bool;
    std::string silentName = "model 1";
    std::string waitName = "model 2";

private:
    auto onGenerationPauseChanged(bool paused) -> void override {
        if (! paused) {
            pedalReleased.store(true);
            tdSoftResetRequested.store(true); // as v1.1: a pedal press only drops a negative gamma
        }
    }
    [[nodiscard]] auto tdGamma() const -> std::optional<float>;
    auto tickTdControl() -> void;
    auto nowCs() const -> int32_t;
    [[nodiscard]] auto wallMs() const -> int64_t;
    auto applySettings() -> void;
    auto resetStreams(int32_t now) -> void;
    auto drainInput() -> bool;
    auto updateHybrid(int32_t now) -> void;
    auto setSilent(bool silent, Reason why, int32_t now) -> void;
    auto cutGeneratedFrom(int32_t now) -> void;
    [[nodiscard]] auto predictsSilenceFrom(int32_t now) const -> bool;
    auto generate(int32_t now) -> bool;
    auto resetGenerationClock(int32_t now) -> void;
    auto rewindFrom(int32_t cut) -> void;
    auto absorbWhileStopped(int32_t now) -> void;
    /** One note out (playback, OT, the RT's context view); returns its note id. */
    auto emitNote(int32_t onsetCs, int32_t durationCs, int32_t pitch, int32_t velocity, bool melody, bool simultaneous) -> int32_t;
    /** Model 2 cut / dropped notes it already sent. */
    auto applyUpdates(const std::vector<R66::Engine::Update> &updates) -> void;
    auto shortenToken(Token &old, int32_t durationCs) -> void; // a sent note gets a shorter length (TokenUpdate)
    /** Model 2's event holding a sent note (its own, or a mirrored model-1 group) ends when its last sent note ends. */
    auto syncSimDuration(int32_t noteId) -> void;
    int32_t lastSentDurationCs = 0; // emitNote: the length the last sent note went out with
    auto findSent(int32_t noteId) -> Token *;
    auto forgetSoundingFrom(int32_t t) -> void;

    std::unique_ptr<StreamingKv::Backend> silentBackend;
    std::unique_ptr<R66::Model> simModel;
    InformativeWaitEngine silentEngine;
    TdController tdControl; // model 1's density controller (presets / TD pads), v1.1's
    int64_t lastTdTickMs = -1;
    std::atomic<bool> tdResetRequested{false};
    std::atomic<bool> tdSoftResetRequested{false};
    R66::Engine simEngine;
    mutable std::mutex simStatsMutex;
    R66::Engine::Stats simStats;

    std::atomic<bool> silentActive{true};
    std::atomic<Reason> reasonValue{Reason::Start};
    std::atomic<bool> pedalReleased{false};
    int64_t playingSinceMs = -1;
    std::atomic<int64_t> playingForValue{-1};
    uint64_t silentSeed = 0;
    uint64_t simSeed = 1;
    int32_t simSinceCs = INT32_MIN;
    bool streamsStarted = false;
    std::map<int64_t, std::vector<Token>> simTokens; // model 2 event id -> the notes it sent (cut / drop later)
    std::map<int32_t, Token> silentTokens;           // model 1's notes by id (model 2 may cut them on a clash)
    struct Sounding {
        int32_t noteId = -1, onset = 0, end = 0;
    };
    std::map<int32_t, Sounding> soundingByPitch; // the latest sent note per pitch (r66_decode.no_same_pitch_overlap)
    std::mutex noteModelMutex;
    std::map<int32_t, bool> noteIsSimultaneous; // note id -> model 2 (operation log)
};
