#pragma once

#include "VirtualOrch/reduction/TdSizeBias.h"
#include "VirtualOrch/DensitySplit.h"
#include "VirtualOrch/OrchestraTdMeter.h"
#include <deque>

#include <JuceHeader.h>

#include <atomic>
#include <functional>
#include <optional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "VirtualOrch/MusicToken.h"
#include "VirtualOrch/reduction/GroupTokenEngine.h"
#include "VirtualOrch/reduction/R66HarmEngine.h"
#include <map>
#include "VirtualOrch/reduction/ReductionTransformer.h"
#include "VirtualOrch/reduction/RtLogitAdjustments.h"
#include "VirtualOrch/reduction/StreamingKvCache.h"
#include "VirtualOrch/reduction/TdController.h"
#include "VirtualOrch/reduction/WaitTracker.h"

/**
 * HYBRID v1.4 (2026-11-26): HybridChordTokenReductionTransformer (v1.2) copied, with the v1.4 group-token models
 * (orchestration docs/model_specs/v14_group_tokens.txt): model 1 = m1_v4 (rt_continuation_chordal.onnx, vocab 12096),
 * model 2 = m2_v4 (rt_simultaneous_chordal.onnx, vocab 12239), both run by GroupTokenEngine. A group (and a WAIT
 * block) goes to the OT and playback as ONE Token (bass pitch + chordShape), decoded there with the v4 voicing bank
 * (GroupChord::expand; the bank is loadVoicingBank's, shared through GroupChord::setSharedBank). The mirrored note
 * keeps its group, so each model sees the other's groups as groups. The v1.2 comment follows.
 *
 * Hybrid v1.2, its own reduction transformer (Joel, 2026-11-25: "each one inherits from the base reduction
 * Transformer class so that they are all independent of each other. i don't want v1.2's changes to affect v1.1").
 * A copy of HybridInformativeWaitReductionTransformer / InformativeWaitEngine as of v1.2 (GroupTokenEngine), so
 * nothing here changes v1.1. The original comment follows.
 *
 * Hybrid v1.1: overnight model 1 (continuation, vocab 11768) while the pianist is silent, the informative-WAIT
 * model (overnight model 2, vocab 11879) while they play. The switching rules are W3's HybridTransformer's
 * (TwoInstrumentAnticipatedReductionTransformer::Variant::Hybrid):
 *   - a pedal release (or un-pause) switches to model 1 at once;
 *   - pedal up and the user playing for 1 s ("playing" = a key down or the last release < 0.5 s ago): model 2;
 *   - on model 2 and the user silent for 0.5 s: every note generated from now on is cut and model 1 takes over;
 *   - on model 2, not paused, nothing generated sounding now and the next generated onset >= 2 s ahead (or nothing
 *     queued for 2 s): the same cut, model 1 takes over and the 1 s playing timer starts again.
 * Each model has its own engine and token stream (their vocabularies differ); both get every piano note, and each
 * generated note is mirrored into the other model's context, so both always see the same music.
 *
 * Dynamic LogitTD as in W3's Hybrid: one TdController per model ("m1", "m2"), ticked every TdController::kTickMs
 * from the orchestra's measured density, each updated only while its model draws (m2 frozen while it waits on a
 * WAIT); the gamma goes to that model's onset draws (GroupTokenEngine::Settings::tdGamma). Both go back to
 * their warm-start gamma on a stream restart; a pedal press only drops a negative gamma. TD AUTO: no shift.
 *
 * Hybrid v1.2 (2026-11-24): the same, with the chord-token model 2 (m2c, vocab 14071; picked by the ONNX vocab): its
 * engine runs GroupTokenEngine::Settings::chordTokens (CHORD blocks decoded for the OT with the preset's voicing
 * bank, [LATE d], [DUR?]). Model 1 needs nothing new: it never reads model 2's tokens; each model-2 note it mirrors
 * is a decoded chord note (or the leftover), so model 1 sees the chord as plain quads, and its own piano durations
 * stay its own estimate / release rewrite.
 *
 * Logit adjustments as the legacy Hybrid (RtLogitAdjustments): model 1 takes the silent side's (hybridV1*, all ON,
 * base taus), model 2 the main ones (all OFF, the widget's taus); the BiasSettings switch and silence gate apply to
 * the three biases; both draw within the Launchpad register range.
 */
class HybridGroupReductionTransformer : public ReductionTransformer, public RtLogitAdjustments {
public:
    static constexpr int64_t kPlayToWaitMs = 1000;
    static constexpr int64_t kStopMs = 500;
    /** v1.6, model 2 -> model 1 (Joel, Dec 5 2026): only after this long with no piano key down (v1.4: kStopMs or predicted silence). */
    static constexpr int64_t kSilenceToModel1Ms = 1000;
    static constexpr int32_t kPredictedSilenceCs = 200;
    /** Added to model 2's output velocities (capped at 127): heard over the pianist. */
    static constexpr int32_t kSimultaneousVelocityBoost = 16;

    enum class Reason { Start, PedalReleased, Playing, Stopped, PredictedSilence, Accompaniment };

    /**
     * Hybrid v1.6 (Dec 5 2026, docs/HYBRID_V16.md) is this class with Variant::V16: model 1 = v1.4's group-token
     * continuation model with v1.5's sampling style fixed in code (no logit adjustments, no knobs) and OD/CD; model 2 =
     * the harmony-first R66 model (orchestration docs/v1.6_simultaneous_docs.md) run by R66::HarmEngine with samplingV1's
     * rules (it cuts clashes itself, so the OT's clash release is off while v1.6 is active). v1.4's switching rules; each
     * model's notes mirrored into the other's context.
     */
    enum class Variant { V14, V16 };
    explicit HybridGroupReductionTransformer(ModelConfig &modelConfig, Variant variant = Variant::V14);
    [[nodiscard]] auto isV16() const -> bool { return variant == Variant::V16; }

    [[nodiscard]] auto hasSilentSide() const -> bool override { return true; }
    [[nodiscard]] auto usesWaitMinPlay() const -> bool override { return false; }

    void run() override {
        threadInit();
        threadRun();
        threadStop();
    }
    void threadInit() {}
    void threadRun();
    void threadStop() {}

    /** Load model 1 (silent side, vocab 11768) and the chord-token model 2 (playing side, vocab 14071). */
    auto init(const char *silentModelPath, const char *waitModelPath) -> bool;
    /** v1.4: the voicing bank v4 (orchestration/overnight/build_voicing_bank_v4.py, voicing_bank_v4.json); false if unreadable. */
    auto loadVoicingBank(const std::string &path) -> bool;
    /** Tests: the bank directly, and the chord-token mode without an ONNX vocab check. */
    auto setVoicingBank(std::shared_ptr<const GroupChord::VoicingBankV4> bank) -> void { voicings = std::move(bank); GroupChord::setSharedBank(voicings); }
    auto setChordModel(bool on) -> void { chordModel.store(on); }
    [[nodiscard]] auto isChordModel() const -> bool { return chordModel.load(); }
    [[nodiscard]] auto label() const -> const char * { return isV16() ? "Hybrid v1.6" : "Hybrid v1.4"; }
    /** v1.6: model 2's counters (R66::HarmEngine). */
    [[nodiscard]] auto harmStats() const -> R66::HarmEngine::Stats;
    /** v1.6: which model 1 this is (checkpoint JSON "model1Melody" / "model1Top"): cont_r4 = melody, cont_r5 = melody +
     *  TOP; both false = v1.4's m1_v4. */
    auto setModel1Tokens(bool melody, bool top) -> void {
        model1Melody.store(melody);
        model1Top.store(top);
    }
    /**
     * The Model Delay widget (Dec 6 2026): every note sent, with how far ahead of the clock it went out (lead, cs; < 0
     * = late), and model 2's step times. Kept for the last 60 s of wall time.
     */
    struct DelaySample {
        int64_t wallMs = 0;
        int32_t leadCs = 0;
        bool model2 = false;
    };
    struct StepSample {
        int64_t wallMs = 0;
        float ms = 0;
    };
    [[nodiscard]] auto delaySamples() const -> std::vector<DelaySample>;
    [[nodiscard]] auto model2Steps() const -> std::vector<StepSample>;
    /** Model 2's KV cache stays on the GPU (R66::OnnxModel::deviceKv). */
    [[nodiscard]] auto model2DeviceKv() const -> bool;
    /** v1.6: model 2's pedal notes (checkpoint JSON "model2Pedal", default false: Joel, Dec 6 2026, melody and chords
     *  only for now). Applied at the next stream reset (Start). */
    auto setModel2Pedal(bool on) -> void { model2Pedal.store(on); }
    /** v1.6: model 2's new-phrase threshold (R105; checkpoint JSON "model2MelPhrase"; the Reduction Temperature
     *  widget's "New phrase" slider). Applied at model 2's next step. Default 0.3 (Joel, Dec 6 2026: at samplingV2's 0.5
     *  the melody hardly started); the phrase-continuation threshold (R106, "model2MelCont") likewise 0.3. */
    auto setModel2MelCont(float p) -> void { model2MelCont.store(p); }
    [[nodiscard]] auto getModel2MelCont() const -> float { return model2MelCont.load(); }
    auto setModel2MelPhrase(float p) -> void { model2MelPhrase.store(p); }
    /** v1.6: R105's threshold for model 2's first melody note after each switch into simultaneous mode (checkpoint
     *  JSON "model2FirstMelPhrase", default 0.1; Joel, Dec 7 2026: lock in to a melody sooner); then model2MelPhrase. */
    auto setModel2FirstMelPhrase(float p) -> void { model2FirstMelPhrase.store(p); }
    [[nodiscard]] auto getModel2FirstMelPhrase() const -> float { return model2FirstMelPhrase.load(); }
    /** v1.6: the melody-only pitch bias's base τ / τ′, both models (checkpoint JSON "melodyPitchTau", default 0.05);
     *  applied while UserSettings::melodyPitchBias() is on (the switch in the Generation widget). */
    auto setMelodyPitchTau(float tau) -> void { melodyPitchTau.store(tau); }
    [[nodiscard]] auto melodyPitchTauNow() const -> float;
    [[nodiscard]] auto getModel2MelPhrase() const -> float { return model2MelPhrase.load(); }
    /**
     * v1.6: model 2's mix, relative to the pianist (Joel, Dec 6 2026). With p the median velocity of the piano's recent
     * keys and v the model's own (r66_decode.write's), a note plays at p + (v - p) x k: chords k = chordRel (default
     * 1.5), never above p (Joel, Dec 6 2026: a chord the model makes louder than the pianist plays at p, a softer one
     * further down), the melody k = melodyRel (default 1.5: further from it), never below p, at most melodyCap
     * (120). The pedal plays at v. Checkpoint JSON "model2ChordRel" / "model2MelodyRel" / "model2MelodyCap"; live: the
     * Reduction Temperature widget. Only what is played: the models' contexts keep v. Before: chords x 0.7 under a
     * melody, then x 1.2; melody + 8.
     */
    auto setModel2ChordRel(float k) -> void { model2ChordRel.store(k); }
    [[nodiscard]] auto getModel2ChordRel() const -> float { return model2ChordRel.load(); }
    auto setModel2MelodyRel(float k) -> void { model2MelodyRel.store(k); }
    [[nodiscard]] auto getModel2MelodyRel() const -> float { return model2MelodyRel.load(); }
    auto setModel2MelodyCap(int32_t v) -> void { model2MelodyCap.store(v); }
    [[nodiscard]] auto getModel2MelodyCap() const -> int32_t { return model2MelodyCap.load(); }
    /** The piano's recent median velocity (the last 64 keys of the last 30 s; 64 before any). */
    [[nodiscard]] auto pianoMedianVelocity() const -> int32_t;
    static constexpr int32_t kPianoMedianKeys = 64;
    static constexpr int64_t kPianoMedianMs = 30000;
    static constexpr int32_t kPianoMedianDefault = 64;
    /** r66_decode.write's velocity (level + 10, 20..127; a chord note of a group of n > 1 voiced notes / sqrt(n), at
     *  least 20): v, what the contexts get. */
    [[nodiscard]] static auto model2ContextVelocity(int32_t level, R66::Kind kind, int32_t groupSize) -> int32_t;
    /** The velocity a model 2 note is played at: p + (v - p) x k (chords chordRel, melody melodyRel and at most
     *  melodyCap; the pedal v), 1..127. */
    [[nodiscard]] static auto model2Velocity(int32_t level, R66::Kind kind, int32_t groupSize, int32_t pianoMedian, float chordRel,
                                             float melodyRel, int32_t melodyCap) -> int32_t;
    /** Both models' mix (Joel, Dec 6 2026): v, the model's own velocity, played at p + (v - p) x k. The melody: k =
     *  melodyRel, never below p, at most melodyCap; the rest (chords, groups, lone notes): k = chordRel, never above p.
     *  1..127. */
    [[nodiscard]] static auto mixVelocity(int32_t v, bool melody, int32_t pianoMedian, float chordRel, float melodyRel,
                                          int32_t melodyCap) -> int32_t;
    /** Tests: v1.6's model 1 backend and model 2 (owned). */
    auto initV16WithModels(std::unique_ptr<StreamingKv::Backend> silent, std::unique_ptr<R66::Model> harm) -> void;
    /** Tests: other backends (owned). */
    auto initWithBackends(std::unique_ptr<StreamingKv::Backend> silent, std::unique_ptr<StreamingKv::Backend> wait)
        -> void;
    std::string lastInitError;

    [[nodiscard]] auto isModelLoaded() const -> bool override {
        return silentBackend != nullptr && (isV16() ? harmModel != nullptr : waitBackend != nullptr);
    }
    [[nodiscard]] auto inputEventWidth() const -> size_t override { return 4; }

    /** Model 2's mode (unconstrained by default). */
    auto setWaitMode(GroupTokenEngine::Mode mode) -> void { waitMode.store(static_cast<int>(mode)); }
    auto setPrecompute(bool on) -> void { precompute.store(on); }
    /**
     * The temperature of each model's pitch / velocity / SHAPE draws (otherTemperature; Nov 29 2026, Joel, set from the
     * sample viewer): model 1 (piano-silent) and model 2 (playing). The app keeps 0.5 for both; durations have their own.
     */
    static inline std::atomic<float> silentOtherTemperature{0.5f};
    static inline std::atomic<float> waitOtherTemperature{0.5f};
    /** Model 2's shortest allowed WAIT (cs; 0 = any): GroupTokenEngine::Settings::minWaitCs. */
    auto setMinWaitCs(int32_t cs) -> void { minWaitCs.store(cs); }
    /**
     * Both models' duration draws (DUR / SDUR): temperature and min-p (< 0 = the engine's otherTemperature /
     * minP): GroupTokenEngine::Settings::durationTemperature / durationMinP. The checkpoint JSON's
     * "durationTemperature" / "durationMinP".
     */
    auto setDurationSampling(float temperature, float minP) -> void {
        durationTemperature.store(temperature);
        durationMinP.store(minP);
    }
    /** Model 2's WAIT share cap at the onset step (0 = off): Settings::waitCeiling, the JSON's "waitCeiling". */
    auto setWaitCeiling(float c) -> void { waitCeiling.store(c); }
    /** Model 2's longest WAIT (cs; 0 = the vocabulary's 3 s): Settings::maxWaitCs. */
    auto setMaxWaitCs(int32_t cs) -> void { maxWaitCs.store(cs); }
    /** How long model 2 keeps a piano group open (cs; Settings::groupCloseCs, default the 5 cs training merge). */
    auto setPianoGroupCloseCs(int32_t cs) -> void { pianoGroupCloseCs.store(std::clamp(cs, 0, GroupTokenEngine::kMergeCs)); }
    /** The speculative WAIT: with an early close, a late note of the onset rolls back and joins it (Settings::mergeLateNotes). */
    auto setPianoLateMerge(bool on) -> void { pianoLateMerge.store(on); }
    /** Model 2: a fired group's close (cs; -1 = the group close), Settings::firedGroupCloseCs. */
    auto setFiredGroupCloseCs(int32_t cs) -> void { firedGroupCloseCs.store(cs < 0 ? -1 : std::min(cs, GroupTokenEngine::kMergeCs)); }
    /** Model 2's WAIT minimum: base + perNote x the chord's notes (cs; default 4 + 4), Settings::waitMinBaseCs / waitMinPerNoteCs. */
    /** Model 2 drops a WAIT the piano plays through: after `onsets` distinct onsets and `afterCs` (0 = off). */
    auto setDropWait(int32_t onsets, int32_t afterCs) -> void {
        dropWaitOnsets.store(std::max(0, onsets));
        dropWaitAfterCs.store(std::max(0, afterCs));
    }
    auto setWaitMinimum(int32_t baseCs, int32_t perNoteCs) -> void {
        waitMinBaseCs.store(std::max(0, baseCs));
        waitMinPerNoteCs.store(std::max(0, perNoteCs));
    }
    /** Model 2's start delay (ms; 0 = none): GroupTokenEngine::Settings::startDelayCs. */
    auto setStartDelayMs(int32_t ms) -> void { startDelayMs.store(ms); }
    /** Model 1 draws nothing for the first ms of a performance (0 = none); the piano still goes into its context.
     *  The sample viewer's continuation: model 1 listens to the prompt and plays from the cut. */
    auto setSilentStartDelayMs(int32_t ms) -> void { silentStartDelayMs.store(ms); }
    /**
     * Groups leave the RT decoded (Nov 26 2026, for now): each group is expanded into its notes here
     * (GroupChord::expand, the voicing bank) and the OT and playback get plain notes. false: one note with its
     * shape, decoded at the OT / playback (the design in HYBRID_V14.md, for later).
     */
    auto setDecodeGroupsAtRt(bool on) -> void { decodeGroupsAtRt.store(on); }
    /** A short WAIT's orchestra note: at its predicted onset (false) or at a redrawn onset (true). */
    auto setShortWaitRedraw(bool on) -> void { shortWaitRedraw.store(on); }
    [[nodiscard]] auto usesSilentModel() const -> bool { return silentActive.load(); }
    /** Model 1 holds while the piano plays (UserSettings::silentModelOnlyInSilence; tests). */
    [[nodiscard]] auto heldForPiano() const -> bool { return silentHeldForPiano; }
    [[nodiscard]] auto reason() const -> Reason { return reasonValue.load(); }
    /** ms the pianist has been playing (-1 = not playing): the Active Model widget's progress to model 2. */
    [[nodiscard]] auto playingForMs() const -> int64_t { return playingForValue.load(); }

    /** Clock / wall clock (tests replace them). */
    std::function<int32_t()> nowCsProvider;
    std::function<int64_t()> wallMsProvider;
    /** One loop iteration without waiting (tests). True when notes were produced. */
    auto stepOnce() -> bool;
    std::string silentName = "model 1";
    /** Launchpad TD value (TemporalDensity::kAuto or a level); tests replace it. */
    std::function<int32_t()> tdValueProvider;
    /**
     * The orchestra's TD measured AFTER the OT (OrchestrationTransformer::orchestraTd: model notes as they will sound,
     * tremolo at 8 events a second), read at every TD tick; empty (or unset) = the RT's own count of its generated
     * onsets, as before. Set by AppSession (Nov 25 2026).
     */
    std::function<std::optional<double>()> measuredTdProvider;
    /** DensitySplit: the OT meter's full reading (its T: events per orchestra note, the tremolo share). */
    std::function<std::optional<OrchestraTdMeter::Reading>()> orchestraReadingProvider;
    /** Dynamic LogitTD, per model ("m1" silent side, "m2" playing side): what the TD widget shows. */
    struct TdControlView {
        std::string model;
        TdController::State state;
    };
    [[nodiscard]] auto getTdControlStates() const -> std::vector<TdControlView> {
        const std::lock_guard<std::mutex> lock(tdViewMutex);
        return tdViews;
    }
    /** The playing side's WAITs (WAIT Visualizer); nothing pending while model 1 draws. */
    [[nodiscard]] auto waitState() const -> WaitTracker::Snapshot { return waitTracker.snapshot(); }
    /** The gamma a model draws with now (empty at TD AUTO). */
    [[nodiscard]] auto tdGamma(bool silentModel) const -> std::optional<float>;
    std::string waitName = "informative WAIT";

private:
    const Variant variant;
    // ---- v1.6: model 2 = the harmony-first R66 model
    R66::HarmEngine harmEngine;
    std::unique_ptr<R66::Model> harmModel;
    uint64_t harmSeed = 1;
    std::map<int64_t, std::vector<Token>> harmTokens; // model 2 event id -> the notes it sent (cut / drop later)
    std::map<int32_t, Token> m1Tokens;                 // model 1's sent tokens by note id (model 2 may cut them)
    mutable std::mutex harmStatsMutex;
    R66::HarmEngine::Stats harmStatsValue;
    /** v1.6: model 1's settings on top of v1.4's: v1.5's sampling style, OD/CD kept. */
    auto applyV16(GroupTokenEngine::Settings &silent) -> void;
    /** v1.6: model 2 drew (or the piano came): its notes out, its cuts applied, its notes mirrored into model 1. */
    auto generateV16Model2(int32_t now) -> bool;
    /** v1.6: model 2 cut / dropped notes already sent (its own, or model 1's mirrored ones). */
    auto applyHarmUpdates(const std::vector<R66::HarmEngine::Update> &updates) -> void;
    /** v1.6: a sent token gets a shorter length (TokenUpdate to the OT, the history, both contexts). */
    /** A sent note's new length (a cut; with longer, R104's legato may also lengthen it): OT, playback, both contexts. */
    /** contexts false: only what plays (the OT, the playback, the record) changes; model 1's context keeps the length. */
    auto shortenSent(Token &old, int32_t durationCs, bool longer = false, bool contexts = true) -> void;
    /** v1.6: model 1's sent note joins model 2's context (a group: its voiced pitches). */
    auto mirrorIntoHarm(const Token &sent, bool melody, int32_t contextVelocity) -> void; // model 1's own velocity, not the mix
    std::atomic<bool> model1Melody{false};
    std::atomic<bool> model1Top{false};
    std::atomic<bool> model2Pedal{false};
    std::atomic<float> model2MelPhrase{0.3f};
    std::atomic<float> model2FirstMelPhrase{0.1f};
    std::atomic<float> melodyPitchTau{0.05f};
    std::atomic<float> model2MelCont{0.5f};
    std::atomic<float> model2ChordRel{1.5f};
    std::atomic<float> model2MelodyRel{1.5f};
    std::atomic<int32_t> model2MelodyCap{120};
    std::deque<std::pair<int64_t, int32_t>> pianoVelocities; // (wall ms, velocity) of the piano's recent keys
    auto recordDelay(int32_t onsetCs, bool model2) -> void;
    mutable std::mutex delayMutex;
    std::deque<DelaySample> delays;
    std::deque<StepSample> steps2;
    /** Model 2's settings (v1.4's; split out of applySettings so v1.6 can follow both). */
    auto applyWaitSettings(GroupTokenEngine::Settings &w, const GroupTokenEngine::Settings &s,
                           GroupTokenEngine::Settings::InputCut inputCut, int32_t minOnset, bool biases, int32_t low,
                           int32_t high) -> void;
    /** The operation log: an RT_DRAW per generated note, an RT_WAIT per WAIT event of model 2. */
    auto logDraw(const GroupTokenEngine &engine, const char *model, const GroupTokenEngine::OutNote &n,
                 int32_t noteId, int32_t now) -> void;
    auto logWaitEvent(const GroupTokenEngine::Event &e) -> void;

    auto onGenerationPauseChanged(bool paused) -> void override {
        if (! paused) {
            pedalReleased.store(true);
            // only drop a negative gamma: a full reset here zeroed it on every pedal press (Nov 25 2026)
            tdSoftResetRequested.store(true);
        }
    }
    auto nowCs() const -> int32_t;
    auto applySettings() -> void;
    auto resetStreams(int32_t now) -> void;
    auto drainInput() -> bool;
    auto updateHybrid(int32_t now) -> void;
    auto setSilent(bool silent, Reason why, int32_t now) -> void;
    auto cutGeneratedFrom(int32_t now) -> void;
    [[nodiscard]] auto predictsSilenceFrom(int32_t now) const -> bool;
    auto generate(int32_t now) -> bool;
    /** Publish the active engine's key estimate (CurrentKey) for the orchestration model. */
    auto publishKey(int32_t now) -> void;
    /**
     * After a cut: the generation clock (currentTime, and with it the polyphony lower bound) goes to the
     * newest generated note left, or `now`. Left at the furthest onset ever drawn, model 1 was forced
     * tens of seconds ahead and model 2 was switched out at once (Nov 24 2026).
     */
    auto resetGenerationClock(int32_t now) -> void;
    /** A mode cut: the generated notes from `cut` on leave both contexts (the rest stays). */
    auto rewindFrom(int32_t cut) -> void;
    /** Paused or stopped: both engines take in the input (nothing is drawn). */
    auto absorbWhileStopped(int32_t now) -> void;
    auto tickTdControl() -> void;
    /** CD v2 (DensitySplit::CdController): on OD v2's cadence (from tickOdV2), else on tickTdControl's 2 s gate. */
    auto tickCd() -> void;
    auto tickCd(const GroupTokenEngine::SplitStats &st1, const GroupTokenEngine::SplitStats &st2) -> void;
    /** OD v2: gamma every 5 new drawn onsets (or 2 s), and the runaway guard (DensitySplit.h). */
    auto tickOdV2() -> void;
    /** The distinct drawn onsets in ascending order (itemMutex held). */
    [[nodiscard]] auto drawnOnsets() const -> std::vector<int32_t>;
    [[nodiscard]] auto wallMs() const -> int64_t;

    std::unique_ptr<StreamingKv::Backend> silentBackend;
    std::unique_ptr<StreamingKv::Backend> waitBackend;
    GroupTokenEngine silentEngine;
    GroupTokenEngine waitEngine;

    std::atomic<bool> silentActive{true};
    std::atomic<Reason> reasonValue{Reason::Start};
    std::atomic<bool> pedalReleased{false};
    std::atomic<int> waitMode{0};
    std::atomic<bool> precompute{true};
    std::atomic<int32_t> minWaitCs{0};
    std::atomic<float> durationTemperature{-1.0f};
    std::atomic<float> durationMinP{-1.0f};
    std::atomic<float> waitCeiling{0.0f};
    std::atomic<int32_t> maxWaitCs{0};
    std::atomic<int32_t> pianoGroupCloseCs{GroupTokenEngine::kMergeCs};
    std::atomic<bool> pianoLateMerge{false};
    std::atomic<int32_t> firedGroupCloseCs{-1};
    std::atomic<int32_t> dropWaitOnsets{0};
    std::atomic<int32_t> dropWaitAfterCs{50};
    std::atomic<int32_t> waitMinBaseCs{4};
    std::atomic<int32_t> waitMinPerNoteCs{4};
    std::atomic<int32_t> startDelayMs{0};
    std::atomic<int32_t> silentStartDelayMs{0};
    std::atomic<bool> decodeGroupsAtRt{true};
    /** Where the RT loop's time went while model 2 precomputed (RT_PRECOMPUTE, Nov 30 2026). RT thread. */
    struct PrecomputeLoopSplit {
        double drain = 0, hybrid = 0, ticks = 0, activeStep = 0, otherAbsorb = 0, outputs = 0, rest = 0;
        int loops = 0, outputNotes = 0;
    };
    PrecomputeLoopSplit precomputeSplit;
    /** One RT loop's parts (RT_WAIT_LAG: the time outside model 2's steps). */
    struct LoopRecord {
        int64_t startUs = 0;
        double pre = 0, drain = 0, hybrid = 0, ticks = 0, m1 = 0, m2 = 0, outputs = 0, gen = 0, nap = 0, total = 0;
    };
    std::vector<LoopRecord> loopRing; // the recent loops, oldest first (capped)
    LoopRecord thisLoop;              // the current loop, so far
    double genStepMs = 0, genAbsorbMs = 0, genOutputMs = 0; // the last generate()'s parts
    int genOutputNotes = 0;
    int precomputeTraceSeen = 0;
    int waitLagTraceSeen = 0;
    bool wasPrecomputing = false;
    auto emitPrecomputeTrace() -> void;
    auto emitWaitLagTrace() -> void; // RT_WAIT_LAG: where the time from a WAIT's reference onset to its draw went
    int32_t startedAtCs = 0;
    std::atomic<bool> shortWaitRedraw{false};
    std::atomic<bool> chordModel{true}; // v1.2: always the chord-token model 2 (tests may switch it off)
    std::shared_ptr<const GroupChord::VoicingBankV4> voicings;
    int64_t playingSinceMs = -1;
    bool silentHeldForPiano = false; // UserSettings::silentModelOnlyInSilence: model 1 holds while the piano plays
    bool pedalGo = false;         // the pedal was pressed: no kStopMs tail until a key goes down after it (updateHybrid)
    bool pedalSawRelease = false; // ... no key was down at some point since the press
    std::atomic<int64_t> playingForValue{-1};
    uint64_t silentSeed = 0; // random per run (threadRun); fixed in tests
    uint64_t waitSeed = 1;
    int32_t waitSinceCs = INT32_MIN;
    bool streamsStarted = false;

    WaitTracker waitTracker;
    TdController tdControlSilent, tdControlWait;
    TdSizeBias sizeBiasControl;               // v1.4's second TD lever (bigger groups), between tremolo and gamma
    std::atomic<float> sizeBiasValue{0.0f};   // its bonus, read by both engines (Settings::sizeBias)
    // DensitySplit (Nov 27 2026): gamma steers OD, the CD controller alpha (size, tremolo) and beta
    DensitySplit::CdController cdControl;
    DensitySplit::OdController odControl;     // iteration 6: gamma for OD (log-gap tilt, response curve)
    std::atomic<float> odGammaValue{0.0f};
    // OD v2 (Nov 27 2026): one gamma per model, the guard, the cadence
    DensitySplit::OdGammaController odV2Silent, odV2Wait;
    DensitySplit::OdGuard odGuard;
    int newOnsetsSinceOdUpdate = 0;  // itemMutex
    std::vector<int32_t> freshOnsets; // itemMutex: the new onsets drawn since gamma last changed (OD v2's evidence)
    int32_t lastItemOnset = INT32_MIN; // itemMutex
    int64_t lastOdUpdateMs = -1; // the 5-onset cadence's fallback timer (CD; OD v2's own measurement)
    int64_t lastOdGammaMs = -1;  // gamma's 2 s cadence (odOldMeasure)
    std::atomic<float> betaValue{0.0f};
    std::atomic<float> thetaValue{0.0f}; // CD v2 theta (the OT tremolo lever); commanded only while model 1 draws
    std::atomic<float> splitSizeValue{0.0f}; // alpha's size bias (read by the settings build)
    std::atomic<float> splitLengthValue{0.0f}; // alpha's length tilt (iteration 7)
    std::atomic<int32_t> odTargetValue{0}; // the OD gamma steers to (0: split off / AUTO)
    struct ItemRecord {
        int32_t onsetCs = 0;
        int32_t notes = 1; // a plain note 1, a group its N
        bool melody = false; // v1.6 cont: a melody note: an onset for OD, never an item for CD (B, N)
    };
    std::mutex itemMutex;
    std::deque<ItemRecord> itemRecords; // the reduction's items, for OD / B / N
    auto dropItemsFrom(int32_t cs) -> void;
    /** The density targets the OD / CD levers were learnt for: a change resets them (resetDensityLevers). */
    struct DensityTargets {
        int32_t td = 0, presetOd = 0, odOverride = 0;
        double cdOverride = 0.0;
        auto operator==(const DensityTargets &o) const -> bool {
            return td == o.td && presetOd == o.presetOd && odOverride == o.odOverride && cdOverride == o.cdOverride;
        }
    };
    std::optional<DensityTargets> lastDensityTargets;
    std::atomic<bool> model2OnGpu{true};      // v1.6: model 2's ONNX session got CUDA (else model 1 keeps playing)
    std::atomic<bool> model2CpuLogged{false};
    auto resetDensityLevers(const DensityTargets &to) -> void;
    std::atomic<bool> tdResetRequested{false};
    std::atomic<bool> tdSoftResetRequested{false};
    int64_t lastTdTickMs = -1;
    mutable std::mutex tdViewMutex;
    std::vector<TdControlView> tdViews;
};
