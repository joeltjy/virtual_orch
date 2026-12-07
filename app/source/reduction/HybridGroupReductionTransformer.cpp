#include "VirtualOrch/reduction/HybridGroupReductionTransformer.h"
#include "VirtualOrch/reduction/R66OnnxModel.h"
#include "VirtualOrch/reduction/R66Rules.h"
#include <cmath>
#include <set>

#include "VirtualOrch/CurrentKey.h"
#include "VirtualOrch/UserSettings.h"
#include "VirtualOrch/reduction/GroupChord.h"

#include <chrono>

#include "VirtualOrch/KeyLanding.h"
#include "VirtualOrch/MelodyNotes.h"
#include "VirtualOrch/OpLog.h"
#include "VirtualOrch/PolyphonyCap.h"
#include "VirtualOrch/RegisterRange.h"
#include "VirtualOrch/SessionLog.h"
#include "VirtualOrch/vocsep/VoiceSeparation.h"
#include "VirtualOrch/TemporalDensity.h"
#include "VirtualOrch/reduction/DenseTypes.h"
#include "VirtualOrch/reduction/TdOnsetBias.h"

#include <algorithm>
#include <random>
#include <set>

namespace {

constexpr int kEventWidth = 4;

auto denseQuad(int32_t time, int32_t durCs, int32_t instrument, int32_t pitch, int32_t velocity)
    -> std::array<int32_t, 4> {
    return {time, static_cast<int32_t>(DenseVocab::DurOffset) + durCs,
            static_cast<int32_t>(DenseVocab::NoteOffset) + DenseConfig::MaxPitch * instrument + pitch,
            static_cast<int32_t>(DenseVocab::VelocityOffset) + velocity};
}

auto loadOnnx(const char *path, std::vector<size_t> vocabs, std::string &error)
    -> std::unique_ptr<StreamingKv::OnnxBackend> {
    auto onnx = std::make_unique<StreamingKv::OnnxBackend>();
    if (! onnx->init(path, error))
        return nullptr;
    if (std::find(vocabs.begin(), vocabs.end(), onnx->vocabSize()) == vocabs.end()) {
        error = std::string(path) + ": vocab " + std::to_string(onnx->vocabSize()) + ", expected " + std::to_string(vocabs.front())
                + (vocabs.size() > 1 ? " or " + std::to_string(vocabs.back()) : std::string());
        return nullptr;
    }
    return onnx;
}


/** Both models' curves, weighted by their draws (DensitySplit). */
auto mixCurves(const std::optional<DensitySplit::Curve> &a, int na, const std::optional<DensitySplit::Curve> &b, int nb)
    -> std::optional<DensitySplit::Curve> {
    const int wa = a.has_value() ? std::max(1, na) : 0, wb = b.has_value() ? std::max(1, nb) : 0;
    if (wa + wb == 0)
        return std::nullopt;
    DensitySplit::Curve c{};
    for (size_t k = 0; k < c.size(); ++k)
        c[k] = ((a ? (*a)[k] * wa : 0.0) + (b ? (*b)[k] * wb : 0.0)) / (wa + wb);
    return c;
}
} // namespace

HybridGroupReductionTransformer::HybridGroupReductionTransformer(ModelConfig &modelConfigIn, Variant variantIn)
    : ReductionTransformer(variantIn == Variant::V16 ? "Reduction Transformer Hybrid v1.6" : "Reduction Transformer Hybrid v1.4",
                           modelConfigIn),
      variant(variantIn) {
    const auto logger = [this](const char *who) {
        return [this, who](const GroupTokenEngine::Event &e) {
            if (SessionLog::isRunning())
                SessionLog::add("IWAIT", juce::String(who) + " | " + juce::String(e.what) + " @" + juce::String(e.atCs)
                                             + " " + juce::String(e.a) + " " + juce::String(e.b)
                                             + (e.text.empty() ? juce::String() : " (" + juce::String(e.text) + ")"));
        };
    };
    silentEngine.onEvent = logger("m1");
    waitEngine.onEvent = [this, log = logger("m2")](const GroupTokenEngine::Event &e) {
        log(e);
        waitTracker.onEvent(e, nowCs());
        logWaitEvent(e);
    };
    tdValueProvider = [] { return DensitySplit::effectiveTd(TemporalDensity::get()); }; // OD x CD when both are set
}

auto HybridGroupReductionTransformer::init(const char *silentModelPath, const char *waitModelPath) -> bool {
    lastInitError.clear();
    std::string error;
    if (isV16()) {
        // v1.6: model 1 = v1.4's group-token continuation model (vocab 12096); model 2 = the harmony-first R66 model
        auto silent = loadOnnx(silentModelPath, {static_cast<size_t>(GroupTokenEngine::kContinuationVocab)}, error);
        if (silent == nullptr) {
            lastInitError = "model 1 (v1.4 group-token continuation, vocab 12096): " + error;
            reportSamplingError(juce::String(label()) + ": " + juce::String(lastInitError));
            return false;
        }
        auto harm = std::make_unique<R66::OnnxModel>();
        if (! harm->init(waitModelPath, error, 0, true, R66H::kVocab)) {
            lastInitError = "model 2 (harmony-first R66, vocab 56075): " + error;
            reportSamplingError(juce::String(label()) + ": " + juce::String(lastInitError));
            return false;
        }
        // model 2 decides before each piano onset (a held chord waits for it): on the CPU a step takes ~300-400 ms, every
        // proposal comes after its key, and the model only writes no-chord markers (the 18:21 log, Dec 6 2026)
        model2OnGpu = harm->onGpu();
        // either model on the CPU is an error the performer sees (Joel, Dec 6 2026): both are too slow there
        SessionLog::add("HYBRID16", juce::String("model 1 on the ") + (silent->onGpu() ? "GPU" : "CPU")
                                        + (silent->onGpu() ? juce::String() : juce::String(" (") + silent->deviceNote + ")")
                                        + juce::String(", model 2 on the ") + (harm->onGpu() ? "GPU" : "CPU")
                                        + (harm->onGpu() ? juce::String() : juce::String(" (") + harm->deviceNote + ")"));
        juce::String cpuError;
        if (! silent->onGpu())
            cpuError << "model 1 is on the CPU (" << juce::String(silent->deviceNote) << "): it will lag. ";
        if (! harm->onGpu())
            cpuError << "model 2 is on the CPU (" << juce::String(harm->deviceNote)
                     << "): too slow to play, so model 1 keeps playing while you play. ";
        if (cpuError.isNotEmpty())
            reportSamplingError(juce::String(label()) + ": " + cpuError + "Restart the app to retry the GPU.");
        if (voicings == nullptr || voicings->empty())
            SessionLog::add("HYBRID16", "v1.6: no voicing bank v4 loaded: model 1's groups are decoded in close position from the bass");
        silentName = juce::File(silentModelPath).getFileNameWithoutExtension().toStdString();
        waitName = juce::File(waitModelPath).getFileNameWithoutExtension().toStdString();
        initV16WithModels(std::move(silent), std::move(harm));
        return true;
    }
    auto silent = loadOnnx(silentModelPath, {static_cast<size_t>(GroupTokenEngine::kContinuationVocab)}, error);
    if (silent == nullptr) {
        lastInitError = "silent-side model (m1_v4 rt_continuation_chordal, vocab 12096): " + error;
        reportSamplingError(juce::String(label()) + ": " + juce::String(lastInitError));
        return false;
    }
    // model 2: the v1.4 group model m2_v4 (vocab 12239)
    auto wait = loadOnnx(waitModelPath, {static_cast<size_t>(GroupTokenEngine::kGroupVocab)}, error);
    if (wait == nullptr) {
        lastInitError = "playing-side model (m2_v4 rt_simultaneous_chordal, vocab 12239): " + error;
        reportSamplingError(juce::String(label()) + ": " + juce::String(lastInitError));
        return false;
    }
    chordModel.store(wait->vocabSize() == static_cast<size_t>(GroupTokenEngine::kGroupVocab));
    if (voicings == nullptr || voicings->empty())
        SessionLog::add("HYBRID14", "v1.4: no voicing bank v4 loaded: groups are decoded in close position from the bass");
    silentName = juce::File(silentModelPath).getFileNameWithoutExtension().toStdString();
    waitName = juce::File(waitModelPath).getFileNameWithoutExtension().toStdString();
    initWithBackends(std::move(silent), std::move(wait));
    return true;
}

auto HybridGroupReductionTransformer::loadVoicingBank(const std::string &path) -> bool {
    const juce::File file(path);
    std::string error;
    auto bank = std::make_shared<GroupChord::VoicingBankV4>();
    if (! file.existsAsFile()) {
        error = "voicing bank v4 not found: " + path;
    } else if (bank->loadJson(file.loadFileAsString().toStdString(), error)) {
        voicings = std::move(bank);
        // the OT and reduction playback decode the groups (chord tokens) with it
        GroupChord::setSharedBank(voicings);
        SessionLog::add("HYBRID14", "voicing bank v4 " + juce::String(path) + ": " + juce::String(static_cast<int>(voicings->size())) + " shapes");
        return true;
    }
    voicings.reset();
    GroupChord::setSharedBank(nullptr);
    lastInitError = error;
    SessionLog::add("HYBRID", juce::String(error));
    return false;
}

auto HybridGroupReductionTransformer::initV16WithModels(std::unique_ptr<StreamingKv::Backend> silent,
                                                        std::unique_ptr<R66::Model> harm) -> void {
    silentBackend = std::move(silent);
    silentEngine.setBackend(silentBackend.get());
    harmModel = std::move(harm);
    harmEngine.setModel(harmModel.get());
    // piano onset groups close 15 ms after their last note, on the wall clock (the engine's clock is in cs)
    harmEngine.msClock = [this] { return wallMsProvider ? static_cast<double>(wallMsProvider()) : juce::Time::getMillisecondCounterHiRes(); };
    // model 2's decisions and their timing into the oplog (Joel, Dec 6 2026: which piano onsets get no chord, and is
    // it the model's choice or its inference time): M2_PROBE {"j": the probe's record}. With the probabilities too
    // (Joel, Dec 6 2026: as v1.4's top 10): the slot masses and top options cost ~1 ms a proposal (one softmax pass of
    // ~0.3 ms per row since jSlot was folded into one pass), next to ~10 ms of model calls; the matched chord takes none.
    harmEngine.probeDetail = true;
    harmEngine.probe = [](const std::string &j) {
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Rt, "M2_PROBE", {{"j", OpLog::Raw{j}}});
    };
}

auto HybridGroupReductionTransformer::initWithBackends(std::unique_ptr<StreamingKv::Backend> silent,
                                                                 std::unique_ptr<StreamingKv::Backend> wait) -> void {
    silentBackend = std::move(silent);
    waitBackend = std::move(wait);
    silentEngine.setBackend(silentBackend.get());
    waitEngine.setBackend(waitBackend.get());
}

auto HybridGroupReductionTransformer::nowCs() const -> int32_t {
    if (nowCsProvider)
        return nowCsProvider();
    return clock != nullptr ? static_cast<int32_t>(clock->getTime()) : 0;
}

auto HybridGroupReductionTransformer::applySettings() -> void {
    auto s = silentEngine.settings();
    s.continuation = true;
    s.mode = GroupTokenEngine::Mode::Unconstrained;
    s.precompute = false;
    // As the legacy Hybrid (Nov 24 2026): its input modes, polyphony cap, held keys rewritten at their
    // release (committed after 10 s), 10-500 cs durations, at most 10 notes a chord, no chord note in the
    // past, the global ahead throttle instead of a per-engine limit; a random seed per run. Sampling
    // (temperatures, min-p, top-p) stays the Python sampler's, as the models were evaluated with.
    const auto inputCut = isEditMode()         ? GroupTokenEngine::Settings::InputCut::Edit
                          : keepsQueueOnInput() ? GroupTokenEngine::Settings::InputCut::Accompaniment
                                                : GroupTokenEngine::Settings::InputCut::Jam;
    const int32_t minOnset = onsetLowerBoundCs();
    for (auto *x: {&s}) {
        x->inputCut = inputCut;
        x->editKeepCs = kEditCutAheadCs;
        x->minOnsetCs = minOnset;
        x->rewriteHeldDurations = true;
        x->holdCommitCs = 1000;
        x->minDurationCs = 10;
        x->maxDurationCs = 500;
        x->maxChordNotes = 10;
        x->chordLateCs = 0;
        x->drawAheadCs = 1 << 20; // no per-engine limit: the ahead throttle (outputMaxAheadSeconds)
    }
    s.ascendingChords = false; // v1's T3'' rules: no order at a shared onset
    s.maxAheadCs = GroupTokenEngine::kOnsetMax; // v1: no per-draw limit
    s.seed = silentSeed;
    const int32_t td = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    const bool split = DensitySplit::enabled.load() && (td != TemporalDensity::kAuto || DensitySplit::odOverride.load() > 0);
    const bool v2 = split && DensitySplit::odV2.load();
    // DensitySplit: gamma's kernel and the duration taper scale with the OD target (the onset gap), not the TD
    // (OD v2: OD per second, the taper still per 2 s: x 2)
    s.tdLevel = split && odTargetValue.load() > 0 ? (v2 ? 2 : 1) * odTargetValue.load() : td;
    s.targetGapCs = v2 && ! DensitySplit::odKernelGamma.load() && odTargetValue.load() > 0
                        ? static_cast<float>(DensitySplit::targetGapCs(odTargetValue.load()))
                        : 0.0f; // the kernel controller: its own kernel (on tdLevel = OD per 2 s)
    s.guardGapLoCs = v2 ? DensitySplit::guardGapLoCs.load() : 0;
    s.guardGapHiCs = v2 ? DensitySplit::guardGapHiCs.load() : 0;
    s.tdGamma = tdGamma(true);
    s.sizeBias = split ? splitSizeValue.load() : sizeBiasValue.load();
    s.chordBeta = split ? std::optional<float>(betaValue.load()) : std::nullopt;
    s.sizeBiasLog = split;
    s.gammaLogTilt = split && DensitySplit::odCurve.load();
    s.durationTilt = split ? splitLengthValue.load() : 0.0f;
    s.maxGapCs = split && odTargetValue.load() > 0
                     ? static_cast<int32_t>(std::lround(TdOnsetBias::kNegativeGammaMaxGaps
                                                        * (v2 ? DensitySplit::targetGapCs(odTargetValue.load())
                                                              : 200.0 / odTargetValue.load())))
                     : 0;
    const bool biases = biasesActiveNow(); // BiasSettings: the switch and the piano-silence gate
    const int32_t high = RegisterRange::highPitch();
    const int32_t low = PolyphonyCap::lowestPitch(getMaxPolyphony(), RegisterRange::lowPitch(), high); // Mono: above C4
    // model 1: the silent side's adjustments, with the base taus (the legacy Hybrid's v1)
    s.pitchBias = biases && hybridV1PitchBias.load();
    s.durationBias = biases && hybridV1DurationBias.load() && durationBiasAtTd(td);
    s.onsetGapBias = biases && hybridV1OnsetGapBias.load();
    s.shortGap = hybridV1ShortGapPenalty.load();
    s.logitTd = hybridV1LogitTd.load();
    // a polyphony cap: the density follows the durations, so they get the TD taper too (Nov 25 2026)
    s.tdDurationTaper = s.logitTd && getMaxPolyphony() > 0 && td > 4;
    s.pitchTau = hybridV1PitchTau.load();
    s.pitchTauPrime = hybridV1PitchTauPrime.load();
    s.durationTau = hybridV1DurationTau.load();
    s.durationTauPrime = hybridV1DurationTauPrime.load();
    s.onsetGapTau = hybridV1OnsetGapTau.load();
    s.pitchLow = low;
    s.pitchHigh = high;
    const float durT = durationTemperature.load();
    const float durP = durationMinP.load();
    s.durationTemperature = durT >= 0 ? std::optional<float>(durT) : std::nullopt;
    s.durationMinP = durP >= 0 ? std::optional<float>(durP) : std::nullopt;
    s.otherTemperature = silentOtherTemperature.load(); // model 1: pitch / velocity / SHAPE
    // model 1 (continuation): the 5 cs close and no speculative WAIT / late-note rollback, whatever model 2 uses
    s.groupCloseCs = GroupTokenEngine::kMergeCs;
    s.mergeLateNotes = false;
    auto w = waitEngine.settings();
    applyWaitSettings(w, s, inputCut, minOnset, biases, low, high);
    if (isV16()) {
        applyV16(s);
        harmEngine.setPitchBounds(low, high); // the preset's pitch bounds: hard bounds on model 2 too (as v1.5)
    }
    silentEngine.setSettings(s);
    waitEngine.setSettings(w);
}

auto HybridGroupReductionTransformer::applyWaitSettings(GroupTokenEngine::Settings &w, const GroupTokenEngine::Settings &s,
                                                        GroupTokenEngine::Settings::InputCut inputCut, int32_t minOnset,
                                                        bool biases, int32_t low, int32_t high) -> void {
    w.continuation = false;
    w.mode = static_cast<GroupTokenEngine::Mode>(waitMode.load());
    w.precompute = precompute.load();
    w.seed = waitSeed;
    w.inputCut = inputCut;
    w.editKeepCs = kEditCutAheadCs;
    w.minOnsetCs = minOnset;
    w.rewriteHeldDurations = true;
    w.holdCommitCs = 1000;
    w.minDurationCs = 10;
    w.maxDurationCs = 500;
    w.maxChordNotes = 10;
    w.chordLateCs = 0;
    w.drawAheadCs = 1 << 20;
    w.noWaitAfterExpiry = true; // no retry WAITs after an expiry: m2 plays on until the next piano note
    w.fireWindowCs = 6;         // +-6 cs, as in training
    w.waitTopK = 3;             // a piano onset at any of the model's 3 most likely WAIT lengths fires
    w.minWaitCs = minWaitCs.load(); // the checkpoint JSON's "minWaitCs" (0 = any length)
    w.durationTemperature = s.durationTemperature; // ... "durationTemperature" / "durationMinP" (both models)
    w.durationMinP = s.durationMinP;
    w.waitCeiling = waitCeiling.load();            // ... and "waitCeiling" (0 = off)
    w.maxWaitCs = maxWaitCs.load();                // ... and the longest WAIT (0 = 3 s)
    w.startDelayCs = startDelayMs.load() / 10; // ... and "startDelayMs" (v1.2 default 3000)
    w.shortWaitRedraw = shortWaitRedraw.load(); // ... and "shortWaitRedraw"
    w.expiryGraceCs = 20;       // live input arrives ~12 cs late (p90 ~15): wait for it before expiring
    w.groupCloseCs = pianoGroupCloseCs.load(); // the checkpoint JSON's "pianoGroupCloseMs" (default 50)
    w.mergeLateNotes = pianoLateMerge.load();  // ... and "pianoLateMerge" (the speculative WAIT)
    w.firedGroupCloseCs = firedGroupCloseCs.load(); // ... and "firedGroupCloseMs" (-1 = the group close)
    w.waitMinBaseCs = waitMinBaseCs.load();         // ... and "waitMinBaseMs" / "waitMinPerNoteMs" (40 + 40 x notes)
    w.waitMinPerNoteCs = waitMinPerNoteCs.load();
    w.dropWaitOnsets = dropWaitOnsets.load();       // ... and "model2DropWaitOnsets" / "model2DropWaitMs" (0 = off)
    w.dropWaitAfterCs = dropWaitAfterCs.load();
    // a pitch outside the anticipated top 5 is decoded for the note played (not the rank-1 branch's):
    // with the substitution, half the fires in a B-flat/D passage played chords made for other pitches
    w.outsideTopFiveAsRankOne = false;
    w.maxFireNotes = getMaxPolyphony(); // monophonic (cap 1): a fire places one note, not COUNT
    // "hybrid" (Nov 27 2026, viewer trial): the free notes one mono line, the WAIT-fired notes anything
    // MONO (cap 1) wins over hybrid (Nov 30 2026): with both, hybrid lifted the fire cap and a fire placed a chord
    w.freeMonophonic = UserSettings::simultaneousHybrid() && getMaxPolyphony() != 1;
    if (w.freeMonophonic)
        w.maxFireNotes = 0;
    w.ascendingChords = true; // W's rule: pitch >= the previous one at a shared onset
    w.maxAheadCs = 300;       // W: onsets at most 3 s ahead
    // Model 2 (the piano playing) has no density target (Joel, Nov 27 2026: simultaneous playing is auto or
    // monophonic only): as TD AUTO, whatever the TD / OD / CD. Only model 1 (continuation) is steered.
    w.tdLevel = TemporalDensity::kAuto;
    w.tdGamma = std::nullopt;
    w.sizeBias = 0.0f;
    w.chordBeta = std::nullopt;
    w.sizeBiasLog = false;
    w.gammaLogTilt = false;
    w.durationTilt = 0.0f;
    w.maxGapCs = 0;
    w.targetGapCs = 0.0f;
    w.guardGapLoCs = 0;
    w.guardGapHiCs = 0;
    // model 2: the main adjustments (all OFF by default) with the widget's taus
    w.pitchBias = biases && isPitchBiasEnabled();
    w.durationBias = biases && isDurationBiasEnabled() && durationBiasAtTd(TemporalDensity::kAuto);
    w.onsetGapBias = biases && isOnsetGapBiasEnabled();
    w.shortGap = isShortGapPenaltyEnabled();
    w.logitTd = isLogitTdEnabled();
    w.tdDurationTaper = false; // no target
    w.pitchTau = getPitchTauBase();
    w.pitchTauPrime = getPitchTauPrimeBase();
    w.durationTau = getDurationTauBase();
    w.durationTauPrime = getDurationTauPrimeBase();
    w.coarseDurationBins = true; // model 2 only: durations biased in coarse bins (τ′ = the preset's durationTauPrime)
    w.onsetGapTau = getOnsetGapTauBase();
    w.pitchLow = low;
    w.pitchHigh = high;
    // v1.4: the group model m2_v4: WAIT blocks with group tokens, [LATE d] (at most 2, then give up), [DUR?]
    w.chordTokens = chordModel.load();
    w.maxLates = 2;
    w.lateAnyOnset = UserSettings::lateAnyOnset(); // trial: after a LATE, the next piano onset fires
    w.otherTemperature = waitOtherTemperature.load(); // model 2: pitch / velocity / SHAPE (its fire blocks too)
}

auto HybridGroupReductionTransformer::applyV16(GroupTokenEngine::Settings &s) -> void {
    // Hybrid v1.6 (docs/HYBRID_V16.md): v1.5's sampling style, fixed here, whatever the checkpoint JSON or the widgets say.
    // Model 1 as v1.5's (overnight/cont_sample.py): onset at temperature 1 (no min-p, no top-p); duration, pitch / BASS,
    // SHAPE and velocity min-p 0.05 on the masked distribution, then temperature 1; no top-p. Durations 5..995 cs, at
    // most 12 notes a chord. No logit adjustment but OD / CD (DensitySplit, set above as v1.4's model 1).
    s.onsetTemperature = 1.0f;
    s.onsetTopP = 1.0f;
    s.otherTemperature = 1.0f;
    s.minP = 0.05f;
    s.topP = 1.0f;
    s.durationTemperature = 1.0f;
    s.durationMinP = 0.05f;
    s.minDurationCs = 10; // no note under 100 ms in the context (Joel, Dec 6 2026; v1.5's sampling had 5)
    s.maxDurationCs = 995;
    s.maxChordNotes = 12;
    s.minChordNoteShare = 0.0f;
    s.pitchBias = s.durationBias = s.onsetGapBias = s.shortGap = s.logitTd = s.tdDurationTaper = false;
    s.coarseDurationBins = false;
    s.keepSentWhileAbsorbing = true; // both models keep the past context (model 2's sent notes stay)
    // cont_r4 / cont_r5 (orchestration docs/v1.6_continuation_docs.md): the melody instrument and, for cont_r5, the TOP
    // token; the checkpoint JSON says which model 1 is ("model1Melody", "model1Top")
    s.melodySplit = model1Melody.load();
    s.melodyPitchTau = melodyPitchTauNow(); // the melody-only pitch bias (Dec 6 2026)
    s.groupTop = model1Top.load();
    s.topBank = voicings;
}

auto HybridGroupReductionTransformer::melodyPitchTauNow() const -> float {
    return UserSettings::melodyPitchBias() ? melodyPitchTau.load() : 0.0f;
}

auto HybridGroupReductionTransformer::resetStreams(int32_t now) -> void {
    silentEngine.reset(now);
    waitEngine.reset(now);
    if (isV16()) {
        harmEngine.setSeed(harmSeed);
        harmEngine.reset(now);
        harmEngine.setPedal(model2Pedal.load());
        harmTokens.clear();
        m1Tokens.clear();
    }
    CurrentKey::clear();
    waitTracker.clear();
    startedAtCs = now;
    streamsStarted = true;
    tdResetRequested.store(true); // a restart starts from gamma 0, not the last stream's
    dropItemsFrom(INT32_MIN);
    currentTime = now;
    playingSinceMs = -1;
    silentActive.store(true);
    reasonValue.store(Reason::Start);
    SessionLog::add("HYBRID", juce::String(silentName) + " from " + juce::String(now) + " (start)");
}

auto HybridGroupReductionTransformer::drainInput() -> bool {
    Token discarded{-1, -1, -1};
    while (inputConditioningQueue.pull(discarded)) {
    }
    bool applied = false;
    Token in{-1, -1, -1};
    // Accompaniment: the pianist is ignored. Their notes never reach either model's context (model 1
    // keeps continuing its own music; see updateHybrid); releases of keys pressed before still apply.
    if (keepsQueueOnInput()) {
        while (inputTokenQueue.pull(in)) {
        }
    }
    while (inputTokenQueue.pull(in)) {
        const int32_t pitch = DenseQuantize::snapPianoPitch(in.getPitch());
        const int32_t velocity = std::clamp(in.velocity > 0 ? in.velocity : DenseConfig::DefaultVelocity, 1, 127);
        const bool held = DenseSampling::isProvisionalDurationToken(in.duration, modelConfig.inputDuration);
        for (auto *e: {&silentEngine, &waitEngine}) {
            e->noteOn(in.time, pitch, velocity, KeyLanding::get(in.keyId));
            if (! held)
                e->noteOff(in.time, pitch, std::max(1, in.getRealDuration()));
        }
        if (isV16()) {
            harmEngine.noteOn(in.time, pitch, velocity);
            { // the piano's recent velocities (model 2's mix is relative to their median)
                const int64_t w = wallMs();
                pianoVelocities.emplace_back(w, velocity);
                while (! pianoVelocities.empty()
                       && (pianoVelocities.size() > static_cast<size_t>(kPianoMedianKeys) || pianoVelocities.front().first < w - kPianoMedianMs))
                    pianoVelocities.pop_front();
            }
            if (! held)
                harmEngine.noteOff(in.time, pitch, std::max(1, in.getRealDuration()));
        }
        const auto quad = denseQuad(in.time, DenseQuantize::snapDurationCs(in.getRealDuration()),
                                    DenseConfig::PianoReductionInputInstrument, pitch, DenseQuantize::snapVelocity(velocity));
        inputData.insert(inputData.end(), quad.begin(), quad.end());
        applied = true;
    }
    TokenUpdate update{};
    bool updated = false;
    while (updatesFromFilter.pull(update)) {
        if (orchestrationUpdatesIncoming != nullptr)
            orchestrationUpdatesIncoming->push(update);
        const int32_t pitch = DenseQuantize::snapPianoPitch(update.oldNote.getPitch());
        const int32_t finalDur = std::max(1, update.newNote.getRealDuration());
        silentEngine.noteOff(update.oldNote.time, pitch, finalDur);
        waitEngine.noteOff(update.oldNote.time, pitch, finalDur);
        if (isV16())
            harmEngine.noteOff(update.oldNote.time, pitch, finalDur);
        for (size_t i = 0; i + 3 < inputData.size(); i += kEventWidth)
            if (inputData[i] == update.oldNote.time
                && DenseQuantize::instrumentOfNoteToken(inputData[i + 2]) == DenseConfig::PianoReductionInputInstrument
                && inputData[i + 2] - static_cast<int32_t>(DenseVocab::NoteOffset) == pitch) {
                inputData[i + 1] = static_cast<int32_t>(DenseVocab::DurOffset) + DenseQuantize::snapDurationCs(finalDur);
                updated = true;
            }
    }
    if (applied || updated)
        notifyInputDataChanged();
    return applied;
}

auto HybridGroupReductionTransformer::setSilent(bool silent, Reason why, int32_t now) -> void {
    if (isV16() && ! silent && ! model2OnGpu.load()) {
        // model 2 on the CPU: too slow to answer a key before it comes (see the init): model 1 keeps playing
        if (! model2CpuLogged.exchange(true) && OpLog::on())
            OpLog::emit(OpLog::Src::Rt, "RT_HYBRID_HELD", {{"from", now}, {"why", "model 2 on the CPU"}});
        return;
    }
    reasonValue.store(why);
    if (silentActive.exchange(silent) == silent)
        return;
    if (isV16() && silent)
        harmEngine.interrupt(); // v1.6: model 2 stops: its proposal and held chords go
    else
        (silent ? waitEngine : silentEngine).interrupt(); // the model that stops drawing forgets its pending WAIT
    if (silent)
        waitTracker.cancel();
    if (! silent)
        waitSinceCs = now;
    if (isV16() && ! silent)
        harmEngine.armFirstMelody(); // its first melody note on a lower R105 threshold (model2FirstMelPhrase)
    static constexpr const char *kWhy[] = {"start", "pedal released", "playing 1 s", "silent 0.5 s",
                                           "2 s of predicted silence", "Accompaniment: the pianist is ignored"};
    const char *whyText = isV16() && why == Reason::Stopped ? "silent 1 s (no key down)" : kWhy[static_cast<int>(why)];
    SessionLog::add("HYBRID", juce::String(silent ? silentName : waitName) + " from " + juce::String(now) + " ("
                                  + whyText + ")");
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "RT_HYBRID", {{"model", silent ? "m1" : "m2"}, {"from", now}, {"why", whyText}});
}

auto HybridGroupReductionTransformer::cutGeneratedFrom(int32_t now) -> void {
    resetAheadThrottle();
    if (! hasGeneratedFrom(now)) {
        resetGenerationClock(now); // also with nothing to cut: the bound may still be far ahead
        return;
    }
    dropOutputHistoryFrom(now);
    dropItemsFrom(now);
    pushOutputToken(Token{now, static_cast<int32_t>(DenseVocab::DurOffset), static_cast<int32_t>(Vocab::ClearQueue)});
    silentEngine.dropGeneratedFrom(now, std::max(now, nowCs()));
    waitEngine.dropGeneratedFrom(now, std::max(now, nowCs()));
    if (isV16())
        harmEngine.dropGeneratedFrom(now);
    eraseStridedFrom(inputData, kEventWidth, now);
    notifyInputDataChanged();
    resetGenerationClock(now); // the generation clock goes back with the cut (see generate)
}

auto HybridGroupReductionTransformer::predictsSilenceFrom(int32_t now) const -> bool {
    int32_t nextOnset = INT32_MAX;
    int32_t lastEnd = waitSinceCs;
    for (const auto &t: getOutputHistory()) {
        if (t.note < static_cast<int32_t>(Vocab::NoteOffset) || t.note >= static_cast<int32_t>(Vocab::Rest))
            continue;
        const int32_t end = t.time + t.getRealDuration();
        if (t.time <= now && now < end)
            return false;
        if (t.time > now)
            nextOnset = std::min(nextOnset, t.time);
        else
            lastEnd = std::max(lastEnd, end);
    }
    if (nextOnset != INT32_MAX)
        return nextOnset - now >= kPredictedSilenceCs;
    return lastEnd != INT32_MIN && now - lastEnd >= kPredictedSilenceCs;
}

auto HybridGroupReductionTransformer::wallMs() const -> int64_t {
    return wallMsProvider ? wallMsProvider() : juce::Time::currentTimeMillis();
}

auto HybridGroupReductionTransformer::tdGamma(bool silentModel) const -> std::optional<float> {
    const int32_t td = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    const bool split = DensitySplit::enabled.load() && (td != TemporalDensity::kAuto || DensitySplit::odOverride.load() > 0);
    if (! split && td == TemporalDensity::kAuto)
        return std::nullopt;
    if (split && DensitySplit::odV2.load() && ! DensitySplit::odKernelGamma.load())
        return static_cast<float>((silentModel ? odV2Silent : odV2Wait).current().gamma);
    if (DensitySplit::enabled.load() && DensitySplit::odCurve.load())
        return odGammaValue.load(); // DensitySplit: one gamma (OdController) for both models
    return static_cast<float>((silentModel ? tdControlSilent : tdControlWait).current().gamma);
}

auto HybridGroupReductionTransformer::dropItemsFrom(int32_t cs) -> void {
    const std::lock_guard<std::mutex> lock(itemMutex);
    itemRecords.erase(std::remove_if(itemRecords.begin(), itemRecords.end(),
                                     [cs](const ItemRecord &r) { return r.onsetCs >= cs; }),
                      itemRecords.end());
}

auto HybridGroupReductionTransformer::resetDensityLevers(const DensityTargets &to) -> void {
    const auto &cd = cdControl.current();
    const double alpha = cd.x[DensitySplit::CdController::Size], beta = cd.x[DensitySplit::CdController::Beta];
    const double theta = cd.x[DensitySplit::CdController::Tremolo], delta = cd.x[DensitySplit::CdController::Length];
    const double gamma = tdControlSilent.current().gamma;
    tdControlSilent.reset();
    tdControlWait.reset();
    cdControl.reset();
    odControl.reset();
    odGammaValue.store(0.0f);
    odV2Silent.reset();
    odV2Wait.reset();
    {
        const std::lock_guard<std::mutex> lock(itemMutex);
        odGuard.reset();
    }
    DensitySplit::guardGapLoCs.store(0);
    DensitySplit::guardGapHiCs.store(0);
    betaValue.store(0.0f);
    thetaValue.store(0.0f);
    splitSizeValue.store(0.0f);
    splitLengthValue.store(0.0f);
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "DENSITY_RESET",
                    {{"td", to.td}, {"preset_od", to.presetOd}, {"od_override", to.odOverride}, {"cd_override", to.cdOverride},
                     {"gamma_was", gamma}, {"alpha_was", alpha}, {"beta_was", beta}, {"theta_was", theta}, {"delta_was", delta}});
}

auto HybridGroupReductionTransformer::tickTdControl() -> void {
    // Before the rate limit, so the next draw already uses gamma 0.
    const int32_t tdNow = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    const bool split = DensitySplit::enabled.load() && (tdNow != TemporalDensity::kAuto || DensitySplit::odOverride.load() > 0);
    // v1.4: far under the target, gamma waits two updates (tremolo first, then the size bias); split: gamma steers
    // OD alone, the CD controller has its own holds
    tdControlSilent.setFarUnderHoldTicks(split ? 0 : 2);
    tdControlWait.setFarUnderHoldTicks(split ? 0 : 2);
    tdControlSilent.setMinGamma(split ? TdController::kMinGammaSplit : TdController::kMinGamma);
    tdControlWait.setMinGamma(split ? TdController::kMinGammaSplit : TdController::kMinGamma);
    if (tdResetRequested.exchange(false)) {
        tdControlSilent.reset();
        tdControlWait.reset();
        sizeBiasControl.reset();
        sizeBiasValue.store(0.0f);
        cdControl.reset();
        odControl.reset();
        odGammaValue.store(0.0f);
        odV2Silent.reset();
        odV2Wait.reset();
        {
            const std::lock_guard<std::mutex> lock(itemMutex);
            odGuard.reset();
            newOnsetsSinceOdUpdate = 0;
            lastItemOnset = INT32_MIN;
            freshOnsets.clear();
        }
        DensitySplit::guardGapLoCs.store(0);
        DensitySplit::guardGapHiCs.store(0);
        lastOdUpdateMs = -1;
        lastOdGammaMs = -1;
        betaValue.store(0.0f);
        thetaValue.store(0.0f);
        splitSizeValue.store(0.0f);
        splitLengthValue.store(0.0f);
        lastTdTickMs = wallMs(); // the first update after a full tick of new notes
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Rt, "TD_CTRL_RESET", {});
    }
    if (tdSoftResetRequested.exchange(false)) {
        // Under a density target (a preset or a TD pad; Joel, Dec 6 2026) a pedal press keeps the levers: the soft reset
        // dropped a negative gamma, the thinning Solemn needs, at every press, and a preset is to hold for its 20 s
        // whatever the pedal does. With no target (AUTO) it runs as before.
        if (split) {
            if (OpLog::on())
                OpLog::emit(OpLog::Src::Rt, "TD_CTRL_SOFT_RESET", {{"skipped", "density target set"}, {"gamma_m1", tdControlSilent.current().gamma}});
        } else {
            tdControlSilent.softReset();
            tdControlWait.softReset();
            if (OpLog::on())
                OpLog::emit(OpLog::Src::Rt, "TD_CTRL_SOFT_RESET",
                            {{"gamma_m1", tdControlSilent.current().gamma}, {"gamma_m2", tdControlWait.current().gamma}});
        }
    }
    // A new density target (a preset, a TD press, the preset's expiry to AUTO; Joel, Dec 6 2026): the OD and CD levers
    // start from rest instead of carrying the last target's (the 14:21 log: Passionate's length tilt 1.43 and size
    // bias 4-6 stayed through "no preset" into Passionate again and Heroic, every note at the longest duration)
    const DensityTargets targets{tdNow, DensitySplit::presetOd.load(), DensitySplit::odOverride.load(), DensitySplit::cdOverride.load()};
    if (lastDensityTargets.has_value() && ! (*lastDensityTargets == targets))
        resetDensityLevers(targets);
    lastDensityTargets = targets;
    // The OT's tremolo lever (theta) belongs to model 1's CD control: 0 while model 2 plays (no target), the CD
    // controller's again when model 1 draws. Re-sent on every step so the command stays fresh and the OT's own
    // TD-based tremolo controller stays off.
    if (split)
        DensitySplit::commandTremolo(silentActive.load() ? thetaValue.load() : 0.0f, juce::Time::getMillisecondCounterHiRes());
    const int64_t nowMs = wallMs();
    if (lastTdTickMs >= 0 && static_cast<double>(nowMs - lastTdTickMs) < TdController::kTickMs)
        return;
    lastTdTickMs = nowMs;

    // The orchestra's density: the generated notes in the 3 s ending at the newest one (every note one event).
    std::optional<double> measured;
    {
        const auto history = getOutputHistorySince(INT32_MIN);
        const auto isNote = [](const Token &t) {
            return t.note >= static_cast<int32_t>(Vocab::NoteOffset) && t.note < static_cast<int32_t>(Vocab::Rest);
        };
        int32_t frontier = INT32_MIN;
        for (const auto &t: history)
            if (isNote(t))
                frontier = std::max(frontier, t.time);
        if (frontier != INT32_MIN) {
            int notes = 0; // every note is one event (a chord counts its notes), as OrchestraTdMeter
            for (const auto &t: history)
                if (isNote(t) && t.time > frontier - TdController::kWindowCs && t.time <= frontier)
                    ++notes;
            measured = TdController::measure(notes);
        }
    }
    // the orchestra after the OT, when it has a fresh reading (tremolo counts 8 a second there)
    bool measuredAfterOt = false;
    if (measuredTdProvider)
        if (const auto ot = measuredTdProvider()) {
            measured = *ot;
            measuredAfterOt = true;
        }
    const int32_t td = tdNow;
    const bool clockRunning = clock == nullptr || clock->isRunning();

    // DensitySplit: the reduction's onsets, items and notes in the 3 s ending at its newest item
    std::optional<double> od, b, n;
    int onsetsInWindow = 0, accOnsetsInWindow = 0, itemsInWindow = 0, notesInWindow = 0;
    {
        const std::lock_guard<std::mutex> lock(itemMutex);
        int32_t frontier = INT32_MIN;
        for (const auto &r: itemRecords)
            frontier = std::max(frontier, r.onsetCs);
        if (frontier != INT32_MIN) {
            std::set<int32_t> onsets, accOnsets; // every onset (OD); the accompaniment's (CD's B)
            for (const auto &r: itemRecords)
                if (r.onsetCs > frontier - TdController::kWindowCs && r.onsetCs <= frontier) {
                    onsets.insert(r.onsetCs);
                    if (r.melody)
                        continue;
                    accOnsets.insert(r.onsetCs);
                    ++itemsInWindow;
                    notesInWindow += r.notes;
                }
            onsetsInWindow = static_cast<int>(onsets.size());
            accOnsetsInWindow = static_cast<int>(accOnsets.size());
        }
    }
    if (onsetsInWindow > 0)
        od = TdController::measure(onsetsInWindow);
    if (accOnsetsInWindow > 0) {
        b = static_cast<double>(itemsInWindow) / accOnsetsInWindow;
        n = static_cast<double>(notesInWindow) / std::max(1, itemsInWindow);
    }
    std::optional<OrchestraTdMeter::Reading> otReading;
    if (orchestraReadingProvider)
        otReading = orchestraReadingProvider();
    const int32_t odTarget = split ? DensitySplit::odFor(td, DensitySplit::presetOd.load()) : 0;
    odTargetValue.store(odTarget);

    std::vector<TdControlView> views;
    if (split) {
        // CD v2: with OD v2 on its cadence (tickOdV2 -> tickCd), else here on the 2 s gate
        GroupTokenEngine::SplitStats st1, st2;
        if (! DensitySplit::odV2.load()) {
            st1 = silentEngine.takeSplitStats();
            st2 = waitEngine.takeSplitStats();
            tickCd(st1, st2);
        }
        const auto mix = mixCurves;
        // gamma: OD from the model's own gap curve (iteration 6)
        DensitySplit::OdController::Input oi;
        oi.target = odTarget;
        oi.measured = od;
        oi.gapCurve = mix(st1.gapCurve, st1.gapDraws, st2.gapCurve, st2.gapDraws);
        oi.draws = st1.gapDraws + st2.gapDraws;
        oi.clockRunning = clockRunning;
        const auto &os = odControl.tick(oi);
        odGammaValue.store(static_cast<float>(os.gamma));
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Rt, "OD_CTRL",
                        {{"od_target", odTarget}, {"od", od.value_or(-1.0)}, {"od_pred", os.predicted},
                         {"gamma", os.gamma}, {"error", os.error}, {"step", os.step}, {"expected", os.expected},
                         {"observed", os.observed}, {"rho", os.rho}, {"draws", oi.draws},
                         {"why", os.why.empty() ? OpLog::Value() : OpLog::Value(os.why)}});
    } else if (DensitySplit::tremoloCommand.load() >= 0.0f) {
        DensitySplit::commandTremolo(-1.0f, juce::Time::getMillisecondCounterHiRes()); // AUTO / off: the OT's own again
    }
    // the size bias: one for both models, on the same reading (held while the clock is stopped); split: alpha's
    const auto &size = ! split && clockRunning ? sizeBiasControl.tick(td, measured) : sizeBiasControl.current();
    sizeBiasValue.store(static_cast<float>(size.bonus));
    // gamma: the TD, or with the split the OD (the reduction's onsets)
    const bool kernelV2 = split && DensitySplit::odV2.load() && DensitySplit::odKernelGamma.load();
    // the kernel controller in OD v2's frame: OD per second outside, per 2 s inside
    const int32_t gammaTarget = split ? (kernelV2 ? 2 * odTarget : odTarget) : td;
    bool guardOn = false;
    if (kernelV2) {
        const std::lock_guard<std::mutex> lock(itemMutex);
        guardOn = odGuard.active();
    }
    const auto gammaMeasured = split ? od : measured;
    const auto tickOne = [&](TdController &controller, GroupTokenEngine &engine, const char *model) {
        const auto [sensitivity, draws] = engine.takeSensitivity();
        juce::ignoreUnused(draws);
        // waiting: drew nothing this tick because a WAIT is pending (not "not drawing")
        const bool waiting = ! sensitivity.has_value() && engine.hasPendingWait();
        // under the runaway guard gamma is frozen (the guard's mask, not gamma, sets those onsets): no update
        const auto &state = guardOn ? controller.current()
                                    : controller.tick({gammaTarget, gammaMeasured, sensitivity, clockRunning, waiting});
        views.push_back({model, state});
        if (kernelV2 && OpLog::on()) // the viewer's OD lane, in onsets per second
            OpLog::emit(OpLog::Src::Rt, "OD_CTRL",
                        {{"v", 2}, {"model", model}, {"controller", "kernel"}, {"od_target", odTarget},
                         {"od", gammaMeasured.has_value() ? *gammaMeasured / 2.0 : -1.0}, {"gamma", state.gamma},
                         {"error", state.error}, {"guard_left", guardOn ? 1 : 0},
                         {"why", guardOn ? OpLog::Value("guard") : state.why.empty() ? OpLog::Value() : OpLog::Value(state.why)}});
        if (OpLog::on()) // td 0 = AUTO (no target: the controller holds)
            OpLog::emit(OpLog::Src::Rt, "TD_CTRL",
                        {{"model", model}, {"td", td}, {"measured", state.measured},
                         {"measured_by", split ? "rt_onsets" : measuredAfterOt ? "ot" : "rt"},
                         {"target", gammaTarget}, {"error", state.error},
                         {"gamma", state.gamma}, {"k", state.k}, {"s_hat", state.sensitivity}, {"m", state.m},
                         {"frozen", state.frozen},
                         {"why", state.why.empty() ? OpLog::Value() : OpLog::Value(state.why)},
                         {"rho", state.rho}, {"slope", state.slope}, {"predicted", state.predicted},
                         {"observed", state.observed},
                         {"size_bias", size.bonus}, {"size_held", size.held}});
    };
    if (split && DensitySplit::odCurve.load()) {
        silentEngine.takeSensitivity();
        waitEngine.takeSensitivity();
        const auto &os = odControl.current();
        if (OpLog::on()) // for the viewer / report: gamma and OD in the usual record
            OpLog::emit(OpLog::Src::Rt, "TD_CTRL",
                        {{"model", "m1"}, {"td", td}, {"measured", od.value_or(0.0)}, {"measured_by", "rt_onsets"},
                         {"target", gammaTarget}, {"error", os.error}, {"gamma", os.gamma}, {"rho", os.rho},
                         {"predicted", os.expected}, {"observed", os.observed},
                         {"why", os.why.empty() ? OpLog::Value() : OpLog::Value(os.why)}});
    } else if (split && DensitySplit::odV2.load() && ! DensitySplit::odKernelGamma.load()) {
        // OD v2: gamma on its own cadence (tickOdV2), which takes the engines' sensitivity
    } else {
        tickOne(tdControlSilent, silentEngine, "m1");
        // model 2 has no density target: its controller does not tick (so it does not wind up either)
    }
    const std::lock_guard<std::mutex> lock(tdViewMutex);
    tdViews = std::move(views);
}

auto HybridGroupReductionTransformer::drawnOnsets() const -> std::vector<int32_t> {
    std::vector<int32_t> onsets;
    onsets.reserve(itemRecords.size());
    for (const auto &r: itemRecords)
        onsets.push_back(r.onsetCs);
    std::sort(onsets.begin(), onsets.end());
    onsets.erase(std::unique(onsets.begin(), onsets.end()), onsets.end());
    return onsets;
}

auto HybridGroupReductionTransformer::tickOdV2() -> void {
    const int32_t td = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    const bool split = DensitySplit::enabled.load() && (td != TemporalDensity::kAuto || DensitySplit::odOverride.load() > 0);
    if (! split || ! DensitySplit::odV2.load())
        return;
    const int32_t odT = DensitySplit::odFor(td, DensitySplit::presetOd.load());
    odTargetValue.store(odT);
    const int64_t nowMs = wallMs();
    // Nov 27 2026 (Joel): gamma on the old measurement and cadence (the onsets in the 3 s window / 3 s, every 2 s);
    // the rest of OD v2 as before (per second, the kernel on the real gap, bracketing, the guard). CD stays on the
    // 5-onset cadence. odOldMeasure false: OD v2's own (the onsets since gamma last changed, every 5 onsets).
    const bool oldMeasure = DensitySplit::odOldMeasure.load();
    std::optional<DensitySplit::OdReading> reading;
    bool guard = false;
    int guardLeft = 0;
    int freshCount = 0;
    int32_t frontierCs = 0;
    bool odDue = false;
    bool cdDue = false;
    {
        const std::lock_guard<std::mutex> lock(itemMutex);
        if (lastOdUpdateMs < 0)
            lastOdUpdateMs = nowMs; // the fallback counts from the first call
        if (lastOdGammaMs < 0)
            lastOdGammaMs = nowMs;
        cdDue = newOnsetsSinceOdUpdate >= DensitySplit::kOdUpdateOnsets
                || static_cast<double>(nowMs - lastOdUpdateMs) >= DensitySplit::kOdUpdateFallbackMs;
        odDue = DensitySplit::odKernelGamma.load() ? false // the kernel controller ticks in tickTdControl
                : oldMeasure                       ? static_cast<double>(nowMs - lastOdGammaMs) >= TdController::kTickMs
                                                   : cdDue;
        if (cdDue) {
            newOnsetsSinceOdUpdate = 0;
            lastOdUpdateMs = nowMs;
        }
        if (odDue) {
            lastOdGammaMs = nowMs;
            guard = odGuard.active();
            guardLeft = odGuard.onsetsLeft();
            frontierCs = lastItemOnset == INT32_MIN ? 0 : lastItemOnset;
            if (oldMeasure) {
                // the old measurement: the distinct onsets in the 3 s ending at the newest drawn one, over 3 s
                const auto onsets = drawnOnsets();
                int count = 0;
                for (const auto o: onsets)
                    if (o > frontierCs - DensitySplit::kOdWindowCs && o <= frontierCs)
                        ++count;
                if (count > 0)
                    reading = DensitySplit::OdReading{count * 100.0 / DensitySplit::kOdWindowCs, count, false};
            } else {
                if (guard)
                    freshOnsets.clear(); // drawn under the guard's mask: not gamma's evidence
                // the onsets drawn since gamma last changed (5 or more); with fewer, the 3 s window (n / 3 s if sparse)
                std::vector<int32_t> fresh = freshOnsets;
                std::sort(fresh.begin(), fresh.end());
                fresh.erase(std::unique(fresh.begin(), fresh.end()), fresh.end());
                freshCount = static_cast<int>(fresh.size());
                reading = freshCount >= DensitySplit::kOdMinOnsets ? DensitySplit::measureOd(fresh)
                                                                   : DensitySplit::measureOd(drawnOnsets());
            }
        }
    }
    if (odDue) {
        const bool clockRunning = clock == nullptr || clock->isRunning();
        const auto tickOne = [&](DensitySplit::OdGammaController &c, GroupTokenEngine &engine, const char *model) -> bool {
            const auto [sensitivity, draws] = engine.takeSensitivity();
            juce::ignoreUnused(draws);
            const bool waiting = ! sensitivity.has_value() && engine.hasPendingWait();
            const auto &st = c.tick({static_cast<double>(odT), reading, sensitivity, clockRunning, waiting, guard, frontierCs});
            if (OpLog::on())
                OpLog::emit(OpLog::Src::Rt, "OD_CTRL",
                            {{"v", 2}, {"model", model}, {"od_target", odT}, {"od", reading.has_value() ? reading->od : -1.0},
                             {"n", reading.has_value() ? reading->n : 0}, {"gamma", st.gamma}, {"error", st.error},
                             {"step", st.step}, {"s_hat", st.sensitivity}, {"slope", st.slope}, {"rho", st.rho},
                             {"predicted", st.predicted}, {"observed", st.observed}, {"guard_left", guardLeft},
                             {"fresh", freshCount}, {"measure", oldMeasure ? "window" : "fresh"},
                             {"why", st.why.empty() ? OpLog::Value() : OpLog::Value(st.why)}});
            return std::abs(st.step) > 1e-9;
        };
        const bool moved1 = tickOne(odV2Silent, silentEngine, "m1");
        const bool moved2 = tickOne(odV2Wait, waitEngine, "m2");
        if (moved1 || moved2) {
            const std::lock_guard<std::mutex> lock(itemMutex);
            freshOnsets.clear(); // gamma changed: only onsets drawn from now on are its evidence
        }
    }
    if (cdDue)
        tickCd(); // CD v2 every 5 drawn onsets (or the 2 s fallback)
}

auto HybridGroupReductionTransformer::tickCd() -> void {
    tickCd(silentEngine.takeSplitStats(), waitEngine.takeSplitStats());
}

auto HybridGroupReductionTransformer::tickCd(const GroupTokenEngine::SplitStats &st1,
                                             const GroupTokenEngine::SplitStats &modelTwo) -> void {
    // model 2 has no density target: its draws are not the controller's to learn from (its stats are dropped)
    (void) modelTwo;
    const GroupTokenEngine::SplitStats st2{};
    const int32_t td = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    const bool split = DensitySplit::enabled.load() && (td != TemporalDensity::kAuto || DensitySplit::odOverride.load() > 0);
    if (! split)
        return;
    const int32_t odTarget = DensitySplit::odFor(td, DensitySplit::presetOd.load());
    const bool clockRunning = clock == nullptr || clock->isRunning();
    // the counted values, for the log: B, N (and OD) in the 3 s ending at the newest drawn item, where alpha and beta
    // act; T from the OT's newest voiced notes, where theta acts; the orchestra's TD after the OT
    std::optional<double> od, b, n;
    std::optional<int32_t> musicCs; // the draw frontier: the CD boost's settle time runs on it
    {
        const std::lock_guard<std::mutex> lock(itemMutex);
        int32_t frontier = INT32_MIN;
        for (const auto &r: itemRecords)
            frontier = std::max(frontier, r.onsetCs);
        if (frontier != INT32_MIN) {
            musicCs = frontier;
            std::set<int32_t> onsets, accOnsets; // every onset (OD); the accompaniment's (B, N)
            int items = 0, notes = 0;
            for (const auto &r: itemRecords)
                if (r.onsetCs > frontier - TdController::kWindowCs && r.onsetCs <= frontier) {
                    onsets.insert(r.onsetCs);
                    if (r.melody)
                        continue;
                    accOnsets.insert(r.onsetCs);
                    ++items;
                    notes += r.notes;
                }
            if (! onsets.empty())
                od = TdController::measure(static_cast<int>(onsets.size()));
            if (! accOnsets.empty()) {
                b = static_cast<double>(items) / static_cast<double>(accOnsets.size());
                n = static_cast<double>(notes) / std::max(1, items);
            }
        }
        if (DensitySplit::odV2.load()) { // OD v2's own reading (onsets per second), as OD_CTRL logs it
            const auto r = DensitySplit::measureOd(drawnOnsets());
            od = r.has_value() ? std::optional<double>(r->od) : std::nullopt;
        }
    }
    std::optional<OrchestraTdMeter::Reading> otReading;
    if (orchestraReadingProvider)
        otReading = orchestraReadingProvider();
    std::optional<double> measured;
    if (measuredTdProvider)
        measured = measuredTdProvider();
    DensitySplit::CdController::Input in;
    in.target = DensitySplit::cdFor(td, odTarget);
    // the counted values (logged for scoring): B, N where alpha / beta act (the RT's window), T where theta acts
    // (the OT's newest voiced notes)
    in.b = b;
    in.n = n;
    if (otReading.has_value() && otReading->notes > 0)
        in.t = otReading->events / otReading->notes;
    else if (b.has_value())
        in.t = 1.0; // no OT reading yet: no tremolo
    const int od1 = st1.onsetDraws, od2 = st2.onsetDraws;
    std::optional<double> pSame;
    if (od1 + od2 > 0)
        pSame = (st1.pSame.value_or(0.0) * od1 + st2.pSame.value_or(0.0) * od2) / (od1 + od2);
    const int sd1 = st1.shapeDraws, sd2 = st2.shapeDraws;
    const auto mix = mixCurves;
    in.sizeCurve = mix(st1.sizeCurve, sd1, st2.sizeCurve, sd2);
    in.shapeDraws = sd1 + sd2;
    in.durCurve = mix(st1.durCurve, sd1, st2.durCurve, sd2);
    in.tremoloCurve = DensitySplit::takeTremoloCurve();
    in.sameCurve = mix(st1.sameCurve, st1.sameDraws, st2.sameCurve, st2.sameDraws);
    in.onsetDraws = st1.sameDraws + st2.sameDraws;
    in.tremoloAvailable = DensitySplit::tremoloAvailable.load();
    in.drew = od1 + od2 + sd1 + sd2 > 0;
    in.clockRunning = clockRunning;
    in.musicCs = musicCs;
    const auto &cd = cdControl.tick(in);
    using L = DensitySplit::CdController;
    thetaValue.store(static_cast<float>(cd.x[L::Tremolo]));
    DensitySplit::commandTremolo(silentActive.load() ? thetaValue.load() : 0.0f, juce::Time::getMillisecondCounterHiRes());
    splitSizeValue.store(static_cast<float>(cd.x[L::Size]));
    splitLengthValue.store(static_cast<float>(cd.x[L::Length]));
    betaValue.store(static_cast<float>(cd.x[L::Beta]));
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "CD_CTRL",
                    {{"td", td}, {"od_target", odTarget}, {"od", od.value_or(-1.0)},
                     {"cd_target", cd.target}, {"cd", cd.measured}, {"cd_window", cd.windowCd}, {"error", cd.error},
                     {"B", cd.factor[L::Beta]}, {"N", cd.factor[L::Size]}, {"T", cd.factor[L::Tremolo]},
                     {"B_window", cd.measuredB}, {"N_window", cd.measuredN}, {"T_window", cd.measuredT},
                     {"alpha", cd.x[L::Size]}, {"beta", cd.x[L::Beta]}, {"theta", cd.x[L::Tremolo]},
                     {"delta", cd.x[L::Length]},
                     {"d_alpha", cd.step[L::Size]}, {"d_beta", cd.step[L::Beta]}, {"d_theta", cd.step[L::Tremolo]},
                     {"d_delta", cd.step[L::Length]},
                     {"g_alpha", cd.grad[L::Size]}, {"g_beta", cd.grad[L::Beta]}, {"g_theta", cd.grad[L::Tremolo]},
                     {"g_delta", cd.grad[L::Length]},
                     {"active", L::leverName(cd.active)}, {"predicted_change", cd.predictedChange},
                     {"p_same", pSame.value_or(-1.0)}, {"onset_draws", od1 + od2}, {"shape_draws", sd1 + sd2},
                     {"tremolo_available", in.tremoloAvailable}, {"settle_held", cd.pushHeld},
                     {"trem_pred", in.tremoloCurve.has_value() ? (*in.tremoloCurve)[DensitySplit::kCurveZero] : -1.0},
                     {"why", cd.why.empty() ? OpLog::Value() : OpLog::Value(cd.why)},
                     {"ot_td", measured.value_or(-1.0)}});
}

auto HybridGroupReductionTransformer::updateHybrid(int32_t now) -> void {
    const int64_t wallMs = this->wallMs();
    const int64_t silentFor = pianoSilentForMs ? pianoSilentForMs() : INT64_MAX;
    // the pedal pressed (Joel, Dec 6 2026): model 1 starts at once, without the kStopMs tail after the last key-up (it
    // waited 0.5 s after every press, and its likeliest first onsets had passed by then); keys still down hold it until
    // they are up. The first key pressed after the pedal ends this: the pianist plays again.
    const bool pedalPressed = pedalReleased.exchange(false);
    if (pedalPressed) {
        pedalGo = true;
        pedalSawRelease = silentFor > 0;
    } else if (pedalGo) {
        if (silentFor > 0)
            pedalSawRelease = true;
        else if (pedalSawRelease)
            pedalGo = false;
    }
    const bool playing = pedalGo ? silentFor == 0 : silentFor <= kStopMs;
    if (! playing)
        playingSinceMs = -1;
    else if (playingSinceMs < 0)
        playingSinceMs = wallMs;
    if (pedalPressed) {
        setSilent(true, Reason::PedalReleased, now);
        playingSinceMs = playing ? wallMs : -1;
    }
    playingForValue.store(playingSinceMs >= 0 ? wallMs - playingSinceMs : -1);
    if (keepsQueueOnInput()) {
        // Accompaniment: model 1 only, whatever the pianist does (model 2 follows the pianist). Its
        // notes so far stay (Accompaniment keeps the future); model 2's pending WAIT is dropped.
        if (! silentActive.load() || reasonValue.load() != Reason::Accompaniment)
            setSilent(true, Reason::Accompaniment, now);
        playingSinceMs = -1;
        playingForValue.store(-1);
        return;
    }
    // model 1 only in the piano's silences (UserSettings::silentModelOnlyInSilence, Nov 29 2026): while the pianist plays
    // it draws nothing, and what it drew ahead (without knowing the piano) is cut when the piano starts
    const bool holdSilent = UserSettings::silentModelOnlyInSilence() && silentActive.load() && playing;
    if (holdSilent && ! silentHeldForPiano)
        cutGeneratedFrom(now);
    silentHeldForPiano = holdSilent;
    if (silentActive.load()) {
        if (! generationPause.get() && playingSinceMs >= 0 && wallMs - playingSinceMs >= kPlayToWaitMs)
            setSilent(false, Reason::Playing, now);
    } else if (isV16()) {
        // Joel, Dec 5 2026: back to model 1 only after 1 s of piano silence (pianoSilentForMs is 0 while any key is down,
        // so a long held note is not silence); model 2's predicted silence no longer switches
        if (silentFor >= kSilenceToModel1Ms) {
            cutGeneratedFrom(now);
            setSilent(true, Reason::Stopped, now);
        }
    } else if (! playing) {
        cutGeneratedFrom(now);
        setSilent(true, Reason::Stopped, now);
    } else if (! generationPause.get() && predictsSilenceFrom(now)) {
        cutGeneratedFrom(now);
        setSilent(true, Reason::PredictedSilence, now);
        playingSinceMs = wallMs;
    }
}

auto HybridGroupReductionTransformer::publishKey(int32_t now) -> void {
    // the key for the orchestration model's rules (CurrentKey: the timpani on the root / dominant), from the engine
    // drawing now (both engines hold the piano and every orchestra note)
    const int32_t key = (silentActive.load() || isV16() ? silentEngine : waitEngine).estimatedKey(now);
    if (key != CurrentKey::value.load()) {
        CurrentKey::value.store(key);
        if (OpLog::on() && key >= 0)
            OpLog::emit(OpLog::Src::Rt, "RT_KEY", {{"tonic", key % 12}, {"minor", key >= 12}});
    }
}

auto HybridGroupReductionTransformer::generate(int32_t now) -> bool {
    // The settings again, after the mode cut and the hybrid switch of this iteration: the lower bound
    // (onsetLowerBoundCs) must be the one after their cuts, as the legacy Hybrid computes its draw
    // params right before drawing. With the one from the top of the loop, model 1 drew past the notes
    // just cut, seconds ahead, and model 2 was switched out at once (Nov 24 2026).
    applySettings();
    publishKey(now);
    if (silentActive.load() && (now < startedAtCs + silentStartDelayMs.load() / 10 || silentHeldForPiano)) {
        silentEngine.absorb(now); // model 1's start delay, or the piano is playing (silentModelOnlyInSilence): it listens
        if (isV16())
            applyHarmUpdates(harmEngine.absorb(now, playingSinceMs >= 0).updates);
        else
            waitEngine.absorb(now);
        return false;
    }
    if (isV16() && ! silentActive.load())
        return generateV16Model2(now); // v1.6: model 2 is the harmony-first R66 model
    auto &active = silentActive.load() ? silentEngine : waitEngine;
    auto &other = silentActive.load() ? waitEngine : silentEngine;
    const bool logging = OpLog::on();
    silentEngine.logDraws = logging;
    waitEngine.logDraws = logging;
    const auto tStep = std::chrono::steady_clock::now();
    const auto out = active.step(now);
    const auto tAbsorb = std::chrono::steady_clock::now();
    if (isV16()) // model 2 reads model 1's notes only once the pianist plays (as v1.5's, Dec 5 2026): no forward pass per chord
        applyHarmUpdates(harmEngine.absorb(now, playingSinceMs >= 0).updates);
    else
        other.absorb(now);
    const auto tAbsorbEnd = std::chrono::steady_clock::now();
    genStepMs = std::chrono::duration<double, std::milli>(tAbsorb - tStep).count();
    genAbsorbMs = std::chrono::duration<double, std::milli>(tAbsorbEnd - tAbsorb).count();
    genOutputNotes = static_cast<int>(out.size());
    struct OutputTimer {
        double &ms;
        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~OutputTimer() { ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
    } outputTimer{genOutputMs};
    const int32_t cancel = active.takeCancelFrom(nowCs()); // the live clock: notes already sent keep sounding
    if (cancel != INT32_MAX) {
        dropOutputHistoryFrom(cancel);
        dropItemsFrom(cancel);
        pushOutputToken(Token{cancel, static_cast<int32_t>(DenseVocab::DurOffset), static_cast<int32_t>(Vocab::ClearQueue)});
        if (isV16())
            harmEngine.dropGeneratedFrom(cancel);
        else
            other.dropGeneratedFrom(cancel, nowCs());
        eraseStridedFrom(inputData, kEventWidth, cancel);
        resetAheadThrottle(); // as the legacy cut on input
        // the generation clock (and so the polyphony lower bound, onsetLowerBoundCs) goes back with the cut:
        // left at the furthest onset ever drawn, every later note of model 1 was forced past it, tens of
        // seconds ahead, and model 2 was switched out at once for "2 s of predicted silence" (Nov 24 2026)
        resetGenerationClock(nowCs());
        notifyInputDataChanged();
    }
    const OutputBatch batch(*this); // the step's notes (a fired chord) reach the playback and the OT together
    for (const auto &n: out) {
        if (! isV16())
            other.mirrorNote(n); // v1.6: mirrorIntoHarm below, with the sent note's id
        const int32_t dur = std::clamp(n.durationCs, 1, 995);
        const auto quad = denseQuad(n.onsetCs, dur, 1, n.pitch, n.velocity);
        inputData.insert(inputData.end(), quad.begin(), quad.end());
        // Model 2 plays while the pianist does: its notes go out louder so the orchestra is heard over
        // the piano (the context keeps the model's own velocity). Both models give 120 almost always,
        // so this is at most +7, to 127.
        // v1.6 (Joel, Dec 6 2026): model 1 plays with model 2's mix (Chord x / Melody x, relative to the pianist's median)
        const int32_t outVelocity = isV16() ? mixVelocity(n.velocity, n.melody, pianoMedianVelocity(), model2ChordRel.load(),
                                                          model2MelodyRel.load(), model2MelodyCap.load())
                                    : &active == &waitEngine ? std::min(127, n.velocity + kSimultaneousVelocityBoost)
                                                             : n.velocity;
        Token token{n.onsetCs, static_cast<int32_t>(DenseVocab::DurOffset) + dur,
                    static_cast<int32_t>(DenseVocab::NoteOffset) + n.pitch, outVelocity};
        token.noteId = nextNoteId.fetch_add(1, std::memory_order_relaxed);
        token.chordShape = n.shape; // v1.4: a group is its bass + SHAPE x N
        if (n.melody)
            MelodyNotes::mark(token.noteId); // the OT's clash release leaves it alone
        // CD counts the accompaniment only (Joel, Dec 6 2026): a melody note is never an item (cutting B to bring an
        // overshoot down used to cut the melody). OD counts every onset, the melody's too (Joel, Dec 6 2026, later: with
        // the melody out of OD, Solemn played 2.5 melody notes / s on top of its 2 onsets / s)
        {
            const std::lock_guard<std::mutex> lock(itemMutex);
            // the notes that play: a group's notes within the register (GroupChord::expand caps them), not its N
            itemRecords.push_back({n.onsetCs, n.shape >= 0 ? static_cast<int32_t>(GroupChord::expand(token).size()) : 1, n.melody});
            while (itemRecords.size() > 4096)
                itemRecords.pop_front();
            if (n.onsetCs != lastItemOnset) { // OD v2: a new onset (stacking onto the last one is not)
                lastItemOnset = n.onsetCs;
                ++newOnsetsSinceOdUpdate;
                freshOnsets.push_back(n.onsetCs);
                const int32_t odT = odTargetValue.load();
                if (DensitySplit::odV2.load() && odT > 0) {
                    const auto reading = DensitySplit::measureOd(drawnOnsets());
                    const bool wasOn = odGuard.active();
                    const bool trip = odGuard.onOnset(n.onsetCs, reading.has_value() ? std::optional<double>(reading->od) : std::nullopt, odT);
                    const double g = DensitySplit::targetGapCs(odT);
                    if (trip) {
                        DensitySplit::guardGapLoCs.store(static_cast<int32_t>(std::lround(DensitySplit::OdGuard::kLoGaps * g)));
                        DensitySplit::guardGapHiCs.store(static_cast<int32_t>(std::lround(DensitySplit::OdGuard::kHiGaps * g)));
                    } else if (wasOn && ! odGuard.active()) {
                        DensitySplit::guardGapLoCs.store(0);
                        DensitySplit::guardGapHiCs.store(0);
                    }
                    if (OpLog::on() && (trip || (wasOn && ! odGuard.active())))
                        OpLog::emit(OpLog::Src::Rt, "OD_GUARD",
                                    {{"on", trip}, {"onset", n.onsetCs}, {"od", reading.has_value() ? reading->od : -1.0},
                                     {"od_target", odT}, {"side", odGuard.lastSide()},
                                     {"gap_lo", DensitySplit::guardGapLoCs.load()}, {"gap_hi", DensitySplit::guardGapHiCs.load()}});
                }
            }
        }
        if (logging)
            logDraw(active, &active == &silentEngine ? "m1" : "m2", n, token.noteId, now);
        if (token.chordShape >= 0 && (decodeGroupsAtRt.load() || isV16())) {
            // the group is decoded here and the OT / playback get its notes (the first keeps the drawn note's id, so its
            // RT_DRAW stays linked; the others get their own). v1.6 always: a cont_r5 TOP picks the bank voicings with
            // exactly that span (VoicingBankV4::decodeTop)
            std::vector<Token> notes;
            if (isV16() && n.top >= 0 && voicings != nullptr) {
                for (const int32_t q: voicings->decodeTop(n.pitch, n.shape, n.top, static_cast<uint64_t>(token.noteId))) {
                    Token x = token;
                    x.note = static_cast<int32_t>(DenseVocab::NoteOffset) + q;
                    notes.push_back(x);
                }
            } else {
                notes = GroupChord::expand(token);
            }
            for (size_t i = 0; i < notes.size(); ++i) {
                notes[i].chordShape = -1;
                if (i > 0)
                    notes[i].noteId = nextNoteId.fetch_add(1, std::memory_order_relaxed);
                pushOutputToken(notes[i]);
                afterOutputDelivered(notes[i]);
                if (isV16() && i == 0)
                    recordDelay(notes[i].time, &active != &silentEngine);
                if (isV16())
                    mirrorIntoHarm(notes[i], false, n.velocity);
            }
        } else {
            pushOutputToken(token);
            afterOutputDelivered(token); // more than outputMaxAheadSeconds ahead: generation pauses (the legacy throttle)
            if (isV16())
                recordDelay(token.time, &active != &silentEngine);
            if (isV16())
                mirrorIntoHarm(token, n.melody, n.velocity);
        }
        currentTime = std::max(currentTime, n.onsetCs);
        logGeneratedTokenIfResumed(n.onsetCs);
    }
    if (! out.empty())
        notifyInputDataChanged();
    if (! active.lastError.empty()) {
        reportSamplingError(juce::String(label()) + ": " + juce::String(active.lastError));
        active.lastError.clear();
    }
    return ! out.empty();
}

auto HybridGroupReductionTransformer::resetGenerationClock(int32_t now) -> void {
    // After a cut: the newest generated note left, or now (the legacy stream clock after a rewind).
    int32_t latest = INT32_MIN;
    for (const auto &t: getOutputHistory())
        if (t.note >= static_cast<int32_t>(Vocab::NoteOffset) && t.note < static_cast<int32_t>(Vocab::Rest))
            latest = std::max(latest, t.time);
    currentTime = std::max(latest, now);
}

auto HybridGroupReductionTransformer::rewindFrom(int32_t cut) -> void {
    // A mode cut (pedal up, TD / register press, preset, leaving Accompaniment): as the legacy Hybrid's
    // rewind, only the generated notes from the cut on go (consumeModeCut already cleared them
    // downstream); the context stays, so the next pedal press or TD change continues from it. It used
    // to restart both streams, and an empty stream waits for the pianist.
    for (auto *e: {&silentEngine, &waitEngine}) {
        e->interrupt(); // a pending WAIT, its anticipation and any stack being decoded
        e->dropGeneratedFrom(cut, nowCs());
    }
    if (isV16()) {
        harmEngine.interrupt();
        harmEngine.dropGeneratedFrom(cut);
    }
    waitTracker.cancel();
    dropItemsFrom(cut);
    eraseStridedFrom(inputData, kEventWidth, cut);
    resetGenerationClock(std::min(nowCs(), cut));
    notifyInputDataChanged();
    resetAheadThrottle();
}

auto HybridGroupReductionTransformer::absorbWhileStopped(int32_t now) -> void {
    // Paused (pedal up) or stopped: the pianist's notes still go into both contexts as they
    // arrive, as the legacy Hybrid writes its input at once. Left queued, they were applied in
    // one go at the pedal press, possibly many seconds later, and model 1 then drew 5 cs
    // velocity-120 runs from that context (Nov 23 2026).
    silentEngine.absorb(now);
    if (isV16())
        applyHarmUpdates(harmEngine.absorb(now, playingSinceMs >= 0).updates);
    else
        waitEngine.absorb(now);
}

// ---------------------------------------------------------------- v1.6: model 2 = the harmony-first R66 model

auto HybridGroupReductionTransformer::harmStats() const -> R66::HarmEngine::Stats {
    const std::lock_guard<std::mutex> lock(harmStatsMutex);
    return harmStatsValue;
}

auto HybridGroupReductionTransformer::mirrorIntoHarm(const Token &sent, bool melody, int32_t contextVelocity) -> void {
    // model 1's sent note (a group: its voiced pitches, as the OT / playback decode it) joins model 2's context; R66's
    // mirror makes one group per onset when it is one chord (else the biggest chord + lone notes) and labels its harmony
    m1Tokens[sent.noteId] = sent;
    if (m1Tokens.size() > 4096)
        m1Tokens.erase(m1Tokens.begin());
    const int32_t dur = std::max(1, sent.getRealDuration());
    if (sent.chordShape >= 0) {
        for (const auto &n: GroupChord::expand(sent))
            harmEngine.mirror(sent.time, dur, n.getPitch(), contextVelocity, false, sent.noteId);
    } else {
        harmEngine.mirror(sent.time, dur, sent.getPitch(), contextVelocity, melody, sent.noteId); // cont's melody -> R66's melody
    }
}

auto HybridGroupReductionTransformer::shortenSent(Token &old, int32_t durationCs, bool longer, bool contexts) -> void {
    Token now = old;
    now.duration = static_cast<int32_t>(DenseVocab::DurOffset) + std::clamp(durationCs, 1, 995);
    if (now.duration == old.duration || (now.duration > old.duration && ! longer))
        return;
    if (orchestrationUpdatesIncoming != nullptr)
        orchestrationUpdatesIncoming->push(TokenUpdate{old, now});
    {
        const juce::ScopedLock lock(outputHistoryLock);
        for (auto &t: outputHistory)
            if (t.noteId == old.noteId)
                t.duration = now.duration;
    }
    for (size_t i = 0; i + 3 < inputData.size(); i += kEventWidth)
        if (inputData[i] == old.time && DenseQuantize::instrumentOfNoteToken(inputData[i + 2]) != DenseConfig::PianoReductionInputInstrument
            && (inputData[i + 2] - static_cast<int32_t>(DenseVocab::NoteOffset)) % DenseConfig::MaxPitch == old.getPitch())
            inputData[i + 1] = now.duration;
    // both contexts keep what was heard: model 1's (its own group by its bass, or model 2's mirrored note)
    if (contexts)
        silentEngine.shortenOrchestraNote(old.time, old.getPitch(), std::clamp(durationCs, 1, 995), longer);
    old = now;
}

auto HybridGroupReductionTransformer::applyHarmUpdates(const std::vector<R66::HarmEngine::Update> &updates) -> void {
    for (const auto &u: updates) {
        if (const auto it = harmTokens.find(u.eventId); it != harmTokens.end())
            for (auto &t: it->second)
                shortenSent(t, u.durationCs, true, ! u.keepContext); // cuts, and R104 / R106 holding a melody note over
        for (const int32_t id: u.external) // a mirrored model-1 group cut on a clash (R66 CUT_CLASH), or its melody held over
            if (const auto it = m1Tokens.find(id); it != m1Tokens.end())
                shortenSent(it->second, u.durationCs, true);
    }
    if (! updates.empty())
        notifyInputDataChanged();
}

auto HybridGroupReductionTransformer::recordDelay(int32_t onsetCs, bool model2) -> void {
    const int64_t w = wallMs();
    const std::lock_guard<std::mutex> lock(delayMutex);
    delays.push_back({w, onsetCs - nowCs(), model2});
    while (! delays.empty() && (delays.front().wallMs < w - 60000 || delays.size() > 4000))
        delays.pop_front();
}

auto HybridGroupReductionTransformer::delaySamples() const -> std::vector<DelaySample> {
    const std::lock_guard<std::mutex> lock(delayMutex);
    return {delays.begin(), delays.end()};
}

auto HybridGroupReductionTransformer::model2Steps() const -> std::vector<StepSample> {
    const std::lock_guard<std::mutex> lock(delayMutex);
    return {steps2.begin(), steps2.end()};
}

auto HybridGroupReductionTransformer::model2ContextVelocity(int32_t level, R66::Kind kind, int32_t groupSize) -> int32_t {
    // r66_decode.write: the model's level + 10, 20..127; each note of a group of n > 1 voiced notes / sqrt(n) (Python's
    // round, half to even), at least 20
    int32_t vel = std::clamp(level + 10, 20, 127);
    if (kind == R66::Kind::Chord && groupSize > 1)
        vel = std::max(20, static_cast<int32_t>(std::nearbyint(static_cast<double>(vel) / std::sqrt(static_cast<double>(groupSize)))));
    return vel;
}

auto HybridGroupReductionTransformer::model2Velocity(int32_t level, R66::Kind kind, int32_t groupSize, int32_t pianoMedian,
                                                     float chordRel, float melodyRel, int32_t melodyCap) -> int32_t {
    const int32_t v = model2ContextVelocity(level, kind, groupSize);
    if (kind == R66::Kind::Chord || kind == R66::Kind::Mel)
        return mixVelocity(v, kind == R66::Kind::Mel, pianoMedian, chordRel, melodyRel, melodyCap);
    return std::clamp(v, 1, 127); // the pedal
}

auto HybridGroupReductionTransformer::mixVelocity(int32_t v, bool melody, int32_t pianoMedian, float chordRel, float melodyRel,
                                                  int32_t melodyCap) -> int32_t {
    // relative to the pianist (Dec 6 2026): p + (v - p) x k
    const auto rel = [&](float k) {
        return static_cast<int32_t>(std::nearbyint(pianoMedian + (v - pianoMedian) * static_cast<double>(k)));
    };
    if (melody) // never below the pianist's median (a soft melody would otherwise go softer)
        return std::clamp(std::max(rel(melodyRel), pianoMedian), 1, std::clamp(melodyCap, 1, 127));
    return std::clamp(std::min(rel(chordRel), pianoMedian), 1, 127); // never above it (k > 1 takes it further down)
}

auto HybridGroupReductionTransformer::pianoMedianVelocity() const -> int32_t {
    std::vector<int32_t> v;
    for (const auto &[ms, vel]: pianoVelocities)
        v.push_back(vel);
    if (v.empty())
        return kPianoMedianDefault;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 == 1 ? v[n / 2] : static_cast<int32_t>(std::lround((v[n / 2 - 1] + v[n / 2]) / 2.0));
}

auto HybridGroupReductionTransformer::model2DeviceKv() const -> bool {
    const auto *onnx = dynamic_cast<const R66::OnnxModel *>(harmModel.get());
    return onnx != nullptr && onnx->deviceKv();
}

auto HybridGroupReductionTransformer::generateV16Model2(int32_t now) -> bool {
    harmEngine.setMelPhrase(static_cast<double>(model2MelPhrase.load()));
    harmEngine.setFirstMelPhrase(static_cast<double>(model2FirstMelPhrase.load()));
    harmEngine.setMelodyPitchTau(melodyPitchTauNow());
    // R106: the preset's threshold while the Generation widget's "Melody continuation" is on; off, never offered
    harmEngine.setMelCont(UserSettings::melodyContinuation() ? static_cast<double>(model2MelCont.load()) : 1.1);
    const auto stepStart = std::chrono::steady_clock::now();
    const auto o = harmEngine.step(now);
    {
        const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - stepStart).count();
        const int64_t w = wallMs();
        const std::lock_guard<std::mutex> lock(delayMutex);
        steps2.push_back({w, ms});
        if (ms >= 20.0f && OpLog::on()) // a slow step: keys that arrive meanwhile wait for it
            OpLog::emit(OpLog::Src::Rt, "M2_STEP", {{"now", now}, {"ms", ms}});
        while (! steps2.empty() && (steps2.front().wallMs < w - 60000 || steps2.size() > 20000))
            steps2.pop_front();
    }
    silentEngine.absorb(now);
    applyHarmUpdates(o.updates);
    const OutputBatch batch(*this); // a matched chord's notes reach the playback and the OT together
    std::map<int64_t, std::vector<Token>> byEvent; // this step's notes per event (model 1 gets a chord as one group)
    std::map<int64_t, R66::Kind> kindOf;
    const float chordRel = model2ChordRel.load(), melodyRel = model2MelodyRel.load();
    const int32_t melodyCap = model2MelodyCap.load();
    const int32_t pianoMedian = pianoMedianVelocity();
    for (const auto &n: o.notes) {
        // the context velocity (r66_decode.write's, no mix) and the played one (model2Velocity: relative to the piano)
        const int32_t vel = model2ContextVelocity(n.velocity, n.kind, n.groupSize);
        const int32_t playedVel = model2Velocity(n.velocity, n.kind, n.groupSize, pianoMedian, chordRel, melodyRel, melodyCap);
        const int32_t dur = std::clamp(n.durationCs, 1, 995);
        const auto quad = denseQuad(n.onsetCs, dur, 1, n.pitch, vel);
        inputData.insert(inputData.end(), quad.begin(), quad.end());
        Token token{n.onsetCs, static_cast<int32_t>(DenseVocab::DurOffset) + dur, static_cast<int32_t>(DenseVocab::NoteOffset) + n.pitch, playedVel};
        token.noteId = nextNoteId.fetch_add(1, std::memory_order_relaxed);
        if (n.kind == R66::Kind::Mel) {
            MelodyNotes::mark(token.noteId); // the OT's clash release leaves it alone
            if (harmEngine.firstMelodyPending() && OpLog::on())
                OpLog::emit(OpLog::Src::Rt, "M2_FIRST_MELODY", {{"onset", n.onsetCs}, {"pitch", n.pitch}, {"after_cs", n.onsetCs - waitSinceCs}});
            harmEngine.firstMelodyPlayed(); // R105 back to model2MelPhrase
        }
        pushOutputToken(token);
        afterOutputDelivered(token);
        recordDelay(n.onsetCs, true);
        currentTime = std::max(currentTime, n.onsetCs);
        logGeneratedTokenIfResumed(n.onsetCs);
        harmTokens[n.eventId].push_back(token);
        Token context = token; // model 1 reads model 2's own velocity, not the mix
        context.velocity = vel;
        byEvent[n.eventId].push_back(context);
        kindOf[n.eventId] = n.kind;
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Rt, "RT_DRAW",
                        {{"model", "m2"}, {"r", OpLog::id('r', token.noteId)}, {"onset", n.onsetCs}, {"pitch", n.pitch},
                         {"dur", dur}, {"vel", vel}, {"kind", n.kind == R66::Kind::Chord ? "chord" : n.kind == R66::Kind::Mel ? "melody" : "pedal"},
                         {"fallback", n.fallback ? 1 : 0}});
    }
    if (harmTokens.size() > 2048)
        harmTokens.erase(harmTokens.begin());
    // model 2's notes into model 1's context: a chord as one v1.4 group when its shape exists there, else note by note
    for (const auto &[event, tokens]: byEvent) {
        std::vector<int32_t> pitches;
        for (const auto &t: tokens)
            pitches.push_back(t.getPitch());
        std::sort(pitches.begin(), pitches.end());
        int32_t offset = -1;
        if (kindOf[event] == R66::Kind::Chord && pitches.size() >= 2) {
            std::set<int32_t> iv;
            for (const int32_t q: pitches)
                iv.insert(((q - pitches.front()) % 12 + 12) % 12);
            offset = GroupChord::offsetOf({iv.begin(), iv.end()}, static_cast<int32_t>(pitches.size()));
        }
        const auto &first = tokens.front();
        if (offset >= 0) {
            GroupTokenEngine::OutNote g{first.time, std::max(1, first.getRealDuration()), pitches.front(), first.velocity};
            g.shape = offset;
            g.top = pitches.back(); // cont_r5's TOP (ignored unless model 1 writes TOP tokens)
            silentEngine.mirrorNote(g);
        } else {
            for (const auto &t: tokens) {
                GroupTokenEngine::OutNote m{t.time, std::max(1, t.getRealDuration()), t.getPitch(), t.velocity};
                m.melody = kindOf[event] == R66::Kind::Mel; // R66's melody -> cont's melody (ignored unless melodySplit)
                silentEngine.mirrorNote(m);
            }
        }
    }
    {
        const std::lock_guard<std::mutex> lock(harmStatsMutex);
        harmStatsValue = harmEngine.stats();
    }
    if (! harmEngine.lastError.empty()) {
        reportSamplingError(juce::String(label()) + " model 2: " + juce::String(harmEngine.lastError));
        harmEngine.lastError.clear();
    }
    if (! o.notes.empty())
        notifyInputDataChanged();
    return ! o.notes.empty();
}

auto HybridGroupReductionTransformer::stepOnce() -> bool {
    const int32_t now = nowCs();
    finishAheadThrottleIfDue();
    applySettings();
    if (! streamsStarted)
        resetStreams(now);
    if (const auto cut = consumeModeCut())
        rewindFrom(*cut);
    drainInput();
    updateHybrid(now);
    tickTdControl();
    tickOdV2();
    if (isGenerationStopped()) {
        absorbWhileStopped(now);
        return false;
    }
    return generate(now);
}

void HybridGroupReductionTransformer::threadRun() {
    if (! isModelLoaded())
        return;
    if (voiceSeparation != nullptr)
        voiceSeparation->reset();
    {
        std::random_device rd; // a different sequence every run, as the legacy samplers
        silentSeed = (static_cast<uint64_t>(rd()) << 32) | rd();
        waitSeed = (static_cast<uint64_t>(rd()) << 32) | rd();
        harmSeed = (static_cast<uint64_t>(rd()) << 32) | rd();
    }
    inputData.clear();
    clearInputTokenQueue();
    clearInputConditioningQueue();
    clearOutputTokenQueue();
    clearUpdatesFromFilter();
    clearOutputHistory();
    forgetClock();
    applySettings();
    resetStreams(nowCs());
    notifyInputDataChanged();
    resetAheadThrottle();
    resetLoopTiming();
    while (! threadShouldExit()) {
        const double loopStartMs = juce::Time::getMillisecondCounterHiRes();
        const auto loopT0 = std::chrono::steady_clock::now();
        thisLoop = {};
        thisLoop.startUs = std::chrono::duration_cast<std::chrono::microseconds>(loopT0.time_since_epoch()).count();
        finishAheadThrottleIfDue();
        applySettings();
        if (const auto cut = consumeModeCut()) {
            SessionLog::add("HYBRID", "mode cut at " + juce::String(*cut) + ": generated notes from it removed, context kept");
            rewindFrom(*cut);
        }
        const int32_t now = nowCs();
        if (clockJumpedBack(now)) {
            SessionLog::add("CLOCK", "jumped back to " + juce::String(now) + ": streams restarted");
            resetAheadThrottle();
            clearOutputHistory();
            pushOutputToken(Token{now, static_cast<int32_t>(DenseVocab::DurOffset), static_cast<int32_t>(Vocab::ClearQueue)});
            inputData.clear();
            notifyInputDataChanged();
            resetStreams(now);
        }
        // RT_PRECOMPUTE: the loop's parts while model 2 precomputes (a new precompute starts a new split)
        const bool precomputing = ! silentActive.load() && waitEngine.precomputing();
        if (precomputing && ! wasPrecomputing)
            precomputeSplit = {};
        wasPrecomputing = precomputing;
        using Clock = std::chrono::steady_clock;
        const auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const auto t0 = Clock::now();
        drainInput();
        const auto t1 = Clock::now();
        updateHybrid(now);
        const auto t2 = Clock::now();
        tickTdControl();
        tickOdV2();
        const auto t3 = Clock::now();
        thisLoop.pre = ms(loopT0, t0);
        thisLoop.drain = ms(t0, t1);
        thisLoop.hybrid = ms(t1, t2);
        thisLoop.ticks = ms(t2, t3);
        if (precomputing) {
            precomputeSplit.drain += ms(t0, t1);
            precomputeSplit.hybrid += ms(t1, t2);
            precomputeSplit.ticks += ms(t2, t3);
        }
        if (isGenerationStopped()) {
            absorbWhileStopped(now);
            maybeEmitGenerationPauseSoftStopClear();
            wait(5);
            recordThreadLoopMs(loopStartMs);
            continue;
        }
        wasGenerationPaused = false;
        // no note this step: nap 2 ms (a key or update wakes the thread at once, InputFilter::onReductionInput),
        // but not between the precompute's model calls: the naps added ~2 ms a call (Nov 24 2026)
        genStepMs = genAbsorbMs = genOutputMs = 0;
        genOutputNotes = 0;
        const auto t4 = Clock::now();
        const bool drew = generate(now);
        const auto t5 = Clock::now();
        {
            const bool m1Active = silentActive.load();
            thisLoop.m1 = m1Active ? genStepMs : genAbsorbMs;
            thisLoop.m2 = m1Active ? genAbsorbMs : genStepMs;
            thisLoop.outputs = genOutputMs;
            thisLoop.gen = std::max(0.0, ms(t3, t5) - genStepMs - genAbsorbMs - genOutputMs);
        }
        if (precomputing) {
            precomputeSplit.activeStep += genStepMs;
            precomputeSplit.otherAbsorb += genAbsorbMs;
            precomputeSplit.outputs += genOutputMs;
            precomputeSplit.outputNotes += genOutputNotes;
            precomputeSplit.rest += ms(t3, t4) + std::max(0.0, ms(t4, t5) - genStepMs - genAbsorbMs - genOutputMs);
            ++precomputeSplit.loops;
        }
        if (waitEngine.precomputeTraceCount() != precomputeTraceSeen) {
            precomputeTraceSeen = waitEngine.precomputeTraceCount();
            emitPrecomputeTrace();
        }
        if (waitEngine.waitLagTraceCount() != waitLagTraceSeen) {
            waitLagTraceSeen = waitEngine.waitLagTraceCount();
            emitWaitLagTrace();
        }
        const auto tNap = Clock::now();
        if (! drew && ! (! silentActive.load() && waitEngine.precomputing()))
            wait(2);
        const auto tEnd = Clock::now();
        thisLoop.nap = ms(tNap, tEnd);
        thisLoop.total = ms(loopT0, tEnd);
        loopRing.push_back(thisLoop);
        if (loopRing.size() > 4096)
            loopRing.erase(loopRing.begin(), loopRing.begin() + 1024);
        recordThreadLoopMs(loopStartMs);
    }
}

auto HybridGroupReductionTransformer::logDraw(const GroupTokenEngine &engine, const char *model,
                                                        const GroupTokenEngine::OutNote &n, int32_t noteId,
                                                        int32_t now) -> void {
    // As the legacy RT_DRAW: the note's draws (onset, dur, pitch, vel; tokens in model 2's vocab, onsets
    // relative to `base`). A note from a precomputed branch was sampled in the batched precompute and a
    // stacked note of a fire has no onset draw (the pianist's onset); "source" says which.
    std::string fields = "[";
    for (size_t i = 0; i < n.draws.size(); ++i)
        fields += (i ? "," : "") + n.draws[i].json();
    fields += "]";
    const char *source = n.precomputed ? "precomputed" : n.draws.empty() ? "unlogged" : "sampled";
    OpLog::emit(OpLog::Src::Rt, "RT_DRAW",
                {{"model", model}, {"r", OpLog::id('r', noteId)}, {"now", now}, {"floor", onsetLowerBoundCs()},
                 {"base", engine.base()}, {"context_len", engine.tokens().size()}, {"source", source},
                 {"onset", n.onsetCs}, {"fields", OpLog::Raw{fields}}});
}

auto HybridGroupReductionTransformer::emitPrecomputeTrace() -> void {
    if (! OpLog::on())
        return;
    const auto &t = waitEngine.lastPrecomputeTrace();
    const auto &s = precomputeSplit;
    const auto round2 = [](const std::vector<double> &v) {
        OpLog::Floats out;
        for (const double x: v)
            out.push_back(static_cast<float>(std::round(x * 100.0) / 100.0));
        return out;
    };
    OpLog::emit(OpLog::Src::Rt, "RT_PRECOMPUTE",
                {{"model", "m2"}, {"status", t.ok ? "done" : t.abandoned ? "abandoned" : "failed"}, {"target", t.targetCs},
                 {"k", t.k}, {"plus", t.plus}, {"calls", t.calls}, {"infer_ms", t.inferMs}, {"wall_ms", t.wallMs},
                 {"input_ms", t.inputMs}, {"call_ms", round2(t.callMs)}, {"gap_ms", round2(t.gapMs)},
                 {"loops", s.loops}, {"loop_drain_ms", s.drain}, {"loop_hybrid_ms", s.hybrid}, {"loop_ticks_ms", s.ticks},
                 {"loop_step_ms", s.activeStep}, {"loop_absorb_m1_ms", s.otherAbsorb}, {"loop_outputs_ms", s.outputs},
                 {"loop_output_notes", s.outputNotes}, {"loop_rest_ms", s.rest},
                 {"p0_ran", t.phase0.ran}, {"p0_state_ms", t.phase0.stateMs}, {"p0_cache_calls", t.phase0.cacheCalls},
                 {"p0_cache_rollbacks", t.phase0.cacheRollbacks}, {"p0_cache_rebuilds", t.phase0.cacheRebuilds},
                 {"p0_fed_before", t.phase0.fedBefore}, {"p0_fed_after", t.phase0.fedAfter},
                 {"p0_tokens", t.phase0.tokens}, {"p0_committed", t.phase0.committed}, {"p0_copy_ms", t.phase0.copyMs},
                 {"p0_rows", t.phase0.rows}, {"p0_evict_ms", t.phase0.evictMs}, {"p0_run_ms", t.phase0.runMs},
                 {"p0_post_ms", t.phase0.postMs}});
}

auto HybridGroupReductionTransformer::emitWaitLagTrace() -> void {
    if (! OpLog::on())
        return;
    const auto &t = waitEngine.lastWaitLagTrace();
    const auto r2 = [](double x) { return std::round(x * 100.0) / 100.0; };
    std::vector<OpLog::Field> f{{"model", "m2"}, {"ref", t.ref}, {"ref_cs", t.refCs}, {"now", t.nowCs},
                                {"lag_cs", t.nowCs - t.refCs}, {"d", t.d}, {"k", t.k}, {"chain", t.chain},
                                {"piano_notes", t.pianoNotes}, {"key_ms", r2(t.keyMs)}, {"seen_ms", r2(t.seenMs)},
                                {"set_ms", r2(t.setMs)}, {"set_same_step", t.setInSameStep}, {"steps", t.steps},
                                {"outside_ms", r2(t.outsideMs)}, {"same_step_ms", r2(t.sameStepMs)},
                                {"wait_draw_ms", r2(t.drawMs)}, {"onset_logits_ms", r2(t.onsetLogitsMs)},
                                {"count_logits_ms", r2(t.countLogitsMs)}, {"cache_calls", t.cacheCalls},
                                {"cache_rollbacks", t.cacheRollbacks}, {"cache_rebuilds", t.cacheRebuilds},
                                {"fed_before", t.fedBefore}, {"tokens", t.tokens}, {"committed", t.committed}};
    static const auto keys = [] { // OpLog keys are const char *: kept alive here
        std::array<std::pair<std::string, std::string>, GroupTokenEngine::kStepKinds> k;
        for (size_t i = 0; i < k.size(); ++i)
            k[i] = {std::string(GroupTokenEngine::kStepKindNames[i]) + "_ms", std::string(GroupTokenEngine::kStepKindNames[i]) + "_steps"};
        return k;
    }();
    for (size_t i = 0; i < keys.size(); ++i) {
        f.push_back({keys[i].first.c_str(), r2(t.kindMs[i])});
        f.push_back({keys[i].second.c_str(), t.kindSteps[i]});
    }
    // the RT loops in the interval (key -> the draw's start): where the time outside model 2's steps went. The
    // loop of the draw is not in the ring yet: its part before generate() is added from thisLoop.
    LoopRecord sum;
    int loops = 0;
    for (const auto &l: loopRing)
        if (l.startUs >= t.fromUs && l.startUs < t.drawStartUs) {
            ++loops;
            sum.pre += l.pre;
            sum.drain += l.drain;
            sum.hybrid += l.hybrid;
            sum.ticks += l.ticks;
            sum.m1 += l.m1;
            sum.m2 += l.m2;
            sum.outputs += l.outputs;
            sum.gen += l.gen;
            sum.nap += l.nap;
            sum.total += l.total;
        }
    // the first loop in the interval began before the key: the part of it after the key is in no record
    f.push_back({"loops", loops});
    f.push_back({"loop_pre_ms", r2(sum.pre + thisLoop.pre)});
    f.push_back({"loop_drain_ms", r2(sum.drain + thisLoop.drain)});
    f.push_back({"loop_hybrid_ms", r2(sum.hybrid + thisLoop.hybrid)});
    f.push_back({"loop_ticks_ms", r2(sum.ticks + thisLoop.ticks)});
    f.push_back({"loop_m1_ms", r2(sum.m1)});
    f.push_back({"loop_m2_ms", r2(sum.m2)});
    f.push_back({"loop_outputs_ms", r2(sum.outputs)});
    f.push_back({"loop_gen_other_ms", r2(sum.gen)});
    f.push_back({"loop_nap_ms", r2(sum.nap)});
    f.push_back({"loop_total_ms", r2(sum.total)});
    {
        // the loop running when the key landed: from the key to its end
        int64_t partial = 0;
        for (const auto &l: loopRing)
            if (l.startUs < t.fromUs && l.startUs + static_cast<int64_t>(l.total * 1000.0) > t.fromUs)
                partial = l.startUs + static_cast<int64_t>(l.total * 1000.0) - t.fromUs;
        f.push_back({"key_loop_rest_ms", r2(static_cast<double>(partial) / 1000.0)});
    }
    OpLog::emit(OpLog::Src::Rt, "RT_WAIT_LAG", f);
}

auto HybridGroupReductionTransformer::logWaitEvent(const GroupTokenEngine::Event &e) -> void {
    // Model 2's WAITs, as RT_WAIT records: "wait" (drawn: d, COUNT k, the onset-step and COUNT draws),
    // then what became of it: "fire", "snap" (a top-3 length), "early" (a piano onset before / between
    // the windows: ordinary input), "expired", "hit" / "miss" (the precomputed branch or not), "short".
    static const std::set<std::string> kinds{"wait", "fire", "snap", "early", "expired", "hit", "miss", "short", "late", "chord",
                                             "branches", "merge", "dropwait"}; // branches: the precomputed guesses at a fire (Nov 29 2026)
    if (! OpLog::on() || kinds.count(e.what) == 0)
        return;
    std::vector<OpLog::Field> f{{"model", "m2"}, {"decision", e.what}, {"at", e.atCs}, {"a", e.a}, {"b", e.b}};
    if (! e.text.empty())
        f.push_back({"text", e.text});
    if (std::string(e.what) == "wait") {
        f.push_back({"d", e.a});
        f.push_back({"k", e.b});
        f.push_back({"target", e.atCs + e.a});
        std::string fields = "[";
        const auto &draws = waitEngine.lastWaitDraws();
        for (size_t i = 0; i < draws.size(); ++i)
            fields += (i ? "," : "") + draws[i].json();
        fields += "]";
        f.push_back({"fields", OpLog::Raw{fields}});
    }
    OpLog::emit(OpLog::Src::Rt, "RT_WAIT", f);
}
