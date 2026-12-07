#include "VirtualOrch/reduction/HybridV15ReductionTransformer.h"

#include "VirtualOrch/KeyLanding.h"
#include "VirtualOrch/OpLog.h"
#include "VirtualOrch/TemporalDensity.h"
#include "VirtualOrch/PolyphonyCap.h"
#include "VirtualOrch/RegisterRange.h"
#include "VirtualOrch/SessionLog.h"
#include "VirtualOrch/reduction/DenseTypes.h"
#include "VirtualOrch/reduction/R66OnnxModel.h"
#include "VirtualOrch/vocsep/VoiceSeparation.h"

#include <algorithm>
#include <cmath>
#include <random>

namespace {

constexpr int kEventWidth = 4;

auto denseQuad(int32_t time, int32_t durCs, int32_t instrument, int32_t pitch, int32_t velocity)
    -> std::array<int32_t, 4> {
    return {time, static_cast<int32_t>(DenseVocab::DurOffset) + durCs,
            static_cast<int32_t>(DenseVocab::NoteOffset) + DenseConfig::MaxPitch * instrument + pitch,
            static_cast<int32_t>(DenseVocab::VelocityOffset) + velocity};
}

} // namespace

HybridV15ReductionTransformer::HybridV15ReductionTransformer(ModelConfig &modelConfigIn)
    : ReductionTransformer("Reduction Transformer Hybrid v1.5", modelConfigIn) {
    tdValueProvider = [] { return TemporalDensity::get(); }; // the TD pads / mood preset, as v1.1
    silentEngine.onEvent = [](const InformativeWaitEngine::Event &e) {
        if (SessionLog::isRunning())
            SessionLog::add("IWAIT", juce::String("m1 | ") + juce::String(e.what) + " @" + juce::String(e.atCs) + " "
                                         + juce::String(e.a) + " " + juce::String(e.b));
    };
}

auto HybridV15ReductionTransformer::init(const char *silentModelPath, const char *simultaneousModelPath) -> bool {
    lastInitError.clear();
    std::string error;
    auto silent = std::make_unique<StreamingKv::OnnxBackend>();
    if (! silent->init(silentModelPath, error)
        || silent->vocabSize() != static_cast<size_t>(InformativeWaitEngine::kWait0)) {
        lastInitError = "model 1 (cont_r3, vocab 11768): " + (error.empty() ? "vocab " + std::to_string(silent->vocabSize()) : error);
        reportSamplingError("Hybrid v1.5: " + juce::String(lastInitError));
        return false;
    }
    auto sim = std::make_unique<R66::OnnxModel>();
    if (! sim->init(simultaneousModelPath, error)) {
        lastInitError = "model 2 (R66, vocab 55793): " + error;
        reportSamplingError("Hybrid v1.5: " + juce::String(lastInitError));
        return false;
    }
    silentName = juce::File(silentModelPath).getFileNameWithoutExtension().toStdString();
    waitName = juce::File(simultaneousModelPath).getFileNameWithoutExtension().toStdString();
    initWithModels(std::move(silent), std::move(sim));
    return true;
}

auto HybridV15ReductionTransformer::initWithModels(std::unique_ptr<StreamingKv::Backend> silent,
                                                   std::unique_ptr<R66::Model> simultaneous) -> void {
    silentBackend = std::move(silent);
    simModel = std::move(simultaneous);
    silentEngine.setBackend(silentBackend.get());
    simEngine.setModel(simModel.get());
}

auto HybridV15ReductionTransformer::nowCs() const -> int32_t {
    if (nowCsProvider)
        return nowCsProvider();
    return clock != nullptr ? static_cast<int32_t>(clock->getTime()) : 0;
}

auto HybridV15ReductionTransformer::wallMs() const -> int64_t {
    return wallMsProvider ? wallMsProvider() : juce::Time::currentTimeMillis();
}

auto HybridV15ReductionTransformer::applySettings() -> void {
    // Model 1 as overnight/cont_sample.py (the viewer's samples): no WAIT (continuation), melody then accompaniment at
    // an onset, each ascending; onsets at temperature 1 (no min-p); durations 5..995 cs, pitches 21..108, velocities
    // with min-p 0.05 on the masked distribution, then temperature 1; no top-p; no logit adjustment. The app's input
    // modes, the polyphony cap's onset bound and the held-key rewrite are the RT's plumbing, as v1.1.
    auto s = silentEngine.settings();
    s.continuation = true;
    s.melodySplit = true;
    s.keepSentWhileAbsorbing = true; // Joel, Dec 5 2026: both models keep the past context (model 2's sent notes stay)
    s.mode = InformativeWaitEngine::Mode::Unconstrained;
    s.precompute = false;
    s.inputCut = isEditMode()         ? InformativeWaitEngine::Settings::InputCut::Edit
                 : keepsQueueOnInput() ? InformativeWaitEngine::Settings::InputCut::Accompaniment
                                       : InformativeWaitEngine::Settings::InputCut::Jam;
    s.editKeepCs = kEditCutAheadCs;
    s.minOnsetCs = onsetLowerBoundCs();
    s.rewriteHeldDurations = true;
    s.holdCommitCs = 1000;
    s.onsetTemperature = 1.0f;
    s.otherTemperature = 1.0f;
    s.minP = 0.05f;
    s.topP = 1.0f;
    s.minDurationCs = 5;
    s.maxDurationCs = 995;
    s.maxChordNotes = 12;
    s.minChordNoteShare = 0.0f;
    s.chordLateCs = 0;
    s.drawAheadCs = 1 << 20; // no per-engine limit: the ahead throttle (outputMaxAheadSeconds)
    s.ascendingChords = false;
    s.maxAheadCs = InformativeWaitEngine::kOnsetMax;
    s.seed = silentSeed;
    // Presets (Joel, Dec 5 2026: "presets should also bias the model", without the onset / pitch / duration / onset-gap
    // logit adjustments): the TD target steers model 1's onsets through v1.1's TdController gamma, and the preset's
    // pitch bounds (RegisterRange, + the polyphony cap's mono floor) are hard bounds on both models' pitches.
    const int32_t td = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    s.tdLevel = td;
    s.tdGamma = tdGamma();
    s.pitchBias = s.durationBias = s.onsetGapBias = s.shortGap = s.logitTd = s.tdDurationTaper = false;
    s.registerMix.reset(); // presets clear the register mix (LaunchpadGrid::applyPreset)
    const int32_t high = RegisterRange::highPitch();
    const int32_t low = PolyphonyCap::lowestPitch(getMaxPolyphony(), RegisterRange::lowPitch(), high);
    s.pitchLow = low;
    s.pitchHigh = high;
    silentEngine.setSettings(s);
    simEngine.setPitchBounds(low, high);
}

auto HybridV15ReductionTransformer::tdGamma() const -> std::optional<float> {
    const int32_t td = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    if (td == TemporalDensity::kAuto)
        return std::nullopt;
    return static_cast<float>(tdControl.current().gamma);
}

auto HybridV15ReductionTransformer::tickTdControl() -> void {
    // v1.1's controller, for model 1 only (v1.4's model 2 has no TD either). Updated only while model 1 draws.
    if (tdResetRequested.exchange(false)) {
        tdControl.reset();
        lastTdTickMs = wallMs();
    }
    if (tdSoftResetRequested.exchange(false))
        tdControl.softReset();
    const int64_t nowMs = wallMs();
    if (lastTdTickMs >= 0 && static_cast<double>(nowMs - lastTdTickMs) < TdController::kTickMs)
        return;
    lastTdTickMs = nowMs;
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
            int notes = 0;
            for (const auto &t: history)
                if (isNote(t) && t.time > frontier - TdController::kWindowCs && t.time <= frontier)
                    ++notes;
            measured = TdController::measure(notes);
        }
    }
    if (measuredTdProvider)
        if (const auto ot = measuredTdProvider())
            measured = *ot;
    const int32_t td = tdValueProvider ? tdValueProvider() : TemporalDensity::kAuto;
    const bool clockRunning = clock == nullptr || clock->isRunning();
    const auto [sensitivity, draws] = silentEngine.takeSensitivity();
    juce::ignoreUnused(draws);
    const auto &state = tdControl.tick({td, measured, sensitivity, clockRunning, false});
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "TD_CTRL",
                    {{"model", "m1"}, {"td", td}, {"measured", state.measured}, {"error", state.error},
                     {"gamma", state.gamma}, {"k", state.k}, {"frozen", state.frozen}});
}

auto HybridV15ReductionTransformer::resetStreams(int32_t now) -> void {
    silentEngine.reset(now);
    simEngine.setSeed(simSeed);
    simEngine.reset(now);
    simTokens.clear();
    silentTokens.clear();
    soundingByPitch.clear();
    tdResetRequested.store(true); // a restart starts from gamma 0
    currentTime = now;
    playingSinceMs = -1;
    silentActive.store(true);
    reasonValue.store(Reason::Start);
    streamsStarted = true;
    SessionLog::add("HYBRID15", juce::String(silentName) + " from " + juce::String(now) + " (start)");
}

auto HybridV15ReductionTransformer::drainInput() -> bool {
    Token discarded{-1, -1, -1};
    while (inputConditioningQueue.pull(discarded)) {
    }
    bool applied = false;
    Token in{-1, -1, -1};
    if (keepsQueueOnInput()) // Accompaniment: the pianist is ignored (releases of earlier keys still apply)
        while (inputTokenQueue.pull(in)) {
        }
    while (inputTokenQueue.pull(in)) {
        const int32_t pitch = DenseQuantize::snapPianoPitch(in.getPitch());
        const int32_t velocity = std::clamp(in.velocity > 0 ? in.velocity : DenseConfig::DefaultVelocity, 1, 127);
        const bool held = DenseSampling::isProvisionalDurationToken(in.duration, modelConfig.inputDuration);
        silentEngine.noteOn(in.time, pitch, velocity, KeyLanding::get(in.keyId));
        simEngine.noteOn(in.time, pitch, velocity);
        if (! held) {
            silentEngine.noteOff(in.time, pitch, std::max(1, in.getRealDuration()));
            simEngine.noteOff(in.time, pitch, std::max(1, in.getRealDuration()));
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
        simEngine.noteOff(update.oldNote.time, pitch, finalDur);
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

auto HybridV15ReductionTransformer::setSilent(bool silent, Reason why, int32_t now) -> void {
    reasonValue.store(why);
    if (silentActive.exchange(silent) == silent)
        return;
    if (silent)
        simEngine.interrupt(); // model 2 stops: its proposal and held chords go
    else
        silentEngine.interrupt();
    if (! silent)
        simSinceCs = now;
    static constexpr const char *kWhy[] = {"start", "pedal released", "playing 1 s", "silent 1 s (no key down)",
                                           "2 s of predicted silence", "Accompaniment: the pianist is ignored"};
    SessionLog::add("HYBRID15", juce::String(silent ? silentName : waitName) + " from " + juce::String(now) + " ("
                                    + kWhy[static_cast<int>(why)] + ")");
}

auto HybridV15ReductionTransformer::cutGeneratedFrom(int32_t now) -> void {
    resetAheadThrottle();
    if (! hasGeneratedFrom(now)) {
        resetGenerationClock(now);
        return;
    }
    dropOutputHistoryFrom(now);
    forgetSoundingFrom(now);
    pushOutputToken(Token{now, static_cast<int32_t>(DenseVocab::DurOffset), static_cast<int32_t>(Vocab::ClearQueue)});
    silentEngine.dropGeneratedFrom(now);
    simEngine.dropGeneratedFrom(now);
    eraseStridedFrom(inputData, kEventWidth, now);
    notifyInputDataChanged();
    resetGenerationClock(now);
}

auto HybridV15ReductionTransformer::predictsSilenceFrom(int32_t now) const -> bool {
    int32_t nextOnset = INT32_MAX;
    int32_t lastEnd = simSinceCs;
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

auto HybridV15ReductionTransformer::updateHybrid(int32_t now) -> void {
    const int64_t ms = wallMs();
    const int64_t silentFor = pianoSilentForMs ? pianoSilentForMs() : INT64_MAX;
    const bool playing = silentFor <= kStopMs;
    if (! playing)
        playingSinceMs = -1;
    else if (playingSinceMs < 0)
        playingSinceMs = ms;
    if (pedalReleased.exchange(false)) {
        setSilent(true, Reason::PedalReleased, now);
        playingSinceMs = playing ? ms : -1;
    }
    playingForValue.store(playingSinceMs >= 0 ? ms - playingSinceMs : -1);
    if (keepsQueueOnInput()) {
        if (! silentActive.load() || reasonValue.load() != Reason::Accompaniment)
            setSilent(true, Reason::Accompaniment, now);
        playingSinceMs = -1;
        playingForValue.store(-1);
        return;
    }
    if (silentActive.load()) {
        if (! generationPause.get() && playingSinceMs >= 0 && ms - playingSinceMs >= kPlayToWaitMs)
            setSilent(false, Reason::Playing, now);
    } else if (silentFor >= kSilenceToModel1Ms) {
        // Joel, Dec 5 2026: back to model 1 only after 1 s of piano silence. pianoSilentForMs is 0 while any key is down,
        // so a long held note is not silence; model 2's predicted silence no longer switches.
        cutGeneratedFrom(now);
        setSilent(true, Reason::Stopped, now);
    }
}

auto HybridV15ReductionTransformer::emitNote(int32_t onsetCs, int32_t durationCs, int32_t pitch, int32_t velocity,
                                             bool melody, bool simultaneous) -> int32_t {
    int32_t dur = std::clamp(durationCs, 1, 995);
    // r66_decode.no_same_pitch_overlap (2026-12-05): one output stream cannot tell overlapping notes of one pitch apart
    // (the first note-off silences both). Struck together (< 1 cs): one note to the later end; struck while the pitch
    // still sounds: the earlier note ends there and the new one lasts to the later of the two ends.
    if (const auto it = soundingByPitch.find(pitch);
        it != soundingByPitch.end() && onsetCs >= it->second.onset && onsetCs < it->second.end) {
        const Sounding prev = it->second;
        if (onsetCs - prev.onset < 1 && onsetCs + dur <= prev.end)
            return -1; // already sounding to at least this end: nothing new to send
        const int32_t end = std::max(prev.end, onsetCs + dur);
        if (Token *old = findSent(prev.noteId))
            shortenToken(*old, std::max(1, onsetCs - prev.onset));
        dur = std::clamp(end - onsetCs, 1, 995);
    }
    const auto quad = denseQuad(onsetCs, dur, 1, pitch, std::clamp(velocity, 1, 127));
    inputData.insert(inputData.end(), quad.begin(), quad.end());
    Token token{onsetCs, static_cast<int32_t>(DenseVocab::DurOffset) + dur, static_cast<int32_t>(DenseVocab::NoteOffset) + pitch,
                std::clamp(velocity, 1, 127)};
    token.noteId = nextNoteId.fetch_add(1, std::memory_order_relaxed);
    {
        const std::lock_guard<std::mutex> lock(noteModelMutex);
        noteIsSimultaneous[token.noteId] = simultaneous;
        if (noteIsSimultaneous.size() > 4096)
            noteIsSimultaneous.erase(noteIsSimultaneous.begin());
    }
    soundingByPitch[pitch] = {token.noteId, onsetCs, onsetCs + dur};
    lastSentDurationCs = dur;
    pushOutputToken(token);
    afterOutputDelivered(token); // more than outputMaxAheadSeconds ahead: generation pauses (the legacy throttle)
    currentTime = std::max(currentTime, onsetCs);
    logGeneratedTokenIfResumed(onsetCs);
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "RT_DRAW",
                    {{"model", simultaneous ? "m2" : "m1"}, {"r", OpLog::id('r', token.noteId)}, {"onset", onsetCs},
                     {"pitch", pitch}, {"dur", dur}, {"vel", token.velocity}, {"melody", melody ? 1 : 0}});
    return token.noteId;
}

auto HybridV15ReductionTransformer::applyUpdates(const std::vector<R66::Engine::Update> &updates) -> void {
    for (const auto &u: updates) {
        // model 2's own notes by event, a mirrored model-1 group by the note ids model 1 sent
        std::vector<Token *> sent;
        if (const auto it = simTokens.find(u.eventId); it != simTokens.end())
            for (auto &t: it->second)
                sent.push_back(&t);
        for (const int32_t id: u.external)
            if (const auto it = silentTokens.find(id); it != silentTokens.end())
                sent.push_back(&it->second);
        for (auto *oldPtr: sent)
            shortenToken(*oldPtr, u.durationCs);
    }
    if (! updates.empty())
        notifyInputDataChanged();
}

auto HybridV15ReductionTransformer::shortenToken(Token &old, int32_t durationCs) -> void {
    Token now = old;
    now.duration = static_cast<int32_t>(DenseVocab::DurOffset) + std::clamp(durationCs, 1, 995);
    if (now.duration >= old.duration)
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
        if (inputData[i] == old.time && (inputData[i + 2] - static_cast<int32_t>(DenseVocab::NoteOffset)) % DenseConfig::MaxPitch == old.getPitch())
            inputData[i + 1] = now.duration;
    if (const auto it = soundingByPitch.find(old.getPitch()); it != soundingByPitch.end() && it->second.noteId == old.noteId)
        it->second.end = old.time + std::clamp(durationCs, 1, 995);
    old = now;
    // Both contexts keep what was heard (Joel, Dec 5 2026): the note is shorter in model 1's context (its own note or
    // model 2's mirrored one) and model 2's event that holds it ends when its last note ends.
    silentEngine.shortenOrchestraNote(old.time, old.getPitch(), old.getRealDuration());
    syncSimDuration(old.noteId);
}

auto HybridV15ReductionTransformer::syncSimDuration(int32_t noteId) -> void {
    int64_t event = -1;
    int32_t end = INT32_MIN;
    for (const auto &[ev, tokens]: simTokens)
        if (std::any_of(tokens.begin(), tokens.end(), [noteId](const Token &t) { return t.noteId == noteId; })) {
            event = ev;
            for (const auto &t: tokens)
                end = std::max(end, t.time + t.getRealDuration());
            break;
        }
    if (event < 0) { // a model 1 note: the mirrored group it is part of
        event = simEngine.eventOfExternal(noteId);
        if (event < 0)
            return;
        for (const int32_t id: simEngine.externalsOf(event))
            if (const auto it = silentTokens.find(id); it != silentTokens.end())
                end = std::max(end, it->second.time + it->second.getRealDuration());
    }
    if (end != INT32_MIN)
        simEngine.shortenEventTo(event, end);
}

auto HybridV15ReductionTransformer::findSent(int32_t noteId) -> Token * {
    if (const auto it = silentTokens.find(noteId); it != silentTokens.end())
        return &it->second;
    for (auto &[event, tokens]: simTokens)
        for (auto &t: tokens)
            if (t.noteId == noteId)
                return &t;
    return nullptr;
}

auto HybridV15ReductionTransformer::forgetSoundingFrom(int32_t t) -> void {
    for (auto it = soundingByPitch.begin(); it != soundingByPitch.end();)
        it = it->second.onset >= t ? soundingByPitch.erase(it) : std::next(it);
}

auto HybridV15ReductionTransformer::generate(int32_t now) -> bool {
    applySettings();
    bool any = false;
    if (silentActive.load()) {
        const auto out = silentEngine.step(now);
        // model 2 reads model 1's notes only once the pianist plays (a switch comes after 1 s of playing): until then
        // it stores them, so model 1 does not wait for model 2's forward pass after every chord (Dec 5 2026)
        applyUpdates(simEngine.absorb(now, playingSinceMs >= 0).updates);
        const int32_t cancel = silentEngine.takeCancelFrom();
        if (cancel != INT32_MAX) {
            dropOutputHistoryFrom(cancel);
            forgetSoundingFrom(cancel);
            pushOutputToken(Token{cancel, static_cast<int32_t>(DenseVocab::DurOffset), static_cast<int32_t>(Vocab::ClearQueue)});
            simEngine.dropGeneratedFrom(cancel);
            eraseStridedFrom(inputData, kEventWidth, cancel);
            resetAheadThrottle();
            resetGenerationClock(nowCs());
            notifyInputDataChanged();
        }
        for (const auto &n: out) {
            const int32_t id = emitNote(n.onsetCs, n.durationCs, n.pitch, n.velocity, n.melody, false);
            if (id < 0)
                continue; // the same pitch already sounds to at least its end: nothing new was heard
            // model 2's context gets what was sent (a same-pitch merge may have lengthened it)
            simEngine.mirror(n.onsetCs, lastSentDurationCs, n.pitch, n.velocity, n.melody, id);
            Token sent{n.onsetCs, static_cast<int32_t>(DenseVocab::DurOffset) + lastSentDurationCs,
                       static_cast<int32_t>(DenseVocab::NoteOffset) + n.pitch, std::clamp(n.velocity, 1, 127)};
            sent.noteId = id;
            silentTokens[id] = sent;
            any = true;
        }
        if (silentTokens.size() > 4096)
            silentTokens.erase(silentTokens.begin());
        if (! silentEngine.lastError.empty()) {
            reportSamplingError("Hybrid v1.5 model 1: " + juce::String(silentEngine.lastError));
            silentEngine.lastError.clear();
        }
    } else {
        const auto out = simEngine.step(now);
        silentEngine.absorb(now);
        applyUpdates(out.updates);
        for (const auto &n: out.notes) {
            InformativeWaitEngine::OutNote m;
            m.onsetCs = n.onsetCs;
            m.durationCs = n.durationCs;
            m.pitch = n.pitch;
            m.velocity = n.velocity;
            m.melody = n.kind == R66::Kind::Mel;
            // r66_decode.write's velocity: +10, 20..127; a chord group's notes / sqrt(its note count), min 20 (so the
            // melody stands out; melody, pedal, lone notes and doublings unchanged)
            int32_t vel = std::clamp(n.velocity + 10, 20, 127);
            if (n.kind == R66::Kind::Chord && n.groupSize > 1)
                vel = std::max(20, static_cast<int32_t>(std::nearbyint(vel / std::sqrt(static_cast<double>(n.groupSize)))) /* Python round: half to even */);
            const int32_t id = emitNote(n.onsetCs, n.durationCs, n.pitch, vel, m.melody, true);
            if (id < 0)
                continue; // the same pitch already sounds to at least its end: nothing new was heard
            m.durationCs = lastSentDurationCs; // model 1's context gets what was sent
            silentEngine.mirrorNote(m);
            Token sent{n.onsetCs, static_cast<int32_t>(DenseVocab::DurOffset) + lastSentDurationCs,
                       static_cast<int32_t>(DenseVocab::NoteOffset) + n.pitch, vel};
            sent.noteId = id;
            simTokens[n.eventId].push_back(sent);
            any = true;
        }
        if (simTokens.size() > 2048)
            simTokens.erase(simTokens.begin());
        {
            const std::lock_guard<std::mutex> lock(simStatsMutex);
            simStats = simEngine.stats();
        }
        if (! simEngine.lastError.empty()) {
            reportSamplingError("Hybrid v1.5 model 2: " + juce::String(simEngine.lastError));
            simEngine.lastError.clear();
        }
    }
    if (any)
        notifyInputDataChanged();
    return any;
}

auto HybridV15ReductionTransformer::simultaneousStats() const -> R66::Engine::Stats {
    const std::lock_guard<std::mutex> lock(simStatsMutex);
    return simStats;
}

auto HybridV15ReductionTransformer::modelOfNote(int32_t noteId) -> std::string {
    const std::lock_guard<std::mutex> lock(noteModelMutex);
    const auto it = noteIsSimultaneous.find(noteId);
    if (it == noteIsSimultaneous.end())
        return {};
    return it->second ? "m2" : "m1";
}

auto HybridV15ReductionTransformer::resetGenerationClock(int32_t now) -> void {
    int32_t latest = INT32_MIN;
    for (const auto &t: getOutputHistory())
        if (t.note >= static_cast<int32_t>(Vocab::NoteOffset) && t.note < static_cast<int32_t>(Vocab::Rest))
            latest = std::max(latest, t.time);
    currentTime = std::max(latest, now);
}

auto HybridV15ReductionTransformer::rewindFrom(int32_t cut) -> void {
    silentEngine.interrupt();
    silentEngine.dropGeneratedFrom(cut);
    simEngine.dropGeneratedFrom(cut);
    eraseStridedFrom(inputData, kEventWidth, cut);
    resetGenerationClock(std::min(nowCs(), cut));
    notifyInputDataChanged();
    resetAheadThrottle();
}

auto HybridV15ReductionTransformer::absorbWhileStopped(int32_t now) -> void {
    silentEngine.absorb(now);
    applyUpdates(simEngine.absorb(now, playingSinceMs >= 0).updates);
}

auto HybridV15ReductionTransformer::stepOnce() -> bool {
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
    if (isGenerationStopped()) {
        absorbWhileStopped(now);
        return false;
    }
    return generate(now);
}

void HybridV15ReductionTransformer::threadRun() {
    if (! isModelLoaded())
        return;
    if (voiceSeparation != nullptr)
        voiceSeparation->reset();
    {
        std::random_device rd; // a different sequence every run
        silentSeed = (static_cast<uint64_t>(rd()) << 32) | rd();
        simSeed = (static_cast<uint64_t>(rd()) << 32) | rd();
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
        finishAheadThrottleIfDue();
        applySettings();
        if (const auto cut = consumeModeCut()) {
            SessionLog::add("HYBRID15", "mode cut at " + juce::String(*cut) + ": generated notes from it removed, context kept");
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
        drainInput();
        updateHybrid(now);
        tickTdControl();
        if (isGenerationStopped()) {
            absorbWhileStopped(now);
            maybeEmitGenerationPauseSoftStopClear();
            wait(5);
            recordThreadLoopMs(loopStartMs);
            continue;
        }
        wasGenerationPaused = false;
        if (! generate(now))
            wait(2); // a key or update wakes the thread at once (InputFilter::onReductionInput)
        recordThreadLoopMs(loopStartMs);
    }
}
