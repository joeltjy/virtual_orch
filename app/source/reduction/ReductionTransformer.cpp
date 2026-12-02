#include "VirtualOrch/reduction/ReductionTransformer.h"
#include "VirtualOrch/AppTime.h"
#include "VirtualOrch/OpLog.h"
#include "VirtualOrch/PedalClear.h"
#include "VirtualOrch/PolyphonyCap.h"
#include "VirtualOrch/SessionLog.h"
#include "VirtualOrch/Sympathetic.h"
#include "VirtualOrch/TemporalDensity.h"
#include "VirtualOrch/reduction/TdOnsetBias.h"

#include "VirtualOrch/NoteWindow.h"
#include "VirtualOrch/reduction/DenseTypes.h"
#include "VirtualOrch/vocsep/VoiceSeparation.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

ReductionTransformer::ReductionTransformer(const juce::String &threadName, ModelConfig &modelConfigIn)
    : Thread(threadName),
      modelConfig(modelConfigIn) {
}

auto ReductionTransformer::isGeneratedTooFarAhead(int32_t generatedTime) const -> bool {
    if (clock == nullptr || modelConfig.outputMaxAheadSeconds <= 0)
        return false;
    const auto maxAheadTicks = modelConfig.outputMaxAheadSeconds * Config::TimeResolution;
    return generatedTime - static_cast<int32_t>(clock->getTime()) > maxAheadTicks;
}

auto ReductionTransformer::hasUnresolvedProvisionalInputNotes() const -> bool {
    // Dense only (4 ints/note). Live keyboard is always instrument 0; Piano Reduction
    // keeps generated notes on instrument 1 so they are not mistaken for MIDI holds.
    const auto width = static_cast<int>(inputEventWidth());
    if (width < 4)
        return false;
    return DenseSampling::hasProvisionalDurationNotes(
        inputData, modelConfig.inputDuration, width,
        DenseConfig::PianoReductionInputInstrument);
}

auto ReductionTransformer::notifyPausedChanged() -> void {
    if (! onPausedChanged)
        return;
    juce::MessageManager::callAsync([callback = onPausedChanged] {
        if (callback)
            callback();
    });
}

auto ReductionTransformer::setGenerationPause(bool paused, const char *reason) -> void {
    if (generationPause.get() == paused)
        return;
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "RT_PAUSE", {{"paused", paused}, {"reason", reason}});
    const bool wasPaused = generationPause.get();
    generationPause.set(paused);
    const int32_t clockCs =
        clock != nullptr ? static_cast<int32_t>(clock->getTime()) : -1;
    juce::Logger::writeToLog(
        "[rt] generationPause " + juce::String(wasPaused ? "true" : "false") + " -> "
        + juce::String(paused ? "true" : "false") + " clockCs=" + juce::String(clockCs)
        + " overflow=" + juce::String(overflowPause.get() ? "true" : "false")
        + " stopped="
        + juce::String(isGenerationStopped() ? "true" : "false")
        + " reason="
        + juce::String(generationPause.get() ? "generationPause"
                      : (overflowPause.get() ? "overflowPause" : "none")));
    if (wasPaused && ! paused)
        logFirstTokenAfterResume.store(true, std::memory_order_relaxed);
    onGenerationPauseChanged(paused);
    notifyPausedChanged();
}

auto ReductionTransformer::logGeneratedTokenIfResumed(int32_t onset) -> void {
    if (! logFirstTokenAfterResume.exchange(false, std::memory_order_relaxed))
        return;
    const int32_t clockCs =
        clock != nullptr ? static_cast<int32_t>(clock->getTime()) : -1;
    juce::Logger::writeToLog(
        "[rt] firstTokenAfterResume onset=" + juce::String(onset)
        + " currentTime=" + juce::String(currentTime)
        + " clockCs=" + juce::String(clockCs)
        + " deltaOnsetMinusClock=" + juce::String(onset - clockCs));
}

auto ReductionTransformer::startAheadThrottle() -> void {
    if (aheadThrottleUntilMs != 0)
        return;
    const auto sleepMs =
        static_cast<uint32_t>(std::max(0, modelConfig.outputAheadThrottleSeconds) * 1000);
    if (sleepMs == 0)
        return;
    overflowPause.set(true);
    aheadThrottleUntilMs = AppTime::counterMs() + sleepMs;
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "RT_THROTTLE", {{"state", "start"}, {"for_ms", static_cast<int64_t>(sleepMs)},
                                                    {"ahead_of", static_cast<int64_t>(currentTime)}});
    const int32_t clockCs =
        clock != nullptr ? static_cast<int32_t>(clock->getTime()) : -1;
    juce::Logger::writeToLog(
        "[rt] overflowPause start throttleMs=" + juce::String(static_cast<int>(sleepMs))
        + " clockCs=" + juce::String(clockCs)
        + " currentTime=" + juce::String(currentTime));
}

auto ReductionTransformer::finishAheadThrottleIfDue() -> void {
    if (aheadThrottleUntilMs == 0)
        return;
    if (AppTime::counterMs() < aheadThrottleUntilMs)
        return;
    // Still too far ahead (the model chose long gaps): keep waiting for the clock instead of
    // drawing one more note, which would push the lead further each throttle period.
    if (isGeneratedTooFarAhead(currentTime))
        return;
    resetAheadThrottle();
}

auto ReductionTransformer::resetAheadThrottle() -> void {
    const bool wasOverflow = overflowPause.get();
    if (wasOverflow && OpLog::on())
        OpLog::emit(OpLog::Src::Rt, "RT_THROTTLE", {{"state", "end"}});
    aheadThrottleUntilMs = 0;
    overflowPause.set(false);
    wasGenerationPaused = generationPause.get();
    if (wasOverflow) {
        const int32_t clockCs =
            clock != nullptr ? static_cast<int32_t>(clock->getTime()) : -1;
        juce::Logger::writeToLog(
            "[rt] overflowPause end clockCs=" + juce::String(clockCs)
            + " generationPause="
            + juce::String(generationPause.get() ? "true" : "false")
            + " stopped="
            + juce::String(isGenerationStopped() ? "true" : "false"));
    }
}

auto ReductionTransformer::maybeEmitGenerationPauseSoftStopClear() -> void {
    const bool paused = generationPause.get();

    // Pedal press: clear stamped with the press time, on every press (also when generation
    // was already paused). It replaces the "now + 1 s" soft stop for this pause.
    const int32_t pedalTime = pedalClearTimeCs.exchange(-1, std::memory_order_acq_rel);
    if (pedalTime >= 0) {
        pushOutputToken(PedalClear::makeClearToken(pedalTime));
        wasGenerationPaused = paused;
        return;
    }

    if (paused && ! wasGenerationPaused && clock != nullptr) {
        const auto clearAt =
            static_cast<int32_t>(clock->getTime()) + Config::TimeResolution; // now + 1 s
        pushOutputToken(Token{clearAt, static_cast<int32_t>(Vocab::DurOffset),
                              static_cast<int32_t>(Vocab::ClearQueue)});
    }
    wasGenerationPaused = paused;
}

auto ReductionTransformer::notifyInputDataChanged() -> void {
    NoteWindow::trimStridedToLastNotes(inputData, inputEventWidth(),
                                       NoteWindow::maxReductionInputNotes);

    auto callback = onInputDataChanged;
    if (! callback)
        return;
    if (inputDataNotifyPending->exchange(true))
        return;

    auto snapshot = inputData;
    juce::MessageManager::callAsync([callback = std::move(callback),
                                     snapshot = std::move(snapshot),
                                     pending = inputDataNotifyPending]() mutable {
        pending->store(false);
        callback(std::move(snapshot));
    });
}

auto ReductionTransformer::clearInputTokenQueue() -> void {
    Token t{.time = -1, .duration = -1, .note = -1};
    while (inputTokenQueue.pull(t)) {
    }
}

auto ReductionTransformer::clearInputConditioningQueue() -> void {
    Token t{.time = -1, .duration = -1, .note = -1};
    while (inputConditioningQueue.pull(t)) {
    }
}

auto ReductionTransformer::clearOutputTokenQueue() -> void {
    Token t{.time = -1, .duration = -1, .note = -1};
    while (outputTokenQueue.pull(t)) {
    }
    pedalClearTimeCs.store(-1, std::memory_order_release);
}

auto ReductionTransformer::clearUpdatesFromFilter() -> void {
    TokenUpdate u{};
    while (updatesFromFilter.pull(u)) {
    }
}

auto ReductionTransformer::getOutputHistory() const -> std::vector<Token> {
    const juce::ScopedLock lock(outputHistoryLock);
    return outputHistory;
}

auto ReductionTransformer::getOutputHistorySince(int32_t cutoffCs) const -> std::vector<Token> {
    const juce::ScopedLock lock(outputHistoryLock);
    return NoteWindow::filteredTokens(outputHistory, cutoffCs);
}

auto ReductionTransformer::dropOutputHistoryFrom(int32_t cutCs, const std::string &reason) -> void {
    OpLog::Ints removed;
    {
        const juce::ScopedLock lock(outputHistoryLock);
        if (OpLog::on())
            for (const auto &t: outputHistory)
                if (t.time >= cutCs && t.noteId >= 0)
                    removed.push_back(t.noteId);
        std::erase_if(outputHistory, [cutCs](const Token &token) { return token.time >= cutCs; });
    }
    if (OpLog::on()) {
        OpLog::Strings ids;
        for (const auto n: removed)
            ids.push_back(OpLog::id('r', n));
        OpLog::emit(OpLog::Src::Rt, "RT_CUT", {{"from", cutCs}, {"reason", reason}, {"removed", std::move(ids)}});
    }
}

auto ReductionTransformer::hasGeneratedFrom(int32_t fromCs) const -> bool {
    const juce::ScopedLock lock(outputHistoryLock);
    return std::any_of(outputHistory.rbegin(), outputHistory.rend(), [fromCs](const Token &t) {
        return t.time >= fromCs && t.note >= static_cast<int32_t>(Vocab::NoteOffset)
               && t.note < static_cast<int32_t>(Vocab::Rest);
    });
}

auto ReductionTransformer::consumeModeCut() -> std::optional<int32_t> {
    const int32_t cut = modeCutTimeCs.exchange(-1, std::memory_order_acq_rel);
    if (cut < 0)
        return std::nullopt;
    std::string reason;
    {
        const std::lock_guard<std::mutex> lock(modeCutReasonMutex);
        reason = modeCutReason;
    }
    dropOutputHistoryFrom(cut, reason);
    pushOutputToken(PedalClear::makeClearToken(cut));
    return cut;
}

namespace {

[[nodiscard]] auto isContextNoteToken(int32_t note) -> bool {
    return note >= static_cast<int32_t>(Vocab::NoteOffset) && note < static_cast<int32_t>(Vocab::Rest);
}

[[nodiscard]] auto pitchOfContextNote(int32_t note) -> int32_t {
    return (note - static_cast<int32_t>(Vocab::NoteOffset)) % Config::MaxPitch;
}

[[nodiscard]] auto medianCs(std::vector<int32_t> values) -> int32_t {
    std::ranges::sort(values);
    const size_t n = values.size();
    if (n % 2 == 1)
        return values[n / 2];
    return (values[n / 2 - 1] + values[n / 2] + 1) / 2;
}

} // namespace

auto ReductionTransformer::isHeldInput(const Token &token) const -> bool {
    return modelConfig.inputMode == InputMode::Direct
           && token.duration == static_cast<int32_t>(Vocab::DurOffset) + modelConfig.inputDuration;
}

auto ReductionTransformer::provisionalLengthCs(int32_t onsetCs, int32_t pitch) const -> int32_t {
    const size_t width = inputEventWidth();
    const auto isHeldEntry = [this](int32_t time, int32_t note, int32_t dur) {
        return std::ranges::any_of(heldKeys, [&](const HeldKey &k) {
            return k.onsetCs == time && k.noteToken == note && k.durationToken == dur;
        });
    };
    std::vector<int32_t> near;
    std::vector<int32_t> all;
    for (size_t i = 0; width >= 3 && i + width <= inputData.size(); i += width) {
        const int32_t time = inputData[i];
        const int32_t dur = inputData[i + 1];
        const int32_t note = inputData[i + 2];
        if (time < onsetCs - kHeldWindowCs || time > onsetCs || ! isContextNoteToken(note))
            continue;
        if (isHeldEntry(time, note, dur))
            continue; // another key still held: its length is not known either
        const int32_t lengthCs = dur - static_cast<int32_t>(Vocab::DurOffset);
        if (lengthCs <= 0)
            continue;
        all.push_back(lengthCs);
        if (std::abs(pitchOfContextNote(note) - pitch) <= kHeldPitchRange)
            near.push_back(lengthCs);
    }
    if (! near.empty())
        return medianCs(std::move(near));
    if (! all.empty())
        return medianCs(std::move(all));
    return modelConfig.inputDuration;
}

auto ReductionTransformer::rememberHeldKey(const Token &token) -> void {
    const size_t width = inputEventWidth();
    if (width < 3 || inputData.size() < width)
        return;
    const size_t last = inputData.size() - width;
    const int32_t onset = inputData[last];
    std::erase_if(heldKeys, [onset](const HeldKey &k) { return k.onsetCs < onset - kHeldForgetCs; });
    heldKeys.push_back({.keyId = token.keyId,
                        .onsetCs = onset,
                        .rawPitch = token.getPitch(),
                        .noteToken = inputData[last + 2],
                        .durationToken = inputData[last + 1]});
}

auto ReductionTransformer::resolveHeldKey(std::vector<Token> &history, const TokenUpdate &update)
    -> bool {
    const auto &old = update.oldNote;
    const auto it = std::ranges::find_if(heldKeys, [&](const HeldKey &k) {
        if (old.keyId >= 0 && k.keyId >= 0)
            return k.keyId == old.keyId;
        return k.onsetCs == old.time && k.rawPitch == old.getPitch();
    });
    if (it == heldKeys.end())
        return false;
    // First entry in context order with what was written for the key = the live key.
    for (auto &t: history) {
        if (t.time == it->onsetCs && t.note == it->noteToken && t.duration == it->durationToken) {
            t.duration = update.newNote.duration;
            break;
        }
    }
    heldKeys.erase(it); // also when its entry already left the context window
    return true;
}

auto ReductionTransformer::eraseStridedFrom(std::vector<int32_t> &strided, size_t width,
                                            int32_t timeCs) -> void {
    std::vector<int32_t> kept;
    kept.reserve(strided.size());
    for (size_t i = 0; i + width <= strided.size(); i += width) {
        if (strided[i] >= timeCs)
            continue;
        kept.insert(kept.end(), strided.begin() + static_cast<std::ptrdiff_t>(i),
                    strided.begin() + static_cast<std::ptrdiff_t>(i + width));
    }
    strided = std::move(kept);
}

auto ReductionTransformer::rewindInputDataFrom(int32_t timeCs) -> void {
    eraseStridedFrom(inputData, inputEventWidth(), timeCs);
    currentTime = timeCs;
    notifyInputDataChanged();
}

auto ReductionTransformer::clearOutputHistory() -> void {
    const juce::ScopedLock lock(outputHistoryLock);
    outputHistory.clear();
}

auto ReductionTransformer::forwardRestamp(size_t historyIndex, int32_t newVoiceId) -> void {
    int32_t noteId = -1;
    {
        const juce::ScopedLock histLock(outputHistoryLock);
        if (historyIndex >= outputHistory.size())
            return;
        outputHistory[historyIndex].voiceId = newVoiceId;
        noteId = outputHistory[historyIndex].noteId;
    }
    if (noteId >= 0 && orchestrationRestampsIncoming != nullptr)
        orchestrationRestampsIncoming->push(VoiceRestamp{noteId, newVoiceId});
}

auto ReductionTransformer::onsetLowerBoundCs() const -> int32_t {
    const int32_t cap = maxPolyphony.load();
    if (cap <= 0)
        return currentTime;
    const juce::ScopedLock lock(outputHistoryLock);
    return PolyphonyCap::earliestOnsetCs(outputHistory, currentTime, cap);
}

auto ReductionTransformer::generatedNotesAtOnset(int32_t onsetCs) const -> int32_t {
    const juce::ScopedLock lock(outputHistoryLock);
    int32_t n = 0;
    for (auto it = outputHistory.rbegin(); it != outputHistory.rend(); ++it) {
        if (it->note < static_cast<int32_t>(Vocab::NoteOffset)
            || it->note >= static_cast<int32_t>(Vocab::Rest))
            continue;
        if (it->time == onsetCs)
            ++n;
        else if (it->time < onsetCs)
            break; // generated onsets only move forward
    }
    return n;
}

auto ReductionTransformer::applySympatheticWarp(int32_t &onsetCs, int32_t &durationCs) const
    -> void {
    const float warp = Sympathetic::state().currentWarp();
    if (warp == 1.0f || clock == nullptr)
        return;
    const auto nowCs = static_cast<int32_t>(clock->getTime());
    const auto [onset, duration] = Sympathetic::warpNote(onsetCs, durationCs, nowCs, warp,
                                                         currentTime, Config::MaxDur - 1);
    onsetCs = onset;
    durationCs = duration;
}

auto ReductionTransformer::applySympatheticWarp(Token &token) const -> void {
    // Callers pass only notes just drawn by generateNewToken (AMT or dense note tokens).
    if (token.time < 0 || token.note < static_cast<int32_t>(Vocab::NoteOffset))
        return;
    // Vocab::DurOffset == DenseVocab::DurOffset (both MaxTime = 10000), so this holds for both.
    static_assert(static_cast<size_t>(Vocab::DurOffset) == DenseVocab::DurOffset);
    int32_t onset = token.time;
    int32_t duration = token.getRealDuration();
    applySympatheticWarp(onset, duration);
    token.time = onset;
    token.duration = static_cast<int32_t>(Vocab::DurOffset) + duration;
}

auto ReductionTransformer::pushOutputToken(const Token &tokenIn) -> void {
    lastOutputHeld = holdOutput && holdOutput(tokenIn);
    if (lastOutputHeld)
        return; // the replay delivers it later (deliverOutputToken, then afterOutputDelivered)
    deliverOutputToken(tokenIn);
}

auto ReductionTransformer::deliverOutputToken(const Token &tokenIn) -> void {
    Token token = tokenIn;
    if (token.note >= static_cast<int32_t>(Vocab::NoteOffset)
        && token.note < static_cast<int32_t>(Vocab::Rest)) {
        if (token.noteId < 0) // a transformer may assign it when the note is drawn
            token.noteId = nextNoteId.fetch_add(1, std::memory_order_relaxed);
        if (token.getRealDuration() > kMaxNoteDurationCs)
            token.duration = static_cast<int32_t>(Vocab::DurOffset) + kMaxNoteDurationCs;
    }
    if (voiceSeparation != nullptr) {
        std::vector<Token> historyCopy;
        {
            const juce::ScopedLock histLock(outputHistoryLock);
            historyCopy = outputHistory;
        }
        const auto restamps = voiceSeparation->stampVoiceId(token, historyCopy);
        for (const auto &r: restamps)
            forwardRestamp(r.historyIndex, r.newVoiceId);
    }
    if (SessionLog::isRunning()) {
        const int32_t td = TemporalDensity::get();
        SessionLog::add("RT", getThreadName() + " | " + juce::String(token.toUnderstandableString())
                                  + " voice " + juce::String(token.voiceId) + " noteId "
                                  + juce::String(token.noteId) + " | TD "
                                  + (td == TemporalDensity::kAuto ? juce::String("AUTO") : juce::String(td))
                                  + " LogitTD " + (TdOnsetBias::enabled() ? "on" : "off") + " s "
                                  + juce::String(TdOnsetBias::strength(), 1));
    }
    if (OpLog::on()) {
        const bool clear = token.note == static_cast<int32_t>(Vocab::ClearQueue);
        const std::string item = clear ? "CLEAR c" + std::to_string(token.time) : OpLog::id('r', token.noteId);
        if (! clear && token.note >= static_cast<int32_t>(Vocab::NoteOffset) && token.note < static_cast<int32_t>(Vocab::Rest))
            OpLog::emit(OpLog::Src::Rt, "RT_NOTE",
                        {{"r", item}, {"onset", token.time}, {"dur", token.getRealDuration()}, {"pitch", token.getPitch()},
                         {"vel", token.velocity}, {"model", modelOfNote(token.noteId)}, {"voice", token.voiceId}});
        OpLog::emit(OpLog::Src::Rt, "Q_PUSH", {{"queue", "rt→play"}, {"item", item}});
        if (orchestrationReductionIncoming != nullptr)
            OpLog::emit(OpLog::Src::Rt, "Q_PUSH", {{"queue", "rt→ot"}, {"item", item}});
    }
    if (outputBatchDepth.load() > 0 && outputBatchThread.load() == juce::Thread::getCurrentThreadId()) {
        outputBatch.push_back(token);
    } else {
        outputTokenQueue.push(token);
        if (orchestrationReductionIncoming != nullptr)
            orchestrationReductionIncoming->push(token);
    }
    const juce::ScopedLock lock(outputHistoryLock);
    outputHistory.push_back(token);
    NoteWindow::trimToLastNotes(outputHistory);
}

auto ReductionTransformer::endOutputBatch() -> void {
    if (outputBatchDepth.load() <= 0 || outputBatchDepth.fetch_sub(1) > 1)
        return;
    for (const auto &token: outputBatch) {
        outputTokenQueue.push(token);
        if (orchestrationReductionIncoming != nullptr)
            orchestrationReductionIncoming->push(token);
    }
    outputBatch.clear();
}

auto ReductionTransformer::recordThreadLoopMs(double loopStartHiResMs) -> void {
    const auto elapsed =
        static_cast<float>(juce::Time::getMillisecondCounterHiRes() - loopStartHiResMs);
    lastThreadLoopMs.store(elapsed, std::memory_order_relaxed);
    const auto prevMax = lastThreadLoopMsMax.load(std::memory_order_relaxed);
    if (elapsed > prevMax)
        lastThreadLoopMsMax.store(elapsed, std::memory_order_relaxed);
}

auto ReductionTransformer::resetLoopTiming() -> void {
    lastThreadLoopMs.store(0.0f, std::memory_order_relaxed);
    lastThreadLoopMsMax.store(0.0f, std::memory_order_relaxed);
    resetReductionProfile();
}

auto ReductionTransformer::resetReductionProfile() -> void {
    loopAccum = {};
    const juce::ScopedLock lock(reductionProfileLock);
    reductionProfile = {};
}

auto ReductionTransformer::publishBusyReductionProfile(ReductionLoopStepMs step) -> void {
    const juce::ScopedLock lock(reductionProfileLock);
    reductionProfile.publishBusy(step);
}

auto ReductionTransformer::getLastReductionProfile() const -> ReductionLoopProfile {
    const juce::ScopedLock lock(reductionProfileLock);
    return reductionProfile;
}

auto ReductionTransformer::getDurationLogitSnapshot() const -> DurationLogitSnapshot {
    const juce::ScopedLock lock(durationLogitLock);
    return durationLogitSnapshot;
}

auto ReductionTransformer::publishDurationLogits(const std::vector<float> &scores,
                                                 int32_t sampledDurToken) -> void {
    using namespace DenseVocab;
    if (scores.size() < NoteOffset)
        return;

    DurationLogitSnapshot snap;
    for (size_t cs = 0; cs < DurationLogitSnapshot::kNumBins; ++cs) {
        const float v = scores[DurOffset + cs];
        const bool ok = std::isfinite(v);
        snap.valid[cs] = ok;
        snap.logits[cs] = ok ? v : 0.0f;
    }
    if (sampledDurToken >= static_cast<int32_t>(DurOffset)
        && sampledDurToken < static_cast<int32_t>(NoteOffset))
        snap.sampledCs = sampledDurToken - static_cast<int32_t>(DurOffset);

    const juce::ScopedLock lock(durationLogitLock);
    snap.sequence = durationLogitSnapshot.sequence + 1;
    durationLogitSnapshot = snap;
}
