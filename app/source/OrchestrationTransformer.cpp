#include "VirtualOrch/OrchestrationTransformer.h"
#include "VirtualOrch/MelodyNotes.h"
#include "VirtualOrch/DensitySplit.h"
#include "VirtualOrch/reduction/GroupChord.h"
#include "VirtualOrch/CurrentKey.h"
#include "VirtualOrch/TemporalDensity.h"
#include "VirtualOrch/OpLog.h"
#include "VirtualOrch/AppTime.h"
#include "VirtualOrch/Sympathetic.h"
#include "VirtualOrch/PedalClear.h"
#include "VirtualOrch/SessionLog.h"

#include "VirtualOrch/InstrumentConstants.h"
#include "VirtualOrch/NoteWindow.h"

#include <algorithm>
#include <iostream>
#include <set>

namespace {

auto snapshotHasValidLogit(const InstrumentLogitSnapshot &snap) -> bool {
    return std::any_of(snap.valid.begin(), snap.valid.end(), [](bool v) { return v; });
}

} // namespace

OrchestrationTransformer::OrchestrationTransformer()
    : Thread("Orchestration Transformer") {
}

void OrchestrationTransformer::threadInit() {
}


namespace {
auto otItemId(const Token &t) -> std::string {
    if (t.note == static_cast<int32_t>(Vocab::ClearQueue))
        return "CLEAR c" + std::to_string(t.time);
    if (t.keyId >= 0)
        return OpLog::id('k', t.keyId);
    return OpLog::id('r', t.noteId);
}
auto otIds(const std::vector<Token> &tokens) -> OpLog::Strings {
    OpLog::Strings ids;
    ids.reserve(tokens.size());
    for (const auto &t: tokens)
        ids.push_back(otItemId(t));
    return ids;
}
auto modeName(OrchestrationMode m) -> const char * {
    // "Step-in" is the user-facing name of OrchestrationMode::Edit (docs/OPLOGS.txt).
    return m == OrchestrationMode::Edit ? "Step-in" : m == OrchestrationMode::Jam ? "Jam" : "Accompaniment";
}
} // namespace

auto OrchestrationTransformer::applyOneInstrumentUpdate(const InstrumentUpdate &update) -> void {
    if (! InstrumentConstants::isValidLocalInstrumentId(update.localInstrumentId))
        return;
    if (update.state != 0 && update.state != 1)
        return;

    const juce::ScopedLock lock(instrumentsLock);
    const bool isUser = update.target == InstrumentUpdateTarget::User;
    auto &instruments = isUser ? userInstruments : modelInstruments;
    auto &balance = isUser ? userBalance : modelBalance;

    if (update.state == 0) {
        instruments.erase(update.localInstrumentId);
        balance.onInstrumentRemoved(update.localInstrumentId);
    } else {
        instruments.insert(update.localInstrumentId);
        balance.onInstrumentAdded(update.localInstrumentId);
    }
}

auto OrchestrationTransformer::applyInstrumentUpdates() -> void {
    InstrumentUpdate update{};
    while (instrumentUpdates.pull(update))
        applyOneInstrumentUpdate(update);
}

auto OrchestrationTransformer::replaceInstrumentSets(std::set<int32_t> user,
                                                     std::set<int32_t> model) -> void {
    const juce::ScopedLock lock(instrumentsLock);
    userInstruments = std::move(user);
    modelInstruments = std::move(model);
}

auto OrchestrationTransformer::copyInstrumentLists() const
    -> std::pair<std::vector<int32_t>, std::vector<int32_t>> {
    std::vector<int32_t> user;
    std::vector<int32_t> model;
    {
        const juce::ScopedLock lock(instrumentsLock);
        user.assign(userInstruments.begin(), userInstruments.end());
        model.assign(modelInstruments.begin(), modelInstruments.end());
    }
    // Sympathetic cueing: only cued parts are offered to the model, so the forbid masks keep it
    // from giving notes to the rest (no-op while the gesture layer is off).
    const auto &sym = Sympathetic::state();
    return {sym.filterAllowed(user), sym.tangibleInstruments(model)};
}

auto OrchestrationTransformer::applyVoiceRestamps(std::vector<Token> &reductionBatch) -> void {
    VoiceRestamp restamp{};
    while (restampsIncoming.pull(restamp)) {
        applyVoiceRestampToTokens(reductionBatch, restamp);
        applyVoiceRestampToTokens(reductionHistory, restamp);
        holdBack.applyRestamp(restamp);
        if (orchestrationModel != nullptr)
            orchestrationModel->applyVoiceRestamp(restamp.noteId, restamp.newVoiceId);
    }
}

auto OrchestrationTransformer::stampInputVoices(std::vector<Token> &midiBatch) -> void {
    if (inputVoiceSeparation == nullptr || ! inputVoiceSeparation->isLoaded())
        return;
    for (auto &token: midiBatch) {
        if (token.note < static_cast<int32_t>(Vocab::NoteOffset) || token.note >= static_cast<int32_t>(Vocab::Rest)
            || token.voiceId >= 0)
            continue;
        if (token.noteId < 0)
            token.noteId = nextInputNoteId++;
        if (const auto length = releasedLengthOf(token.keyId))
            token.duration = *length;
        const auto restamps = inputVoiceSeparation->stampVoiceId(token, inputVocsepHistory);
        for (const auto &r: restamps) {
            if (r.historyIndex >= inputVocsepHistory.size())
                continue;
            auto &old = inputVocsepHistory[r.historyIndex];
            old.voiceId = r.newVoiceId;
            const VoiceRestamp restamp{old.noteId, r.newVoiceId};
            applyVoiceRestampToTokens(midiBatch, restamp);
            if (orchestrationModel != nullptr)
                orchestrationModel->applyVoiceRestamp(restamp.noteId, restamp.newVoiceId);
        }
        inputVocsepHistory.push_back(token);
    }
    constexpr size_t kKeep = static_cast<size_t>(VoiceSeparation::WindowNotes) * 2;
    if (inputVocsepHistory.size() > kKeep)
        inputVocsepHistory.erase(inputVocsepHistory.begin(),
                                 inputVocsepHistory.end() - static_cast<std::ptrdiff_t>(kKeep));
}

auto OrchestrationTransformer::rememberReleasedKey(const TokenUpdate &update) -> void {
    if (update.oldNote.keyId < 0)
        return;
    std::erase_if(releasedKeyLengths, [&](const auto &e) { return e.first == update.oldNote.keyId; });
    releasedKeyLengths.emplace_back(update.oldNote.keyId, update.newNote.duration);
    if (releasedKeyLengths.size() > kReleasedKeysKept)
        releasedKeyLengths.erase(releasedKeyLengths.begin());
}

auto OrchestrationTransformer::releasedLengthOf(int32_t keyId) const -> std::optional<int32_t> {
    if (keyId < 0)
        return std::nullopt;
    for (auto it = releasedKeyLengths.rbegin(); it != releasedKeyLengths.rend(); ++it)
        if (it->first == keyId)
            return it->second;
    return std::nullopt;
}

auto OrchestrationTransformer::applyTokenUpdates() -> void {
    TokenUpdate update{};
    while (updatesIncoming.pull(update)) {
        rememberReleasedKey(update); // for notes made from this key later (see pushOutputNote)
        // The stamped user notes keep their real lengths for vocsep (matched by keyId).
        for (auto &t: inputVocsepHistory)
            if (tokenMatchesUpdateSource(t, update.oldNote))
                t.duration = update.newNote.duration;
        for (auto &note: outputHistory) {
            // Orch notes store pitch-only note ids; keyboard updates embed instrument.
            // Keyboard notes match by keyId (onset / pitch / velocity may have changed).
            if (! tokenMatchesUpdateSource(note.token, update.oldNote))
                continue;
            note.token.duration = update.newNote.duration;
            if (update.oldNote.keyId < 0)
                note.token.velocity = update.newNote.velocity;
        }

        // Hybrid v1.3: a reduction note's real length (the model's OFF; it went out with a provisional one) for every
        // note the OT made from it, whatever pitch / velocity it was given (matched by the source note id), and for
        // the post-OT TD meter (a provisional 5 s tremolo would count 40 events).
        if (update.oldNote.keyId < 0 && update.oldNote.noteId >= 0) {
            int32_t meterCs = update.newNote.getRealDuration();
            for (auto &note: outputHistory) {
                if (note.sourceNoteId != update.oldNote.noteId)
                    continue;
                auto duration = update.newNote.duration;
                // released on a clash: the OFF may shorten it further, never lengthen it again
                if (const auto it = releasedOnClash.find({note.sourceNoteId, note.localInstrumentId, note.token.getPitch(), note.token.time});
                    it != releasedOnClash.end()) {
                    duration = std::min(duration, static_cast<int32_t>(Vocab::DurOffset) + it->second);
                    meterCs = std::min(meterCs, it->second);
                }
                if (note.token.duration == duration)
                    continue;
                TokenUpdate own{note.token, note.token};
                own.newNote.duration = duration;
                note.token.duration = duration;
                outputDurationUpdates.push(own);
            }
            tdMeter.setDuration(update.oldNote.noteId, meterCs);
        }

        // OT midi history is retagged as piano (15); note-off updates use reduction instr 0.
        {
            TokenUpdate midiUpdate = update;
            if (update.oldNote.note >= static_cast<int32_t>(Vocab::NoteOffset)
                && update.oldNote.note < static_cast<int32_t>(Vocab::Rest)) {
                midiUpdate.oldNote =
                    update.oldNote.withInstrument(InstrumentConstants::kKeyboardLocalInstrumentId);
                midiUpdate.newNote =
                    update.newNote.withInstrument(InstrumentConstants::kKeyboardLocalInstrumentId);
            }
            applyTokenUpdateToHistory(midiInputHistory, midiUpdate);
            applyTokenUpdateToHistory(conditioningHistory, midiUpdate);
        }

        // Playback queue also holds pitch-only orch tokens — strip instrument for match.
        TokenUpdate playbackUpdate = update;
        if (update.oldNote.note >= static_cast<int32_t>(Vocab::NoteOffset)
            && update.oldNote.note < static_cast<int32_t>(Vocab::Rest)) {
            playbackUpdate.oldNote = update.oldNote.withInstrument(0);
            playbackUpdate.newNote = update.newNote.withInstrument(0);
        }
        outputDurationUpdates.push(playbackUpdate);
    }
}

auto OrchestrationTransformer::publishDebugSnapshot(OrchestrationDebugSnapshot snapshot) -> void {
    const juce::ScopedLock lock(debugSnapshotLock);
    debugSnapshot = std::move(snapshot);
}

auto OrchestrationTransformer::getDebugSnapshot() const -> OrchestrationDebugSnapshot {
    const juce::ScopedLock lock(debugSnapshotLock);
    return debugSnapshot;
}

auto OrchestrationTransformer::getDebugSnapshotSince(int32_t cutoffCs) const
    -> OrchestrationDebugSnapshot {
    const juce::ScopedLock lock(debugSnapshotLock);
    OrchestrationDebugSnapshot trimmed;
    trimmed.midiHistory = NoteWindow::filteredTokens(debugSnapshot.midiHistory, cutoffCs);
    trimmed.midiPending = NoteWindow::filteredTokens(debugSnapshot.midiPending, cutoffCs);
    trimmed.conditioningHistory =
        NoteWindow::filteredTokens(debugSnapshot.conditioningHistory, cutoffCs);
    trimmed.conditioningPending =
        NoteWindow::filteredTokens(debugSnapshot.conditioningPending, cutoffCs);
    trimmed.reductionHistory = NoteWindow::filteredTokens(debugSnapshot.reductionHistory, cutoffCs);
    trimmed.reductionPending = NoteWindow::filteredTokens(debugSnapshot.reductionPending, cutoffCs);
    trimmed.outputHistory =
        NoteWindow::filtered(debugSnapshot.outputHistory, cutoffCs, [](const OrchestrationNote &n) {
            return std::pair<int32_t, int32_t>{n.token.time, n.token.getRealDuration()};
        });
    trimmed.userInstruments = debugSnapshot.userInstruments;
    trimmed.modelInstruments = debugSnapshot.modelInstruments;
    return trimmed;
}

auto OrchestrationTransformer::publishInstrumentLogits(InstrumentLogitSnapshot snapshot) -> void {
    const juce::ScopedLock lock(instrumentLogitLock);
    snapshot.sequence = instrumentLogitSnapshot.sequence + 1;
    instrumentLogitSnapshot = std::move(snapshot);
}

auto OrchestrationTransformer::getInstrumentLogitSnapshot() const -> InstrumentLogitSnapshot {
    const juce::ScopedLock lock(instrumentLogitLock);
    return instrumentLogitSnapshot;
}

auto OrchestrationTransformer::clearDebugSnapshot() -> void {
    const juce::ScopedLock lock(debugSnapshotLock);
    debugSnapshot = {};
}

auto OrchestrationTransformer::resetOrchProfile() -> void {
    getOutputAccum = {};
    const juce::ScopedLock lock(orchProfileLock);
    orchProfile = {};
}

auto OrchestrationTransformer::publishBusyOrchProfile(OrchLoopStepMs step) -> void {
    const juce::ScopedLock lock(orchProfileLock);
    orchProfile.publishBusy(step);
}

auto OrchestrationTransformer::getLastOrchProfile() const -> OrchLoopProfile {
    const juce::ScopedLock lock(orchProfileLock);
    return orchProfile;
}

auto OrchestrationTransformer::drainIncoming(CircularFifo<Token> &incoming) -> std::vector<Token> {
    std::vector<Token> batch;
    Token token{};
    while (incoming.pull(token))
        batch.push_back(token);
    return batch;
}

auto OrchestrationTransformer::appendToHistory(std::vector<Token> &history,
                                               const std::vector<Token> &batch) -> void {
    history.insert(history.end(), batch.begin(), batch.end());
    NoteWindow::trimToLastNotes(history);
}

auto OrchestrationTransformer::tokenWithInstrument(Token token, int32_t instrument) -> Token {
    const auto pitch = token.getPitch();
    token.note = static_cast<int32_t>(Vocab::NoteOffset + Config::MaxPitch * instrument + pitch);
    return token;
}

auto OrchestrationTransformer::sortTokensByTimeThenDuration(std::vector<Token> &tokens) -> void {
    std::ranges::sort(tokens, [](const Token &a, const Token &b) {
        if (a.time != b.time)
            return a.time < b.time;
        return a.duration < b.duration;
    });
}

auto OrchestrationTransformer::extractClearQueueTokens(std::vector<Token> &tokens)
    -> std::vector<Token> {
    std::vector<Token> clears;
    std::vector<Token> notes;
    notes.reserve(tokens.size());
    for (const auto &token: tokens) {
        if (token.note == static_cast<int32_t>(Vocab::ClearQueue))
            clears.push_back(token);
        else
            notes.push_back(token);
    }
    tokens = std::move(notes);
    return clears;
}

namespace {
/** 30 ms at Config::TimeResolution (100 cs/s → 10 ms/cs). */
constexpr int32_t kOnsetClusterTolCs = 3;

[[nodiscard]] auto isSoundingNoteToken(const Token &token) -> bool {
    return token.note >= static_cast<int32_t>(Vocab::NoteOffset)
           && token.note < static_cast<int32_t>(Vocab::Rest);
}
} // namespace

auto OrchestrationTransformer::snapNearbyOnsets(std::vector<Token> &tokens) -> void {
    std::vector<size_t> idxs;
    idxs.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (isSoundingNoteToken(tokens[i]))
            idxs.push_back(i);
    }
    if (idxs.size() < 2)
        return;

    std::ranges::sort(idxs, [&](size_t a, size_t b) {
        if (tokens[a].time != tokens[b].time)
            return tokens[a].time < tokens[b].time;
        return a < b;
    });

    size_t clusterBegin = 0;
    while (clusterBegin < idxs.size()) {
        size_t clusterEnd = clusterBegin + 1;
        while (clusterEnd < idxs.size()
               && tokens[idxs[clusterEnd]].time - tokens[idxs[clusterEnd - 1]].time
                      <= kOnsetClusterTolCs) {
            ++clusterEnd;
        }
        const size_t n = clusterEnd - clusterBegin;
        if (n >= 2) {
            int64_t sum = 0;
            for (size_t i = clusterBegin; i < clusterEnd; ++i)
                sum += tokens[idxs[i]].time;
            // Round mean to nearest 10 ms (1 cs) grid.
            const auto snapped =
                static_cast<int32_t>((sum + static_cast<int64_t>(n) / 2) / static_cast<int64_t>(n));
            for (size_t i = clusterBegin; i < clusterEnd; ++i)
                tokens[idxs[i]].time = snapped;
        }
        clusterBegin = clusterEnd;
    }
}

auto OrchestrationTransformer::getConditioningSignal(const std::vector<Token> &midiInput,
                                                     const std::vector<Token> &conditioning)
    -> ConditioningSignal {
    juce::ignoreUnused(midiInput, conditioning);
    return ConditioningSignal{};
}

auto OrchestrationTransformer::getEditOrchestrationOutput(
    const std::vector<Token> &midiInput,
    const std::vector<Token> &reductionInput,
    const std::vector<int32_t> &userInstruments,
    const std::vector<int32_t> &modelInstruments,
    const ConditioningSignal &signal)
    -> std::pair<std::vector<OrchestrationNote>, std::vector<OrchestrationNote>> {
    if (orchestrationModel == nullptr)
        return {};

    const bool applyBias = proportionBiasEnabled.get();
    const auto nowMs = AppTime::counterMs();

    std::vector<OrchestrationNote> userNotes;
    if (! userInstruments.empty()) {
        auto snappedMidi = midiInput;
        snapNearbyOnsets(snappedMidi);
        const auto userBias = userBalance.makeBiasView(applyBias, nowMs);
        InstrumentLogitSnapshot logitScratch;
        orchestrationModel->instrumentLogitSink = &logitScratch;
        orchestrationModel->octaveDeltaSink = &octaveDeltaTracker;
        orchestrationModel->currentStream = OrchestrationModel::InputStream::User;
        userNotes = orchestrationModel->getOutput(snappedMidi,
                                                  userInstruments,
                                                  signal,
                                                  &userBalance,
                                                  &userBias);
        orchestrationModel->instrumentLogitSink = nullptr;
        orchestrationModel->octaveDeltaSink = nullptr;
        if (snapshotHasValidLogit(logitScratch))
            publishInstrumentLogits(std::move(logitScratch));
    }

    std::vector<OrchestrationNote> modelNotes;
    if (! modelInstruments.empty()) {
        auto snappedReduction = reductionInput;
        snapNearbyOnsets(snappedReduction);
        const auto modelBias = modelBalance.makeBiasView(applyBias, nowMs);
        InstrumentLogitSnapshot logitScratch;
        orchestrationModel->instrumentLogitSink = &logitScratch;
        orchestrationModel->octaveDeltaSink = &octaveDeltaTracker;
        orchestrationModel->currentStream = OrchestrationModel::InputStream::Reduction;
        modelNotes = orchestrationModel->getOutput(snappedReduction,
                                                   modelInstruments,
                                                   signal,
                                                   &modelBalance,
                                                   &modelBias);
        orchestrationModel->instrumentLogitSink = nullptr;
        orchestrationModel->octaveDeltaSink = nullptr;
        // Prefer model stream for the bar chart when both run.
        if (snapshotHasValidLogit(logitScratch))
            publishInstrumentLogits(std::move(logitScratch));
    }

    return {std::move(userNotes), std::move(modelNotes)};
}

auto OrchestrationTransformer::getJamOrchestrationOutput(
    const std::vector<Token> &orchestrationInput,
    const std::vector<int32_t> &orchestrationInstruments,
    const ConditioningSignal &signal) -> std::vector<OrchestrationNote> {
    if (orchestrationModel == nullptr || orchestrationInstruments.empty())
        return {};

    const bool applyBias = proportionBiasEnabled.get();
    const auto nowMs = AppTime::counterMs();
    std::set<int32_t> userSnap;
    std::set<int32_t> modelSnap;
    {
        const juce::ScopedLock lock(instrumentsLock);
        userSnap = userInstruments;
        modelSnap = modelInstruments;
    }
    // Jam counts live on modelBalance (reduction stream); τ comes from the owning pad set.
    auto &counts = modelSnap.empty() ? userBalance : modelBalance;
    const auto jamBias = OrchestrationBalanceTracker::makeJamBiasView(userBalance,
                                                                      modelBalance,
                                                                      counts,
                                                                      userSnap,
                                                                      modelSnap,
                                                                      applyBias,
                                                                      nowMs);
    InstrumentLogitSnapshot logitScratch;
    orchestrationModel->instrumentLogitSink = &logitScratch;
    orchestrationModel->octaveDeltaSink = &octaveDeltaTracker;
    orchestrationModel->currentStream = OrchestrationModel::InputStream::Reduction;
    auto snappedInput = orchestrationInput;
    snapNearbyOnsets(snappedInput);
    auto notes = orchestrationModel->getOutput(snappedInput,
                                               orchestrationInstruments,
                                               signal,
                                               &counts,
                                               &jamBias);
    orchestrationModel->instrumentLogitSink = nullptr;
    orchestrationModel->octaveDeltaSink = nullptr;
    if (snapshotHasValidLogit(logitScratch))
        publishInstrumentLogits(std::move(logitScratch));
    return notes;
}

auto OrchestrationTransformer::setChordTemplates(std::shared_ptr<const ChordTemplates> bank) -> void {
    const juce::SpinLock::ScopedLockType lock(chordTemplatesLock);
    chordTemplates = std::move(bank);
}

auto OrchestrationTransformer::setTemplateGrouping(const TemplateGrouping &g) -> void { templateGrouping = g; }

auto OrchestrationTransformer::similarForTemplates(const Token &a, const Token &first, const TemplateGrouping &g) -> bool {
    if (std::abs(a.time - first.time) > g.onsetCs)
        return false;
    const int32_t da = a.getRealDuration(), d0 = first.getRealDuration();
    const double tol = std::max(static_cast<double>(g.durationCs), g.durationRatio * static_cast<double>(d0));
    return std::abs(da - d0) <= tol;
}

auto OrchestrationTransformer::groupForTemplates(const std::vector<Token> &notes, const TemplateGrouping &g)
    -> std::vector<std::vector<Token>> {
    std::vector<Token> sorted(notes);
    std::stable_sort(sorted.begin(), sorted.end(), [](const Token &a, const Token &b) { return a.time < b.time; });
    std::vector<std::vector<Token>> groups;
    for (const auto &t: sorted) {
        // the earliest open group it fits (onset within onsetCs of its first note, similar duration), else a new one
        std::vector<Token> *home = nullptr;
        for (auto &grp: groups)
            if (similarForTemplates(t, grp.front(), g)) {
                home = &grp;
                break;
            }
        if (home != nullptr)
            home->push_back(t);
        else
            groups.push_back({t});
    }
    return groups; // ordered by first onset (each group starts at a note no earlier than the previous group's)
}

auto OrchestrationTransformer::getJamOutputWithTemplates(const std::vector<Token> &input,
                                                         const std::vector<int32_t> &instruments,
                                                         const ConditioningSignal &signal,
                                                         const std::vector<Token> &clears)
    -> std::vector<OrchestrationNote> {
    std::shared_ptr<const ChordTemplates> bank;
    {
        const juce::SpinLock::ScopedLockType lock(chordTemplatesLock);
        bank = chordTemplates;
    }
    if (bank == nullptr || bank->empty() || ! chordTemplatesEnabled.load()) {
        recentTemplateGroups.clear();
        return getJamOrchestrationOutput(input, instruments, signal);
    }
    // a clear drops the recent groups it covers (their notes are gone downstream)
    for (const auto &c: clears)
        std::erase_if(recentTemplateGroups, [&](const TemplateGroup &grp) { return grp.first.time >= c.time; });
    std::vector<Token> sounding, other;
    for (const auto &t: input)
        (t.note >= static_cast<int32_t>(Vocab::NoteOffset) && t.note < static_cast<int32_t>(Vocab::Rest) ? sounding : other).push_back(t);
    const auto g = templateGrouping;
    std::vector<Token> modelNotes(other);
    std::vector<std::vector<Token>> templated;
    for (auto &grp: groupForTemplates(sounding, g)) {
        const bool late = std::any_of(recentTemplateGroups.begin(), recentTemplateGroups.end(),
                                      [&](const TemplateGroup &r) { return similarForTemplates(grp.front(), r.first, g); });
        if (late || static_cast<int32_t>(grp.size()) >= std::max(1, g.minNotes))
            templated.push_back(std::move(grp));
        else
            modelNotes.insert(modelNotes.end(), grp.begin(), grp.end());
    }
    if (templated.empty())
        return getJamOrchestrationOutput(modelNotes, instruments, signal);
    std::stable_sort(modelNotes.begin(), modelNotes.end(), [](const Token &a, const Token &b) { return a.time < b.time; });
    // in onset order, so the model's context keeps the music's order: the model notes before each group, the group
    std::vector<OrchestrationNote> out;
    size_t next = 0;
    for (auto &grp: templated) {
        std::vector<Token> before;
        while (next < modelNotes.size() && modelNotes[next].time < grp.front().time)
            before.push_back(modelNotes[next++]);
        if (! before.empty()) {
            auto notes = getJamOrchestrationOutput(before, instruments, signal);
            out.insert(out.end(), notes.begin(), notes.end());
        }
        auto notes = orchestrateGroup(*bank, std::move(grp), instruments);
        out.insert(out.end(), notes.begin(), notes.end());
    }
    if (next < modelNotes.size()) {
        auto notes = getJamOrchestrationOutput(std::vector<Token>(modelNotes.begin() + static_cast<std::ptrdiff_t>(next),
                                                                  modelNotes.end()),
                                               instruments, signal);
        out.insert(out.end(), notes.begin(), notes.end());
    }
    return out;
}

constexpr int32_t kTimpaniLocalId = 16; // InstrumentConstants: local 16 = GM 47

auto OrchestrationTransformer::orchestrateGroup(const ChordTemplates &bank, std::vector<Token> group,
                                                const std::vector<int32_t> &instruments)
    -> std::vector<OrchestrationNote> {
    if (group.empty() || instruments.empty())
        return {};
    std::sort(group.begin(), group.end(), [](const Token &a, const Token &b) { return a.getPitch() < b.getPitch(); });
    std::vector<int> pitches;
    int vel = 0, dur = 0;
    int32_t seedId = group.front().noteId;
    for (const auto &t: group) {
        pitches.push_back(t.getPitch());
        vel = std::max(vel, static_cast<int>(t.velocity));
        dur = std::max(dur, static_cast<int>(t.getRealDuration()));
        seedId = std::min(seedId, t.noteId);
    }
    const uint32_t allowed = bank.programMaskForLocalIds(instruments);
    // a late part of a recent group (the RT sends a chord's notes one by one; the OT may pull them in two steps):
    // that group's template, transferred to the new pitches, no new draw
    TemplateGroup *recent = nullptr;
    for (auto it = recentTemplateGroups.rbegin(); it != recentTemplateGroups.rend(); ++it)
        if (similarForTemplates(group.front(), it->first, templateGrouping)) {
            recent = &*it;
            break;
        }
    std::vector<std::pair<int, std::vector<ChordTemplates::Hit>>> perNote;
    ChordTemplates::Result res;
    if (recent != nullptr) {
        for (const int p: pitches)
            perNote.emplace_back(p, bank.extend(recent->result, p));
        recent->pitches.insert(recent->pitches.end(), pitches.begin(), pitches.end());
        res = recent->result;
    } else {
        res = bank.orchestrate(pitches, vel, dur, static_cast<uint64_t>(static_cast<int64_t>(seedId)), &chordTemplateState,
                               allowed);
        perNote = res.perNote;
        recentTemplateGroups.push_back({group.front(), pitches, res});
        while (static_cast<int32_t>(recentTemplateGroups.size()) > std::max(1, templateGrouping.recentGroups))
            recentTemplateGroups.erase(recentTemplateGroups.begin());
    }
    // 1. the template's (local id, pitch) pairs per note; every note joins the model's list with them as its choice
    std::vector<std::vector<std::pair<int32_t, int32_t>>> fromTemplate(group.size());
    for (size_t k = 0; k < group.size(); ++k) {
        const auto &t = group[k];
        const int p = t.getPitch();
        const auto entry = std::find_if(perNote.begin(), perNote.end(), [&](const auto &e) { return e.first == p; });
        std::vector<std::pair<int32_t, int32_t>> gmDelta;
        if (entry != perNote.end()) {
            for (const auto &hit: entry->second) {
                const int32_t local = bank.localIds()[static_cast<size_t>(hit.program)];
                if ((allowed & (1U << hit.program)) == 0)
                    continue; // a late note under instruments changed since the group's draw
                // the timpani only on the key's root or dominant (the OT's rule, Nov 29 2026)
                if (local == kTimpaniLocalId && ! CurrentKey::timpaniAllowed(hit.pitch))
                    continue;
                gmDelta.emplace_back(bank.gmProgram(hit.program), (hit.pitch - p) / 12);
                fromTemplate[k].emplace_back(local, hit.pitch);
            }
        }
        if (orchestrationModel != nullptr)
            orchestrationModel->recordPreOrchestrated(t, gmDelta);
    }
    // 2. a note that continues a vocsep voice plays that voice's ensemble choice instead (Dec 6 2026), once the
    //    whole chord is in the list (the outer-voice rule looks at the notes sounding with it)
    std::vector<OrchestrationNote> out;
    std::set<std::pair<int32_t, int32_t>> played; // (local id, pitch): once across the group, as the reference
    std::vector<int32_t> used;
    OpLog::Strings voiced;
    for (size_t k = 0; k < group.size(); ++k) {
        const auto &t = group[k];
        std::optional<std::vector<std::pair<int32_t, int32_t>>> voice;
        if (orchestrationModel != nullptr && templateVoices.load())
            voice = orchestrationModel->voiceOverride(t.noteId, instruments);
        if (voice.has_value())
            voiced.push_back(OpLog::id('r', t.noteId));
        for (const auto &[local, pitch]: voice.has_value() ? *voice : fromTemplate[k]) {
            if (! played.insert({local, pitch}).second)
                continue;
            OrchestrationNote n;
            n.token = t;
            n.token.note = static_cast<int32_t>(Vocab::NoteOffset) + pitch;
            n.token.chordShape = -1;
            n.token.keyId = -1;
            n.localInstrumentId = local;
            n.velocity = t.velocity;
            n.sourceNoteId = t.noteId;
            out.push_back(n);
            used.push_back(local);
        }
    }
    {
        // the balance counts see the template's instruments as the model's own choices
        std::set<int32_t> modelSnap;
        {
            const juce::ScopedLock lock(instrumentsLock);
            modelSnap = modelInstruments;
        }
        auto &counts = modelSnap.empty() ? userBalance : modelBalance;
        if (! used.empty())
            counts.recordNote(used);
    }
    if (OpLog::on()) {
        OpLog::Strings ids;
        for (const auto &t: group)
            ids.push_back(OpLog::id('r', t.noteId));
        OpLog::Ints notes;
        for (const auto &n: out) {
            notes.push_back(n.localInstrumentId);
            notes.push_back(n.token.getPitch());
        }
        OpLog::emit(OpLog::Src::Ot, "OT_TEMPLATE",
                    {{"ids", std::move(ids)}, {"onset", group.front().time},
                     {"pitches", OpLog::Ints(pitches.begin(), pitches.end())}, {"vel", vel}, {"dur", dur},
                     {"template", res.templateIndex}, {"distance", res.distance}, {"candidates", res.candidates},
                     {"allowed", static_cast<int>(allowed)}, {"notes", std::move(notes)}, {"late", recent != nullptr},
                     {"voiced", std::move(voiced)}});
    }
    return out;
}

auto OrchestrationTransformer::packSortAndPushOutput(const std::vector<OrchestrationNote> &notes)
    -> void {
    auto packed = notes;
    PedalClear::sortForOutput(packed);

    for (const auto &note: packed)
        pushOutputNote(note);
}

auto OrchestrationTransformer::pushOutputNote(const OrchestrationNote &noteIn) -> void {
    if (holdOutput && holdOutput(noteIn))
        return; // the replay delivers it later (deliverOutputNote)
    deliverOutputNote(noteIn);
}

auto OrchestrationTransformer::deliverOutputNote(const OrchestrationNote &noteIn) -> void {
    OrchestrationNote note = noteIn;
    // The key was already released: the note takes its real length, not the provisional one.
    if (const auto length = releasedLengthOf(note.token.keyId))
        note.token.duration = *length;
    if (OpLog::on()) {
        if (note.token.note == static_cast<int32_t>(Vocab::ClearQueue)) {
            OpLog::emit(OpLog::Src::Ot, "OT_CLEAR", {{"from", note.token.time}});
            OpLog::emit(OpLog::Src::Ot, "Q_PUSH", {{"queue", "ot→play"}, {"item", otItemId(note.token)}});
        } else {
            note.outputId = OpLog::nextOutputId();
            const auto o = OpLog::id('o', note.outputId);
            OpLog::emit(OpLog::Src::Ot, "OT_NOTE",
                        {{"o", o},
                         {"from", note.token.keyId >= 0 ? OpLog::id('k', note.token.keyId) : OpLog::id('r', note.sourceNoteId)},
                         {"instrument", note.localInstrumentId}, {"pitch", note.token.getPitch()}, {"vel", note.velocity},
                         {"onset", note.token.time}, {"dur", note.token.getRealDuration()}, {"voice", note.token.voiceId}});
            OpLog::emit(OpLog::Src::Ot, "Q_PUSH", {{"queue", "ot→play"}, {"item", o}});
        }
    }
    // the orchestra's TD after the OT: the model's notes only (keyId < 0), not the pianist's orchestrated keys
    if (note.token.note == static_cast<int32_t>(Vocab::ClearQueue))
        tdMeter.clearFrom(note.token.time);
    else if (note.token.keyId < 0) {
        const bool tremolo = note.localInstrumentId == OrchestraTdMeter::kTremoloLocalId;
        tdMeter.add(note.token.time, note.token.getRealDuration(), tremolo, note.sourceNoteId);
        if (! tremolo) // DensitySplit iteration 12: the per-orchestra-note tremolo share's denominator
            DensitySplit::addPlainOrchestraNote();
    }
    currentOTTime = note.token.time;
    SessionLog::add("OT", juce::String(note.token.toUnderstandableString()) + " instr "
                              + juce::String(note.localInstrumentId) + " vel "
                              + juce::String(note.velocity) + " voice "
                              + juce::String(note.token.voiceId));
    if (note.token.note != static_cast<int32_t>(Vocab::ClearQueue)) {
        ++notesSinceTremoloTick;
        if (releaseOnClash.load() && ! rtCutsClashesNow())
            releaseClashingHeldNotes(note); // before the new note goes out: its note-on follows the release
    }
    outputTokenQueue.push(note);
    outputHistory.push_back(note);
    NoteWindow::trimToLastNotes(outputHistory);
}

auto OrchestrationTransformer::releaseClashingHeldNotes(const OrchestrationNote &incoming) -> void {
    const int32_t at = incoming.token.time;
    const int32_t pitch = incoming.token.getPitch();
    std::map<int32_t, int32_t> meterCaps; // source note -> its shortest released length
    for (auto &held: outputHistory) {
        if (held.token.keyId >= 0 || held.sourceNoteId < 0 || held.token.note == static_cast<int32_t>(Vocab::ClearQueue))
            continue; // the model's notes only (not the pianist's orchestrated keys)
        if (MelodyNotes::is(held.sourceNoteId))
            continue; // a melody note is never released (Joel, Dec 6 2026)
        const int32_t start = held.token.time;
        const int32_t length = held.token.getRealDuration();
        if (start >= at || start + length <= at)
            continue; // not sounding at the new onset (same-onset notes are the new chord's own)
        const int ic = ((held.token.getPitch() - pitch) % 12 + 12) % 12;
        if (ic != 1 && ic != 11)
            continue;
        const int32_t cut = at - start;
        TokenUpdate own{held.token, held.token};
        own.newNote.duration = static_cast<int32_t>(Vocab::DurOffset) + cut;
        held.token.duration = own.newNote.duration;
        outputDurationUpdates.push(own);
        releasedOnClash[{held.sourceNoteId, held.localInstrumentId, held.token.getPitch(), start}] = cut;
        auto &m = meterCaps[held.sourceNoteId];
        m = m == 0 ? cut : std::min(m, cut);
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Ot, "OT_CLASH_RELEASE",
                        {{"o", OpLog::id('o', held.outputId)}, {"instrument", held.localInstrumentId},
                         {"pitch", held.token.getPitch()}, {"onset", start}, {"was", length}, {"dur", cut},
                         {"by_pitch", pitch}, {"by_instrument", incoming.localInstrumentId}, {"at", at}});
    }
    for (const auto &[source, cut]: meterCaps)
        tdMeter.setDuration(source, cut);
    // the caps stay bounded: drop those that ended well before this onset
    for (auto it = releasedOnClash.begin(); it != releasedOnClash.end();)
        it = std::get<3>(it->first) + it->second < at - 3000 ? releasedOnClash.erase(it) : std::next(it);
}

auto OrchestrationTransformer::clearOutputNotes() -> void {
    OrchestrationNote n{};
    while (outputTokenQueue.pull(n)) {
    }
    outputHistory.clear();
    releasedOnClash.clear();
    currentOTTime = 0;
    tdMeter.clear();
    tremoloBias.reset();
    tremoloBiasValue.store(0.0f);
    if (orchestrationModel != nullptr)
        orchestrationModel->setTremoloBias(0.0f);
}

auto OrchestrationTransformer::orchestraTd() const -> std::optional<OrchestraTdMeter::Reading> {
    const auto nowCs = clock != nullptr ? std::optional<int32_t>(static_cast<int32_t>(clock->getTime())) : std::nullopt;
    auto r = tdMeter.read(nowCs);
    if (! r.has_value() || r->events <= 0.0)
        return std::nullopt; // nothing sounding or starting in the last 3 s (paused, silent): the RT counts itself
    return r;
}

auto OrchestrationTransformer::tickTremoloBias() -> void {
    // DensitySplit (Hybrid v1.4): the RT's CD controller commands the bonus; it goes to the model at once
    const double nowMs = juce::Time::getMillisecondCounterHiRes();
    const float command = DensitySplit::tremoloCommandAt(nowMs);
    if (command >= 0.0f && command != tremoloBiasValue.load()) {
        tremoloBiasValue.store(command);
        if (orchestrationModel != nullptr)
            orchestrationModel->setTremoloBias(command);
    }
    if (lastTremoloTickMs >= 0.0 && nowMs - lastTremoloTickMs < TremoloBiasController::kTickMs)
        return;
    lastTremoloTickMs = nowMs;
    const bool running = ! paused.get() && (clock == nullptr || clock->isRunning());
    const auto reading = running ? orchestraTd() : std::nullopt;
    const int32_t target = DensitySplit::effectiveTd(TemporalDensity::get());
    const bool drew = notesSinceTremoloTick.exchange(0) > 0;
    double bonus = command;
    if (command < 0.0f) {
        bonus = tremoloBias.tick(target, reading.has_value() ? std::optional<double>(reading->td) : std::nullopt, drew);
        tremoloBiasValue.store(static_cast<float>(bonus));
        if (orchestrationModel != nullptr)
            orchestrationModel->setTremoloBias(static_cast<float>(bonus));
    }
    if (OpLog::on()) // td 0 = AUTO (no target)
        OpLog::emit(OpLog::Src::Ot, "OT_TD",
                    {{"td", target}, {"measured", reading.has_value() ? reading->td : -1.0},
                     {"events", reading.has_value() ? reading->events : 0.0},
                     {"tremolo_events", reading.has_value() ? reading->tremoloEvents : 0.0},
                     {"notes", reading.has_value() ? reading->notes : 0},
                     {"tremolo_notes", reading.has_value() ? reading->tremoloNotes : 0},
                     {"tremolo_bias", bonus}, {"commanded", command >= 0.0f}, {"drew", drew}});
}

void OrchestrationTransformer::threadRun() {
    beginSteps();
    while (! threadShouldExit())
        stepOnce();
}

auto OrchestrationTransformer::beginSteps() -> void {
    holdBack.clear();
    heldCountValue.store(0);
    midiInputHistory.clear();
    inputVocsepHistory.clear();
    releasedKeyLengths.clear();
    nextInputNoteId = kInputNoteIdBase;
    if (inputVoiceSeparation != nullptr)
        inputVoiceSeparation->reset();
    conditioningHistory.clear();
    reductionHistory.clear();
    clearMidiInputIncoming();
    clearConditioningIncoming();
    clearReductionIncoming();
    clearOutputNotes();
    clearInstrumentUpdates();
    clearUpdatesIncoming();
    clearRestampsIncoming();
    clearOutputDurationUpdates();
    clearDebugSnapshot();
    {
        const juce::ScopedLock lock(instrumentLogitLock);
        instrumentLogitSnapshot = {};
    }
    // Prefer Launchpad effective pads as source of truth. Clearing the FIFO without
    // applying would drop pad/side changes made while generation was stopped.
    clearInstrumentUpdates();
    if (rebuildInstrumentsFromPads)
        rebuildInstrumentsFromPads();
    userBalance.reset();
    modelBalance.reset();
    octaveDeltaTracker.reset();
    {
        const juce::ScopedLock lock(instrumentsLock);
        userBalance.syncActive(userInstruments);
        modelBalance.syncActive(modelInstruments);
    }
    resetOrchProfile();
    chordTemplateState.reset();
    recentTemplateGroups.clear();
    if (orchestrationModel != nullptr) {
        orchestrationModel->resetState();
        orchestrationModel->getOutputTimings = &getOutputAccum;
    }
}

auto OrchestrationTransformer::stepOnce() -> void {
    const double loopStartMs = juce::Time::getMillisecondCounterHiRes();
    OrchLoopStepMs step{};
    getOutputAccum = {};

    applyInstrumentUpdates();
    tickTremoloBias();

    std::vector<Token> midiUpdate;
    std::vector<Token> conditioningUpdate;
    std::vector<Token> reductionUpdate;
    {
        const ScopedMs drainMs(&step.drain);
        midiUpdate = drainIncoming(midiInputIncoming);
        conditioningUpdate = drainIncoming(conditioningIncoming);
        reductionUpdate = drainIncoming(reductionIncoming);
        // Hybrid v1.4: a chord token (a group not decoded in the RT) becomes its notes here (GroupChord::expand)
        reductionUpdate = GroupChord::expandAll(reductionUpdate);
    }
    applyVoiceRestamps(reductionUpdate);
    const bool logging = OpLog::on();
    if (logging) {
        for (const auto &t: midiUpdate)
            OpLog::emit(OpLog::Src::Ot, "Q_POP", {{"queue", "input→ot"}, {"item", otItemId(t)}});
        for (const auto &t: reductionUpdate)
            OpLog::emit(OpLog::Src::Ot, "Q_POP", {{"queue", "rt→ot"}, {"item", otItemId(t)}});
    }
    const auto heldBefore = logging ? otIds(holdBack.notes()) : OpLog::Strings{};
    // Reduction notes wait here (un-orchestrated) until their onset is within the hold-back
    // window; clears erase what they cover, in arrival order. Only the released notes reach
    // the model, with the instrument list that is current now.
    std::vector<Token> reductionForModel;
    {
        holdBack.accept(reductionUpdate);
        const int32_t nowCs = clock != nullptr ? static_cast<int32_t>(clock->getTime()) : -1;
        if (paused.get()) {
            // Paused: nothing is released, and notes that are already past are dropped.
            if (nowCs >= 0)
                holdBack.dropPast(nowCs);
            else
                holdBack.clear();
        } else {
            reductionForModel = holdBack.release(nowCs, holdBackWindowCs.load());
        }
        heldCountValue.store(holdBack.size());
        if (logging) {
            // hold-back diff: what arrived, what was released, what was dropped (and why)
            std::set<std::string> released;
            for (const auto &t: reductionForModel)
                released.insert(otItemId(t));
            const auto heldAfter = otIds(holdBack.notes());
            const std::set<std::string> after(heldAfter.begin(), heldAfter.end());
            std::set<std::string> before(heldBefore.begin(), heldBefore.end());
            std::string lastClear;
            OpLog::Strings droppedByClear, droppedPaused;
            for (const auto &t: reductionUpdate) {
                if (t.note == static_cast<int32_t>(Vocab::ClearQueue)) {
                    lastClear = otItemId(t);
                    continue;
                }
                const auto id = otItemId(t);
                if (! after.count(id) && ! released.count(id) && ! paused.get())
                    droppedByClear.push_back(id); // arrived and was cleared in the same batch
                OpLog::emit(OpLog::Src::Ot, "OT_HOLD", {{"id", id}, {"onset", t.time}});
                before.insert(id);
            }
            for (const auto &id: heldBefore)
                if (! after.count(id) && ! released.count(id))
                    (paused.get() ? droppedPaused : droppedByClear).push_back(id);
            if (! droppedByClear.empty())
                OpLog::emit(OpLog::Src::Ot, "OT_DROP", {{"ids", std::move(droppedByClear)}, {"reason", lastClear.empty() ? std::string("cleared") : lastClear}});
            if (! droppedPaused.empty())
                OpLog::emit(OpLog::Src::Ot, "OT_DROP", {{"ids", std::move(droppedPaused)}, {"reason", "paused, past"}});
            if (! reductionForModel.empty())
                OpLog::emit(OpLog::Src::Ot, "OT_RELEASE", {{"ids", otIds(reductionForModel)}, {"window_cs", holdBackWindowCs.load()}});
        }
    }
    step.midiIn = static_cast<int>(midiUpdate.size());
    step.reductionIn = static_cast<int>(reductionUpdate.size());

    {
        const ScopedMs snapMs(&step.snap);
        OrchestrationDebugSnapshot snapshot;
        snapshot.midiHistory = midiInputHistory;
        snapshot.midiPending = midiUpdate;
        snapshot.conditioningHistory = conditioningHistory;
        snapshot.conditioningPending = conditioningUpdate;
        snapshot.reductionHistory = reductionHistory;
        snapshot.reductionPending = reductionUpdate;
        snapshot.outputHistory = outputHistory;
        {
            const juce::ScopedLock lock(instrumentsLock);
            snapshot.userInstruments = userInstruments;
            snapshot.modelInstruments = modelInstruments;
        }
        publishDebugSnapshot(std::move(snapshot));
    }

    std::vector<Token> clearFromMidi;
    std::vector<Token> clearFromReduction;
    OrchestrationTransformer::ConditioningSignal signal{};
    {
        const ScopedMs histMs(&step.hist);
        clearFromMidi = extractClearQueueTokens(midiUpdate);
        clearFromReduction = extractClearQueueTokens(reductionUpdate);
        signal = getConditioningSignal(midiUpdate, conditioningUpdate);
        appendToHistory(midiInputHistory, midiUpdate);
        appendToHistory(conditioningHistory, conditioningUpdate);
        appendToHistory(reductionHistory, reductionUpdate);
    }

    std::vector<OrchestrationNote> toOutput;
    if (! paused.get()) {
        const auto [userInstrumentList, modelInstrumentList] = copyInstrumentLists();
        newInstrumentDoubling.onInstrumentSets({userInstrumentList.begin(), userInstrumentList.end()},
                                               {modelInstrumentList.begin(), modelInstrumentList.end()},
                                               AppTime::hiResMs());

        const auto mode = getMode();
        if (logging && (! midiUpdate.empty() || ! reductionForModel.empty())) {
            const auto userList = OpLog::Ints(userInstrumentList.begin(), userInstrumentList.end());
            const auto modelList = OpLog::Ints(modelInstrumentList.begin(), modelInstrumentList.end());
            OpLog::emit(OpLog::Src::Ot, "OT_CALL",
                        {{"mode", modeName(mode)},
                         {"user_inputs", mode == OrchestrationMode::Edit ? otIds(midiUpdate) : OpLog::Strings{}},
                         {"reduction_inputs", otIds(reductionForModel)},
                         {"user_instruments", userList}, {"model_instruments", modelList}});
        }
        if (mode == OrchestrationMode::Edit) {
            const ScopedMs modelMs(&step.model);
            stampInputVoices(midiUpdate); // the user's notes through vocsep too
            auto [userNotes, modelNotes] = getEditOrchestrationOutput(
                midiUpdate, reductionForModel, userInstrumentList, modelInstrumentList, signal);
            toOutput.reserve(userNotes.size() + modelNotes.size() + clearFromMidi.size()
                             + clearFromReduction.size());
            toOutput.insert(toOutput.end(), userNotes.begin(), userNotes.end());
            toOutput.insert(toOutput.end(), modelNotes.begin(), modelNotes.end());
        } else if (isJamLike(mode)) {
            const ScopedMs modelMs(&step.model);
            // Jam: the reduction plays the model instruments only (the user instruments are
            // for the user's own notes, in Edit). Accompaniment keeps both.
            std::set<int32_t> instrumentUnion(modelInstrumentList.begin(), modelInstrumentList.end());
            if (mode != OrchestrationMode::Jam)
                instrumentUnion.insert(userInstrumentList.begin(), userInstrumentList.end());
            const std::vector<int32_t> orchestrationInstruments(instrumentUnion.begin(),
                                                                instrumentUnion.end());
            toOutput = getJamOutputWithTemplates(reductionForModel, orchestrationInstruments, signal,
                                                 clearFromReduction);
            toOutput.reserve(toOutput.size() + clearFromMidi.size() + clearFromReduction.size());
        } else {
            juce::Logger::writeToLog("Invalid orchestration mode");
            step.total = static_cast<float>(
                juce::Time::getMillisecondCounterHiRes() - loopStartMs);
            lastThreadLoopMs.store(step.total, std::memory_order_relaxed);
            return;
        }
    } else {
        toOutput.reserve(clearFromMidi.size() + clearFromReduction.size());
    }

    step.prep = getOutputAccum.prep;
    step.onnx = getOutputAccum.onnx;
    step.logits = getOutputAccum.logits;
    step.mask = getOutputAccum.mask;
    step.sample = getOutputAccum.sample;
    step.decode = getOutputAccum.decode;
    step.getOutputCalls = getOutputAccum.getOutputCalls;
    step.contextTokens = getOutputAccum.contextTokens;

    {
        const ScopedMs packMs(&step.pack);
        // a newly enabled instrument / group with nothing of its own yet: one of it doubles the closest line (up to 4 s)
        if (const auto watched = newInstrumentDoubling.watchedInstrument()) {
            const int added = newInstrumentDoubling.process(toOutput, AppTime::hiResMs());
            if (added > 0)
                SessionLog::add("OT", "new instrument " + juce::String(*watched) + ": " + juce::String(added)
                                          + " doubled note(s)");
        }
        if (const auto why = newInstrumentDoubling.takeStop(); why != NewInstrumentDoubling::Stop::None)
            SessionLog::add("OT", juce::String("new instrument doubling ended: ")
                                      + (why == NewInstrumentDoubling::Stop::OwnNotes ? "it (or one of its group) has notes of its own"
                                                                                     : "4 s passed"));
        // Bypass orch model: ClearQueue must reach OutputPlayback as-is.
        for (const auto &token: clearFromMidi)
            toOutput.push_back(OrchestrationNote{
                .token = token,
                .velocity = 0,
                .localInstrumentId = InstrumentConstants::kReductionPlaybackLocalId});
        for (const auto &token: clearFromReduction)
            toOutput.push_back(OrchestrationNote{
                .token = token,
                .velocity = 0,
                .localInstrumentId = InstrumentConstants::kReductionPlaybackLocalId});

        packSortAndPushOutput(toOutput);
    }

    // After notes are queued so OutputPlayback cannot drain a duration update
    // before the matching note exists (same-loop note-on + note-off race).
    {
        const ScopedMs updMs(&step.upd);
        applyTokenUpdates();
    }

    step.total =
        static_cast<float>(juce::Time::getMillisecondCounterHiRes() - loopStartMs);
    lastThreadLoopMs.store(step.total, std::memory_order_relaxed);

    if (logging) {
        const double t = AppTime::hiResMs();
        if (OpLog::checkpointDue(OpLog::Src::Ot, t)) {
            OpLog::markCheckpoint(OpLog::Src::Ot, t);
            const auto [userList, modelList] = copyInstrumentLists();
            OpLog::Obj ot;
            ot.add("holdback", otIds(holdBack.notes())).add("paused", paused.get())
                .add("mode", std::string(modeName(getMode())))
                .add("user_instruments", OpLog::Ints(userList.begin(), userList.end()))
                .add("model_instruments", OpLog::Ints(modelList.begin(), modelList.end()));
            OpLog::emit(OpLog::Src::State, "CHECKPOINT", {{"part", "ot"}, {"ot", ot.raw()}});
        }
    }

    const bool busy = step.midiIn > 0 || step.reductionIn > 0 || step.getOutputCalls > 0
                      || ! conditioningUpdate.empty();
    if (busy)
        publishBusyOrchProfile(step);
}

void OrchestrationTransformer::threadStop() {
}
