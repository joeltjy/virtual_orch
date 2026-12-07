#include "VirtualOrch/orchestration-models/OrchestrationModel.h"

#include "VirtualOrch/orchestration-models/VocsepEnsemble.h"

namespace {

[[nodiscard]] auto isSoundingNote(const Token &token) -> bool {
    return token.note >= static_cast<int32_t>(Vocab::NoteOffset)
           && token.note < static_cast<int32_t>(Vocab::Rest);
}

} // namespace

auto OrchestrationModel::soundingNotes(const std::vector<Token> &tokens) -> std::vector<Token> {
    std::vector<Token> out;
    out.reserve(tokens.size());
    for (const auto &token: tokens) {
        if (isSoundingNote(token))
            out.push_back(token);
    }
    return out;
}

auto OrchestrationModel::recordIncoming(const std::vector<Token> &incoming,
                                        int32_t gapClearCs,
                                        bool *cleared) -> size_t {
    size_t newBegin = inputNotes.size();
    for (const auto &token: incoming) {
        if (! isSoundingNote(token))
            continue;
        if (gapClearCs > 0 && ! inputNotes.empty()
            && token.time - inputNotes.back().token.time > gapClearCs) {
            inputNotes.clear();
            if (cleared != nullptr)
                *cleared = true;
        }
        if (inputNotes.empty())
            newBegin = 0;
        InputNote record;
        record.token = token;
        record.stream = currentStream;
        inputNotes.push_back(std::move(record));
    }

    if (inputNotes.size() > kInputNoteCap) {
        const size_t drop = inputNotes.size() - kInputNoteCap;
        inputNotes.erase(inputNotes.begin(), inputNotes.begin() + static_cast<std::ptrdiff_t>(drop));
        newBegin = newBegin >= drop ? newBegin - drop : 0;
    }
    return newBegin;
}

auto OrchestrationModel::recordWithResult(const Token &token, std::vector<int32_t> keys, std::vector<int32_t> data,
                                          int32_t gapClearCs) -> void {
    const auto stream = currentStream;
    currentStream = InputStream::Reduction;
    recordIncoming({token}, gapClearCs);
    currentStream = stream;
    if (inputNotes.empty() || inputNotes.back().token.noteId != token.noteId)
        return; // not a sounding note
    auto &rec = inputNotes.back();
    if (keys.empty() && data.empty())
        return;
    rec.keysA = keys;
    rec.keysB = std::move(keys);
    rec.dataA = data;
    rec.dataB = std::move(data);
    rec.hasResult = true;
}

auto OrchestrationModel::continuingVoiceNote(int32_t noteId) const -> std::optional<size_t> {
    if (! ensembleEnabled.load() || noteId < 0)
        return std::nullopt;
    for (size_t i = inputNotes.size(); i-- > 0;) {
        const auto &cur = inputNotes[i];
        if (cur.token.noteId != noteId)
            continue;
        if (! cur.hasResult || cur.token.voiceId < 0)
            return std::nullopt;
        for (size_t j = i; j-- > 0;) {
            const auto &prev = inputNotes[j];
            if (prev.hasResult && prev.token.voiceId == cur.token.voiceId && prev.stream == cur.stream)
                return i;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

auto OrchestrationModel::ensembleKeysB(size_t idx) const -> std::vector<int32_t> {
    return VocsepEnsemble::computeKeysB(inputNotes, idx, ensembleAddP.load(), ensembleRemoveP.load());
}

auto OrchestrationModel::applyVoiceRestamp(int32_t noteId, int32_t newVoiceId) -> void {
    if (noteId < 0)
        return;
    for (auto it = inputNotes.rbegin(); it != inputNotes.rend(); ++it) {
        if (it->token.noteId == noteId) {
            it->token.voiceId = newVoiceId;
            return;
        }
    }
}
