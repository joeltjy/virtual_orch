#include <gtest/gtest.h>

#include <algorithm>
#include <utility>
#include <vector>

#include <VirtualOrch/MusicToken.h>
#include <VirtualOrch/orchestration-models/IodPretrained.h>

// Chord templates + vocsep (Dec 6 2026, docs/CHORD_TEMPLATES.md): a templated note that continues a vocsep voice
// plays that voice's ensemble choice; a new voice keeps the template's.

namespace virtual_orch_test {
namespace {

constexpr int32_t kStringsGm = 48, kFluteGm = 73;
constexpr int32_t kStringsLocal = 6, kFluteLocal = 7;

auto note(int32_t id, int32_t onset, int32_t pitch, int32_t voice) -> Token {
    Token t;
    t.time = onset;
    t.duration = static_cast<int32_t>(Vocab::DurOffset) + 20;
    t.note = static_cast<int32_t>(Vocab::NoteOffset) + pitch;
    t.velocity = 80;
    t.noteId = id;
    t.voiceId = voice;
    return t;
}

using Pairs = std::vector<std::pair<int32_t, int32_t>>;

TEST(TemplateVoices, AContinuingVoiceOverridesTheTemplateAndANewVoiceKeepsIt) {
    IodPretrained model; // no ONNX: the note list and the ensemble only
    model.setVocsepEnsembleEnabled(true);
    const std::vector<int32_t> instruments{kStringsLocal, kFluteLocal};
    // voice 0 has played strings three times
    for (int32_t i = 0; i < 3; ++i)
        model.recordPreOrchestrated(note(i, i * 30, 60 + i, 0), {{kStringsGm, 0}});
    // a chord: the template gives flute to voice 0's next note and to a new voice
    model.recordPreOrchestrated(note(10, 100, 64, 0), {{kFluteGm, 0}});
    model.recordPreOrchestrated(note(11, 100, 72, 5), {{kFluteGm, 0}});

    const auto continuing = model.voiceOverride(10, instruments);
    ASSERT_TRUE(continuing.has_value());
    EXPECT_EQ(*continuing, (Pairs{{kStringsLocal, 64}}));
    EXPECT_FALSE(model.voiceOverride(11, instruments).has_value()); // a new voice: the template's flute

    // the override is the note's B, so the voice carries strings on
    const auto &list = model.getInputNotes();
    const auto rec = std::find_if(list.begin(), list.end(), [](const auto &n) { return n.token.noteId == 10; });
    ASSERT_NE(rec, list.end());
    EXPECT_NE(rec->keysB, rec->keysA);
}

TEST(TemplateVoices, NothingChangesWithTheEnsembleOffOrWithoutAVoice) {
    IodPretrained model;
    model.setVocsepEnsembleEnabled(false);
    const std::vector<int32_t> instruments{kStringsLocal, kFluteLocal};
    for (int32_t i = 0; i < 3; ++i)
        model.recordPreOrchestrated(note(i, i * 30, 60 + i, 0), {{kStringsGm, 0}});
    model.recordPreOrchestrated(note(10, 100, 64, 0), {{kFluteGm, 0}});
    model.recordPreOrchestrated(note(12, 130, 65, -1), {{kFluteGm, 0}});
    EXPECT_FALSE(model.voiceOverride(10, instruments).has_value());
    model.setVocsepEnsembleEnabled(true);
    EXPECT_FALSE(model.voiceOverride(12, instruments).has_value()); // no voice
    EXPECT_FALSE(model.voiceOverride(99, instruments).has_value()); // not in the list
}

TEST(TemplateVoices, AVoiceInstrumentThatIsOffKeepsTheTemplate) {
    IodPretrained model;
    model.setVocsepEnsembleEnabled(true);
    for (int32_t i = 0; i < 3; ++i)
        model.recordPreOrchestrated(note(i, i * 30, 60 + i, 0), {{kStringsGm, 0}});
    model.recordPreOrchestrated(note(10, 100, 64, 0), {{kFluteGm, 0}});
    // strings switched off since: the voice's choice is unplayable, so the template's flute stays
    EXPECT_FALSE(model.voiceOverride(10, {kFluteLocal}).has_value());
}

} // namespace
} // namespace virtual_orch_test
