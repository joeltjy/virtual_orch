#include <gtest/gtest.h>

#include <VirtualOrch/MelodyNotes.h>
#include <VirtualOrch/OrchestrationTransformer.h>

namespace virtual_orch_test {

namespace {

auto modelNote(int32_t onset, int32_t pitch, int32_t durCs, int32_t sourceNoteId) -> OrchestrationNote {
    OrchestrationNote n;
    n.token = Token{onset, static_cast<int32_t>(Vocab::DurOffset) + durCs, static_cast<int32_t>(Vocab::NoteOffset) + pitch, 80};
    n.velocity = 80;
    n.localInstrumentId = 6;
    n.sourceNoteId = sourceNoteId;
    return n;
}

} // namespace

// Dec 6 2026: a new orchestra note a semitone from a held one releases the held one, unless it is melody.
TEST(MelodyClashRelease, AHeldMelodyNoteIsNotReleasedButAccompanimentIs) {
    MelodyNotes::clear();
    const bool was = OrchestrationTransformer::releaseOnClash.load();
    OrchestrationTransformer::releaseOnClash.store(true);
    OrchestrationTransformer ot;
    MelodyNotes::mark(900001);
    ot.deliverOutputNote(modelNote(100, 72, 200, 900001)); // melody C5, 100..300
    ot.deliverOutputNote(modelNote(100, 60, 200, 900002)); // accompaniment C4, 100..300
    ot.deliverOutputNote(modelNote(150, 61, 50, 900003));  // C#4 at 150: a semitone from both (ic 1 / 11)
    std::vector<TokenUpdate> cuts;
    TokenUpdate u;
    while (ot.outputDurationUpdates.pull(u))
        cuts.push_back(u);
    ASSERT_EQ(cuts.size(), 1u);
    EXPECT_EQ(cuts[0].newNote.getPitch(), 60); // only the accompaniment
    EXPECT_EQ(cuts[0].newNote.getRealDuration(), 50);
    OrchestrationTransformer::releaseOnClash.store(was);
    MelodyNotes::clear();
}

TEST(MelodyClashRelease, TheRegistryForgetsTheOldestIds) {
    MelodyNotes::clear();
    for (int32_t i = 0; i < static_cast<int32_t>(MelodyNotes::kKeep) + 10; ++i)
        MelodyNotes::mark(i);
    EXPECT_FALSE(MelodyNotes::is(0));
    EXPECT_TRUE(MelodyNotes::is(static_cast<int32_t>(MelodyNotes::kKeep) + 9));
    EXPECT_FALSE(MelodyNotes::is(-1));
    MelodyNotes::clear();
}

} // namespace virtual_orch_test
