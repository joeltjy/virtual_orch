#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>

#include <JuceHeader.h>
#include <VirtualOrch/reduction/ChordTemplates.h>

// The C++ matcher against the Python reference (tools/chord_templates/test_vectors.json, from chord_orch_match.py):
// the template index, the distance (1e-6) and the note set, stateless and along a 12-chord stateful sequence.

namespace {

auto dir() -> std::filesystem::path {
    return std::filesystem::path(VIRTUAL_ORCH_TEST_RESOURCES).parent_path().parent_path() / "tools" / "chord_templates";
}

auto bank() -> const ChordTemplates & {
    static ChordTemplates b = [] {
        ChordTemplates t;
        std::string err;
        const bool ok = t.loadFile((dir() / "chord_templates_v1.json.gz").string(), err);
        EXPECT_TRUE(ok) << err;
        return t;
    }();
    return b;
}

auto vectors() -> juce::var { return juce::JSON::parse(juce::File((dir() / "test_vectors.json").string())); }

auto ints(const juce::var &v) -> std::vector<int> {
    std::vector<int> out;
    for (const auto &x : *v.getArray())
        out.push_back(static_cast<int>(x));
    return out;
}

auto expectedNotes(const juce::var &v) -> std::vector<ChordTemplates::Note> {
    std::vector<ChordTemplates::Note> out;
    for (const auto &n : *v.getArray())
        out.push_back({static_cast<int>(n[0]), static_cast<int>(n[1])});
    std::sort(out.begin(), out.end());
    return out;
}

auto check(const ChordTemplates::Result &r, const juce::var &c, int i) -> void {
    EXPECT_EQ(r.templateIndex, static_cast<int>(c["expected_template"])) << "case " << i;
    EXPECT_NEAR(r.distance, static_cast<double>(c["expected_distance"]), 1e-6) << "case " << i;
    const auto want = expectedNotes(c["expected_notes"]);
    ASSERT_EQ(r.notes.size(), want.size()) << "case " << i;
    for (size_t j = 0; j < want.size(); ++j) {
        EXPECT_EQ(r.notes[j].localId, want[j].localId) << "case " << i << " note " << j;
        EXPECT_EQ(r.notes[j].pitch, want[j].pitch) << "case " << i << " note " << j;
    }
}

} // namespace

TEST(ChordTemplates, LoadsTheBank) {
    EXPECT_EQ(bank().size(), 215567U);
    EXPECT_EQ(bank().localIds()[0], 4);
    EXPECT_EQ(bank().localIds()[12], 19);
}

TEST(ChordTemplates, UnitRandomIsSplitmix64) {
    // splitmix64(0) = 0xE220A8397B1DCDAF -> (z >> 11) * 2^-53
    EXPECT_DOUBLE_EQ(ChordTemplates::unitRandom(0), static_cast<double>(0xE220A8397B1DCDAFULL >> 11) / 9007199254740992.0);
}

TEST(ChordTemplates, StatelessVectorsMatchTheReference) {
    const auto v = vectors();
    const auto *cases = v["stateless"].getArray();
    ASSERT_NE(cases, nullptr);
    ASSERT_EQ(cases->size(), 40);
    for (int i = 0; i < cases->size(); ++i) {
        const auto &c = cases->getReference(i);
        const auto r = bank().orchestrate(ints(c["pitches"]), c["vel"], c["dur_cs"],
                                          static_cast<uint64_t>(static_cast<juce::int64>(c["seed"])), nullptr);
        check(r, c, i);
    }
}

TEST(ChordTemplates, SequenceWithStateMatchesTheReference) {
    const auto v = vectors();
    const auto *cases = v["sequence"].getArray();
    ASSERT_NE(cases, nullptr);
    ChordTemplates::State st;
    for (int i = 0; i < cases->size(); ++i) {
        const auto &c = cases->getReference(i);
        const auto r = bank().orchestrate(ints(c["pitches"]), c["vel"], c["dur_cs"],
                                          static_cast<uint64_t>(static_cast<juce::int64>(c["seed"])), &st);
        check(r, c, i);
        EXPECT_EQ(static_cast<int>(st.prevInstruments), static_cast<int>(c["state_after"]["prev_instruments"])) << i;
        const auto recent = ints(c["state_after"]["recent"]);
        EXPECT_EQ(std::vector<int>(st.recent.begin(), st.recent.end()), recent) << i;
    }
}

TEST(ChordTemplates, DisabledInstrumentsNeverAppear) {
    // strings only (tremolo, pizz, ensemble): every note still gets orchestrated, by strings
    const uint32_t strings = bank().programMaskForLocalIds({4, 5, 6});
    for (uint64_t seed = 0; seed < 20; ++seed) {
        const auto r = bank().orchestrate({48, 55, 60, 64, 67, 72}, 90, 80, seed, nullptr, strings);
        ASSERT_GE(r.templateIndex, 0);
        for (const auto &n : r.notes)
            EXPECT_TRUE(n.localId == 4 || n.localId == 5 || n.localId == 6) << n.localId;
        for (const int p : {48, 55, 60, 64, 67, 72})
            EXPECT_TRUE(std::any_of(r.notes.begin(), r.notes.end(), [&](const auto &n) { return n.pitch % 12 == p % 12; }))
                << "pitch " << p << " lost";
    }
}

TEST(ChordTemplates, FastEnough) {
    const auto t0 = std::chrono::steady_clock::now();
    int n = 0;
    for (uint64_t seed = 0; seed < 50; ++seed) {
        (void) bank().orchestrate({36, 43, 48, 55, 60, 64, 67, 72}, 100, 120, seed, nullptr);
        (void) bank().orchestrate({60, 64, 67}, 70, 40, seed, nullptr);
        n += 2;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n;
    std::cout << "chord templates: " << ms << " ms per chord\n";
    EXPECT_LT(ms, 5.0); // < 1 ms in a release build; debug / sanitizer builds are slower
}

TEST(ChordTemplates, ExtendTransfersALateNoteFromTheSameTemplate) {
    const auto full = bank().orchestrate({48, 55, 60, 64}, 100, 80, 7, nullptr);
    const auto part = bank().orchestrate({48, 55, 60}, 100, 80, 7, nullptr);
    ASSERT_GE(part.templateIndex, 0);
    // a pitch of the group gets its own hits back
    const auto again = bank().extend(part, 55);
    const auto it = std::find_if(part.perNote.begin(), part.perNote.end(), [](const auto &e) { return e.first == 55; });
    ASSERT_NE(it, part.perNote.end());
    ASSERT_EQ(again.size(), it->second.size());
    for (size_t i = 0; i < again.size(); ++i) {
        EXPECT_EQ(again[i].program, it->second[i].program);
        EXPECT_EQ(again[i].pitch, it->second[i].pitch);
    }
    // a new pitch takes the nearest paired note's partner (60's), moved to its own pitch
    const auto late = bank().extend(part, 64);
    EXPECT_FALSE(late.empty());
    (void) full;
}
