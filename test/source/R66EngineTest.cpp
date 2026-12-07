#include <gtest/gtest.h>

#include <VirtualOrch/reduction/R66Engine.h>
#include <VirtualOrch/reduction/R66Rules.h>

#include <algorithm>
#include <set>

/**
 * Hybrid v1.5, model 2: the R66 tables and rules (the full cross-check against Python is tools/r66_rules_check.cpp
 * with overnight/r66_cpp_fixture.py), and R66::Engine's held on-onset chord against a scripted model.
 */
namespace {

using namespace R66;

TEST(R66Rules, TablesMatchR66Tok) {
    EXPECT_EQ(shapeNs().size(), 764u); // r66_tok.SHAPE_N
    EXPECT_EQ(noChord(), 55792);
    EXPECT_EQ(vocab(), 55793);
    EXPECT_TRUE(shapes().front().empty()); // () first: lone notes / unisons
    EXPECT_GE(shapeIndex({4, 7}), 0);
    EXPECT_EQ(shapeIndex({1, 2}), -1);
}

TEST(R66Rules, Seventh3) {
    const auto pcs = [](std::initializer_list<int> xs) {
        Pcs m = 0;
        for (const int x: xs)
            m = static_cast<Pcs>(m | pcBit(x));
        return m;
    };
    EXPECT_TRUE(isChord(pcs({0, 4})));        // inside a triad
    EXPECT_FALSE(isChord(pcs({0, 11})));      // a major 7th alone is no chord
    EXPECT_FALSE(isChord(pcs({0, 1})));       // nor a semitone
    EXPECT_TRUE(isChord(pcs({0, 4, 7, 10})));  // a dominant seventh is
    EXPECT_TRUE(isChord(pcs({0, 4, 10})));     // and 3 of its notes
    EXPECT_FALSE(isChord(pcs({0, 4, 7, 11}))); // R89: no maj7
    EXPECT_FALSE(isChord(pcs({0, 4, 11})));    // nor 3 notes of one
    EXPECT_FALSE(isChord(pcs({11, 2, 10})));   // B + D + B-flat (minor-major 7th)
    EXPECT_TRUE(isChord(pcs({0, 3, 6, 9})));   // diminished 7th
    EXPECT_TRUE(isChord(0));
}

TEST(R66Rules, PianoFit) {
    const auto pcs = [](std::initializer_list<int> xs) {
        Pcs m = 0;
        for (const int x: xs)
            m = static_cast<Pcs>(m | pcBit(x));
        return m;
    };
    EXPECT_TRUE(pianoFit(pcs({0, 4, 7}), pcs({0, 4})));      // P a chord: P + orchestra one chord
    EXPECT_FALSE(pianoFit(pcs({1, 5, 8}), pcs({0, 4})));     // C + E against D-flat major
    EXPECT_TRUE(pianoFit(pcs({0, 4, 7}), pcs({0, 4, 7, 2}))); // the passing D is exempt
    EXPECT_FALSE(pianoFit(pcs({0}), pcs({0, 1, 2, 3})));     // two notes would have to go
}

TEST(R66Rules, Voicing) {
    Event e;
    e.kind = Kind::Chord;
    e.p = 48;
    e.top = 67;
    e.shape = shapeIndex({4, 7});
    e.n = 3;
    EXPECT_EQ(voicing(e), (std::vector<int32_t>{48, 55, 67}));
    e.n = 1;
    e.shape = 0;
    e.top = 48;
    EXPECT_EQ(voicing(e), (std::vector<int32_t>{48}));
}

/** Logits that strongly prefer one chord: TIME 140, DUR 50, bass C3, major triad of 3, top G4; velocity level 9. */
class ChordScript : public Model {
public:
    [[nodiscard]] auto layers() const -> int32_t override { return 1; }
    [[nodiscard]] auto heads() const -> int32_t override { return 1; }
    [[nodiscard]] auto headDim() const -> int32_t override { return 1; }
    [[nodiscard]] auto vocabSize() const -> int32_t override { return vocab(); }
    auto run(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> & /*vels*/, Kv &present,
             std::vector<float> &logits, std::vector<float> &velLogits) -> bool override {
        present.rows = past.rows + static_cast<int32_t>(ids.size());
        logits.assign(static_cast<size_t>(vocab()), 0.0f);
        for (const int32_t t: {140, kDurOffset + 50, noteId(kOn, 48), shapeNId(shapeIndex({4, 7}), 3), noteId(kOn, 67)})
            logits[static_cast<size_t>(t)] = 50.0f;
        velLogits.assign(kVelLevels, 0.0f);
        velLogits[8] = 50.0f;
        ++calls;
        return true;
    }
    int calls = 0;
};

auto notesAt(const Engine::Out &o, int32_t onset) -> std::vector<Engine::Note> {
    std::vector<Engine::Note> out;
    for (const auto &n: o.notes)
        if (n.onsetCs == onset)
            out.push_back(n);
    return out;
}

TEST(R66Engine, HeldChordPlaysAtThePianoOnsetWhenItFits) {
    ChordScript model;
    Engine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0); // stream times = absolute + 50: TIME 140 is t = 90, key 75
    auto o = e.step(0);
    EXPECT_TRUE(o.notes.empty());
    o = e.step(75); // decided at its key: held, nothing sounds yet
    EXPECT_TRUE(notesAt(o, 90).empty());
    EXPECT_EQ(e.heldCount(), 1u);
    e.noteOn(100, 60, 80); // C4 + E4: the triad fits
    e.noteOn(100, 64, 80);
    o = e.step(110); // the group closes 10 cs after its first note
    const auto played = notesAt(o, 100);
    ASSERT_EQ(played.size(), 3u);
    std::set<int32_t> pitches;
    for (const auto &n: played) {
        pitches.insert(n.pitch);
        EXPECT_EQ(n.durationCs, 50);
        EXPECT_FALSE(n.fallback);
        EXPECT_EQ(n.velocity, 8 * 8 + 4); // level 9
    }
    EXPECT_EQ(pitches, (std::set<int32_t>{48, 55, 67}));
    EXPECT_EQ(e.stats().soundedHeld, 1);
    ASSERT_FALSE(e.stats().topkRank.empty());
    EXPECT_EQ(e.stats().topkRank.front(), 1);
}

TEST(R66Engine, ClashingHeldChordFallsBackToDoublingThePiano) {
    ChordScript model;
    Engine e;
    e.setModel(&model);
    e.setSeed(2);
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    // C#4 + D#4 (inside G# sus4): the candidates (C major, C unisons) all clash; C# doubled fits
    e.noteOn(100, 61, 80);
    e.noteOn(100, 63, 80);
    const auto o = e.step(110);
    const auto played = notesAt(o, 100);
    ASSERT_EQ(played.size(), 1u);
    EXPECT_EQ(played.front().pitch, 61);
    EXPECT_TRUE(played.front().fallback);
    EXPECT_EQ(e.stats().doubled, 1);
    EXPECT_EQ(e.stats().soundedHeld, 0);
}

TEST(R66Engine, APianoNoteBeforeTheKeyDiscardsTheProposal) {
    ChordScript model;
    Engine e;
    e.setModel(&model);
    e.reset(0);
    e.step(0); // the chord at t 90 (key 75) is pending
    e.noteOn(60, 72, 80);
    e.step(61);
    EXPECT_EQ(e.stats().rejects, 1);
    EXPECT_EQ(e.heldCount(), 0u);
}

TEST(R66Engine, AMirroredGroupIsFoundByItsNoteIdsAndCanBeShortened) {
    // Hybrid v1.5 (Dec 5 2026): model 1's notes at one onset are one group in model 2's context; a later same-pitch
    // merge shortens it there (only shortens)
    ChordScript model;
    Engine e;
    e.setModel(&model);
    e.reset(0);
    e.mirror(100, 50, 60, 80, false, 7);
    e.mirror(100, 50, 64, 80, false, 8);
    e.mirror(100, 50, 67, 80, false, 9);
    e.absorb(150);
    const int64_t ev = e.eventOfExternal(8);
    ASSERT_GE(ev, 0);
    EXPECT_EQ(e.eventOfExternal(9), ev);
    EXPECT_EQ(e.eventOfExternal(42), -1);
    auto ext = e.externalsOf(ev);
    std::sort(ext.begin(), ext.end());
    EXPECT_EQ(ext, (std::vector<int32_t>{7, 8, 9}));
    EXPECT_TRUE(e.shortenEventTo(ev, 120));
    EXPECT_FALSE(e.shortenEventTo(ev, 140));
    bool seen = false;
    for (const auto &x: e.contextEvents())
        if (x.id == ev) {
            seen = true;
            EXPECT_EQ(x.d, 20);
        }
    EXPECT_TRUE(seen);
}

} // namespace
