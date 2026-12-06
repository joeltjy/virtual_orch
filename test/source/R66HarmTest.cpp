#include <gtest/gtest.h>

#include <VirtualOrch/reduction/R66Harm.h>
#include <VirtualOrch/reduction/R66HarmEngine.h>

#include <algorithm>
#include <set>

/**
 * Hybrid v1.6, model 2: the harmony-first R66 tables and samplingV1 rules (R66Harm), and R66::HarmEngine's held chord
 * against a scripted model (docs/HYBRID_V16.md).
 */
namespace {

using namespace R66;

auto chordEvent(int32_t t, int32_t d, int32_t bass, const std::vector<int32_t> &intervals, int32_t n, int32_t top) -> Event {
    Event e;
    e.kind = Kind::Chord;
    e.t = t;
    e.d = d;
    e.prog = kOn;
    e.p = bass;
    e.shape = shapeIndex(intervals);
    e.n = n;
    e.top = top;
    e.v = 80;
    return e;
}

auto progsOf(const std::vector<int32_t> &ids) -> std::set<int32_t> {
    std::set<int32_t> out;
    for (const int32_t id: ids)
        out.insert(R66H::isHarmToken(id) ? -1 : (id - kNoteOffset) / 128);
    return out;
}

} // namespace

TEST(R66Harm, TheHarmonyTableIsHarmLabels) {
    const auto &h = R66H::harmonies();
    ASSERT_EQ(static_cast<int32_t>(h.size()), R66H::kHarmonies); // 13 qualities x 12 roots, duplicates dropped
    EXPECT_EQ(h[0].name, "C");
    EXPECT_EQ(h[0].pcs, static_cast<Pcs>(pcBit(0) | pcBit(4) | pcBit(7)));
    EXPECT_EQ(h[12].name, "Cm");
    int aug = 0, dim7 = 0, maj7 = 0;
    for (const auto &x: h) {
        aug += x.quality == 3 ? 1 : 0;
        dim7 += x.quality == 10 ? 1 : 0;
        maj7 += x.maj7 ? 1 : 0;
    }
    EXPECT_EQ(aug, 4);
    EXPECT_EQ(dim7, 3);
    EXPECT_EQ(maj7, 36);
    EXPECT_EQ(R66H::kVocab, 56075);
    EXPECT_EQ(R66H::harmId(kOn, R66H::kNone), 55793 + 139);
    EXPECT_EQ(R66H::harmId(kOff, 0), 55933);
    EXPECT_EQ(R66H::idHarm(55933 + 5), std::make_pair(kOff, 5));
}

TEST(R66Harm, NoMaj7HarmonyIsOfferedAndNoneIs) {
    const auto allowed = R66H::harmAllowed(0);
    EXPECT_EQ(std::count(allowed.begin(), allowed.end(), R66H::kNone), 1);
    for (const int32_t x: allowed)
        if (x != R66H::kNone)
            EXPECT_FALSE(R66H::harmonies()[static_cast<size_t>(x)].maj7) << R66H::harmName(x);
}

TEST(R66Harm, ChordsOfferHarmoniesAndOneGroupPerOnset) {
    Events none;
    const auto ids = R66H::allowedNotes(none, 100, 0, {kOn}, {}, {}, {});
    ASSERT_FALSE(ids.empty());
    EXPECT_EQ(progsOf(ids), std::set<int32_t>{-1}); // HARM tokens only
    const auto g = chordEvent(100, 50, 48, {4, 7}, 3, 67);
    const Events one{&g};
    EXPECT_TRUE(R66H::allowedNotes(one, 102, 0, {kOn}, {}, {}, {}).empty()); // --max_groups 1
}

TEST(R66Harm, ThePedalStartsOnlyOnAGroupOnsetInsideItsChord) {
    Events none;
    EXPECT_TRUE(R66H::allowedNotes(none, 100, 0, {kPed}, {}, {}, {}).empty());
    const auto g = chordEvent(100, 50, 48, {4, 7}, 3, 67); // C E G
    const Events one{&g};
    const auto ids = R66H::allowedNotes(one, 100, 0, {kPed}, {}, {}, {});
    ASSERT_FALSE(ids.empty());
    for (const int32_t id: ids) {
        const int32_t pc = ((id - kNoteOffset) % 128) % 12;
        EXPECT_TRUE(pc == 0 || pc == 4 || pc == 7) << id;
    }
}

TEST(R66Harm, TheMelodyStaysOutOfThePianosRegister) {
    Events none;
    const std::vector<R66H::PianoKey> keys{{90, INT32_MAX, 60}, {90, INT32_MAX, 64}}; // C4 E4 down
    const auto ids = R66H::allowedNotes(none, 100, 0, {kMel}, keys, {}, {});
    ASSERT_FALSE(ids.empty());
    for (const int32_t id: ids) {
        const int32_t p = (id - kNoteOffset) % 128;
        EXPECT_GE(p, 65); // above the piano's top key, in C4..C7 (no octave of room below)
        EXPECT_LE(p, 96);
        EXPECT_NE(p % 12, 1); // MELSTART: no semitone from C or E
        EXPECT_NE(p % 12, 3);
        EXPECT_NE(p % 12, 5);
        EXPECT_NE(p % 12, 11);
    }
}

TEST(R66Harm, AMirroredGroupGetsTheHarmonyThatContainsIt) {
    EXPECT_EQ(R66H::harmName(R66H::labelOf(static_cast<Pcs>(pcBit(0) | pcBit(4) | pcBit(7)), 48)), "C");
    EXPECT_EQ(R66H::harmName(R66H::labelOf(static_cast<Pcs>(pcBit(9) | pcBit(0) | pcBit(4)), 57)), "Am");
    EXPECT_EQ(R66H::labelOf(pcBit(7), 55), R66H::kNone); // one pitch class
    EXPECT_EQ(R66H::harmName(R66H::labelOf(static_cast<Pcs>(pcBit(7) | pcBit(11) | pcBit(2) | pcBit(5)), 43)), "G7");
}

TEST(R66Harm, AChordIsHarmonyFirst) {
    auto e = chordEvent(150, 50, 48, {4, 7}, 3, 67);
    e.h = 0;
    std::vector<int64_t> ids, vels;
    R66H::appendTokens(e, 50, ids, vels);
    ASSERT_EQ(ids.size(), 6u);
    EXPECT_EQ(ids[0], 100);
    EXPECT_EQ(ids[1], kDurOffset + 50);
    EXPECT_EQ(ids[2], R66H::harmId(kOn, 0));
    EXPECT_EQ(ids[3], noteId(kOn, 48));
    EXPECT_EQ(ids[4], shapeNId(shapeIndex({4, 7}), 3));
    EXPECT_EQ(ids[5], noteId(kOn, 67));
    EXPECT_EQ(vels[2], vlev(80));
    EXPECT_EQ(vels[5], vlev(80));
}

namespace {

/** Scripted harmony-first model: TIME 140, DUR 50, HARM C major, bass C3, major root x3, top G4; the masks pick. */
class HarmScript : public Model {
public:
    [[nodiscard]] auto layers() const -> int32_t override { return 1; }
    [[nodiscard]] auto heads() const -> int32_t override { return 1; }
    [[nodiscard]] auto headDim() const -> int32_t override { return 1; }
    [[nodiscard]] auto vocabSize() const -> int32_t override { return R66H::kVocab; }
    auto run(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> & /*vels*/, Kv &present,
             std::vector<float> &logits, std::vector<float> &velLogits) -> bool override {
        present.rows = past.rows + static_cast<int32_t>(ids.size());
        logits.assign(static_cast<size_t>(R66H::kVocab), 0.0f);
        for (const int32_t t: {140, kDurOffset + 50, R66H::harmId(kOn, harmony), noteId(kOn, 48),
                               shapeNId(shapeIndex({4, 7}), 3), noteId(kOn, 67)})
            logits[static_cast<size_t>(t)] = 50.0f;
        velLogits.assign(kVelLevels, 0.0f);
        velLogits[8] = 50.0f;
        return true;
    }
    int32_t harmony = 0; // C major
};

} // namespace

TEST(R66HarmEngine, AHeldChordPlaysItsTopHarmonyWhenItFitsThePiano) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0); // stream times = absolute + 50: TIME 140 is t = 90, key 75
    auto o = e.step(0);
    o = e.step(75); // decided at its key: held, with its top harmonies
    EXPECT_EQ(e.heldCount(), 1u);
    e.noteOn(100, 60, 80); // C4 + E4: C major fits
    e.noteOn(100, 64, 80);
    o = e.step(110);
    std::set<int32_t> pitches;
    for (const auto &n: o.notes)
        if (n.onsetCs == 100)
            pitches.insert(n.pitch);
    EXPECT_EQ(pitches, (std::set<int32_t>{48, 55, 67}));
    EXPECT_EQ(e.stats().soundedHeld, 1);
    for (const auto &x: e.contextEvents())
        if (x.kind == Kind::Chord && x.t == 100)
            EXPECT_EQ(x.h, 0); // the harmony is in the context
}

TEST(R66HarmEngine, NothingPlaysWhenTheTopHarmonyClashesAndTheRestAreUnderMinP) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    e.noteOn(100, 61, 80); // C# + F#: C major does not fit; every other harmony has p ~ e^-50 < 0.1
    e.noteOn(100, 66, 80);
    const auto o = e.step(110);
    for (const auto &n: o.notes)
        EXPECT_NE(n.onsetCs, 100);
    EXPECT_EQ(e.stats().soundedHeld, 0);
    EXPECT_EQ(e.stats().dropNoCandidate, 1);
    EXPECT_EQ(e.stats().doubled, 0); // --double 0
}

namespace {

/**
 * Scripted melody line (samplingV2): TIME 140 -> DUR 20 -> melody C5; then TIME 170 -> DUR 50 -> melody D5; then TIME
 * 900. With pianoBias > 0 a piano note outweighs the first melody note (p(melody) ~ 1 / (1 + e^bias)).
 */
class MelScript : public Model {
public:
    [[nodiscard]] auto layers() const -> int32_t override { return 1; }
    [[nodiscard]] auto heads() const -> int32_t override { return 1; }
    [[nodiscard]] auto headDim() const -> int32_t override { return 1; }
    [[nodiscard]] auto vocabSize() const -> int32_t override { return R66H::kVocab; }
    auto run(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> & /*vels*/, Kv &present,
             std::vector<float> &logits, std::vector<float> &velLogits) -> bool override {
        present.rows = past.rows + static_cast<int32_t>(ids.size());
        logits.assign(static_cast<size_t>(R66H::kVocab), 0.0f);
        const int64_t last = ids.empty() ? -1 : ids.back();
        const auto hi = [&](int32_t t, float x = 50.0f) { logits[static_cast<size_t>(t)] = x; };
        if (last == 140)
            hi(kDurOffset + 20);
        else if (last == 170)
            hi(kDurOffset + 50);
        else if (last == kDurOffset + 20) {
            hi(noteId(kMel, 72));
            if (pianoBias > 0)
                hi(noteId(kPiano, 50), 50.0f + pianoBias);
        } else if (last == kDurOffset + 50)
            hi(noteId(kMel, 74));
        else if (last == noteId(kMel, 72))
            hi(170);
        else if (last == noteId(kMel, 74) || last == noteId(kPiano, 50))
            hi(900);
        else
            hi(140);
        velLogits.assign(kVelLevels, 0.0f);
        velLogits[8] = 50.0f;
        return true;
    }
    float pianoBias = 0.0f;
};

auto melodyNotes(HarmEngine &e, int32_t until) -> std::vector<HarmEngine::Note> {
    std::vector<HarmEngine::Note> out;
    for (int32_t now = 0; now <= until; now += 5)
        for (const auto &n: e.step(now).notes)
            if (n.kind == Kind::Mel)
                out.push_back(n);
    return out;
}

} // namespace

TEST(R66HarmEngine, R104AStillSoundingMelodyNoteIsHeldOverToMeetTheNext) {
    MelScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0); // stream times = absolute + 50: C5 at 90 for 20 cs, D5 at 120 (a 10 cs gap)
    const auto mel = melodyNotes(e, 110);
    ASSERT_EQ(mel.size(), 2u);
    EXPECT_EQ(mel[0].pitch, 72);
    EXPECT_EQ(mel[1].pitch, 74);
    EXPECT_EQ(e.stats().melLegato, 1);
    for (const auto &x: e.contextEvents())
        if (x.kind == Kind::Mel && x.p == 72)
            EXPECT_EQ(x.d, 30); // held on until D5 starts
}

TEST(R66HarmEngine, R105ANewPhraseNeedsPMelodyAtLeastHalf) {
    MelScript model;
    model.pianoBias = 2.0f; // p(melody) ~ 0.12 at the first note's slot: a new phrase, so melody is masked
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    EXPECT_TRUE(melodyNotes(e, 110).empty());
    EXPECT_GE(e.stats().melPhrMasked, 1);
}
