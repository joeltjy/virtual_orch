#include <gtest/gtest.h>

#include <VirtualOrch/reduction/HybridGroupReductionTransformer.h>
#include <VirtualOrch/reduction/R66Harm.h>
#include <VirtualOrch/reduction/R66HarmEngine.h>

#include <algorithm>
#include <map>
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

// A key still held from before counts as piano (Dec 6 2026): E4 struck alone fits C major, but with B3 held the
// orchestra's C major would make Cmaj7 (as B + F# over a held D#3 + A#3 made Bmaj7 live).
TEST(R66HarmEngine, AKeyStillHeldCountsWhenAHeldChordIsMatched) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    e.noteOn(20, 59, 80); // B3, still down (no note-off)
    e.noteOn(100, 64, 80); // E4 struck at the held chord's onset
    const auto o = e.step(110);
    for (const auto &n: o.notes)
        EXPECT_NE(n.onsetCs, 100) << n.pitch;
    EXPECT_EQ(e.stats().soundedHeld, 0);
}

TEST(R66Harm, AnOffOnsetGroupFitsTheKeysHeld) {
    const Events none;
    const auto offHarms = [&](const std::vector<R66H::PianoKey> &keys) {
        std::set<int32_t> hs;
        for (const int32_t id: R66H::allowedNotes(none, 200, 0, {kOff}, keys, {}, {}))
            if (R66H::isHarmToken(id))
                hs.insert(id);
        return hs;
    };
    const auto cMajor = R66H::harmId(kOff, 0);
    EXPECT_EQ(offHarms({}).count(cMajor), 1u);
    // D#m held (D#3, A#3, F#4): B major (B D# F# + A# = Bmaj7) is out, D#m itself stays
    const std::vector<R66H::PianoKey> dsm{{100, INT32_MAX, 51}, {100, INT32_MAX, 58}, {150, INT32_MAX, 66}};
    int32_t bMajor = -1, dsMinor = -1;
    for (int32_t i = 0; i < R66H::kHarmonies; ++i) {
        if (R66H::harmPcs(i) == static_cast<Pcs>(pcBit(11) | pcBit(3) | pcBit(6)))
            bMajor = i;
        if (R66H::harmPcs(i) == static_cast<Pcs>(pcBit(3) | pcBit(6) | pcBit(10)))
            dsMinor = i;
    }
    ASSERT_GE(bMajor, 0);
    ASSERT_GE(dsMinor, 0);
    const auto held = offHarms(dsm);
    EXPECT_EQ(held.count(R66H::harmId(kOff, bMajor)), 0u);
    EXPECT_EQ(held.count(R66H::harmId(kOff, dsMinor)), 1u);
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

namespace {
/** C5 drawn 2 s long (stream TIME 140 = 90 cs), then D5 at stream TIME 170 (120 cs): 30 cs into the C5. */
class CutScript : public Model {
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
        const auto hi = [&](int32_t t) { logits[static_cast<size_t>(t)] = 50.0f; };
        if (last == 140)
            hi(kDurOffset + 200);
        else if (last == kDurOffset + 200)
            hi(noteId(kMel, 72));
        else if (last == noteId(kMel, 72))
            hi(170);
        else if (last == 170)
            hi(kDurOffset + 50);
        else if (last == kDurOffset + 50)
            hi(noteId(kMel, 74));
        else if (last == noteId(kMel, 74))
            hi(900);
        else
            hi(140);
        velLogits.assign(kVelLevels, 0.0f);
        velLogits[8] = 50.0f;
        return true;
    }
};
} // namespace

// Dec 6 2026 (Joel): a new melody note may start once the sounding one has played kMelCutMin (25 cs), and cuts it there;
// the cut note's tokens keep the length the model wrote (no re-encoding), only what plays changes
TEST(R66HarmEngine, ANewMelodyNoteCutsTheSoundingOneAndTheContextKeepsItsLength) {
    CutScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    std::vector<HarmEngine::Note> mel;
    std::vector<HarmEngine::Update> ups;
    for (int32_t now = 0; now <= 200; now += 5) {
        const auto o = e.step(now);
        for (const auto &n: o.notes)
            if (n.kind == Kind::Mel)
                mel.push_back(n);
        ups.insert(ups.end(), o.updates.begin(), o.updates.end());
    }
    ASSERT_EQ(mel.size(), 2u);
    EXPECT_EQ(mel[0].pitch, 72);
    EXPECT_EQ(mel[0].durationCs, 200);
    EXPECT_EQ(mel[1].pitch, 74);
    EXPECT_EQ(mel[1].onsetCs, 120);
    EXPECT_EQ(e.stats().melCut, 1);
    ASSERT_EQ(ups.size(), 1u);
    EXPECT_EQ(ups[0].durationCs, 30); // C5 ends where D5 starts
    EXPECT_TRUE(ups[0].keepContext);
    for (const auto &x: e.contextEvents())
        if (x.kind == Kind::Mel && x.p == 72) {
            EXPECT_EQ(x.d, 30);
            EXPECT_EQ(x.ctxD, 200); // the tokens keep 200
        }
}

TEST(R66HarmEngine, WithoutTheCutTheNextMelodyNoteWaitsForTheSoundingOne) {
    CutScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.setMelodyCutMin(-1); // samplingV2
    e.reset(0);
    for (const auto &n: melodyNotes(e, 200))
        EXPECT_NE(n.pitch, 74) << "masked while the C5 sounds";
    EXPECT_EQ(e.stats().melCut, 0);
}

TEST(R66Harm, AMelodyNoteMayStartOnceTheSoundingOneHasPlayedTheMinimum) {
    Event a;
    a.kind = Kind::Mel;
    a.prog = kMel;
    a.t = 100;
    a.d = 200;
    a.p = 72;
    const Events ev{&a};
    const auto hasMel = [](const std::vector<int32_t> &ids) {
        return std::any_of(ids.begin(), ids.end(), [](int32_t id) { return id >= noteId(kMel, 0) && id < noteId(kMel, 128); });
    };
    EXPECT_FALSE(hasMel(R66H::allowedNotes(ev, 124, 0, {kMel}, {}, {}, {}, R66H::kMelCutMin))) << "24 cs in: too soon";
    EXPECT_TRUE(hasMel(R66H::allowedNotes(ev, 125, 0, {kMel}, {}, {}, {}, R66H::kMelCutMin))) << "25 cs in";
    EXPECT_FALSE(hasMel(R66H::allowedNotes(ev, 125, 0, {kMel}, {}, {}, {}))) << "samplingV2: until it ends";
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

TEST(R66HarmEngine, R105sThresholdIsASetting) {
    MelScript model;
    model.pianoBias = 2.0f; // p(melody) ~ 0.12: masked at 0.5 (the test above); at 0 the rule is off
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.setMelPhrase(0.0);
    e.reset(0);
    melodyNotes(e, 110);
    EXPECT_EQ(e.stats().melPhrMasked, 0);
    EXPECT_DOUBLE_EQ(e.melPhrase(), 0.0);
}

// Piano onset groups (Dec 6 2026): a group closes 30 ms after its last note arrives; its notes join the context
// together, at the first note's onset.
TEST(R66HarmEngine, AnOnsetGroupClosesThirtyMsAfterItsLastNoteAndSitsAtOneOnset) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    double wall = 0;
    e.msClock = [&] { return wall; };
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    // a rolled chord: C4 at 100, E4 25 ms later, G4 25 ms after that (onsets 100, 102, 105): gaps over 15 ms, one group
    wall = 1000;
    e.noteOn(100, 60, 80);
    auto o = e.step(100);
    EXPECT_EQ(e.stats().soundedHeld, 0); // the group is open
    wall = 1025;
    e.noteOn(102, 64, 80);
    o = e.step(102);
    wall = 1050;
    e.noteOn(105, 67, 80);
    o = e.step(105);
    wall = 1079; // 29 ms after the last note: still open
    o = e.step(107);
    EXPECT_EQ(e.stats().soundedHeld, 0);
    bool chordBefore = false;
    for (const auto &x: e.contextEvents())
        chordBefore = chordBefore || (x.kind == Kind::Piano && x.t >= 100);
    EXPECT_FALSE(chordBefore); // nothing of the open group in the context yet
    wall = 1080; // 30 ms after the last note: closed and resolved
    o = e.step(108);
    EXPECT_EQ(e.stats().soundedHeld, 1);
    std::set<int32_t> onsets, pitches;
    for (const auto &x: e.contextEvents())
        if (x.kind == Kind::Piano) {
            onsets.insert(x.t);
            pitches.insert(x.p);
        }
    EXPECT_EQ(onsets, (std::set<int32_t>{100})); // all three at the first note's onset
    EXPECT_EQ(pitches, (std::set<int32_t>{60, 64, 67}));
}

TEST(R66HarmEngine, ANoteAfterTheQuietWindowStartsANewGroup) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    double wall = 0;
    e.msClock = [&] { return wall; };
    e.reset(0);
    wall = 1000;
    e.noteOn(100, 60, 80);
    wall = 1040; // 40 ms later: a new onset
    e.noteOn(104, 64, 80);
    e.absorb(104);
    wall = 1080;
    e.absorb(108);
    std::map<int32_t, int> perOnset;
    for (const auto &x: e.contextEvents())
        if (x.kind == Kind::Piano)
            ++perOnset[x.t];
    EXPECT_EQ(perOnset, (std::map<int32_t, int>{{100, 1}, {104, 1}}));
}

namespace {

/** HarmScript that remembers its tokens (one float per cache row): after a chord's top note, TIME (the same onset) and
 *  DUR, its next note is the melody G5. */
class OnsetMelScript : public Model {
public:
    [[nodiscard]] auto layers() const -> int32_t override { return 1; }
    [[nodiscard]] auto heads() const -> int32_t override { return 1; }
    [[nodiscard]] auto headDim() const -> int32_t override { return 1; }
    [[nodiscard]] auto vocabSize() const -> int32_t override { return R66H::kVocab; }
    auto run(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> & /*vels*/, Kv &present,
             std::vector<float> &logits, std::vector<float> &velLogits) -> bool override {
        present.key = past.key;
        for (const auto id: ids)
            present.key.push_back(static_cast<float>(id));
        present.value = present.key;
        present.rows = static_cast<int32_t>(present.key.size());
        const auto &h = present.key;
        const auto n = h.size();
        logits.assign(static_cast<size_t>(R66H::kVocab), 0.0f);
        if (n >= 3 && h[n - 3] == static_cast<float>(noteId(kOn, 67)) && h[n - 2] == 140.0f
            && h[n - 1] == static_cast<float>(kDurOffset + 50)) {
            logits[static_cast<size_t>(noteId(kMel, 79))] = 50.0f;
        } else {
            for (const int32_t t: {140, kDurOffset + 50, R66H::harmId(kOn, 0), noteId(kOn, 48),
                                   shapeNId(shapeIndex({4, 7}), 3), noteId(kOn, 67)})
                logits[static_cast<size_t>(t)] = 50.0f;
        }
        velLogits.assign(kVelLevels, 0.0f);
        velLogits[8] = 50.0f;
        return true;
    }
};

} // namespace

// Dec 6 2026: each held chord candidate is decoded on to its melody at the same onset (batched, before the piano
// comes); the matched candidate's melody goes out with its chord, in the same step.
TEST(R66HarmEngine, AMatchedChordPlaysItsPrecomputedMelodyInTheSameStep) {
    OnsetMelScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    e.noteOn(100, 60, 80);
    e.noteOn(100, 64, 80);
    const auto o = e.step(110);
    std::set<int32_t> chord, melody;
    for (const auto &n: o.notes)
        if (n.onsetCs == 100)
            (n.kind == Kind::Mel ? melody : chord).insert(n.pitch);
    EXPECT_EQ(chord, (std::set<int32_t>{48, 55, 67}));
    EXPECT_EQ(melody, (std::set<int32_t>{79}));
    EXPECT_EQ(e.stats().melPre, 1);
    EXPECT_EQ(e.stats().soundedHeld, 1);
}

TEST(R66HarmEngine, APrecomputedMelodyASemitoneFromThePianoIsRefused) {
    OnsetMelScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    e.noteOn(100, 60, 80);
    e.noteOn(100, 64, 80);
    e.noteOn(100, 78, 80); // F#5: G5 a semitone above it
    const auto o = e.step(110);
    for (const auto &n: o.notes)
        EXPECT_FALSE(n.kind == Kind::Mel && n.pitch == 79);
}

// Joel, Dec 6 2026: an on-onset chord is proposed as [TIME][DUR] + its HARM slot; its top 8 branches are drawn at its
// key (t - 15 cs), so they have the 15 cs to the onset, and a piano note keyed first discards only the proposal.
TEST(R66HarmEngine, TheChordsBranchesAreDrawnAtItsKeyNotWhenProposed) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0); // TIME 140 is t = 90, key 75
    e.step(0);
    EXPECT_EQ(e.stats().topkCalls, 0); // proposed, waiting for its key
    EXPECT_EQ(e.heldCount(), 0u);
    e.step(75);
    EXPECT_EQ(e.stats().topkCalls, 1); // the branches, at the key
    EXPECT_EQ(e.heldCount(), 1u);
    for (const auto &x: e.contextEvents())
        EXPECT_NE(x.kind, Kind::Chord); // no placeholder: the stream waits at the branch point
}

TEST(R66HarmEngine, APianoNoteBeforeTheKeyDiscardsOnlyTheProposal) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    e.step(0);
    e.noteOn(70, 60, 80); // keyed before 75
    e.step(70);
    EXPECT_EQ(e.stats().rejects, 1);
    EXPECT_EQ(e.stats().topkCalls, 0); // no search was run for it
}

TEST(R66HarmEngine, NothingIsProposedWhileAChordIsHeldAndKeysBeforeTheMatchAreIgnored) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    const int proposals = e.stats().proposals;
    e.noteOn(80, 60, 80); // after the key, before key + 10: no match, no discard
    e.step(80);
    e.step(84);
    EXPECT_EQ(e.stats().proposals, proposals);
    EXPECT_EQ(e.heldCount(), 1u);
    EXPECT_EQ(e.stats().soundedHeld, 0);
    e.noteOn(100, 60, 80); // the onset: matched
    e.noteOn(100, 64, 80);
    const auto o = e.step(110);
    EXPECT_EQ(e.stats().soundedHeld, 1);
    std::set<int32_t> chord;
    for (const auto &n: o.notes)
        if (n.onsetCs == 100)
            chord.insert(n.pitch);
    EXPECT_EQ(chord, (std::set<int32_t>{48, 55, 67}));
    EXPECT_EQ(e.heldCount(), 0u);
}

TEST(R66HarmEngine, AHeldChordWithNoOnsetIsDroppedASecondAfterItsTimeAndProposingResumes) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    e.reset(0);
    e.step(0);
    e.step(75);
    ASSERT_EQ(e.heldCount(), 1u);
    const int proposals = e.stats().proposals;
    e.step(190); // t 90 + 100: still held
    EXPECT_EQ(e.heldCount(), 1u);
    EXPECT_EQ(e.stats().proposals, proposals);
    e.step(191);
    EXPECT_EQ(e.heldCount(), 0u);
    EXPECT_EQ(e.stats().dropNoOnset, 1);
    EXPECT_GT(e.stats().proposals, proposals);
}

// Model 2's mix relative to the pianist (Dec 6 2026): with p the piano's median velocity and v r66_decode.write's
// (level + 10; a chord note / sqrt(n)), a chord note plays at p + (v - p) x chordRel, a melody note at
// p + (v - p) x melodyRel (at most melodyCap); the pedal at v; k = 1 gives v; the contexts always get v.
TEST(HybridV16Mix, VelocitiesAreRelativeToThePianosMedian) {
    using H = HybridGroupReductionTransformer;
    EXPECT_EQ(H::model2ContextVelocity(60, Kind::Chord, 2), 49);          // 70 / sqrt 2 = 49.5 -> 49
    EXPECT_EQ(H::model2Velocity(60, Kind::Chord, 2, 68, 1.0f, 1.0f, 120), 49); // k = 1: v
    EXPECT_EQ(H::model2Velocity(60, Kind::Chord, 2, 68, 0.7f, 1.5f, 120), 55); // 68 - 19 x 0.7 = 54.7: toward the piano
    EXPECT_EQ(H::model2Velocity(40, Kind::Chord, 1, 68, 1.5f, 1.5f, 120), 41); // 68 - 18 x 1.5 = 41: further down
    EXPECT_EQ(H::model2Velocity(90, Kind::Chord, 1, 68, 0.7f, 1.5f, 120), 68); // 90.4: never above the piano's median
    EXPECT_EQ(H::model2Velocity(90, Kind::Chord, 1, 68, 1.5f, 1.5f, 120), 68); // 101 -> 68
    EXPECT_EQ(H::model2Velocity(80, Kind::Mel, 1, 68, 0.7f, 1.5f, 120), 101);  // 68 + 22 x 1.5: away from it
    EXPECT_EQ(H::model2Velocity(40, Kind::Mel, 1, 68, 0.7f, 1.5f, 120), 68);   // 68 - 18 x 1.5 = 41: floored at the median
    EXPECT_EQ(H::model2Velocity(40, Kind::Mel, 1, 125, 0.7f, 1.5f, 120), 120); // a median above the cap: the cap
    EXPECT_EQ(H::model2Velocity(110, Kind::Mel, 1, 68, 0.7f, 1.5f, 120), 120); // 146 -> the cap
    EXPECT_EQ(H::model2Velocity(124, Kind::Ped, 1, 68, 0.7f, 1.5f, 120), 127); // the pedal: v (134 -> 127)
    EXPECT_EQ(H::model2Velocity(0, Kind::Chord, 4, 0, 0.0f, 1.5f, 120), 1);    // never 0 (a note-off)
}

// Model 1 plays with the same mix (Joel, Dec 6 2026): its melody (cont's melody instrument) by Melody x, never below
// the pianist's median; the rest by Chord x, never above it.
TEST(HybridV16Mix, ModelOnesMelodyAndRestUseTheSameRules) {
    using H = HybridGroupReductionTransformer;
    EXPECT_EQ(H::mixVelocity(96, false, 56, 1.5f, 1.5f, 120), 56);  // accompaniment louder than the piano: the median
    EXPECT_EQ(H::mixVelocity(40, false, 56, 1.5f, 1.5f, 120), 32);  // 56 - 16 x 1.5: further down
    EXPECT_EQ(H::mixVelocity(96, true, 56, 1.5f, 1.5f, 120), 116);  // 56 + 40 x 1.5: the melody further up
    EXPECT_EQ(H::mixVelocity(40, true, 56, 1.5f, 1.5f, 120), 56);   // never below the median
    EXPECT_EQ(H::mixVelocity(120, true, 56, 1.5f, 1.5f, 100), 100); // the cap
}

// The mix's "melody playing": a melody note sounding at t, or ended at most gap cs before it.
TEST(R66HarmEngine, AMelodyIsPlayingWhileItSoundsAndForThePhraseGapAfter) {
    HarmEngine e;
    e.reset(0);
    EXPECT_FALSE(e.melodyAround(100, R66H::kPhraseGap));
    e.mirror(100, 50, 72, 64, true); // a melody 100..150 (model 1's, mirrored)
    e.absorb(400, false);
    EXPECT_FALSE(e.melodyAround(99, R66H::kPhraseGap));
    EXPECT_TRUE(e.melodyAround(100, R66H::kPhraseGap));
    EXPECT_TRUE(e.melodyAround(180, R66H::kPhraseGap)); // 30 cs after its end
    EXPECT_FALSE(e.melodyAround(181, R66H::kPhraseGap));
}

// Every velocity entering model 2's context is on the 8 grid (Joel, Dec 6 2026): the piano's and model 1's mirrored notes.
TEST(R66HarmEngine, PianoVelocitiesEnterTheContextOnTheEightGrid) {
    HarmScript model;
    HarmEngine e;
    e.setModel(&model);
    e.setSeed(1);
    double wall = 0;
    e.msClock = [&] { return wall; };
    e.reset(0);
    e.step(0);
    wall = 1000;
    e.noteOn(100, 60, 87); // -> 88
    e.noteOn(100, 64, 83); // -> 80
    e.step(100);
    wall = 1100;
    e.step(110);
    std::map<int32_t, int32_t> vel;
    for (const auto &x: e.contextEvents())
        if (x.kind == Kind::Piano)
            vel[x.p] = x.v;
    ASSERT_EQ(vel.size(), 2u);
    EXPECT_EQ(vel[60], 88);
    EXPECT_EQ(vel[64], 80);
}

TEST(R66Harm, SnapVelIsTheNearestMultipleOfEight) {
    EXPECT_EQ(R66::snapVel(83), 80);
    EXPECT_EQ(R66::snapVel(84), 88);
    EXPECT_EQ(R66::snapVel(127), 120);
    EXPECT_EQ(R66::snapVel(0), 0);
}

// No orchestra note under 100 ms in model 2's context: a 3 cs melody note is written as 10; the piano as written.
TEST(R66Harm, OrchestraNotesEnterTheContextAtLeastTenCsLong) {
    Event m;
    m.kind = Kind::Mel;
    m.t = 100;
    m.d = 3;
    m.prog = kMel;
    m.p = 72;
    m.v = 80;
    Event p = m;
    p.kind = Kind::Piano;
    p.prog = kPiano;
    p.d = 4;
    std::vector<int64_t> ids, vels;
    R66H::appendTokens(m, 0, ids, vels);
    R66H::appendTokens(p, 0, ids, vels);
    ASSERT_EQ(ids.size(), 6u);
    EXPECT_EQ(ids[1], kDurOffset + kContextMinCs);
    EXPECT_EQ(ids[4], kDurOffset + 4);
}

// The first melody after a switch into simultaneous mode uses its own, lower R105 threshold (Joel, Dec 7 2026).
TEST(R66HarmEngine, R105TheFirstMelodyHasItsOwnThreshold) {
    int masked[2] = {0, 0};
    size_t melodies[2] = {0, 0};
    for (const bool armed: {false, true}) {
        MelScript model;
        model.pianoBias = 2.0f; // p(melody) ~ 0.12 at the first note's slot: masked at 0.3, allowed at 0.1
        HarmEngine e;
        e.setModel(&model);
        e.setSeed(1);
        e.setMelPhrase(0.3);
        e.setFirstMelPhrase(0.1);
        e.reset(0);
        if (armed)
            e.armFirstMelody();
        melodies[armed ? 1 : 0] = melodyNotes(e, 110).size();
        masked[armed ? 1 : 0] = e.stats().melPhrMasked;
        e.firstMelodyPlayed();
        EXPECT_FALSE(e.firstMelodyPending());
    }
    EXPECT_GE(masked[0], 1);
    EXPECT_LT(masked[1], masked[0]); // armed: the first slot is not masked
    EXPECT_GE(melodies[1], melodies[0]);
}
