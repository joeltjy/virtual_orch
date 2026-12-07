#include <gtest/gtest.h>

#include <VirtualOrch/reduction/GroupChord.h>
#include <VirtualOrch/reduction/GroupTokenEngine.h>
#include <VirtualOrch/reduction/StreamingKvCache.h>

#include <algorithm>

/**
 * Hybrid v1.6 model 1 (cont_r4 / cont_r5, orchestration docs/v1.6_continuation_docs.md): the melody instrument
 * (11256 + p, never grouped) first at an onset, then accompaniment groups; cont_r5's TOP token after the SHAPE.
 */
namespace {

using Engine = GroupTokenEngine;
using namespace StreamingKv;

const int32_t kMaj3 = GroupChord::offsetOf({0, 4, 7}, 3);

/** Scripted continuation model (vocab 12096): onset 40, duration 50, melody C5 >> bass C3, a C major x3 group, top G4. */
class ContScript : public Backend {
public:
    ContScript() {
        d.layers = 1;
        d.heads = 1;
        d.headDim = 1;
        d.maxRows = 1024;
        d.sinkRows = 4;
    }
    [[nodiscard]] auto dims() const -> Dims override { return d; }
    auto logitsAfter(int64_t last) const -> std::vector<float> {
        std::vector<float> l(Engine::kContinuationVocab, 0.0f);
        const auto set = [&](int32_t id, float v) { l[static_cast<size_t>(id)] = v; };
        const auto t = static_cast<int32_t>(last);
        if (t >= Engine::kVel0 && t < Engine::kVel0 + 128) {
            set(40, 30.0f); // the onset step: onset 40
        } else if (t <= Engine::kOnsetMax) {
            set(Engine::kDur0 + (firstDur > 0 && durSteps++ == 0 ? firstDur : 50), 30.0f);
        } else if (t >= Engine::kDur0 && t < Engine::kPiano0) {
            set(Engine::kMel0 + melPitch, 30.0f); // melody C5 first
            set(Engine::kOrch0 + 48, 20.0f); // then the bass C3
        } else if (t >= Engine::kMel0 && t < Engine::kMel0 + 128) {
            set(Engine::kVel0 + 64, 30.0f);
        } else if (t >= Engine::kOrch0 && t < Engine::kOrch0 + 128 && lastWasShape) {
            set(Engine::kVel0 + 64, 30.0f); // after TOP
        } else if (t >= Engine::kOrch0 && t < Engine::kOrch0 + 128) {
            set(Engine::kShape0Continuation + kMaj3, 30.0f); // after the bass: a group
            set(Engine::kVel0 + 64, 10.0f);
        } else if (t >= Engine::kShape0Continuation && t < Engine::kContinuationVocab) {
            set(Engine::kOrch0 + 67, 30.0f); // TOP G4 (when the mask allows it)
            set(Engine::kOrch0 + 64, 20.0f);
            set(Engine::kVel0 + 64, 25.0f); // without TOP: the velocity
        }
        return l;
    }
    auto run(const State &past, const std::vector<int64_t> &ids, State &present, std::vector<float> &out) -> bool override {
        present = past;
        for (const auto id: ids) {
            present.key.push_back(static_cast<float>(id));
            present.value.push_back(static_cast<float>(id));
            ++present.rows;
        }
        const auto last = static_cast<int32_t>(ids.back());
        const auto prev = ids.size() >= 2 ? static_cast<int32_t>(ids[ids.size() - 2]) : prevToken;
        lastWasShape = prev >= Engine::kShape0Continuation && prev < Engine::kContinuationVocab;
        out = logitsAfter(last);
        prevToken = last;
        return true;
    }
    auto runBatched(const BatchState &, const std::vector<int64_t> &, BatchState &, std::vector<float> &) -> bool override {
        return false;
    }
    Dims d;
    int32_t melPitch = 72;
    int32_t firstDur = 0;         // > 0: the first duration drawn (the melody's), the rest 50
    mutable int durSteps = 0;
    mutable bool lastWasShape = false;
    int32_t prevToken = -1;
};

auto contEngine(Engine &e, ContScript &model, bool top, std::shared_ptr<const GroupChord::VoicingBankV4> bank = nullptr) -> void {
    e.setBackend(&model);
    Engine::Settings s;
    s.continuation = true;
    s.precompute = false;
    s.seed = 3;
    s.onsetTemperature = 1.0f;
    s.onsetTopP = 1.0f;
    s.otherTemperature = 1.0f;
    s.minP = 0.05f;
    s.topP = 1.0f;
    s.minDurationCs = 5;
    s.maxDurationCs = 995;
    s.maxChordNotes = 12;
    s.minChordNoteShare = 0.0f;
    s.ascendingChords = false;
    s.drawAheadCs = 1 << 20;
    s.maxAheadCs = Engine::kOnsetMax;
    s.melodySplit = true;
    s.groupTop = top;
    s.topBank = std::move(bank);
    e.setSettings(s);
    e.reset(0);
}

} // namespace

TEST(GroupTokenEngineCont, TheMelodyComesFirstThenAnAccompanimentGroupWithItsTop) {
    ContScript model;
    Engine e;
    contEngine(e, model, true);
    e.noteOn(0, 60, 80);
    e.noteOff(0, 60, 20);
    std::vector<Engine::OutNote> out;
    for (int32_t t = 0; t <= 12 && out.size() < 2; ++t) {
        const auto o = e.step(t);
        out.insert(out.end(), o.begin(), o.end());
    }
    ASSERT_GE(out.size(), 2u);
    EXPECT_TRUE(out[0].melody);
    EXPECT_EQ(out[0].pitch, 72);
    EXPECT_EQ(out[0].shape, -1); // never grouped
    EXPECT_FALSE(out[1].melody);
    EXPECT_EQ(out[1].onsetCs, out[0].onsetCs); // the same onset
    EXPECT_EQ(out[1].pitch, 48);
    EXPECT_EQ(out[1].shape, kMaj3);
    EXPECT_EQ(out[1].top, 67); // no bank: the shape's pitch classes up to 3 octaves above the bass
    const auto toks = e.tokens();
    // [piano quad][40 dur MEL72 vel][40 dur BASS48 SHAPE TOP67 vel]
    ASSERT_GE(toks.size(), 4u + 4u + 6u);
    EXPECT_EQ(toks[6], Engine::kMel0 + 72);
    EXPECT_EQ(toks[10], Engine::kOrch0 + 48);
    EXPECT_EQ(toks[11], Engine::kShape0Continuation + kMaj3);
    EXPECT_EQ(toks[12], Engine::kOrch0 + 67);
}

TEST(GroupTokenEngineCont, NoMelodyAfterAnAccompanimentItemAtTheSameOnset) {
    ContScript model;
    Engine e;
    contEngine(e, model, true);
    e.noteOn(0, 60, 80);
    e.noteOff(0, 60, 20);
    std::vector<Engine::OutNote> out;
    for (int32_t t = 0; t <= 30 && out.size() < 4; ++t) {
        const auto o = e.step(t);
        out.insert(out.end(), o.begin(), o.end());
    }
    bool acc = false;
    for (const auto &n: out) {
        if (n.onsetCs != out.front().onsetCs)
            break;
        if (acc)
            EXPECT_FALSE(n.melody) << "melody after accompaniment at one onset";
        acc = acc || ! n.melody;
    }
}

TEST(GroupTokenEngineCont, TheTopIsMaskedToTheBanksSpansForTheShape) {
    auto bank = std::make_shared<GroupChord::VoicingBankV4>();
    std::string err;
    ASSERT_TRUE(bank->loadJson("{\"bank\": {\"" + std::to_string(kMaj3) + "\": [[[0, 4, 7, 12, 16], 3]]}}", err)) << err;
    EXPECT_EQ(bank->spans(kMaj3), std::vector<int32_t>{16});
    ContScript model;
    Engine e;
    contEngine(e, model, true, bank);
    e.noteOn(0, 60, 80);
    e.noteOff(0, 60, 20);
    std::vector<Engine::OutNote> out;
    for (int32_t t = 0; t <= 12 && out.size() < 2; ++t) {
        const auto o = e.step(t);
        out.insert(out.end(), o.begin(), o.end());
    }
    ASSERT_GE(out.size(), 2u);
    EXPECT_EQ(out[1].top, 48 + 16); // G4 is not a span the bank has: E4
    const auto voiced = bank->decodeTop(48, kMaj3, 64, 1);
    EXPECT_EQ(voiced, (std::vector<int32_t>{48, 52, 55, 60, 64})); // the bank voicing with exactly that span
    const auto filled = bank->decodeTop(48, kMaj3, 67, 1);  // no voicing with span 19: bass, top, filled downward
    EXPECT_EQ(filled, (std::vector<int32_t>{48, 64, 67}));
}

TEST(GroupTokenEngineCont, AGroupAboveTheMelodyEndsWithTheMelodyNote) {
    // melody G4 (67) for 20 cs, then a C major group on C3 with its top G4... above E4: melody E4 (64)
    ContScript model;
    model.melPitch = 64;
    model.firstDur = 20;
    Engine e;
    contEngine(e, model, true);
    e.noteOn(0, 60, 80);
    e.noteOff(0, 60, 20);
    std::vector<Engine::OutNote> out;
    for (int32_t t = 0; t <= 12 && out.size() < 2; ++t) {
        const auto o = e.step(t);
        out.insert(out.end(), o.begin(), o.end());
    }
    ASSERT_GE(out.size(), 2u);
    ASSERT_TRUE(out[0].melody);
    EXPECT_EQ(out[0].pitch, 64);
    EXPECT_EQ(out[0].durationCs, 20);
    ASSERT_FALSE(out[1].melody);
    EXPECT_EQ(out[1].top, 67);
    EXPECT_EQ(out[1].durationCs, 20) << "drawn 50, above the melody: ends with it";
    EXPECT_EQ(e.stats().cappedAboveMelody, 1);
    const auto toks = e.tokens();
    ASSERT_GE(toks.size(), 10u);
    EXPECT_EQ(toks[9], Engine::kDur0 + 20) << "the context holds the length it plays";
}

TEST(GroupTokenEngineCont, AGroupBelowTheMelodyKeepsItsLength) {
    ContScript model; // melody C5, group top G4
    model.firstDur = 20;
    Engine e;
    contEngine(e, model, true);
    e.noteOn(0, 60, 80);
    e.noteOff(0, 60, 20);
    std::vector<Engine::OutNote> out;
    for (int32_t t = 0; t <= 12 && out.size() < 2; ++t) {
        const auto o = e.step(t);
        out.insert(out.end(), o.begin(), o.end());
    }
    ASSERT_GE(out.size(), 2u);
    EXPECT_EQ(out[1].durationCs, 50);
    EXPECT_EQ(e.stats().cappedAboveMelody, 0);
}

// No orchestra note under 100 ms in model 1's context (Joel, Dec 6 2026): a cut to 3 cs is written as 10.
TEST(GroupTokenEngineCont, ACutNoteIsWrittenAtLeastTenCsLong) {
    ContScript model;
    Engine e;
    contEngine(e, model, true);
    e.noteOn(0, 60, 80);
    e.noteOff(0, 60, 20);
    std::vector<Engine::OutNote> out;
    for (int32_t t = 0; t <= 12 && out.size() < 2; ++t) {
        const auto o = e.step(t);
        out.insert(out.end(), o.begin(), o.end());
    }
    ASSERT_GE(out.size(), 1u);
    ASSERT_TRUE(e.shortenOrchestraNote(out[0].onsetCs, out[0].pitch, 3));
    const auto toks = e.tokens();
    ASSERT_GE(toks.size(), 8u);
    EXPECT_EQ(toks[6], Engine::kMel0 + 72);
    EXPECT_EQ(toks[5], Engine::kDur0 + Engine::kContextMinCs);
}
