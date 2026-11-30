#include <gtest/gtest.h>

#include <JuceHeader.h>

#include <algorithm>
#include <memory>

#include <VirtualOrch/reduction/ChordTheory.h>
#include <VirtualOrch/reduction/GroupChord.h>
#include <VirtualOrch/reduction/GroupTokenEngine.h>
#include <VirtualOrch/reduction/HybridGroupReductionTransformer.h>
#include <VirtualOrch/reduction/StreamingKvCache.h>

/**
 * Hybrid v1.4: GroupTokenEngine (v1.2's engine with the v1.4 group tokens) against a scripted backend: the WAIT block
 * [SDUR][BASS][SHAPE x N][SVEL] at a fire (precomputed or decoded), inference when no candidate matches, free groups
 * [onset][dur][BASS][SHAPE x N][vel], and that a group leaves the engine as ONE note carrying its shape.
 */
namespace {

using Engine = GroupTokenEngine;
using namespace StreamingKv;

constexpr int32_t kBass = 48;
const int32_t kMajRoot3 = GroupChord::offsetOf({0, 4, 7}, 3); // C E G over the bass

/** Scripted m2_v4: the logits depend on the last token only; the engine's masks pick the right field. */
class GroupScript : public Backend {
public:
    GroupScript() {
        d.layers = 1;
        d.heads = 1;
        d.headDim = 1;
        d.maxRows = 512;
        d.sinkRows = 4;
    }
    [[nodiscard]] auto dims() const -> Dims override { return d; }

    auto logitsAfter(int64_t last) const -> std::vector<float> {
        std::vector<float> l(Engine::kGroupVocab, 0.0f);
        const auto set = [&](int32_t id, float v) { l[static_cast<size_t>(id)] = v; };
        const auto t = static_cast<int32_t>(last);
        const bool velocity = t >= Engine::kVel0 && t < Engine::kWait0;
        const bool kTok = t >= Engine::kK0 && t < Engine::kChordExpired;
        const bool shape = t >= Engine::kShape0Group && t < Engine::kGroupVocab;
        if (velocity || kTok) {
            // the onset step (a WAIT or an onset), or the block's SDUR after the target piano quad
            if (waitD > 0)
                set(Engine::waitToken(waitD), 20.0f);
            set(onsetRel, 15.0f);
            set(Engine::kDur0 + 80, 20.0f);
            set(Engine::kChordExpired, -10.0f);
        } else if (t >= Engine::kWait0 && t < Engine::kK0) {
            set(Engine::kToken(k, false), 20.0f);
        } else if (t <= Engine::kOnsetMax) {
            set(Engine::kDur0 + 50, 20.0f); // a free note's duration
        } else if ((t >= Engine::kDur0 && t < Engine::kPiano0) || t == Engine::kDurUnknown) {
            const int pianoPitches[] = {60, 62, 64, 65, 67};
            for (int i = 0; i < 5; ++i)
                set(Engine::kPiano0 + pianoPitches[i], 10.0f - static_cast<float>(i));
            set(Engine::kOrch0 + bass, 20.0f); // BASS / a free note's pitch
        } else if (t >= Engine::kOrch0 && t < Engine::kVel0) {
            set(Engine::kShape0Group + shapeOffset, 20.0f); // after the bass: the group's shape
            set(Engine::kVel0 + 64, 10.0f);
        } else if (shape) {
            set(Engine::kVel0 + 64, 20.0f);
        } else if (t >= Engine::kPiano0 && t < Engine::kOrch0) {
            set(Engine::kVel0 + 64, 20.0f);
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
        out = logitsAfter(ids.back());
        return true;
    }

    auto runBatched(const BatchState &past, const std::vector<int64_t> &ids, BatchState &present,
                    std::vector<float> &logits) -> bool override {
        const auto B = static_cast<size_t>(past.batch);
        const auto r = static_cast<size_t>(past.rows);
        const size_t n = ids.size() / B;
        present.batch = past.batch;
        present.rows = past.rows + static_cast<int>(n);
        present.key.clear();
        for (size_t b = 0; b < B; ++b) {
            present.key.insert(present.key.end(), past.key.begin() + static_cast<std::ptrdiff_t>(b * r),
                               past.key.begin() + static_cast<std::ptrdiff_t>((b + 1) * r));
            for (size_t i = 0; i < n; ++i)
                present.key.push_back(static_cast<float>(ids[b * n + i]));
        }
        present.value = present.key;
        logits.clear();
        for (size_t b = 0; b < B; ++b) {
            const auto l = logitsAfter(ids[b * n + n - 1]);
            logits.insert(logits.end(), l.begin(), l.end());
        }
        ++batchedCalls;
        return true;
    }

    Dims d;
    int32_t waitD = 30;
    int32_t onsetRel = 10;
    int32_t k = 3;
    int32_t shapeOffset = kMajRoot3;
    int32_t bass = kBass;
    int batchedCalls = 0;
};

struct GroupRig {
    GroupScript model;
    Engine engine;
    std::vector<Engine::OutNote> played;

    explicit GroupRig(bool precompute = true) {
        engine.setBackend(&model);
        Engine::Settings s;
        s.chordTokens = true;
        s.precompute = precompute;
        s.seed = 3;
        engine.setSettings(s);
        engine.reset(0);
    }
    auto run(int32_t from, int32_t to) -> void {
        for (int32_t t = from; t <= to; ++t) {
            auto out = engine.step(t);
            played.insert(played.end(), out.begin(), out.end());
        }
    }
};

/** The block [SDUR][BASS][SHAPE][SVEL] right after the target piano quad at `at` (written [DUR?]). */
auto expectGroupBlockAfterPianoQuad(const std::vector<int32_t> &toks, int at, int32_t pianoPitch) -> void {
    ASSERT_GE(static_cast<int>(toks.size()), at + 8);
    EXPECT_EQ(toks[static_cast<size_t>(at + 1)], Engine::kDurUnknown);
    EXPECT_EQ(toks[static_cast<size_t>(at + 2)], Engine::kPiano0 + pianoPitch);
    EXPECT_EQ(toks[static_cast<size_t>(at + 4)], Engine::kDur0 + 80);
    EXPECT_EQ(toks[static_cast<size_t>(at + 5)], Engine::kOrch0 + kBass);
    EXPECT_EQ(toks[static_cast<size_t>(at + 6)], Engine::kShape0Group + kMajRoot3);
    EXPECT_EQ(toks[static_cast<size_t>(at + 7)], Engine::kVel0 + 64);
}

} // namespace

TEST(GroupTokenEngine, FireServedFromThePrecomputedGroupBlock) {
    GroupRig rig;
    rig.engine.noteOn(0, 60, 80);
    rig.run(0, 6); // the group closes at 5; [WAIT 30][K 3]
    ASSERT_TRUE(rig.engine.hasPendingWait());
    rig.run(7, 25); // anticipation + the batched block stages (SDUR, BASS, SHAPE, SVEL)
    ASSERT_TRUE(rig.engine.precomputeComplete());
    EXPECT_TRUE(rig.played.empty()); // silent while the WAIT is pending

    rig.engine.noteOn(30, 60, 80);
    const auto out = rig.engine.step(30);
    ASSERT_EQ(out.size(), 1u); // the group goes out as ONE note: its bass + shape, not decoded
    EXPECT_EQ(out[0].pitch, kBass);
    EXPECT_EQ(out[0].shape, kMajRoot3);
    EXPECT_EQ(out[0].onsetCs, 30);
    EXPECT_EQ(out[0].durationCs, 80); // SDUR
    EXPECT_EQ(out[0].velocity, 64);   // SVEL
    EXPECT_TRUE(out[0].precomputed);
    EXPECT_TRUE(out[0].fromChord);
    EXPECT_EQ(rig.engine.stats().precomputeHits, 1);
    EXPECT_EQ(rig.engine.stats().chordBlocks, 1);
    // context: piano quad, WAIT, K, target piano quad ([DUR?]), the 4 block tokens
    const auto toks = rig.engine.tokens();
    ASSERT_EQ(toks.size(), 4u + 2u + 4u + 4u);
    EXPECT_EQ(toks[4], Engine::waitToken(30));
    EXPECT_EQ(toks[5], Engine::kToken(3, false));
    EXPECT_EQ(toks[6], 30);
    expectGroupBlockAfterPianoQuad(toks, 6, 60);
}

TEST(GroupTokenEngine, FireDecodedOnTheSpotWithoutPrecompute) {
    GroupRig rig(false);
    rig.engine.noteOn(0, 60, 80);
    rig.run(0, 20);
    ASSERT_TRUE(rig.engine.hasPendingWait());
    rig.engine.noteOn(30, 64, 80);
    rig.run(30, 33); // the fire, then the block decoded one step later
    ASSERT_EQ(rig.played.size(), 1u);
    EXPECT_EQ(rig.played[0].pitch, kBass);
    EXPECT_EQ(rig.played[0].shape, kMajRoot3);
    EXPECT_FALSE(rig.played[0].precomputed);
    expectGroupBlockAfterPianoQuad(rig.engine.tokens(), 6, 64);
}

TEST(GroupTokenEngine, NoMatchingCandidateInfersAChordThatFitsThePiano) {
    GroupRig rig;
    rig.engine.noteOn(0, 60, 80);
    rig.run(0, 25);
    ASSERT_TRUE(rig.engine.precomputeComplete());
    // F# A C# at the fire: C E G (the candidates' chord) with them is no triad or seventh -> inferred
    rig.engine.noteOn(30, 54, 80);
    rig.engine.noteOn(30, 57, 80);
    rig.engine.noteOn(30, 61, 80);
    rig.run(30, 40);
    ASSERT_EQ(rig.played.size(), 1u);
    const auto &n = rig.played[0];
    const uint16_t mask = n.shape >= 0 ? GroupChord::pitchClassMask(n.pitch, n.shape)
                                       : static_cast<uint16_t>(1u << (n.pitch % 12));
    const auto piano = ChordTheory::maskOf({54, 57, 61});
    EXPECT_TRUE(ChordTheory::recognized(static_cast<ChordTheory::Pcs>(piano | mask))) << "mask " << mask;
    EXPECT_EQ(rig.engine.stats().precomputeHits, 0);
}

TEST(GroupTokenEngine, AFreeGroupIsOneNoteWithItsShape) {
    GroupRig rig;
    rig.model.waitD = 0; // no WAIT: the onset step draws a free onset
    rig.engine.noteOn(0, 60, 80);
    rig.run(0, 12);
    ASSERT_FALSE(rig.played.empty());
    const auto &n = rig.played.front();
    EXPECT_EQ(n.pitch, kBass);
    EXPECT_EQ(n.shape, kMajRoot3);
    EXPECT_FALSE(n.fromChord);
    // the context has the group as 5 tokens: [onset][dur][BASS][SHAPE][vel]
    const auto toks = rig.engine.tokens();
    const auto it = std::find(toks.begin(), toks.end(), Engine::kShape0Group + kMajRoot3);
    ASSERT_NE(it, toks.end());
    EXPECT_EQ(*(it - 1), Engine::kOrch0 + kBass);
    EXPECT_EQ(*(it + 1), Engine::kVel0 + 64);
}

/** waitCeiling (2026-11-27): the scripted onset step puts ~99% on [WAIT 30]; capped at 0.5, about half the first
 *  onset-step draws over many seeds are a free onset instead (off: all WAITs). */
TEST(GroupTokenEngine, WaitCeilingCapsTheWaitShareAtTheOnsetStep) {
    const auto waits = [](float ceiling) {
        int n = 0;
        for (uint64_t seed = 1; seed <= 200; ++seed) {
            GroupRig rig;
            auto s = rig.engine.settings();
            s.seed = seed;
            s.waitCeiling = ceiling;
            rig.engine.setSettings(s);
            rig.engine.reset(0);
            rig.engine.noteOn(0, 60, 80);
            rig.run(0, 6);
            // the first onset-step token, right after the piano quad (a free note may be followed by a WAIT)
            const auto toks = rig.engine.tokens();
            n += toks.size() > 4 && toks[4] >= Engine::kWait0 && toks[4] < Engine::kK0 ? 1 : 0;
        }
        return n;
    };
    EXPECT_GE(waits(0.0f), 195);
    const int capped = waits(0.5f);
    EXPECT_GE(capped, 70);
    EXPECT_LE(capped, 130);
}

TEST(GroupTokenEngine, HybridV14LoadsTheGroupModels) {
    const auto dir = juce::File::getSpecialLocation(juce::File::userHomeDirectory).getChildFile("Documents/virtual_orch_models");
    const auto m1 = dir.getChildFile("rt_continuation_chordal.onnx");
    const auto m2 = dir.getChildFile("rt_simultaneous_chordal.onnx");
    const auto bank = dir.getChildFile("voicing_bank_v4.json");
    if (! m1.existsAsFile() || ! m2.existsAsFile() || ! bank.existsAsFile())
        GTEST_SKIP() << "rt_continuation_chordal / rt_simultaneous_chordal / voicing_bank_v4 not on this machine";
    ModelConfig config;
    HybridGroupReductionTransformer hy(config);
    ASSERT_TRUE(hy.loadVoicingBank(bank.getFullPathName().toStdString())) << hy.lastInitError;
    ASSERT_TRUE(hy.init(m1.getFullPathName().toRawUTF8(), m2.getFullPathName().toRawUTF8())) << hy.lastInitError;
    EXPECT_TRUE(hy.isModelLoaded());
    EXPECT_TRUE(hy.isChordModel());
    EXPECT_STREQ(hy.label(), "Hybrid v1.4");
    // the OT / playback decode with the same bank: a C major 4-note group over C3 gives 4 pitches with C on the bottom
    Token t{0, static_cast<int32_t>(Vocab::DurOffset) + 50, static_cast<int32_t>(Vocab::NoteOffset) + 48, 80};
    t.noteId = 1;
    t.chordShape = GroupChord::offsetOf({0, 4, 7}, 4);
    const auto notes = GroupChord::expand(t);
    ASSERT_EQ(notes.size(), 4u);
    EXPECT_EQ(notes.front().getPitch(), 48);
    GroupChord::setSharedBank(nullptr);
}

/** freeMonophonic (Nov 29 2026, maestro_long_09): a cut a few cs after a free note's onset drops it from the
 *  context, but playback cannot silence a note that has started, so the next free note must not begin on top of
 *  it. The cursor restored at the cut is from before that note; the free line is kept apart from it. */
TEST(GroupTokenEngine, ACutDoesNotLetTheNextFreeNoteOverlapOneStillSounding) {
    GroupRig rig;
    rig.model.waitD = 0; // no WAIT: free onsets only
    rig.model.bass = 72;   // the free mono line is C#4 and up
    auto s = rig.engine.settings();
    s.freeMonophonic = true;
    rig.engine.setSettings(s);
    rig.engine.reset(0);
    rig.engine.noteOn(0, 60, 80);
    int32_t t = 0;
    for (; t < 200 && rig.played.empty(); ++t)
        rig.run(t, t);
    ASSERT_FALSE(rig.played.empty());
    const auto first = rig.played.front();
    ASSERT_GT(first.durationCs, 6);
    const int32_t end = first.onsetCs + first.durationCs;
    rig.run(t, first.onsetCs + 3); // it has started sounding
    rig.engine.dropGeneratedFrom(first.onsetCs, first.onsetCs + 3);
    rig.engine.setBackend(&rig.model); // a fresh cache: the script cannot roll its KV rows back
    rig.model.onsetRel = first.onsetCs + 20; // the script's favourite onset is inside the note still sounding
    rig.played.clear();
    rig.run(first.onsetCs + 4, end + 400);
    ASSERT_FALSE(rig.played.empty());
    for (const auto &n: rig.played)
        if (! n.fromChord)
            EXPECT_GE(n.onsetCs, end) << "a free note at " << n.onsetCs << " overlaps the one sounding until " << end;
}

/** The engine's own cut (the piano came first) is decided at the step's now, from before the model calls; by the
 *  time the transformer takes it, playback may have sent the note (maestro_long_04, Nov 29 2026: a free note at
 *  7.38 s cut at the step's 7.36 s, taken at 7.40 s, played, and the next free note drawn on top of it). */
TEST(GroupTokenEngine, ACutNoteAlreadySentByTheTimeTheCutIsTakenStillBoundsTheFreeLine) {
    const auto nextFreeOnsets = [](bool sent) {
        GroupRig rig;
        rig.model.waitD = 0;
        rig.model.bass = 72;
        auto s = rig.engine.settings();
        s.freeMonophonic = true;
        rig.engine.setSettings(s);
        rig.engine.reset(0);
        rig.engine.noteOn(0, 60, 80);
        int32_t t = 0;
        for (; t < 200 && rig.played.empty(); ++t)
            rig.run(t, t);
        EXPECT_FALSE(rig.played.empty());
        const auto first = rig.played.front();
        EXPECT_LT(t, first.onsetCs); // drawn ahead: not started at the engine's now
        rig.engine.noteOn(t, 64, 80); // the piano comes first: the engine cuts it
        rig.run(t, t);
        EXPECT_NE(rig.engine.takeCancelFrom(sent ? first.onsetCs + 2 : t), INT32_MAX);
        rig.engine.setBackend(&rig.model); // a fresh cache: the script cannot roll its KV rows back
        rig.model.onsetRel = first.onsetCs + 20; // inside the cut note
        rig.played.clear();
        rig.run(t + 1, first.onsetCs + first.durationCs + 400);
        std::vector<int32_t> onsets;
        for (const auto &n: rig.played)
            if (! n.fromChord)
                onsets.push_back(n.onsetCs - (first.onsetCs + first.durationCs)); // < 0: inside the cut note
        return onsets;
    };
    const auto sent = nextFreeOnsets(true);
    ASSERT_FALSE(sent.empty());
    for (const int32_t d: sent)
        EXPECT_GE(d, 0) << "a free note starts inside one that was already sent";
    const auto notSent = nextFreeOnsets(false); // never sent: the line is free again, and the script's onset wins
    ASSERT_FALSE(notSent.empty());
    EXPECT_LT(notSent.front(), 0);
}

// The speculative WAIT (Nov 30 2026): the group closes after 1 cs and the WAIT is drawn at once; a note of the same
// onset that arrives within the 5 cs training merge rolls the WAIT back and joins the group, so the context is exactly
// the one a 5 cs close gives (onsets snapped, pitch order), and the WAIT is drawn again from it.
TEST(GroupTokenEngine, ALateNoteOfTheOnsetRollsTheSpeculativeWaitBackAndJoinsTheGroup) {
    GroupRig merged;
    {
        auto s = Engine::Settings{};
        s.chordTokens = true;
        s.precompute = true;
        s.seed = 3;
        s.groupCloseCs = 1;
        s.mergeLateNotes = true;
        merged.engine.setSettings(s);
        merged.engine.reset(0);
    }
    merged.engine.noteOn(0, 64, 80);
    merged.run(0, 2); // closed at 1: [WAIT 30][K 3] already drawn
    ASSERT_TRUE(merged.engine.hasPendingWait());
    const auto speculative = merged.engine.tokens();
    ASSERT_EQ(speculative.size(), 4u + 2u);
    merged.engine.noteOn(3, 60, 80); // 3 cs after the head: the same onset in training
    merged.run(3, 8);
    EXPECT_EQ(merged.engine.stats().lateMerges, 1);
    ASSERT_TRUE(merged.engine.hasPendingWait());

    GroupRig closed50; // the 5 cs close, the same notes
    closed50.engine.noteOn(0, 64, 80);
    closed50.engine.noteOn(3, 60, 80);
    closed50.run(0, 8);
    const auto want = closed50.engine.tokens();
    ASSERT_EQ(want.size(), 4u + 4u + 2u);
    EXPECT_EQ(merged.engine.tokens(), want);
    EXPECT_EQ(want[0], 0); // both quads at onset 0, in pitch order
    EXPECT_EQ(want[4], 0);
    EXPECT_EQ(want[2], Engine::kPiano0 + 60);
    EXPECT_EQ(want[6], Engine::kPiano0 + 64);
    EXPECT_TRUE(merged.played.empty());
}

TEST(GroupTokenEngine, ALateNoteAfterTheMergeWindowIsItsOwnOnset) {
    GroupRig rig;
    auto s = Engine::Settings{};
    s.chordTokens = true;
    s.seed = 3;
    s.groupCloseCs = 1;
    s.mergeLateNotes = true;
    rig.engine.setSettings(s);
    rig.engine.reset(0);
    rig.engine.noteOn(0, 64, 80);
    rig.run(0, 2);
    rig.engine.noteOn(6, 60, 80); // 6 cs: past the 5 cs merge
    rig.run(6, 9);
    EXPECT_EQ(rig.engine.stats().lateMerges, 0);
    const auto toks = rig.engine.tokens();
    ASSERT_GE(toks.size(), 4u + 2u + 4u);
    EXPECT_EQ(toks[6], 6); // its own onset, after the WAIT
}

TEST(GroupTokenEngine, ALateNoteOfAFiredOnsetRollsTheNextWaitBackAsTheFiveCsCloseWrites) {
    const auto play = [](int32_t closeCs) {
        auto rig = std::make_unique<GroupRig>();
        auto s = Engine::Settings{};
        s.chordTokens = true;
        s.precompute = true;
        s.seed = 3;
        s.groupCloseCs = closeCs;
        s.mergeLateNotes = closeCs < Engine::kMergeCs;
        rig->engine.setSettings(s);
        rig->engine.reset(0);
        rig->engine.noteOn(0, 60, 80);
        rig->run(0, 29); // [WAIT 30][K 3], precomputed
        rig->engine.noteOn(30, 60, 80); // fires
        rig->run(30, 32);               // 1 cs close: the next WAIT is drawn already
        rig->engine.noteOn(33, 64, 80); // the chord's late note
        rig->run(33, 40);
        return rig;
    };
    const auto fast = play(1);
    const auto slow = play(Engine::kMergeCs);
    EXPECT_EQ(fast->engine.stats().lateMerges, 1);
    EXPECT_EQ(fast->engine.tokens(), slow->engine.tokens());
    EXPECT_EQ(fast->engine.stats().precomputeHits, 1);
}

TEST(GroupTokenEngine, ANoteOfAFiredOnsetThatArrivesWhileItsBlockIsDecodedJoinsTheGroup) {
    // no precompute: the block is decoded over the next steps and the group stays open meanwhile; a note 2 cs after
    // the head must join it (the training merge), as with the 5 cs close, not start an onset of its own
    const auto play = [](int32_t closeCs) {
        auto rig = std::make_unique<GroupRig>(false);
        auto s = Engine::Settings{};
        s.chordTokens = true;
        s.precompute = false;
        s.seed = 3;
        s.groupCloseCs = closeCs;
        s.mergeLateNotes = closeCs < Engine::kMergeCs;
        rig->engine.setSettings(s);
        rig->engine.reset(0);
        rig->engine.noteOn(0, 60, 80);
        rig->run(0, 29);
        rig->engine.noteOn(30, 60, 80); // fires; the block is decoded from here
        rig->run(30, 31);
        rig->engine.noteOn(32, 64, 80);
        rig->run(32, 40);
        return rig;
    };
    const auto fast = play(1);
    const auto slow = play(Engine::kMergeCs);
    EXPECT_EQ(fast->engine.tokens(), slow->engine.tokens());
    EXPECT_EQ(fast->engine.stats().earlyPiano, 0);
}

TEST(GroupTokenEngine, OnlyAFiredGroupClosesEarlyAndItsLateNotesStillJoinTheOnset) {
    const auto play = [](int32_t firedCloseCs) {
        auto rig = std::make_unique<GroupRig>();
        auto s = Engine::Settings{};
        s.chordTokens = true;
        s.precompute = true;
        s.seed = 3;
        s.firedGroupCloseCs = firedCloseCs;
        s.mergeLateNotes = true;
        rig->engine.setSettings(s);
        rig->engine.reset(0);
        rig->engine.noteOn(0, 60, 80);
        rig->engine.noteOn(3, 64, 80); // a plain group: still open at 3 cs (the 5 cs close), no merge needed
        rig->run(0, 29);
        rig->engine.noteOn(30, 60, 80); // fires
        rig->run(30, 33);               // 3 cs close: the next WAIT is drawn already
        rig->engine.noteOn(34, 67, 80); // the chord's late note, 4 cs after the head
        rig->run(34, 40);
        return rig;
    };
    const auto fast = play(3);
    const auto slow = play(-1);
    EXPECT_EQ(fast->engine.stats().lateMerges, 1); // the fired group's note only
    EXPECT_EQ(slow->engine.stats().lateMerges, 0);
    EXPECT_EQ(fast->engine.tokens(), slow->engine.tokens());
}

TEST(GroupTokenEngine, AWaitThePianoPlaysThroughIsDroppedAfterFiveOnsetsAndHalfASecond) {
    GroupRig rig;
    rig.model.waitD = 200; // a 2 s WAIT
    auto s = Engine::Settings{};
    s.chordTokens = true;
    s.precompute = false;
    s.seed = 3;
    s.dropWaitOnsets = 5;
    s.dropWaitAfterCs = 50;
    rig.engine.setSettings(s);
    rig.engine.reset(0);
    rig.engine.noteOn(0, 60, 80);
    rig.run(0, 6);
    ASSERT_TRUE(rig.engine.hasPendingWait());
    const auto waitTokens = [&] {
        const auto t = rig.engine.tokens();
        return std::count_if(t.begin(), t.end(), [](int32_t x) { return x >= Engine::kWait0 && x < Engine::kK0; });
    };
    ASSERT_EQ(waitTokens(), 1);
    // onsets 10, 12 (one onset with 10), 20, 30, 40: 4 distinct, < 50 cs: kept
    for (const int32_t t: {10, 12, 20, 30, 40}) {
        rig.engine.noteOn(t, 62, 80);
        rig.run(t, t + 1);
    }
    EXPECT_EQ(rig.engine.stats().waitsDropped, 0);
    EXPECT_TRUE(rig.engine.hasPendingWait());
    // the 5th distinct onset, but at 45 cs (< 50): still kept
    rig.engine.noteOn(45, 64, 80);
    rig.run(45, 46);
    EXPECT_EQ(rig.engine.stats().waitsDropped, 0);
    // 55 cs: 6 onsets and >= 50 cs: dropped; the WAIT and its K leave the context, the piano notes stay
    const auto pianoBefore = rig.engine.tokens().size();
    rig.engine.noteOn(55, 65, 80);
    rig.engine.step(55);
    EXPECT_EQ(rig.engine.stats().waitsDropped, 1);
    EXPECT_FALSE(rig.engine.hasPendingWait());
    EXPECT_EQ(waitTokens(), 0);
    EXPECT_EQ(rig.engine.tokens().size(), pianoBefore - 2); // WAIT + K gone (the new group is not written yet)
}
