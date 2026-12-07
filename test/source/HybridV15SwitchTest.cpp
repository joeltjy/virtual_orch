#include <gtest/gtest.h>
#include <JuceHeader.h>

#include <VirtualOrch/reduction/DenseTypes.h>
#include <VirtualOrch/reduction/HybridV15ReductionTransformer.h>
#include <VirtualOrch/reduction/InformativeWaitEngine.h>
#include <VirtualOrch/reduction/R66Engine.h>
#include <VirtualOrch/reduction/StreamingKvCache.h>

/**
 * Hybrid v1.5's switching (Joel, Dec 5 2026): model 1 -> model 2 after 1 s of playing; model 2 -> model 1 only after
 * 1 s with no piano key down (a held key is not silence; model 2's own predicted silence no longer switches).
 */
namespace {

class FlatBackend : public StreamingKv::Backend { // model 1: every token equally likely
public:
    [[nodiscard]] auto dims() const -> StreamingKv::Dims override {
        StreamingKv::Dims d;
        d.layers = d.heads = d.headDim = 1;
        d.maxRows = 512;
        d.sinkRows = 4;
        return d;
    }
    auto run(const StreamingKv::State &past, const std::vector<int64_t> &ids, StreamingKv::State &present,
             std::vector<float> &last) -> bool override {
        present = past;
        for (const auto id: ids) {
            present.key.push_back(static_cast<float>(id));
            present.value.push_back(static_cast<float>(id));
            ++present.rows;
        }
        last.assign(InformativeWaitEngine::kVocab, 0.0f);
        return true;
    }
};

class FlatR66 : public R66::Model { // model 2: flat logits
public:
    [[nodiscard]] auto layers() const -> int32_t override { return 1; }
    [[nodiscard]] auto heads() const -> int32_t override { return 1; }
    [[nodiscard]] auto headDim() const -> int32_t override { return 1; }
    [[nodiscard]] auto vocabSize() const -> int32_t override { return R66::vocab(); }
    auto run(const R66::Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> &, R66::Kv &present,
             std::vector<float> &logits, std::vector<float> &velLogits) -> bool override {
        present.rows = past.rows + static_cast<int32_t>(ids.size());
        logits.assign(static_cast<size_t>(R66::vocab()), 0.0f);
        velLogits.assign(R66::kVelLevels, 0.0f);
        return true;
    }
};

struct Rig {
    ModelConfig config;
    HybridV15ReductionTransformer hy{config};
    int32_t now = 0;
    int64_t wall = 0;
    int64_t silentFor = INT64_MAX;
    Rig() {
        hy.initWithModels(std::make_unique<FlatBackend>(), std::make_unique<FlatR66>());
        hy.nowCsProvider = [this] { return now; };
        hy.wallMsProvider = [this] { return wall; };
        hy.pianoSilentForMs = [this] { return silentFor; };
        hy.stepOnce();
    }
    /** ms of steps (10 ms each) with the piano state given. */
    auto run(int ms, int64_t silent) -> void {
        for (int t = 0; t < ms; t += 10) {
            silentFor = silent < 0 ? (silentFor == INT64_MAX ? 0 : silentFor + 10) : silent;
            hy.stepOnce();
            now += 1;
            wall += 10;
        }
    }
};

TEST(HybridV15Switch, AHeldKeyKeepsModel2AndOneSecondWithoutAKeyGoesBack) {
    Rig rig;
    EXPECT_TRUE(rig.hy.usesSilentModel());
    rig.run(1200, 0); // playing (a key down) for 1.2 s: model 2
    ASSERT_FALSE(rig.hy.usesSilentModel());
    rig.run(3000, 0); // a key held 3 s with no note-off (model 2 may well draw nothing): still model 2
    EXPECT_FALSE(rig.hy.usesSilentModel());
    rig.run(600, 600); // keys up 0.6 s: not yet (v1.4 switched at 0.5 s)
    EXPECT_FALSE(rig.hy.usesSilentModel());
    rig.silentFor = 1000; // 1 s with no key down
    rig.hy.stepOnce();
    EXPECT_TRUE(rig.hy.usesSilentModel());
    EXPECT_EQ(rig.hy.reason(), HybridV15ReductionTransformer::Reason::Stopped);
}

} // namespace
