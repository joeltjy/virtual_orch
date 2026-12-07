#include <gtest/gtest.h>

#include <VirtualOrch/UserSettings.h>
#include <VirtualOrch/reduction/HybridGroupReductionTransformer.h>

namespace virtual_orch_test {

namespace {

/** Every logit 0 (the switch logic is what is tested, not the draws). */
class FlatBackend : public StreamingKv::Backend {
public:
    explicit FlatBackend(size_t vocabIn) : vocab(vocabIn) {
        d.layers = 1;
        d.heads = 1;
        d.headDim = 1;
        d.maxRows = 512;
        d.sinkRows = 4;
    }
    [[nodiscard]] auto dims() const -> StreamingKv::Dims override { return d; }
    auto run(const StreamingKv::State &past, const std::vector<int64_t> &ids, StreamingKv::State &present,
             std::vector<float> &last) -> bool override {
        present = past;
        for (size_t i = 0; i < ids.size(); ++i) {
            present.key.push_back(0.0f);
            present.value.push_back(0.0f);
            ++present.rows;
        }
        last.assign(vocab, 0.0f);
        return true;
    }

private:
    size_t vocab;
    StreamingKv::Dims d;
};

} // namespace

// Dec 6 2026: pressing the pedal starts model 1 at once (no 0.5 s tail after the last key-up); a key still down holds it
// until it is up; the first key pressed after the pedal brings the tail back.
TEST(PedalStart, ThePedalSkipsTheReleaseTailUntilTheNextKey) {
    const bool was = UserSettings::silentModelOnlyInSilence();
    UserSettings::setSilentModelOnlyInSilence(true);
    ModelConfig config;
    HybridGroupReductionTransformer hy(config);
    hy.initWithBackends(std::make_unique<FlatBackend>(11776), std::make_unique<FlatBackend>(11777));
    int32_t now = 0;
    int64_t wall = 0, silentFor = INT64_MAX;
    hy.nowCsProvider = [&] { return now; };
    hy.wallMsProvider = [&] { return wall; };
    hy.pianoSilentForMs = [&] { return silentFor; };
    const auto step = [&](int64_t silent) {
        silentFor = silent;
        hy.stepOnce();
        now += 1;
        wall += 10;
    };
    step(INT64_MAX);
    ASSERT_TRUE(hy.usesSilentModel());
    step(0); // a key down: model 1 holds
    EXPECT_TRUE(hy.heldForPiano());
    step(100); // 0.1 s after the release: still the tail
    EXPECT_TRUE(hy.heldForPiano());
    hy.setGenerationPause(true, "pedal");
    hy.setGenerationPause(false, "pedal"); // the pedal pressed
    step(150);
    EXPECT_FALSE(hy.heldForPiano()) << "the pedal starts model 1 without the tail";
    step(300);
    EXPECT_FALSE(hy.heldForPiano());
    step(0); // a new key: the pianist plays again
    EXPECT_TRUE(hy.heldForPiano());
    step(100);
    EXPECT_TRUE(hy.heldForPiano()) << "the tail is back after the next key";
    // the pedal pressed while a key is still down: held until it is up, then no tail
    step(0);
    hy.setGenerationPause(true, "pedal");
    hy.setGenerationPause(false, "pedal");
    step(0);
    EXPECT_TRUE(hy.heldForPiano());
    step(20);
    EXPECT_FALSE(hy.heldForPiano());
    UserSettings::setSilentModelOnlyInSilence(was);
}

} // namespace virtual_orch_test
