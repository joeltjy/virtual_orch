#include <gtest/gtest.h>

#include <map>

#include <VirtualOrch/Clock.h>
#include <VirtualOrch/LaunchpadGrid.h>
#include <VirtualOrch/Metrics.h>
#include <VirtualOrch/PedalClear.h>
#include <VirtualOrch/reduction/ReductionTransformer.h>

namespace {

/** Reduction stub exposing what the polyphony cap and the mode cut use. */
class StubReduction : public ReductionTransformer {
public:
    explicit StubReduction(ModelConfig &config) : ReductionTransformer("stub", config) {}
    [[nodiscard]] auto isModelLoaded() const -> bool override { return true; }
    void run() override {}
    using ReductionTransformer::consumeModeCut;
    using ReductionTransformer::onsetLowerBoundCs;
    using ReductionTransformer::pushOutputToken;
    using ReductionTransformer::rewindInputDataFrom;
    auto setTime(int32_t t) -> void { currentTime = t; }
    [[nodiscard]] auto time() const -> int32_t { return currentTime; }
    auto data() -> std::vector<int32_t> & { return inputData; }
};

auto note(int32_t onset, int32_t durCs, int32_t pitch = 60) -> Token {
    return Token{onset, static_cast<int32_t>(Vocab::DurOffset) + durCs,
                 static_cast<int32_t>(Vocab::NoteOffset) + pitch};
}

struct GridFixture {
    LaunchpadGrid grid;
    std::map<int, uint8_t> leds;
    std::vector<OrchestrationMode> requested;
    int callbacks = 0;
    uint32_t now = 1000;

    GridFixture() {
        grid.set_led = [this](int midiNote, uint8_t colour) { leds[midiNote] = colour; };
        grid.accompaniment_callback = [this] { ++callbacks; };
        grid.mode_callback = [this](OrchestrationMode mode) {
            requested.push_back(mode);
            grid.setSelectedMode(mode); // what AppSession::setOrchestrationMode does
        };
        grid.setSelectedMode(OrchestrationMode::Jam);
        grid.refreshAllLeds();
    }

    auto press(int row, int col) -> void {
        now += 500;
        grid.handleInput(row, col, true, now);
    }
    auto colourOf(int row, int col) -> uint8_t {
        return leds.at(*LaunchpadProgrammerMap::noteFromPad(row, col));
    }
};

constexpr int kRow = LaunchpadGrid::kAccompRow;
/** Column of the polyphony-1 pad; polyphony n is kPoly + n - 1. */
constexpr int kPoly = LaunchpadGrid::kPolyphonyColFirst;

} // namespace

namespace virtual_orch_test {

TEST(AccompanimentMode, isJamLikeForOrchestration) {
    EXPECT_FALSE(isJamLike(OrchestrationMode::Edit));
    EXPECT_TRUE(isJamLike(OrchestrationMode::Jam));
    EXPECT_TRUE(isJamLike(OrchestrationMode::Accompaniment));
}

TEST(AccompanimentGrid, modePadsAreJamAccompanimentStepInFromTheLeft) {
    GridFixture f;
    EXPECT_EQ(LaunchpadGrid::modeForPad(LaunchpadGrid::kModeRow, 0), OrchestrationMode::Jam);
    EXPECT_EQ(LaunchpadGrid::modeForPad(LaunchpadGrid::kModeRow, 1), OrchestrationMode::Accompaniment);
    EXPECT_EQ(LaunchpadGrid::modeForPad(LaunchpadGrid::kModeRow, 2), OrchestrationMode::Edit);
    f.press(LaunchpadGrid::kModeRow, LaunchpadGrid::kAccompanimentCol);
    ASSERT_EQ(f.requested.size(), 1u);
    EXPECT_EQ(f.requested[0], OrchestrationMode::Accompaniment);
    EXPECT_EQ(f.colourOf(LaunchpadGrid::kModeRow, LaunchpadGrid::kAccompanimentCol),
              LaunchpadLighting::kWhite);
    EXPECT_EQ(f.colourOf(LaunchpadGrid::kModeRow, LaunchpadGrid::kJamCol), LaunchpadLighting::kOff);
}

TEST(AccompanimentGrid, startsWithNoCapAndTheOldToggleIsGone) {
    GridFixture f; // Jam
    EXPECT_FALSE(f.grid.isAccompanimentActive());
    EXPECT_EQ(f.grid.getMaxPolyphony(), 0) << "no cap until a pad is pressed";
    EXPECT_EQ(f.grid.effectivePolyphonyCap(), 0);
    for (int col = 0; col < LaunchpadGrid::kPolyphonyPadCount; ++col)
        EXPECT_EQ(f.colourOf(kRow, kPoly + col), LaunchpadLighting::kOff);
}

TEST(AccompanimentGrid, polyphonyPadsWorkInJamAndAccompaniment) { // and Step-in (theMonoPadWorksInStepInToo)
    // One pad (6,4): monophonic (max polyphony 1) on / off. Caps 2-4 (cols 5-7) were dropped.
    for (const auto mode: {OrchestrationMode::Jam, OrchestrationMode::Accompaniment}) {
        GridFixture f;
        f.grid.setMaxPolyphony(0);
        f.grid.setSelectedMode(mode);
        f.grid.setMaxPolyphony(0); // start without a cap in both modes
        for (int col = 1; col < 4; ++col) {
            f.press(kRow, kPoly + col); // the old caps 2-4: nothing
            EXPECT_EQ(f.grid.getMaxPolyphony(), 0) << "col " << kPoly + col;
        }
        f.press(kRow, kPoly + 0);
        EXPECT_EQ(f.grid.getMaxPolyphony(), 1);
        EXPECT_EQ(f.grid.effectivePolyphonyCap(), 1);
        EXPECT_EQ(f.colourOf(kRow, kPoly + 0), LaunchpadLighting::kYellow);
        f.press(kRow, kPoly + 0); // pressing it again clears the cap: unconstrained
        EXPECT_EQ(f.grid.getMaxPolyphony(), 0);
        EXPECT_EQ(f.grid.effectivePolyphonyCap(), 0);
        EXPECT_EQ(f.colourOf(kRow, kPoly + 0), LaunchpadLighting::kOff);
        EXPECT_EQ(f.callbacks, 2);

        f.press(kRow, 3); // not a polyphony pad (between register and polyphony)
        EXPECT_EQ(f.grid.getMaxPolyphony(), 0);
    }
}

TEST(AccompanimentGrid, theMonoPadWorksInStepInToo) {
    GridFixture f;
    f.grid.setSelectedMode(OrchestrationMode::Edit);
    f.press(kRow, kPoly + 0);
    EXPECT_EQ(f.grid.getMaxPolyphony(), 1);
    EXPECT_EQ(f.grid.effectivePolyphonyCap(), 1);
    EXPECT_EQ(f.callbacks, 1);
    EXPECT_EQ(f.colourOf(kRow, kPoly + 0), LaunchpadLighting::kYellow);
}

TEST(AccompanimentGrid, accompanimentDoesNotTurnMonoOnByItself) {
    {
        GridFixture f;
        f.grid.setSelectedMode(OrchestrationMode::Accompaniment);
        EXPECT_TRUE(f.grid.isAccompanimentActive());
        EXPECT_EQ(f.grid.getMaxPolyphony(), 0) << "no automatic monophony";
        EXPECT_EQ(f.grid.effectivePolyphonyCap(), 0);
        EXPECT_EQ(f.colourOf(kRow, kPoly + 0), LaunchpadLighting::kOff);
    }
    {
        GridFixture f;
        f.press(kRow, kPoly + 0); // Mono chosen in Jam
        f.grid.setSelectedMode(OrchestrationMode::Accompaniment);
        EXPECT_EQ(f.grid.getMaxPolyphony(), 1) << "kept";
        f.grid.setSelectedMode(OrchestrationMode::Jam); // back to Jam: the cap stays
        EXPECT_EQ(f.grid.effectivePolyphonyCap(), 1);
    }
}

TEST(AccompanimentGrid, polyphonyIsKeptAcrossModes) {
    GridFixture f;
    f.grid.setSelectedMode(OrchestrationMode::Accompaniment);
    f.press(kRow, kPoly + 0); // Mono on
    ASSERT_EQ(f.grid.getMaxPolyphony(), 1);

    f.grid.setSelectedMode(OrchestrationMode::Edit);
    EXPECT_FALSE(f.grid.isAccompanimentActive());
    EXPECT_EQ(f.grid.effectivePolyphonyCap(), 1) << "Mono applies in Step-in too";
    EXPECT_EQ(f.colourOf(kRow, kPoly + 0), LaunchpadLighting::kYellow);

    f.grid.setSelectedMode(OrchestrationMode::Accompaniment);
    EXPECT_EQ(f.grid.effectivePolyphonyCap(), 1) << "restored";
}

TEST(TdPress, everyTdLevelAndAutoPressCutsTheFuture) {
    GridFixture f;
    int cuts = 0;
    int32_t tdAtCut = -1;
    f.grid.td_callback = [&] {
        ++cuts;
        tdAtCut = TemporalDensity::get();
    };
    f.press(LaunchpadGrid::kTdRow, 1); // TD 16 (pads 8..128)
    EXPECT_EQ(cuts, 1);
    EXPECT_EQ(tdAtCut, 16) << "called after the level is set";
    f.press(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol); // AUTO on
    EXPECT_EQ(cuts, 2);
    EXPECT_EQ(tdAtCut, TemporalDensity::kAuto);
    f.press(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol); // AUTO off
    EXPECT_EQ(cuts, 3);
    f.press(LaunchpadGrid::kModeRow, LaunchpadGrid::kJamCol);
    f.press(kRow, kPoly + 2); // polyphony pad: no cut
    EXPECT_EQ(cuts, 3);
    f.press(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol); // back to AUTO for later tests
    EXPECT_TRUE(TemporalDensity::isAuto());
}

TEST(AccompanimentReduction, capRaisesTheNextOnsetToTheRightOffset) {
    ModelConfig config;
    StubReduction rt(config);
    rt.pushOutputToken(note(0, 100));  // ends 100
    rt.pushOutputToken(note(20, 60));  // ends 80
    rt.setTime(50);

    EXPECT_EQ(rt.onsetLowerBoundCs(), 50) << "no cap";
    rt.setMaxPolyphony(3);
    EXPECT_EQ(rt.onsetLowerBoundCs(), 50) << "room left";
    rt.setMaxPolyphony(2);
    EXPECT_EQ(rt.onsetLowerBoundCs(), 80) << "the next offset";
    rt.setMaxPolyphony(1);
    EXPECT_EQ(rt.onsetLowerBoundCs(), 100) << "two sounding, cap 1: the 2nd earliest offset";
    rt.setMaxPolyphony(0);
    EXPECT_EQ(rt.onsetLowerBoundCs(), 50);
}

TEST(AccompanimentReduction, keepQueueFlagFollowsTheSetter) {
    ModelConfig config;
    StubReduction rt(config);
    EXPECT_FALSE(rt.keepsQueueOnInput());
    rt.setKeepQueueOnInput(true);
    EXPECT_TRUE(rt.keepsQueueOnInput());
}

TEST(AccompanimentReduction, modeCutDropsGeneratedNotesFromTheCutAndSendsTheMarker) {
    ModelConfig config;
    StubReduction rt(config);
    rt.pushOutputToken(note(100, 50, 60)); // played
    rt.pushOutputToken(note(300, 50, 62)); // generated ahead
    rt.pushOutputToken(note(400, 50, 64));
    Token drained{};
    while (rt.outputTokenQueue.pull(drained)) {
    }

    EXPECT_FALSE(rt.consumeModeCut().has_value()) << "nothing pending";
    rt.requestModeCut(250);
    const auto cut = rt.consumeModeCut();
    ASSERT_TRUE(cut.has_value());
    EXPECT_EQ(*cut, 250);
    EXPECT_FALSE(rt.consumeModeCut().has_value()) << "consumed once";

    Token marker{};
    ASSERT_TRUE(rt.outputTokenQueue.pull(marker));
    EXPECT_TRUE(PedalClear::isPedalClear(marker));
    EXPECT_EQ(marker.time, 250);

    for (const auto &t: rt.getOutputHistory())
        if (t.note != static_cast<int32_t>(Vocab::ClearQueue))
            EXPECT_LT(t.time, 250) << "notes from the cut on are dropped";
}

TEST(AccompanimentReduction, rewindDropsContextEventsFromTheCutAndMovesTheClock) {
    ModelConfig config;
    StubReduction rt(config);
    // Stride 3 (time, duration, note): live note at 100, generated at 300 and 400, live at 200.
    rt.data() = {100, 1050, 11060, 300, 1050, 11062, 400, 1050, 11064, 200, 1050, 11067};
    rt.setTime(400);
    rt.rewindInputDataFrom(250);
    EXPECT_EQ(rt.data(), (std::vector<int32_t>{100, 1050, 11060, 200, 1050, 11067}));
    EXPECT_EQ(rt.time(), 250);
}

} // namespace virtual_orch_test
