#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>

#include <VirtualOrch/LaunchpadGrid.h>
#include <VirtualOrch/PerformanceActivity.h>
#include <VirtualOrch/RegisterRange.h>
#include <VirtualOrch/TemporalDensity.h>
#include <VirtualOrch/reduction/AnticipationSampler.h>
#include <VirtualOrch/reduction/DenseTypes.h>

namespace {

struct Pads {
    LaunchpadGrid grid;
    std::map<int, uint8_t> leds;
    uint32_t now = 1000;
    int32_t tdBefore = TemporalDensity::get();
    Pads() {
        grid.set_led = [this](int note, uint8_t colour) { leds[note] = colour; };
        grid.setSelectedMode(OrchestrationMode::Jam);
        grid.refreshAllLeds();
    }
    ~Pads() {
        // the register is global: leave it as the default
        if (! RegisterRange::isAuto())
            press(LaunchpadGrid::kRegisterRow, LaunchpadGrid::kSideCol);
        // so is TD (a register choice may have switched it to AUTO)
        const auto &levels = TemporalDensity::kLevels;
        if (const auto it = std::find(levels.begin(), levels.end(), tdBefore); it != levels.end())
            press(LaunchpadGrid::kTdRow, static_cast<int>(it - levels.begin()));
        else
            tdAutoOn();
    }
    auto tdAutoOff() -> void {
        if (TemporalDensity::isAuto())
            press(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol);
    }
    auto tdAutoOn() -> void {
        if (! TemporalDensity::isAuto())
            press(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol);
    }
    auto press(int row, int col) -> void {
        now += 500;
        grid.handleInput(row, col, true, now);
    }
    auto colourOf(int row, int col) -> uint8_t {
        return leds.at(*LaunchpadProgrammerMap::noteFromPad(row, col));
    }
};

} // namespace

namespace virtual_orch_test {

TEST(RegisterRange, rangesFollowTheSpecWithC4AsMidi60) {
    EXPECT_EQ(RegisterRange::lowPitch(RegisterRange::kLow), 30) << "F#1: C4 - 2.5 octaves";
    EXPECT_EQ(RegisterRange::highPitch(RegisterRange::kLow), 52) << "E3";
    EXPECT_EQ(RegisterRange::lowPitch(RegisterRange::kMedium), 55) << "G3";
    EXPECT_EQ(RegisterRange::highPitch(RegisterRange::kMedium), 74) << "D5";
    EXPECT_EQ(RegisterRange::lowPitch(RegisterRange::kHigh), 77) << "F5";
    EXPECT_EQ(RegisterRange::highPitch(RegisterRange::kHigh), 90) << "F#6: C4 + 2.5 octaves";
    EXPECT_EQ(RegisterRange::lowPitch(RegisterRange::kAuto), 30);
    EXPECT_EQ(RegisterRange::highPitch(RegisterRange::kAuto), 90);
}

TEST(RegisterRange, aRegisterPressAsksTheAppToCutTheFuture) {
    Pads pads;
    int calls = 0;
    pads.grid.register_callback = [&] { ++calls; };
    pads.press(LaunchpadGrid::kRegisterRow, 0); // LOW
    EXPECT_EQ(calls, 1);
    pads.press(LaunchpadGrid::kRegisterRow, LaunchpadGrid::kSideCol); // AUTO
    EXPECT_EQ(calls, 2);
    pads.grid.register_callback = nullptr; // `calls` goes before `pads`
}

TEST(RegisterRange, maskNoteBlockLimitsEveryInstrumentBand) {
    Pads pads;
    pads.press(LaunchpadGrid::kRegisterRow, 0); // LOW
    ASSERT_EQ(RegisterRange::get(), RegisterRange::kLow);
    std::vector<float> logits(11000 + 5 * 128 + 200, 0.0f);
    RegisterRange::maskNoteBlock(logits, 11000, 5);
    for (int instr = 0; instr < 5; ++instr)
        for (int pitch = 0; pitch < 128; ++pitch)
            EXPECT_EQ(std::isfinite(logits[11000 + instr * 128 + pitch]), pitch >= 30 && pitch <= 52)
                << instr << "/" << pitch;
    EXPECT_TRUE(std::isfinite(logits[0])) << "ids outside the note block are untouched";
    EXPECT_TRUE(std::isfinite(logits.back()));
}

TEST(RegisterRange, maskNoteBlockLeavesTheLogitsAloneWhenNothingWouldBeLeft) {
    Pads pads;
    pads.press(LaunchpadGrid::kRegisterRow, 2); // HIGH: 77..90
    std::vector<float> logits(11000 + 128, -INFINITY);
    for (int pitch = 36; pitch <= 60; ++pitch) // the model may only play 36..60 here
        logits[11000 + pitch] = 0.0f;
    RegisterRange::maskNoteBlock(logits, 11000, 1);
    EXPECT_TRUE(std::isfinite(logits[11000 + 50])) << "the register conflicts: generate anyway";
}

TEST(RegisterRange, autoKeepsTheReductionWithinTwoAndAHalfOctavesOfC4) {
    EXPECT_TRUE(RegisterRange::isAuto());
    std::vector<float> logits(11000 + 128, 0.0f);
    RegisterRange::maskNoteBlock(logits, 11000, 1);
    for (int pitch = 0; pitch < 128; ++pitch)
        EXPECT_EQ(std::isfinite(logits[11000 + pitch]), pitch >= 30 && pitch <= 90) << pitch;
}

TEST(RegisterGrid, padsSelectTheRegisterAndAutoRestoresTheLastOne) {
    Pads pads;
    EXPECT_TRUE(RegisterRange::isAuto());
    EXPECT_EQ(pads.colourOf(LaunchpadGrid::kRegisterRow, LaunchpadGrid::kSideCol),
              LaunchpadLighting::kGreen) << "AUTO on";
    for (int col = 0; col < 3; ++col)
        EXPECT_EQ(pads.colourOf(6, col), LaunchpadLighting::kOff);

    pads.press(6, 0);
    EXPECT_EQ(RegisterRange::get(), RegisterRange::kLow);
    EXPECT_NE(pads.colourOf(6, 0), LaunchpadLighting::kOff);
    EXPECT_EQ(pads.colourOf(6, 1), LaunchpadLighting::kOff);
    EXPECT_EQ(pads.colourOf(6, LaunchpadGrid::kSideCol), LaunchpadLighting::kRed) << "AUTO off";

    pads.press(6, 2);
    EXPECT_EQ(RegisterRange::get(), RegisterRange::kHigh);

    pads.press(6, LaunchpadGrid::kSideCol); // AUTO on: no limit
    EXPECT_TRUE(RegisterRange::isAuto());
    for (int col = 0; col < 3; ++col)
        EXPECT_EQ(pads.colourOf(6, col), LaunchpadLighting::kOff);
    pads.press(6, LaunchpadGrid::kSideCol); // AUTO off: back to the last selection
    EXPECT_EQ(RegisterRange::get(), RegisterRange::kHigh);
}

TEST(RegisterGrid, worksInEditModeToo) {
    Pads pads;
    pads.grid.setSelectedMode(OrchestrationMode::Edit);
    pads.press(6, 1);
    EXPECT_EQ(RegisterRange::get(), RegisterRange::kMedium);
}

TEST(RegisterGrid, aRegisterSwitchesTdToAuto) {
    Pads pads;
    int tdCalls = 0;
    pads.grid.td_callback = [&] { ++tdCalls; };
    pads.tdAutoOff();
    tdCalls = 0;
    ASSERT_EQ(TemporalDensity::get(), TemporalDensity::kDefault);

    pads.press(6, 0); // LOW
    EXPECT_TRUE(TemporalDensity::isAuto());
    EXPECT_EQ(tdCalls, 1) << "the app cuts the future for the TD change too";
    EXPECT_EQ(pads.colourOf(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol), LaunchpadLighting::kGreen);

    pads.press(LaunchpadGrid::kTdRow, 1); // a TD level can still be picked
    EXPECT_EQ(TemporalDensity::get(), 16);
    pads.press(6, 2); // another register: AUTO again
    EXPECT_TRUE(TemporalDensity::isAuto());

    pads.press(LaunchpadGrid::kTdRow, 1);
    pads.press(6, LaunchpadGrid::kSideCol); // register AUTO on: TD is left alone
    EXPECT_EQ(TemporalDensity::get(), 16);
    pads.press(6, LaunchpadGrid::kSideCol); // register AUTO off (HIGH): TD AUTO
    EXPECT_TRUE(TemporalDensity::isAuto());
    pads.grid.td_callback = nullptr;
}

TEST(RegisterGrid, thePressesAreLoggedInWords) {
    using K = PerformanceActivity::LaunchpadAction::Kind;
    const auto name = [](int32_t) { return juce::String(); };
    EXPECT_EQ(PerformanceActivity::describe({K::Register, 0, 1, false, false}, name),
              "Register LOW (A0 to E3)");
    EXPECT_EQ(PerformanceActivity::describe({K::Register, 0, 2, false, false}, name),
              "Register MEDIUM (G3 to D5)");
    EXPECT_EQ(PerformanceActivity::describe({K::Register, 0, 3, false, false}, name),
              "Register HIGH (F5 to C8)");
    EXPECT_EQ(PerformanceActivity::describe({K::RegisterAuto, 0, 0, true, false}, name),
              "Register AUTO on (no limit)");
    EXPECT_EQ(PerformanceActivity::describe({K::Polyphony, 0, 0, false, false}, name),
              "Max polyphony off");

    Pads pads;
    pads.tdAutoOn(); // only the register lines below
    std::vector<juce::String> lines;
    pads.grid.action_callback = [&](const PerformanceActivity::LaunchpadAction &a) {
        lines.push_back(PerformanceActivity::describe(a, name));
    };
    pads.press(6, 0);
    pads.press(6, LaunchpadGrid::kSideCol);
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_EQ(lines[0], "Register LOW (A0 to E3)");
    EXPECT_EQ(lines[1], "Register AUTO on (no limit)");
    // ~Pads presses TD AUTO again: the callback must not write into `lines`, destroyed before `pads` (ASAN:
    // heap-use-after-free, which later crashed ReplayDriver / Rerun in the full suite)
    pads.grid.action_callback = nullptr;
}

TEST(RegisterSampler, theShapedPitchMaskFollowsTheRegisterBounds) {
    AnticipationSampler s(AnticipationSampler::kDenseVelocityBase);
    AnticipationSampler::Context ctx;
    ctx.pitchLow = 73;
    ctx.pitchHigh = 108;
    const std::vector<float> logits(11776, 0.0f);
    const auto note = s.masked(2, logits, ctx);
    for (size_t i = 0; i < note.size(); ++i) {
        const bool legal = i >= 11128 + 73 && i <= 11128 + 108;
        EXPECT_EQ(std::isfinite(note[i]), legal) << i;
    }
    for (int n = 0; n < 300; ++n) {
        const auto p = s.sample(2, logits, ctx, 1.0f, 1.0f);
        EXPECT_GE(p - 11128, 73);
        EXPECT_LE(p - 11128, 108);
    }
    // an impossible range falls back to the piano range
    ctx.pitchLow = 120;
    ctx.pitchHigh = 125;
    const auto fallback = s.masked(2, logits, ctx);
    EXPECT_TRUE(std::isfinite(fallback[11128 + 60]));
}

} // namespace virtual_orch_test
