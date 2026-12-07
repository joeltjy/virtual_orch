#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include <VirtualOrch/DensitySplit.h>
#include <VirtualOrch/OrchestraTdMeter.h>
#include <VirtualOrch/reduction/TdOnsetBias.h>

namespace {
/** The CD boost's version for one test (v2 = neither, v3 = sized, v4 = ramp), restored after. */
struct BoostMode {
    bool ramp, sized;
    BoostMode(bool r, bool z) : ramp(DensitySplit::CdController::boostRamp.load()), sized(DensitySplit::CdController::boostSized.load()) {
        DensitySplit::CdController::boostRamp.store(r);
        DensitySplit::CdController::boostSized.store(z);
    }
    ~BoostMode() {
        DensitySplit::CdController::boostRamp.store(ramp);
        DensitySplit::CdController::boostSized.store(sized);
    }
};
} // namespace


using DensitySplit::CdController;

namespace {

auto sigmoid(double x) -> double { return 1.0 / (1.0 + std::exp(-x)); }

/**
 * A toy pair of models for CD v2: each factor a smooth (or switch-like) function of its own lever, as the engines'
 * response curves report it, with the curves over offsets from the current lever values.
 */
struct Plant {
    bool tremoloPad = true;
    [[nodiscard]] static auto n(double alpha) -> double { return 1.0 + 3.0 * sigmoid(2.0 * (alpha - 2.0)); } // switch-like
    [[nodiscard]] static auto pSame(double beta) -> double { return sigmoid(-1.5 + beta); }
    [[nodiscard]] static auto q(double theta) -> double { return 0.5 * sigmoid(-3.0 + theta); }
    [[nodiscard]] static auto dur(double delta) -> double { return 30.0 * std::exp2(delta / 2.0); }

    [[nodiscard]] auto input(const CdController::State &st, double target) const -> CdController::Input {
        const auto &x = st.x;
        DensitySplit::Curve sc{}, bc{}, tc{}, dc{};
        for (int i = 0; i < DensitySplit::kCurveN; ++i) {
            const double d = DensitySplit::curveDelta(i);
            sc[static_cast<size_t>(i)] = n(x[CdController::Size] + d);
            bc[static_cast<size_t>(i)] = pSame(x[CdController::Beta] + d);
            tc[static_cast<size_t>(i)] = q(x[CdController::Tremolo] + d);
            dc[static_cast<size_t>(i)] = dur(x[CdController::Length] + d);
        }
        CdController::Input in;
        in.target = target;
        in.n = n(x[CdController::Size]);
        in.b = 1.0 / (1.0 - pSame(x[CdController::Beta]));
        in.t = tremoloPad ? DensitySplit::expectedT(q(x[CdController::Tremolo]), dur(x[CdController::Length])) : 1.0;
        in.sizeCurve = sc;
        in.sameCurve = bc;
        in.shapeDraws = 10;
        in.onsetDraws = 10;
        in.durCurve = dc;
        if (tremoloPad)
            in.tremoloCurve = tc;
        in.tremoloAvailable = tremoloPad;
        return in;
    }
    /** The CD the models make at these lever values. */
    [[nodiscard]] auto cd(const CdController::State &st) const -> double {
        const auto in = input(st, 1.0);
        return *in.b * *in.n * *in.t;
    }
};

auto run(CdController &c, const Plant &plant, double target, int ticks) -> void {
    for (int i = 0; i < ticks; ++i)
        c.tick(plant.input(c.current(), target));
}

} // namespace

TEST(DensitySplit, odTargetFromThePresetOrTdOverFourNeverAboveTd) {
    // the per-2 s controllers (OD v1): presets per second x 2
    DensitySplit::odV2.store(false);
    EXPECT_EQ(DensitySplit::odFor(64, 3), 6);
    EXPECT_EQ(DensitySplit::odFor(32, 0), 8);
    EXPECT_EQ(DensitySplit::odFor(8, 0), 2);
    EXPECT_EQ(DensitySplit::odFor(128, 0), 16);
    EXPECT_EQ(DensitySplit::odFor(8, 8), 8) << "CD at least 1";
    EXPECT_EQ(DensitySplit::odFor(TemporalDensity::kAuto, 2), TemporalDensity::kAuto);
    DensitySplit::odV2.store(true);
}

TEST(DensitySplit, odV2TargetsArePerSecond) {
    ASSERT_TRUE(DensitySplit::odV2.load());
    EXPECT_EQ(DensitySplit::odFor(64, 3), 3);
    EXPECT_EQ(DensitySplit::odFor(32, 0), 4) << "TD / 8: TD per 2 s, OD per s, CD 4";
    EXPECT_EQ(DensitySplit::odFor(8, 0), 1);
    EXPECT_EQ(DensitySplit::odFor(128, 0), 8);
    EXPECT_EQ(DensitySplit::odFor(8, 8), 4) << "CD = TD / (2 OD) at least 1";
    EXPECT_DOUBLE_EQ(DensitySplit::cdFor(32, 4), 4.0);
    DensitySplit::odOverride.store(3);
    EXPECT_EQ(DensitySplit::odFor(TemporalDensity::kAuto, 0), 3) << "set directly: no TD needed";
    EXPECT_DOUBLE_EQ(DensitySplit::cdFor(TemporalDensity::kAuto, 3), 0.0) << "TD auto: CD off";
    DensitySplit::odOverride.store(0);
}

TEST(DensitySplit, odV2MeasuresTheLastTenOnsetsInThreeSecondsAndNeedsFive) {
    using DensitySplit::measureOd;
    EXPECT_FALSE(measureOd({0, 50, 100, 150}).has_value()) << "4 onsets, no music before them: no reading yet";
    const auto sparse = measureOd({-400, 100, 200, 300});
    ASSERT_TRUE(sparse.has_value()) << "3 onsets in a full window: too sparse";
    EXPECT_TRUE(sparse->sparse);
    EXPECT_NEAR(sparse->od, 1.0, 1e-9) << "n / 3 s";
    const auto five = measureOd({0, 50, 100, 150, 200});
    ASSERT_TRUE(five.has_value());
    EXPECT_NEAR(five->od, 2.0, 1e-9) << "4 gaps of 0.5 s";
    EXPECT_EQ(five->n, 5);
    // a silence before the first onset is not counted: 5 onsets 0.1 s apart after a long gap
    const auto dense = measureOd({-1000, 1000, 1010, 1020, 1030, 1040});
    ASSERT_TRUE(dense.has_value());
    EXPECT_NEAR(dense->od, 10.0, 1e-9);
    // at most the last 10
    std::vector<int32_t> many;
    for (int i = 0; i < 30; ++i)
        many.push_back(i * (i < 20 ? 50 : 10)); // slow, then fast
    const auto last10 = measureOd(many);
    ASSERT_TRUE(last10.has_value());
    EXPECT_EQ(last10->n, 10);
    EXPECT_NEAR(last10->od, 10.0, 1e-9) << "the 10 newest, 0.1 s apart";
}

TEST(DensitySplit, odGuardTripsAfterTwoSecondsBeyondTwiceAndLastsTenOnsets) {
    DensitySplit::OdGuard g;
    const double target = 1.0;
    int32_t t = 0;
    bool tripped = false;
    for (; t < 190; t += 10)
        tripped = tripped || g.onOnset(t, 10.0, target);
    EXPECT_FALSE(tripped) << "1.8 s over: not yet";
    EXPECT_TRUE(g.onOnset(200, 10.0, target)) << "2 s over without a break";
    EXPECT_TRUE(g.active());
    for (int i = 0; i < DensitySplit::OdGuard::kGuardOnsets; ++i)
        g.onOnset(300 + i * 100, 10.0, target);
    EXPECT_FALSE(g.active()) << "10 onsets under the guard";
    // a break in the streak restarts it
    DensitySplit::OdGuard h;
    for (t = 0; t < 150; t += 10)
        h.onOnset(t, 10.0, target);
    h.onOnset(150, 1.5, target); // in range
    bool late = false;
    for (t = 160; t < 300; t += 10)
        late = late || h.onOnset(t, 10.0, target);
    EXPECT_FALSE(late) << "only 1.4 s since the break";
    // under a quarter trips too
    DensitySplit::OdGuard u;
    bool under = false;
    for (t = 0; t <= 200; t += 50)
        under = under || u.onOnset(t, 0.2, target);
    EXPECT_TRUE(under);
    EXPECT_EQ(u.lastSide(), -1);
    // 2.5x trips (5-7 / s at Solemn's 2 did not under the old 4x); 1.9x does not
    DensitySplit::OdGuard over, near;
    bool o = false, n = false;
    for (t = 0; t <= 200; t += 20) {
        o = o || over.onOnset(t, 2.5, target);
        n = n || near.onOnset(t, 1.9, target);
    }
    EXPECT_TRUE(o);
    EXPECT_FALSE(n);
    // the starved side stays at a quarter: 0.3x does not trip
    DensitySplit::OdGuard s;
    bool starved = false;
    for (t = 0; t <= 300; t += 50)
        starved = starved || s.onOnset(t, 0.3, target);
    EXPECT_FALSE(starved);
}

TEST(DensitySplit, odGammaControllerStepsDownWhenTooDenseAndHoldsInBandAndInTheGuard) {
    DensitySplit::OdGammaController c;
    DensitySplit::OdGammaController::Input in;
    in.target = 2.0;
    in.sensitivity = 0.5;
    in.reading = DensitySplit::OdReading{8.0, 10};
    const auto &a = c.tick(in);
    EXPECT_LT(a.step, 0.0) << "4x too dense: gamma down";
    const double g = a.gamma;
    in.guard = true;
    in.frontierCs = 50;
    EXPECT_DOUBLE_EQ(c.tick(in).gamma, g) << "frozen under the guard";
    in.guard = false;
    in.frontierCs = 200;
    EXPECT_EQ(c.tick(in).why, "settling") << "less than a window of music since the step";
    in.frontierCs = 400;
    in.reading = DensitySplit::OdReading{2.1, 10};
    EXPECT_DOUBLE_EQ(c.tick(in).gamma, g) << "at the target: gamma holds";
    EXPECT_EQ(c.current().why, "dead zone");
    in.frontierCs = 800;
    in.reading = DensitySplit::OdReading{4.0 / 3.0, 4, true}; // too sparse: no dead zone, gamma up
    EXPECT_GT(c.tick(in).step, 0.0);
    EXPECT_GE(c.current().gamma, DensitySplit::OdGammaController::kMinGamma);
    in.reading.reset();
    EXPECT_EQ(c.tick(in).why, "no reading");
}

TEST(DensitySplit, kernelGapIsZeroBelowTheTargetGapAndFallsAfter) {
    EXPECT_NEAR(TdOnsetBias::kernelGap(1.0f, 50.0f, 10), 0.0f, 1e-3f);
    EXPECT_LT(TdOnsetBias::kernelGap(1.0f, 50.0f, 150), -1.0f);
    EXPECT_FLOAT_EQ(TdOnsetBias::kernelGap(-1.0f, 50.0f, 1000), TdOnsetBias::kernelGap(-1.0f, 50.0f, 200)) << "held at 4 g*";
}

// CD v2: a regularised Gauss-Newton step over the response curves on the predicted CD
TEST(DensitySplit, cdReachesItsTargetInAFewUpdatesWithoutOvershoot) {
    CdController c;
    Plant plant;
    const double target = 6.0;
    int reached = -1;
    double worst = 0.0;
    for (int i = 0; i < 40; ++i) {
        c.tick(plant.input(c.current(), target));
        const double cd = plant.cd(c.current());
        worst = std::max(worst, cd);
        if (reached < 0 && std::abs(std::log2(cd / target)) <= 0.5)
            reached = i;
    }
    EXPECT_GE(reached, 0);
    EXPECT_LE(reached, 15) << "damped, but not a crawl";
    EXPECT_LT(worst, target * 1.6) << "no overshoot past the band";
    EXPECT_NEAR(std::log2(plant.cd(c.current()) / target), 0.0, 0.3);
    EXPECT_NEAR(std::log2(c.current().measured / plant.cd(c.current())), 0.0, 0.05)
        << "the prediction is the plant's CD (up to the curves' 0.25 grid)";
}

TEST(DensitySplit, cdMovesEveryLeverInProportionToItsGradient) {
    // the weighted Gauss-Newton step: with W = 1, step_k / step_j = g_k / g_j (alpha and beta here; theta's gradient
    // uses the share floor)
    CdController c;
    Plant plant;
    const auto &st = c.tick(plant.input(c.current(), 6.0));
    ASSERT_GT(std::abs(st.grad[CdController::Size]), 1e-3);
    ASSERT_GT(std::abs(st.grad[CdController::Beta]), 1e-3);
    EXPECT_NEAR(st.step[CdController::Size] / st.step[CdController::Beta],
                st.grad[CdController::Size] / st.grad[CdController::Beta], 1e-6);
    EXPECT_GT(st.step[CdController::Size], 0.0);
    EXPECT_GT(st.step[CdController::Beta], 0.0);
}

TEST(DensitySplit, cdLeversComeDownWhenTheTargetDrops) {
    CdController c;
    Plant plant;
    run(c, plant, 10.0, 40);
    const auto high = c.current().x;
    ASSERT_GT(std::abs(high[CdController::Size]) + std::abs(high[CdController::Beta]), 1.0);
    run(c, plant, 1.3, 80);
    EXPECT_LT(c.current().x[CdController::Size], high[CdController::Size]);
    EXPECT_LT(c.current().x[CdController::Beta], high[CdController::Beta]);
    EXPECT_NEAR(std::log2(plant.cd(c.current()) / 1.3), 0.0, 0.5);
}

TEST(DensitySplit, cdTriesTremoloEvenWhenTheOtAlmostNeverChoosesIt) {
    const BoostMode mode{false, false}; // the ordinary step on theta (in v4 theta is the ramp's)
    // the share floor: q ~ 1e-4 at theta 0, long notes (a tremolo note is worth several events): theta's gradient
    // sees a share of at least 0.05, so the step gives theta a real share at once
    struct RarePlant : Plant {
        [[nodiscard]] auto input(const CdController::State &st, double target) const -> CdController::Input {
            auto in = Plant::input(st, target);
            DensitySplit::Curve tc{}, dc{};
            for (int i = 0; i < DensitySplit::kCurveN; ++i) {
                tc[static_cast<size_t>(i)] = sigmoid(-9.0 + st.x[CdController::Tremolo] + DensitySplit::curveDelta(i));
                dc[static_cast<size_t>(i)] = 60.0;
            }
            in.tremoloCurve = tc;
            in.durCurve = dc;
            return in;
        }
    };
    CdController c;
    RarePlant plant;
    const auto &st = c.tick(plant.input(c.current(), 10.0));
    EXPECT_GT(st.step[CdController::Tremolo], 0.1) << "theta gets a share of the first step";
    EXPECT_GT(st.grad[CdController::Tremolo], 0.1);
}

TEST(DensitySplit, cdWithoutTheTremoloPadLeavesThetaAndDeltaAtRest) {
    CdController c;
    Plant plant;
    plant.tremoloPad = false;
    run(c, plant, 8.0, 40);
    EXPECT_DOUBLE_EQ(c.current().x[CdController::Tremolo], 0.0);
    EXPECT_DOUBLE_EQ(c.current().x[CdController::Length], 0.0);
    EXPECT_GT(c.current().x[CdController::Size], 0.0);
}

// Dec 6 2026: delta (every duration's tilt) reaches CD only through tremolo; once no tremolo plays its gradient is 0
// and the step left it where it was (the 14:21 log: 1.43 for the rest of the session, every note at the longest
// duration). It now relaxes halfway per update while it has no effect.
TEST(DensitySplit, cdLengthRelaxesWhenNoTremoloPlays) {
    const BoostMode mode{false, false}; // the ordinary step moves theta and delta
    CdController c;
    Plant plant;
    run(c, plant, 12.0, 30);
    const double high = c.current().x[CdController::Length];
    ASSERT_GT(high, 0.1) << "the tremolo pad on: delta lengthens the tremolo notes";
    plant.tremoloPad = false; // the tremolo is gone
    c.tick(plant.input(c.current(), 12.0));
    EXPECT_NEAR(c.current().x[CdController::Length], 0.5 * high, 1e-9) << "halfway per update";
    run(c, plant, 12.0, 12);
    EXPECT_DOUBLE_EQ(c.current().x[CdController::Length], 0.0);
    EXPECT_GT(c.current().x[CdController::Size], 0.0) << "the other levers carry on";
}

TEST(DensitySplit, cdAfterACappedStepWaitsTheSettleTimeBeforePushingTheSameWayAgain) {
    // a far target asks for more than kMaxStep: the step is capped, and the next one the same way waits settleCs of
    // music (the 16:21 log: alpha +1 per update for 4 updates, then CD 5-7 against 2)
    const BoostMode mode{false, false};
    CdController c;
    Plant plant;
    int32_t music = 0;
    auto in = plant.input(c.current(), 30.0);
    in.musicCs = music;
    auto before = c.current().x;
    c.tick(in);
    double moved = 0.0;
    for (int k = 0; k < 4; ++k)
        moved = std::max(moved, std::abs(c.current().x[static_cast<size_t>(k)] - before[static_cast<size_t>(k)]));
    ASSERT_NEAR(moved, CdController::kMaxStep, 1e-9) << "capped";
    before = c.current().x;
    music += 100; // 1 s later, still settling
    in = plant.input(c.current(), 30.0);
    in.musicCs = music;
    c.tick(in);
    EXPECT_EQ(c.current().x, before) << "no further push the same way";
    EXPECT_TRUE(c.current().pushHeld);
    // a move back (the target now below) is not held
    in = plant.input(c.current(), 1.0);
    in.musicCs = music + 50;
    c.tick(in);
    EXPECT_NE(c.current().x, before);
    // after the settle time it may push again
    c = CdController{};
    in = plant.input(c.current(), 30.0);
    in.musicCs = 0;
    c.tick(in);
    before = c.current().x;
    in = plant.input(c.current(), 30.0);
    in.musicCs = CdController::kSettleCs;
    c.tick(in);
    EXPECT_NE(c.current().x, before);
}

TEST(DensitySplit, cdStepsAreBoundedPerUpdate) {
    CdController c;
    Plant plant;
    for (int i = 0; i < 10; ++i) {
        const auto before = c.current().x;
        const auto why = c.tick(plant.input(c.current(), 30.0)).why;
        if (why.rfind("tremolo boost", 0) == 0 || why.rfind("tremolo cut", 0) == 0 || why.rfind("tremolo ramp", 0) == 0)
            continue; // the last-resort jump is meant to exceed the per-update step
        for (int k = 0; k < 4; ++k)
            EXPECT_LE(std::abs(c.current().x[static_cast<size_t>(k)] - before[static_cast<size_t>(k)]), CdController::kMaxStep + 1e-9);
    }
}

TEST(DensitySplit, cdHoldsWhileNotDrawingOrTheClockIsStopped) {
    CdController c;
    Plant plant;
    run(c, plant, 6.0, 3);
    const auto x = c.current().x;
    auto in = plant.input(c.current(), 20.0);
    in.drew = false;
    EXPECT_EQ(c.tick(in).why, "not drawing");
    in = plant.input(c.current(), 20.0);
    in.clockRunning = false;
    EXPECT_EQ(c.tick(in).why, "clock stopped");
    EXPECT_EQ(c.current().x, x);
}

TEST(DensitySplit, odControllerFollowsTheGapCurveToItsTarget) {
    // a model that wants 18 cs gaps (OD 11), peaky; the tilt moves E[gap]: the controller reaches OD 8 in a few updates
    const auto meanGap = [](double gamma) {
        // gaps 10..60 cs, model weights peaked at 18 cs, odds x (gap / 25)^-gamma
        double z = 0.0, e = 0.0;
        for (int g = 10; g <= 60; ++g) {
            const double lw = -0.5 * std::pow((g - 18) / 6.0, 2.0) - gamma * std::log(g / 25.0);
            const double w = std::exp(lw);
            z += w;
            e += w * g;
        }
        return e / z;
    };
    DensitySplit::OdController c;
    int reached = -1;
    for (int i = 0; i < 10; ++i) {
        DensitySplit::OdController::Input in;
        in.target = 8;
        DensitySplit::Curve curve{};
        for (int k = 0; k < DensitySplit::kCurveN; ++k)
            curve[static_cast<size_t>(k)] = meanGap(c.current().gamma + DensitySplit::curveDelta(k));
        in.gapCurve = curve;
        in.draws = 5;
        const auto &st = c.tick(in);
        const double od = 200.0 / meanGap(st.gamma);
        if (reached < 0 && std::abs(std::log2(od / 8.0)) <= 0.2)
            reached = i;
    }
    EXPECT_GE(reached, 0);
    EXPECT_LE(reached, 4);
    EXPECT_LT(c.current().gamma, 0.0) << "longer gaps: negative gamma";
}


// Iteration 11: an older curve is read at the lever's current value
TEST(DensitySplit, curvePoolShiftsOlderCurvesByTheLeverMove) {
    DensitySplit::CurvePool pool;
    DensitySplit::Curve c{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i)
        c[static_cast<size_t>(i)] = DensitySplit::curveDelta(i); // the response is the absolute lever value: x + delta
    pool.add(c, 5, 0.0);
    DensitySplit::Curve d{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i)
        d[static_cast<size_t>(i)] = 1.0 + DensitySplit::curveDelta(i); // the same response, now drawn at x = 1
    const auto p = pool.add(d, 5, 1.0);
    ASSERT_TRUE(p.has_value());
    EXPECT_NEAR((*p)[static_cast<size_t>(DensitySplit::kCurveZero)], 1.0, 1e-9);
    EXPECT_NEAR((*p)[static_cast<size_t>(DensitySplit::kCurveZero + 4)], 2.0, 1e-9);
    EXPECT_EQ(pool.draws(), 10);
}

// Iteration 12: the expected T is what the meter reads, for a steady stream with tremolo share q and length d
TEST(DensitySplit, expectedTMatchesTheMeter) {
    for (const int every: {2, 4, 10}) {
        for (const int dur: {50, 200, 600}) {
            std::vector<OrchestraTdMeter::Note> notes;
            for (int i = 0; i < 400; ++i)
                notes.push_back({i * 25, dur, i % every == 0, i});
            double events = 0.0, count = 0.0;
            for (int end = 2000; end <= 8000; end += 10) {
                std::vector<OrchestraTdMeter::Note> upTo;
                for (const auto &n: notes)
                    if (n.onsetCs <= end)
                        upTo.push_back(n);
                const auto r = OrchestraTdMeter::measureNotes(upTo, end);
                events += r->events;
                count += r->notes;
            }
            const double q = 1.0 / every;
            EXPECT_NEAR(std::log2(DensitySplit::expectedT(q, dur) / (events / count)), 0.0, 0.1)
                << "q " << q << " d " << dur;
        }
    }
}

// Bracketing: a switch-like response (dense above gamma -4.3, sparse below) is bisected, not stepped across in 1.5s
TEST(DensitySplit, odGammaControllerBisectsASwitchLikeResponse) {
    DensitySplit::OdGammaController c;
    DensitySplit::OdGammaController::Input in;
    in.target = 3.0;
    in.sensitivity = 0.05;
    const auto plant = [](double gamma) { return gamma > -2.3 ? 8.0 : 1.0; };
    std::vector<double> gammas;
    for (int i = 0; i < 80; ++i) {
        const double od = plant(c.current().gamma);
        in.reading = DensitySplit::OdReading{od, od < 4.0 / 3.0 ? 3 : 10, od < 4.0 / 3.0};
        in.frontierCs = i * 100; // an update a second of music
        gammas.push_back(c.tick(in).gamma);
    }
    // it ends at the cliff, within a quarter of a unit, instead of swinging between the floor and the step's far side
    EXPECT_NEAR(gammas.back(), -2.3, 0.25);
    EXPECT_TRUE(c.current().why == "bracket" || c.current().why == "settling") << c.current().why;
}

TEST(DensitySplit, odGammaControllerConvergesOnASmoothResponse) {
    DensitySplit::OdGammaController c;
    DensitySplit::OdGammaController::Input in;
    in.target = 4.0;
    in.sensitivity = 0.2;
    const auto plant = [](double gamma) { return 4.0 * std::exp2(0.25 * (gamma + 2.0)); }; // OD 4 at gamma -2
    for (int i = 0; i < 80; ++i)
        c.tick({4.0, DensitySplit::OdReading{plant(c.current().gamma), 10, false}, 0.25, true, false, false, i * 100});
    EXPECT_NEAR(std::log2(plant(c.current().gamma) / 4.0), 0.0, 1.0 / 3.0) << "in the dead zone of 10 onsets";
}

TEST(DensitySplit, odGammaBracketIsForgottenAfterAWindowOfMusic) {
    DensitySplit::OdGammaController c;
    DensitySplit::OdGammaController::Input in;
    in.target = 4.0;
    in.sensitivity = 0.2;
    in.reading = DensitySplit::OdReading{12.0, 10, false};
    in.frontierCs = 0;
    c.tick(in); // too dense at the warm start
    ASSERT_TRUE(c.current().denseAt.has_value());
    in.reading = DensitySplit::OdReading{1.0, 3, true};
    in.frontierCs = 700; // more than two windows of music later, too sparse
    c.tick(in);
    EXPECT_FALSE(c.current().denseAt.has_value()) << "the dense bound is older than two windows: forgotten";
    EXPECT_NE(c.current().why, "bracket");
}

TEST(DensitySplit, odGammaDropsAStaleBoundWhenTheBracketCollapsesOnOneSide) {
    // the music got sparser: the old dense bound (gamma 1) no longer holds, every gamma up to it reads too sparse
    DensitySplit::OdGammaController c;
    DensitySplit::OdGammaController::Input in;
    in.target = 4.0;
    in.sensitivity = 0.2;
    in.reading = DensitySplit::OdReading{12.0, 10, false};
    c.tick(in); // gamma 1 (warm start) too dense
    for (int i = 1; i < 40; ++i) {
        in.frontierCs = i * 100;
        in.reading = DensitySplit::OdReading{2.0, 6, false}; // too sparse at every gamma now
        c.tick(in);
    }
    EXPECT_GT(c.current().gamma, 1.5) << "past the stale dense bound";
}

TEST(DensitySplit, odGammaActsOnAPersistentErrorInsideTheDeadZone) {
    DensitySplit::OdGammaController c;
    DensitySplit::OdGammaController::Input in;
    in.target = 2.0;
    in.sensitivity = 0.2;
    in.reading = DensitySplit::OdReading{1.5, 5, false}; // 0.42 under: inside the dead zone of 5 onsets (0.5)
    EXPECT_EQ(c.tick(in).why, "dead zone") << "once: could be counting noise";
    in.frontierCs = 100;
    EXPECT_GT(c.tick(in).step, 0.0) << "twice on the same side: act";
}

// The last-resort tremolo boost: a high target, tremolo on, the counted CD stuck under the band -> theta doubles and holds
TEST(DensitySplit, cdTremoloBoostWhenStuckUnderAHighTarget) {
    const BoostMode mode{false, false};
    DensitySplit::CdController c;
    DensitySplit::CdController::Input in;
    in.target = 16.0;
    in.tremoloAvailable = true;
    DensitySplit::Curve flatN{}, flatSame{}, dur{}, trem{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        flatN[static_cast<size_t>(i)] = 16.0; // the prediction says on target ...
        flatSame[static_cast<size_t>(i)] = 0.0;
        dur[static_cast<size_t>(i)] = 15.0;
        trem[static_cast<size_t>(i)] = 0.01;
    }
    in.sizeCurve = flatN;
    in.sameCurve = flatSame;
    in.durCurve = dur;
    in.tremoloCurve = trem;
    in.shapeDraws = in.onsetDraws = 5;
    in.b = 1.0;
    in.n = 2.0; // ... while 2 play
    in.t = 1.0;
    double theta = 0.0;
    for (int i = 0; i < DensitySplit::CdController::kBoostAfterUpdates; ++i)
        theta = c.tick(in).x[DensitySplit::CdController::Tremolo];
    EXPECT_GE(theta, DensitySplit::CdController::kBoostFirstTheta) << "a substantial first jump after the stuck updates";
    EXPECT_EQ(c.current().why, "tremolo boost (stuck under the band)");
    const double boosted = theta;
    theta = c.tick(in).x[DensitySplit::CdController::Tremolo];
    EXPECT_GE(theta, boosted) << "held while still under the band";
    for (int i = 0; i < DensitySplit::CdController::kBoostAfterUpdates; ++i)
        theta = c.tick(in).x[DensitySplit::CdController::Tremolo];
    EXPECT_GE(theta, boosted + DensitySplit::CdController::kBoostStep - 1e-9) << "still stuck: + kBoostStep";
    in.n = 16.0; // the counted CD reaches the band: the hold lets go
    c.tick(in);
    EXPECT_DOUBLE_EQ(c.current().thetaFloor, 0.0);
    in.n = 40.0; // and an overshoot halves theta after kCutAfterUpdates
    const double high = c.current().x[DensitySplit::CdController::Tremolo];
    for (int i = 0; i < DensitySplit::CdController::kCutAfterUpdates; ++i)
        c.tick(in);
    EXPECT_LT(c.current().x[DensitySplit::CdController::Tremolo], high);
}

TEST(DensitySplit, cdTremoloBoostIsCappedAndAFarOvershootCutsAtOnceButNotTwiceInARow) {
    const BoostMode mode{false, false};
    DensitySplit::CdController c;
    DensitySplit::CdController::Input in;
    in.target = 16.0;
    in.tremoloAvailable = true;
    DensitySplit::Curve flatN{}, flatSame{}, dur{}, trem{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        flatN[static_cast<size_t>(i)] = 16.0;
        flatSame[static_cast<size_t>(i)] = 0.0;
        dur[static_cast<size_t>(i)] = 15.0;
        trem[static_cast<size_t>(i)] = 0.01;
    }
    in.sizeCurve = flatN;
    in.sameCurve = flatSame;
    in.durCurve = dur;
    in.tremoloCurve = trem;
    in.shapeDraws = in.onsetDraws = 5;
    in.b = 1.0;
    in.n = 2.0;
    in.t = 1.0;
    for (int i = 0; i < 40; ++i)
        c.tick(in);
    EXPECT_LE(c.current().thetaFloor, DensitySplit::CdController::kBoostMaxTheta + 1e-9) << "boosts stop at the cap";
    in.n = 40.0; // > 2x the target: cut on the first update
    const double before = c.current().x[DensitySplit::CdController::Tremolo];
    EXPECT_EQ(c.tick(in).why, "tremolo cut (over the band)");
    const double once = c.current().x[DensitySplit::CdController::Tremolo];
    EXPECT_LT(once, before);
    EXPECT_NE(c.tick(in).why, "tremolo cut (over the band)") << "the cooldown: not again on the next update";
}

TEST(DensitySplit, cdNoTremoloBoostForLowTargetsOrWithoutTheTremoloPad) {
    DensitySplit::CdController c;
    DensitySplit::CdController::Input in;
    in.target = 4.0; // under kBoostMinTarget
    in.tremoloAvailable = true;
    DensitySplit::Curve n{}, same{}, dur{}, trem{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        n[static_cast<size_t>(i)] = 4.0;
        same[static_cast<size_t>(i)] = 0.0;
        dur[static_cast<size_t>(i)] = 15.0;
        trem[static_cast<size_t>(i)] = 0.01;
    }
    in.sizeCurve = n;
    in.sameCurve = same;
    in.durCurve = dur;
    in.tremoloCurve = trem;
    in.shapeDraws = in.onsetDraws = 5;
    in.b = 1.0;
    in.n = 1.0;
    in.t = 1.0;
    for (int i = 0; i < 10; ++i)
        c.tick(in);
    EXPECT_NE(c.current().why, "tremolo boost (stuck under the band)");
    EXPECT_DOUBLE_EQ(c.current().thetaFloor, 0.0);
}

TEST(DensitySplit, cdTremoloBoostWaitsTheSettleTimeBeforeJudgingAgain) {
    const BoostMode mode{false, false};
    using CC = DensitySplit::CdController;
    CC c;
    CC::Input in;
    in.target = 16.0;
    in.tremoloAvailable = true;
    DensitySplit::Curve flatN{}, flatSame{}, dur{}, trem{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        flatN[static_cast<size_t>(i)] = 16.0;
        flatSame[static_cast<size_t>(i)] = 0.0;
        dur[static_cast<size_t>(i)] = 15.0;
        trem[static_cast<size_t>(i)] = 0.01;
    }
    in.sizeCurve = flatN;
    in.sameCurve = flatSame;
    in.durCurve = dur;
    in.tremoloCurve = trem;
    in.shapeDraws = in.onsetDraws = 5;
    in.b = 1.0;
    in.n = 2.0; // stuck under the band throughout
    in.t = 1.0;
    int32_t t = 1000;
    for (int i = 0; i < CC::kBoostAfterUpdates; ++i, t += 100) {
        in.musicCs = t;
        c.tick(in);
    }
    ASSERT_EQ(c.current().why, "tremolo boost (stuck under the band)");
    const int32_t boostedAt = t - 100;
    const double boosted = c.current().thetaFloor;
    // updates every 1 s of music: inside the settle time, no second boost however long it stays stuck
    for (; t < boostedAt + CC::kSettleCs; t += 100) {
        in.musicCs = t;
        EXPECT_NE(c.tick(in).why, "tremolo boost again (still under)") << "at " << t;
        EXPECT_DOUBLE_EQ(c.current().thetaFloor, boosted);
    }
    // after it, the stuck count starts afresh: kBoostAfterUpdates more updates for the next boost
    bool again = false;
    for (int i = 0; i < CC::kBoostAfterUpdates; ++i, t += 100) {
        in.musicCs = t;
        again = c.tick(in).why == "tremolo boost again (still under)";
    }
    EXPECT_TRUE(again);
}

TEST(DensitySplit, cdOvershootCutJudgesThePredictedCdEvenWhileSettling) {
    const BoostMode mode{false, false};
    using CC = DensitySplit::CdController;
    CC c;
    CC::Input in;
    in.target = 8.0;
    in.tremoloAvailable = true;
    DensitySplit::Curve size{}, same{}, dur{}, trem{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        size[static_cast<size_t>(i)] = 2.0;
        same[static_cast<size_t>(i)] = 0.0;
        dur[static_cast<size_t>(i)] = 15.0;
        trem[static_cast<size_t>(i)] = 0.01;
    }
    in.sizeCurve = size;
    in.sameCurve = same;
    in.durCurve = dur;
    in.tremoloCurve = trem;
    in.shapeDraws = in.onsetDraws = 5;
    in.b = 1.0;
    in.n = 2.0; // the counted CD 2: stuck under 8
    in.t = 1.0;
    int32_t t = 1000;
    for (int i = 0; i < CC::kBoostAfterUpdates; ++i, t += 100) {
        in.musicCs = t;
        c.tick(in);
    }
    ASSERT_EQ(c.current().why, "tremolo boost (stuck under the band)");
    const double boosted = c.current().x[CC::Tremolo];
    // inside the settle time: the counted CD reaches the band (8), while the prediction already reads ~2 x 16 = 32
    in.n = 8.0;
    for (int i = 0; i < DensitySplit::kCurveN; ++i)
        size[static_cast<size_t>(i)] = 16.0;
    in.sizeCurve = size;
    bool cut = false;
    // (the curves are pooled over cdPool updates: the prediction passes the band on the 2nd, the cut after 2 more)
    for (int i = 0; i < CC::kCutAfterUpdates + 3 && ! cut; ++i, t += 100) {
        in.musicCs = t;
        cut = c.tick(in).why == "tremolo cut (over the band)";
    }
    EXPECT_TRUE(cut) << "cut on the prediction while the counted CD (8) is still in the band";
    EXPECT_LT(c.current().x[CC::Tremolo], boosted);
}

TEST(DensitySplit, cdSizedBoostMovesThetaByWhatClosesTheCountedGap) {
    const BoostMode mode{false, true};
    using CC = DensitySplit::CdController;
    CC c;
    CC::Input in;
    in.target = 16.0;
    in.tremoloAvailable = true;
    DensitySplit::Curve size{}, same{}, dur{}, trem{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        size[static_cast<size_t>(i)] = 8.0;
        same[static_cast<size_t>(i)] = 0.0;
        dur[static_cast<size_t>(i)] = 100.0;
        // a steep tremolo curve: 2% now, +5% per 0.25 of theta
        trem[static_cast<size_t>(i)] = std::clamp(0.02 + 0.05 * (i - DensitySplit::kCurveZero), 0.0, 1.0);
    }
    in.sizeCurve = size;
    in.sameCurve = same;
    in.durCurve = dur;
    in.tremoloCurve = trem;
    in.shapeDraws = in.onsetDraws = 5;
    in.b = 1.0;
    in.n = 8.0; // counted 8 against 16 (under the band): T has to double
    in.t = 1.0;
    for (int i = 0; i < CC::kBoostAfterUpdates; ++i)
        c.tick(in);
    ASSERT_EQ(c.current().why, "tremolo boost (stuck under the band)");
    const double theta = c.current().x[CC::Tremolo];
    EXPECT_GE(theta, CC::kBoostMinJump - 1e-9);
    EXPECT_LE(theta, 3.0) << "a steep curve needs a small jump (with the ordinary step), not the 30% share's 6";
}

TEST(DensitySplit, cdRampStepsThetaSlowlyAndCutsOnThePrediction) {
    using CC = DensitySplit::CdController;
    const BoostMode mode{true, false};
    CC c;
    CC::Input in;
    in.target = 16.0;
    in.tremoloAvailable = true;
    DensitySplit::Curve size{}, same{}, dur{};
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        size[static_cast<size_t>(i)] = 2.0;
        same[static_cast<size_t>(i)] = 0.0;
        dur[static_cast<size_t>(i)] = 15.0;
    }
    // the OT's share at theta: 0.1% at 0, odds x e^theta (a logit bonus); the curve is around the current theta
    const auto tremAround = [](double theta) {
        DensitySplit::Curve trem{};
        for (int i = 0; i < DensitySplit::kCurveN; ++i) {
            const double odds = 0.001 / 0.999 * std::exp(theta + DensitySplit::curveDelta(i));
            trem[static_cast<size_t>(i)] = odds / (1.0 + odds);
        }
        return trem;
    };
    in.sizeCurve = size;
    in.sameCurve = same;
    in.durCurve = dur;
    in.shapeDraws = in.onsetDraws = 5;
    in.b = 1.0;
    in.n = 2.0; // counted 2 against 16: stuck
    in.t = 1.0;
    int32_t t = 1000;
    const auto tick = [&] {
        in.tremoloCurve = tremAround(c.current().x[CC::Tremolo]);
        in.musicCs = t;
        t += 100;
        const auto w = c.tick(in).why;
        return w;
    };
    std::string why;
    for (int i = 0; i < CC::kBoostAfterUpdates; ++i)
        why = tick();
    ASSERT_EQ(why, "tremolo ramp (stuck under the band)");
    const double first = c.current().x[CC::Tremolo];
    EXPECT_GE(first, 2.5) << "past the dead zone (a 2% share: theta ~3)";
    EXPECT_LE(first, 4.5) << "not the 6-8 jump";
    const int32_t rampedAt = t - 100;
    // inside the settle time: no ramp step (the ordinary step may still move theta)
    while (t < rampedAt + CC::kSettleCs)
        EXPECT_NE(tick(), "tremolo ramp again (still under)") << "at " << t;
    // after it, still stuck: one more step
    bool again = false;
    for (int i = 0; i < 3 && ! again; ++i)
        again = tick() == "tremolo ramp again (still under)";
    EXPECT_TRUE(again);
    // the prediction over the band while the counted CD still reads 2 (it lags): cut
    for (int i = 0; i < DensitySplit::kCurveN; ++i)
        size[static_cast<size_t>(i)] = 40.0;
    in.sizeCurve = size;
    bool cut = false;
    for (int i = 0; i < 6 && ! cut; ++i)
        cut = tick() == "tremolo cut (over the band)";
    EXPECT_TRUE(cut) << "cut on the prediction though the counted CD lags under the band";
}
