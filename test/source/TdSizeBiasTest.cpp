#include <gtest/gtest.h>

#include <VirtualOrch/reduction/TdController.h>
#include <VirtualOrch/reduction/TdSizeBias.h>

// Hybrid v1.4's order far under the target (Nov 26 2026): tremolo first, then the size bias, then gamma.
TEST(TdSizeBias, farUnderItWaitsOneUpdateThenGrows) {
    TdSizeBias s;
    EXPECT_TRUE(s.tick(32, 4.0).held) << "first update far under: tremolo first";
    EXPECT_DOUBLE_EQ(s.current().bonus, 0.0);
    s.tick(32, 4.0);
    EXPECT_DOUBLE_EQ(s.current().bonus, TdSizeBias::kGain * 2.0) << "then it grows by kGain x error";
    for (int i = 0; i < 20; ++i)
        s.tick(32, 4.0);
    EXPECT_DOUBLE_EQ(s.current().bonus, TdSizeBias::kMax);
}

TEST(TdSizeBias, atOrAboveTheTargetItOnlyDecaysAndNeverGoesNegative) {
    TdSizeBias s;
    s.tick(32, 20.0); // a little under: grows at once (not far under: no hold)
    const double up = s.current().bonus;
    EXPECT_GT(up, 0.0);
    s.tick(32, 64.0);
    EXPECT_DOUBLE_EQ(s.current().bonus, up * TdSizeBias::kDecay);
    for (int i = 0; i < 30; ++i)
        s.tick(32, 128.0);
    EXPECT_DOUBLE_EQ(s.current().bonus, 0.0);
    // TD 4 and below, and AUTO: no size bias
    TdSizeBias low;
    low.tick(4, 0.5);
    EXPECT_DOUBLE_EQ(low.current().bonus, 0.0);
}

TEST(TdSizeBias, gammaWaitsForTremoloThenSizeInV14) {
    TdController c;
    c.setFarUnderHoldTicks(2);
    c.tick({32, 4.0, 0.3, true, false});
    EXPECT_EQ(c.current().why, "tremolo first");
    c.tick({32, 4.0, 0.3, true, false});
    EXPECT_EQ(c.current().why, "size first");
    EXPECT_DOUBLE_EQ(c.current().gamma, TdController::startGamma(32)) << "held 4 s in all";
    c.tick({32, 4.0, 0.3, true, false});
    EXPECT_GT(c.current().gamma, TdController::startGamma(32)) << "then gamma moves";
    c.reset();
    c.tick({32, 4.0, 0.3, true, false});
    c.tick({32, 4.0, 0.3, true, false});
    EXPECT_EQ(c.current().why, "size first") << "the hold survives a reset";
}
