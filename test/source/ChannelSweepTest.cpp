#include <gtest/gtest.h>

#include "VirtualOrch/ChannelSweep.h"

#include <set>

// Every channel 1..16 once, each over its instrument's allowed range.
TEST(ChannelSweep, CoversEveryChannelOnceWithItsRange) {
    const auto p = ChannelSweep::plan();
    ASSERT_EQ(p.size(), 16u);
    std::set<int32_t> seen;
    for (size_t i = 0; i < p.size(); ++i) {
        EXPECT_EQ(p[i].channel, static_cast<int32_t>(i) + 1);
        EXPECT_LE(p[i].low, p[i].high);
        EXPECT_EQ(InstrumentConstants::outputChannelForLocalInstrumentId(p[i].localId, p[i].low), p[i].channel);
        seen.insert(p[i].channel);
    }
    EXPECT_EQ(seen.size(), 16u);
    EXPECT_STREQ(p[0].name, "violin");
    EXPECT_EQ(p[0].low, 55);
    EXPECT_EQ(p[0].high, 103);
    EXPECT_STREQ(p[15].name, "piano");
}

// Low to high on each channel, one note at a time, every note released; a rest between channels.
TEST(ChannelSweep, RunsLowToHighReleasingEachNote) {
    ChannelSweep::Runner r;
    const auto p = ChannelSweep::plan();
    size_t notes = 0, rests = 0;
    int32_t lastCh = 0, lastPitch = -1;
    bool sounding = false;
    while (true) {
        const auto s = r.next();
        if (s.off) {
            EXPECT_TRUE(sounding);
            sounding = false;
        }
        if (! s.on) {
            if (r.done() && ! s.off)
                break;
            ++rests;
            continue;
        }
        EXPECT_FALSE(sounding);
        if (s.channel.channel == lastCh)
            EXPECT_EQ(s.pitch, lastPitch + 1);
        else
            EXPECT_EQ(s.pitch, s.channel.low);
        lastCh = s.channel.channel;
        lastPitch = s.pitch;
        sounding = true;
        ++notes;
    }
    size_t expected = 0;
    for (const auto &c: p)
        expected += static_cast<size_t>(c.high - c.low + 1);
    EXPECT_EQ(notes, expected);
    EXPECT_EQ(rests, p.size());
    EXPECT_FALSE(sounding);
}

TEST(ChannelSweep, StopReleasesTheSoundingNote) {
    ChannelSweep::Runner r;
    const auto a = r.next();
    ASSERT_TRUE(a.on);
    const auto s = r.release();
    EXPECT_TRUE(s.off);
    EXPECT_EQ(s.offPitch, a.pitch);
    EXPECT_TRUE(r.done());
    EXPECT_FALSE(r.next().on);
}
