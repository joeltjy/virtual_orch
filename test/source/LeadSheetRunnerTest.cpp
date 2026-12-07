#include <cmath>
#include <gtest/gtest.h>

#include <VirtualOrch/leadsheet/LeadSheetRunner.h>

#include <algorithm>
#include <tuple>
#include <vector>

#include "LeadSheetFixtures.h"

namespace virtual_orch_test {

using namespace leadsheet;

TEST(LeadSheetRunner, backgroundRunMatchesTheDirectRun) {
    const auto g = leadsheet_fixtures::loadGolden("maestro_150");
    ASSERT_TRUE(g.ok);
    double tEnd = 0.0;
    for (const auto &n: g.notes)
        tEnd = std::max(tEnd, n.off);
    TrackerFeeder direct;
    LeadSheetRunner runner;
    runner.reset();
    for (const auto &n: g.notes) {
        direct.addNote(n.id, n.on, n.off, n.pitch, n.vel);
        runner.noteOn(n.id, n.on, n.pitch, n.vel);
        runner.noteOff(n.id, n.off);
    }
    for (double t = 0.0; t < tEnd + 3.0; t += 0.25)
        runner.advanceTo(t);
    direct.advanceTo(tEnd + 2.99);
    runner.waitIdle();
    const auto snap = runner.snapshot();
    ASSERT_NE(snap, nullptr);
    const auto want = exportSnapshot(direct.get());
    ASSERT_EQ(snap->beats.size(), want.beats.size());
    EXPECT_GT(snap->beats.size(), 20u);
    for (size_t i = 0; i < want.beats.size(); ++i)
        EXPECT_EQ(snap->beats[i].t, want.beats[i].t);
    EXPECT_EQ(snap->melody.size(), want.melody.size());
    EXPECT_EQ(snap->chords.size(), want.chords.size());
}

TEST(LeadSheetRunner, aResetStartsAnEmptyRun) {
    const auto g = leadsheet_fixtures::loadGolden("synthetic");
    ASSERT_TRUE(g.ok);
    LeadSheetRunner runner;
    for (const auto &n: g.notes) {
        runner.noteOn(n.id, n.on, n.pitch, n.vel);
        runner.noteOff(n.id, n.off);
    }
    runner.advanceTo(20.0);
    runner.waitIdle();
    ASSERT_NE(runner.snapshot(), nullptr);
    EXPECT_FALSE(runner.snapshot()->beats.empty());
    EXPECT_TRUE(runner.isCurrent());
    runner.reset();
    runner.waitIdle();
    EXPECT_TRUE(runner.isCurrent());
    ASSERT_NE(runner.snapshot(), nullptr);
    EXPECT_TRUE(runner.snapshot()->beats.empty()) << "nothing of the old run once the new one has published";
}

TEST(LeadSheetRunner, aLookAheadIsTrackedOnACopyAndRolledBackWhenItGoes) {
    // Dec 5 2026: generated notes not heard yet are tracked on a copy of the heard tracker; dropping them returns to
    // the heard run without a replay
    const auto g = leadsheet_fixtures::loadGolden("maestro_150");
    ASSERT_TRUE(g.ok);
    const double heardT = 20.0;
    TrackerFeeder heardOnly, withFuture;
    LeadSheetRunner runner;
    runner.reset();
    std::vector<LeadSheetRunner::FutureNote> future;
    double horizon = heardT;
    for (const auto &n: g.notes) {
        if (n.on <= heardT) {
            heardOnly.addNote(n.id, n.on, n.off, n.pitch, n.vel);
            withFuture.addNote(n.id, n.on, n.off, n.pitch, n.vel);
            runner.noteOn(n.id, n.on, n.pitch, n.vel);
            runner.noteOff(n.id, n.off);
        }
    }
    for (double t = 0.0; t <= heardT; t += 0.25)
        runner.advanceTo(t);
    heardOnly.advanceTo(heardT);
    withFuture.advanceTo(heardT);
    for (const auto &n: g.notes)
        if (n.on > heardT && n.on <= heardT + 4.0) {
            future.push_back({n.id, n.on, n.off, n.pitch, n.vel});
            withFuture.addNote(n.id, n.on, n.off, n.pitch, n.vel);
            horizon = std::max(horizon, n.on);
        }
    ASSERT_FALSE(future.empty());
    withFuture.advanceTo(horizon);
    const auto unfinished = exportSnapshot(withFuture.get());
    withFuture.finishAll(); // Dec 6 2026: the copy is finished at its horizon and clipped to it
    runner.setFuture(future, horizon);
    runner.waitIdle();
    auto [snap, covers] = runner.snapshotWithHorizon();
    ASSERT_NE(snap, nullptr);
    EXPECT_DOUBLE_EQ(covers, horizon);
    EXPECT_GE(runner.speculativeRuns(), 1);
    const auto want = clipToHorizon(exportSnapshot(withFuture.get()), horizon);
    const auto heard = exportSnapshot(heardOnly.get());
    EXPECT_GT(want.beats.size(), heard.beats.size()) << "the look-ahead commits beats past the heard clock";
    EXPECT_GT(want.melody.size(), unfinished.melody.size()) << "finishing commits the notes held back at the horizon";
    for (const auto &b: want.beats)
        EXPECT_LE(b.t, std::lround(horizon * 100.0));
    ASSERT_EQ(snap->beats.size(), want.beats.size());
    for (size_t i = 0; i < want.beats.size(); ++i)
        EXPECT_EQ(snap->beats[i].t, want.beats[i].t);
    EXPECT_EQ(snap->melody.size(), want.melody.size());
    // the generation was cut: back to the heard run
    runner.setFuture({}, 0.0);
    runner.waitIdle();
    std::tie(snap, covers) = runner.snapshotWithHorizon();
    ASSERT_NE(snap, nullptr);
    EXPECT_DOUBLE_EQ(covers, heardT);
    ASSERT_EQ(snap->beats.size(), heard.beats.size());
    for (size_t i = 0; i < heard.beats.size(); ++i)
        EXPECT_EQ(snap->beats[i].t, heard.beats[i].t);
}

TEST(LeadSheetRunner, aLookAheadReleasesTheNotesStillSoundingAsPlanned) {
    // Dec 6 2026: the viewer hands a note's release over only once it is reached; the look-ahead takes the planned
    // release of every note still sounding (heldOnly), as the tracker fed every note in full would
    const auto g = leadsheet_fixtures::loadGolden("maestro_150");
    ASSERT_TRUE(g.ok);
    const double heardT = 20.0;
    TrackerFeeder full;
    std::vector<LeadSheetRunner::FutureNote> future, held;
    double horizon = heardT;
    LeadSheetRunner runner;
    runner.reset();
    for (const auto &n: g.notes) {
        if (n.on <= heardT) {
            runner.noteOn(n.id, n.on, n.pitch, n.vel);
            if (n.off <= heardT)
                runner.noteOff(n.id, n.off);
            else
                held.push_back({n.id, n.on, n.off, n.pitch, n.vel, true});
        } else if (n.on <= heardT + 4.0) {
            future.push_back({n.id, n.on, n.off, n.pitch, n.vel});
            horizon = std::max(horizon, n.on);
        }
        if (n.on <= heardT + 4.0)
            full.addNote(n.id, n.on, n.off, n.pitch, n.vel);
    }
    ASSERT_FALSE(held.empty()) << "the fixture has notes sounding across the heard clock";
    for (double t = 0.0; t <= heardT; t += 0.25)
        runner.advanceTo(t);
    full.advanceTo(horizon);
    full.finishAll();
    const auto want = clipToHorizon(exportSnapshot(full.get()), horizon);

    runner.setFuture(future, horizon); // without the held notes' releases: they sound to the horizon
    runner.waitIdle();
    const auto without = *runner.snapshot();
    auto withHeld = future;
    withHeld.insert(withHeld.end(), held.begin(), held.end());
    runner.setFuture(withHeld, horizon);
    runner.waitIdle();
    const auto snap = runner.snapshot();
    ASSERT_NE(snap, nullptr);
    ASSERT_EQ(snap->beats.size(), want.beats.size());
    for (size_t i = 0; i < want.beats.size(); ++i)
        EXPECT_EQ(snap->beats[i].t, want.beats[i].t);
    ASSERT_EQ(snap->melody.size(), want.melody.size());
    for (size_t i = 0; i < want.melody.size(); ++i) {
        EXPECT_EQ(snap->melody[i].pitch, want.melody[i].pitch);
        EXPECT_EQ(snap->melody[i].beat, want.melody[i].beat);
    }
    ASSERT_EQ(snap->chords.size(), want.chords.size());
    for (size_t i = 0; i < want.chords.size(); ++i)
        EXPECT_EQ(snap->chords[i].name, want.chords[i].name);
    bool differs = without.melody.size() != want.melody.size() || without.chords.size() != want.chords.size();
    for (size_t i = 0; ! differs && i < want.melody.size(); ++i)
        differs = without.melody[i].pitch != want.melody[i].pitch || without.melody[i].beat != want.melody[i].beat;
    for (size_t i = 0; ! differs && i < want.chords.size(); ++i)
        differs = without.chords[i].name != want.chords[i].name;
    EXPECT_TRUE(differs) << "held to the horizon, the sounding notes change the look-ahead";
}

} // namespace virtual_orch_test
