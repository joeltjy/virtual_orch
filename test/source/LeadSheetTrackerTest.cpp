#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdio>

#include <VirtualOrch/leadsheet/ChordTracker.h>
#include <VirtualOrch/leadsheet/LeadSheetTracker.h>

#include "LeadSheetFixtures.h"

namespace virtual_orch_test {

using namespace leadsheet;

namespace {

auto run(const leadsheet_fixtures::Golden &g) -> TrackerFeeder {
    TrackerFeeder f;
    for (const auto &n: g.notes)
        f.addNote(n.id, n.on, n.off, n.pitch, n.vel);
    f.finishAll();
    return f;
}

/** Algorithm A in C++ against the Python prototype on one fixture: beats, grids, melody, chords, meter. */
auto checkParity(const std::string &name) -> void {
    const auto g = leadsheet_fixtures::loadGolden(name);
    ASSERT_TRUE(g.ok) << "fixture " << leadsheet_fixtures::path(name + ".txt");
    const auto t0 = std::chrono::steady_clock::now();
    const auto f = run(g);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto &A = f.get();
    std::printf("[%s] %zu notes: %zu beats (py %zu), %zu melody (py %zu), %zu chords (py %zu), %.1f ms\n",
                name.c_str(), g.notes.size(), A.beats().size(), g.beats.size(), A.melody().size(), g.melody.size(),
                A.chordCommits().size(), g.chords.size(), ms);

    ASSERT_EQ(A.beats().size(), g.beats.size());
    for (size_t i = 0; i < g.beats.size(); ++i) {
        EXPECT_NEAR(A.beats()[i], g.beats[i].t, 1e-9) << "beat " << i;
        EXPECT_NEAR(A.beatCommits()[i], g.beats[i].commit, 1e-9) << "beat commit " << i;
    }
    ASSERT_EQ(A.grids().size(), g.grids.size());
    for (size_t i = 0; i < g.grids.size(); ++i)
        EXPECT_EQ(A.grids()[i], g.grids[i]) << "grid " << i;
    ASSERT_EQ(A.melody().size(), g.melody.size());
    for (size_t i = 0; i < g.melody.size(); ++i) {
        const auto &m = A.melody()[i];
        const auto &e = g.melody[i];
        EXPECT_EQ(m.id, e.id) << "melody " << i;
        EXPECT_EQ(m.pitch, e.pitch) << "melody " << i;
        EXPECT_EQ(m.beat, e.beat) << "melody " << i;
        EXPECT_EQ(m.num, e.num) << "melody " << i;
        EXPECT_EQ(m.den, e.den) << "melody " << i;
        EXPECT_NEAR(m.tCommit, e.commit, 1e-9) << "melody " << i;
    }
    ASSERT_EQ(A.chordCommits().size(), g.chords.size());
    for (size_t i = 0; i < g.chords.size(); ++i) {
        const auto &c = A.chordCommits()[i];
        EXPECT_EQ(c.unit, g.chords[i].unit) << "chord " << i;
        EXPECT_EQ(c.state, g.chords[i].state) << "chord " << i << " " << chords::name(c.state) << " vs "
                                              << g.chords[i].name;
        EXPECT_EQ(chords::name(c.state), g.chords[i].name);
        EXPECT_NEAR(c.tCommit, g.chords[i].commit, 1e-9) << "chord " << i;
    }
    ASSERT_EQ(A.meter().has_value(), g.hasMeter);
    if (g.hasMeter) {
        EXPECT_EQ(A.meter()->beatsPerBar, g.bpb);
        EXPECT_EQ(A.meter()->downbeat, g.downbeat);
        EXPECT_NEAR(A.meter()->tCommit, g.meterCommit, 1e-9);
    }
}

} // namespace

TEST(LeadSheetTracker, matchesPythonOnSyntheticChords) {
    checkParity("synthetic");
}

TEST(LeadSheetTracker, matchesPythonOnAppOplog) {
    checkParity("oplog_1125_run0");
}

TEST(LeadSheetTracker, matchesPythonOnMaestro145) {
    checkParity("maestro_145");
}

TEST(LeadSheetTracker, matchesPythonOnMaestro150) {
    checkParity("maestro_150");
}

TEST(LeadSheetTracker, onlineFeedingMatchesOfflineRun) {
    // the widget hands notes over as the clock reaches them (ons at the onset, offs at the release) and
    // advances at ~30 Hz; that must give what run_notes gives
    const auto g = leadsheet_fixtures::loadGolden("oplog_1125_run0");
    ASSERT_TRUE(g.ok);
    const auto offline = run(g);
    TrackerFeeder online;
    size_t nextOn = 0;
    std::vector<std::pair<double, long long>> offs;
    double tEnd = 0.0;
    for (const auto &n: g.notes)
        tEnd = std::max(tEnd, n.off);
    double maxStepMs = 0.0;
    for (double now = 0.0; now < tEnd + 0.1; now += 1.0 / 30.0) {
        while (nextOn < g.notes.size() && g.notes[nextOn].on <= now + 0.2) { // generated a little ahead
            const auto &n = g.notes[nextOn++];
            online.noteOn(n.id, n.on, n.pitch, n.vel);
            offs.emplace_back(n.off, n.id);
        }
        for (auto it = offs.begin(); it != offs.end();) {
            if (it->first <= now + 0.2) {
                online.noteOff(it->second, it->first);
                it = offs.erase(it);
            } else {
                ++it;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        online.advanceTo(now);
        maxStepMs = std::max(maxStepMs,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    online.finishAll();
    std::printf("[online] worst advanceTo step: %.3f ms\n", maxStepMs);
    ASSERT_EQ(online.get().beats().size(), offline.get().beats().size());
    for (size_t i = 0; i < offline.get().beats().size(); ++i)
        EXPECT_DOUBLE_EQ(online.get().beats()[i], offline.get().beats()[i]);
    ASSERT_EQ(online.get().melody().size(), offline.get().melody().size());
    ASSERT_EQ(online.get().chordCommits().size(), offline.get().chordCommits().size());
    for (size_t i = 0; i < offline.get().chordCommits().size(); ++i)
        EXPECT_EQ(online.get().chordCommits()[i].state, offline.get().chordCommits()[i].state);
}

// ------------------------------------------------------------------ chords.py synthetic checks (DECISIONS.md)

namespace {

auto labels(const std::vector<chords::SoundingNote> &notes) -> std::vector<std::string> {
    std::vector<std::string> out;
    for (const auto &s: chords::segmentOffline(notes))
        out.push_back(chords::name(s.state));
    return out;
}

} // namespace

TEST(ChordTracker, heldFifthWithAppoggiaturaIsOneChord) {
    // F + C held over 2 beats, melody B -> A: one F, not F-C-B then F-C-A
    EXPECT_EQ(labels({{0, 2, 53}, {0, 2, 60}, {0, 1, 71}, {1, 2, 69}}), (std::vector<std::string>{"F"}));
}

TEST(ChordTracker, passingEighthsOverCStayC) {
    std::vector<chords::SoundingNote> n{{0, 4, 48}, {0, 4, 64}, {0, 4, 67}};
    const int run[8] = {72, 74, 76, 77, 79, 77, 76, 74};
    for (int i = 0; i < 8; ++i)
        n.push_back({i * 0.5, i * 0.5 + 0.5, run[i]});
    EXPECT_EQ(labels(n), (std::vector<std::string>{"C"}));
}

TEST(ChordTracker, suspensionResolvesInsideG) {
    // G in the bass and D, a 4-3 suspension C -> B on top: G
    EXPECT_EQ(labels({{0, 2, 43}, {0, 2, 62}, {0, 1, 72}, {1, 2, 71}}), (std::vector<std::string>{"G"}));
}

TEST(ChordTracker, cToG7) {
    EXPECT_EQ(labels({{0, 2, 48}, {0, 2, 64}, {0, 2, 67}, {0, 2, 72}, {2, 4, 43}, {2, 4, 59}, {2, 4, 62}, {2, 4, 65}}),
              (std::vector<std::string>{"C", "G7"}));
}

TEST(ChordTracker, namesFollowTheAppConvention) {
    using chords::Quality;
    EXPECT_EQ(chords::name(chords::stateOf(10, Quality::Maj)), "Bb");
    EXPECT_EQ(chords::name(chords::stateOf(1, Quality::Min)), "C#m");
    EXPECT_EQ(chords::name(chords::stateOf(8, Quality::Min7)), "G#m7");
    EXPECT_EQ(chords::name(chords::stateOf(3, Quality::Dom7)), "Eb7");
    EXPECT_EQ(chords::name(chords::stateOf(6, Quality::Maj)), "F#");
    EXPECT_EQ(chords::name(chords::stateOf(11, Quality::HalfDim7)), "B\xC3\xB8" "7");
}

TEST(ChordTracker, onlineViterbiCommitsWithALag) {
    chords::OnlineViterbi v(4);
    chords::UnitProfile c;
    c.w[0] = c.w[4] = c.w[7] = 1.0 / 3.0;
    c.total = 1.0;
    const auto e = chords::emission(c);
    for (int k = 0; k < 4; ++k)
        EXPECT_TRUE(v.push(e, k % 2 == 0).empty());
    const auto out = v.push(e, true);
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].unit, 0);
    EXPECT_EQ(chords::name(out[0].state), "C");
    EXPECT_EQ(v.flush().size(), 4u);
}

TEST(LeadSheetTracker, liveSettingsReadEvenNotesAsBinaryBeats) {
    // Dec 5 2026: even notes 0.10 s apart for 30 s (a 16th-note stream at a 0.40 s beat, an accent every 4th note).
    // The prototype's settings may settle on a beat holding ~3 of them; the live settings keep 2 or 4 per beat.
    TrackerFeeder live(liveTrackerParams());
    int64_t id = 0;
    for (double t = 1.0; t < 31.0; t += 0.10) {
        const int k = static_cast<int>(id % 4);
        live.addNote(id++, t, t + 0.09, k == 0 ? 48 : 72 + k, k == 0 ? 100 : 60);
    }
    live.finishAll();
    const auto &b = live.get().beats();
    ASSERT_GT(b.size(), 20u);
    int binary = 0, total = 0;
    for (size_t i = 1; i < b.size(); ++i) {
        const double perNote = (b[i] - b[i - 1]) / 0.10;
        ++total;
        if (std::fabs(perNote - 2.0) < 0.3 || std::fabs(perNote - 4.0) < 0.3)
            ++binary;
    }
    // Dec 6 2026: with the shorter lag (COMMIT_S 0.5, SAL_LAG 0.3) 82 of 84 (Dec 5's settings: 84 of 84)
    EXPECT_GE(binary, total - 2) << binary << " of " << total << " beats hold 2 or 4 notes (the prototype: 75 of 83)";
}

TEST(LeadSheetChords, inAKeyAThirdIsNamedByTheChordsOfTheKey) {
    // Dec 6 2026: E G in F major is C (root left out), not Em with an unheard B; played out-of-key notes still win
    using namespace chords;
    const auto best = [](std::initializer_list<int> pitches, std::optional<KeyContext> key) {
        std::vector<SoundingNote> v;
        for (const int p: pitches)
            v.push_back({0.0, 1.0, p});
        const auto sc = emission(unitProfile(v, 0.0, 1.0), kParams, key);
        return name(static_cast<int>(std::max_element(sc.begin(), sc.end()) - sc.begin()));
    };
    const KeyContext F{5, false}, Am{9, true};
    EXPECT_EQ(best({64, 67}, std::nullopt), "Em") << "without a key, as the prototype";
    EXPECT_EQ(best({64, 67}, F), "C");
    EXPECT_EQ(best({55, 64}, F), "C");
    EXPECT_EQ(best({52, 55, 59}, F), "Em") << "B played";
    EXPECT_EQ(best({45, 49, 52, 55}, F), "A7");
    EXPECT_EQ(best({50, 54, 57}, F), "D");
    EXPECT_EQ(best({52, 56, 59}, Am), "E");
    EXPECT_EQ(keyDistance(stateOf(4, Quality::Min), F), 1);
    EXPECT_EQ(keyDistance(stateOf(0, Quality::Maj), F), 0);
    EXPECT_EQ(keyDistance(stateOf(2, Quality::Maj), F), 1) << "D is V of G minor, whose relative major Bb is next to F";
    EXPECT_EQ(keyDistance(stateOf(11, Quality::Maj), F), 2) << "B is V of E minor (relative G major, 2 steps)";
}

} // namespace virtual_orch_test
