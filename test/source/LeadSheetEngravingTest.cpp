#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include <VirtualOrch/leadsheet/LeadSheetEngraving.h>
#include <VirtualOrch/leadsheet/LeadSheetTracker.h>

#include "LeadSheetFixtures.h"

namespace virtual_orch_test {

using namespace leadsheet;

namespace {

/** The browser viewer's golden (view_golden.js): its input and the view state + engraving at many clocks. */
struct ViewGolden {
    Snapshot A;
    std::vector<NoteRow> rows;
    int32_t t0 = 0, t1 = 0;
    struct At {
        double t = 0.0;
        bool none = false;
        std::vector<std::string> state;     // key / st / tre / bas / ch / pv lines
        std::vector<std::string> engraving; // n / tup / tie lines
        std::vector<std::string> symbols;   // sym names
    };
    std::vector<At> at;
    bool ok = false;
};

auto loadView(const std::string &name) -> ViewGolden {
    ViewGolden g;
    std::ifstream in(leadsheet_fixtures::path(name + ".view.txt"));
    if (! in)
        return g;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string k;
        s >> k;
        if (k == "abeat") {
            Snapshot::Beat b;
            s >> b.t >> b.commit;
            g.A.beats.push_back(b);
        } else if (k == "amel") {
            Snapshot::Mel m;
            std::string q0, q1, qc;
            s >> m.pitch >> m.beat >> m.num >> m.den >> m.commit >> q0 >> q1 >> qc;
            if (q0 != "-") {
                m.hasQo = true;
                m.qoNum = std::stoi(q0);
                m.qoDen = std::stoi(q1);
                m.qoCommit = qc == "-" ? 0 : std::stoi(qc);
                m.hasQo = qc != "-";
            }
            g.A.melody.push_back(m);
        } else if (k == "achord") {
            Snapshot::Chord c;
            s >> c.unit >> c.name >> c.commit;
            g.A.chords.push_back(c);
        } else if (k == "ameter") {
            Snapshot::MeterInfo m;
            s >> m.beatsPerBar >> m.downbeat >> m.commit;
            g.A.meter = m;
        } else if (k == "row") {
            NoteRow r;
            std::string id;
            s >> id >> r.onsetCs >> r.durCs >> r.pitch;
            r.id = static_cast<int64_t>(g.rows.size());
            g.rows.push_back(r);
        } else if (k == "range") {
            s >> g.t0 >> g.t1;
        } else if (k == "at") {
            g.at.emplace_back();
            s >> g.at.back().t;
        } else if (k == "none") {
            g.at.back().none = true;
        } else if (k == "key" || k == "st" || k == "tre" || k == "bas" || k == "ch" || k == "pv") {
            g.at.back().state.push_back(line);
        } else if (k == "n" || k == "tup" || k == "tie") {
            g.at.back().engraving.push_back(line);
        } else if (k == "sym") {
            std::string nm;
            s >> nm;
            g.at.back().symbols.push_back(nm);
        }
    }
    g.ok = ! g.rows.empty();
    return g;
}

/** Numbers as JavaScript's template literals print them. */
auto js(double x) -> std::string {
    if (x == static_cast<double>(static_cast<long long>(x)))
        return std::to_string(static_cast<long long>(x));
    char buf[64];
    for (int prec = 1; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*g", prec, x);
        if (std::stod(buf) == x)
            break;
    }
    return buf;
}

auto stateLines(const ViewState &st) -> std::vector<std::string> {
    std::vector<std::string> out;
    if (st.key.has_value())
        out.push_back("key " + std::to_string(st.key->fifths) + " " + std::to_string(st.key->tonic) + " "
                      + (st.key->minor ? "1" : "0"));
    else
        out.emplace_back("key none");
    std::string l = "st " + js(st.nowTick) + " " + std::to_string(st.cutoff) + " " + (st.provisional ? "1" : "0") + " ";
    for (size_t i = 0; i < st.bars.size(); ++i)
        l += (i ? " " : "") + std::to_string(st.bars[i].start) + ":" + std::to_string(st.bars[i].bpb);
    out.push_back(l);
    for (const auto &m: st.treble)
        out.push_back("tre " + std::to_string(m.s) + " " + std::to_string(m.e) + " " + std::to_string(m.pitch));
    for (const auto &m: st.bass)
        out.push_back("bas " + std::to_string(m.s) + " " + std::to_string(m.e) + " " + std::to_string(m.pitch));
    for (const auto &c: st.chords)
        out.push_back("ch " + std::to_string(c.s) + " " + c.name);
    for (const auto &p: st.prov)
        out.push_back("pv " + std::to_string(p.tick) + " " + std::to_string(p.pitch));
    return out;
}

auto durName(const EngravedNote &n) -> std::string {
    if (n.wholeRest)
        return "wr";
    return std::to_string(static_cast<int>(n.value)) + (n.rest ? "r" : "");
}

/** The engraving in the golden's terms: notes numbered in creation order (bars, treble then bass). */
auto engravingLines(const Engraving &e) -> std::vector<std::string> {
    std::vector<std::string> out;
    std::map<std::tuple<int, int, int>, int> id;
    int next = 0;
    for (int b = 0; b < static_cast<int>(e.bars.size()); ++b)
        for (int staff = 0; staff < 2; ++staff) {
            const auto &v = staff == 0 ? e.bars[static_cast<size_t>(b)].treble : e.bars[static_cast<size_t>(b)].bass;
            for (int i = 0; i < static_cast<int>(v.notes.size()); ++i) {
                const auto &n = v.notes[static_cast<size_t>(i)];
                id[{b, staff, i}] = next;
                std::string keys;
                if (n.rest) {
                    keys = staff == 1 ? "d/3" : "b/4";
                } else {
                    keys = std::string(1, "cdefgab"[n.spelled.letter]) + (n.spelled.acc > 0 ? "#" : n.spelled.acc < 0 ? "b" : "")
                           + "/" + std::to_string(n.spelled.oct);
                }
                std::string acc = "-";
                if (n.accidental.has_value())
                    acc = *n.accidental > 0 ? "#" : *n.accidental < 0 ? "b" : "n";
                out.push_back("n " + std::to_string(next) + " " + (staff == 0 ? "treble" : "bass") + " " + keys + " "
                              + durName(n) + " " + std::to_string(n.dots) + " " + acc);
                ++next;
            }
        }
    for (int b = 0; b < static_cast<int>(e.bars.size()); ++b)
        for (int staff = 0; staff < 2; ++staff) {
            const auto &v = staff == 0 ? e.bars[static_cast<size_t>(b)].treble : e.bars[static_cast<size_t>(b)].bass;
            for (const auto &t: v.tuplets) {
                std::string l = std::string("tup ") + (staff == 0 ? "treble" : "bass") + " ";
                for (int i = t.first; i <= t.last; ++i)
                    l += (i > t.first ? "," : "") + std::to_string(id[{b, staff, i}]);
                out.push_back(l);
            }
        }
    for (const auto &t: e.ties)
        out.push_back("tie " + std::to_string(id[{t.from.bar, t.from.staff, t.from.index}]) + " "
                      + std::to_string(id[{t.to.bar, t.to.staff, t.to.index}]));
    return out;
}

auto checkView(const std::string &name) -> void {
    const auto g = loadView(name);
    ASSERT_TRUE(g.ok) << leadsheet_fixtures::path(name + ".view.txt");
    KeyTimeline keys;
    int compared = 0, stateBad = 0, engBad = 0, tupBad = 0;
    for (const auto &at: g.at) {
        keys.update(g.rows, g.t0, g.t1, at.t);
        const auto st = buildViewState(g.A, g.rows, keys.current(), at.t);
        ASSERT_EQ(st.has_value(), ! at.none) << "t " << at.t;
        if (! st.has_value())
            continue;
        ++compared;
        const auto lines = stateLines(*st);
        EXPECT_EQ(lines, at.state) << name << " view state at t " << at.t;
        stateBad += lines != at.state;
        const auto eng = engrave(*st);
        auto mine = engravingLines(eng);
        auto want = at.engraving;
        // tuplet order may differ between the two (per bar vs per staff); compare as sets per kind
        std::vector<std::string> mineT, wantT;
        std::erase_if(mine, [&](const std::string &l) { return l.rfind("tup", 0) == 0 && (mineT.push_back(l), true); });
        std::erase_if(want, [&](const std::string &l) { return l.rfind("tup", 0) == 0 && (wantT.push_back(l), true); });
        std::sort(mineT.begin(), mineT.end());
        std::sort(wantT.begin(), wantT.end());
        EXPECT_EQ(mine, want) << name << " engraving at t " << at.t;
        EXPECT_EQ(mineT, wantT) << name << " tuplets at t " << at.t;
        engBad += mine != want;
        tupBad += mineT != wantT;
        std::multiset<std::string> symMine, symWant(at.symbols.begin(), at.symbols.end());
        for (const auto &s: eng.symbols)
            symMine.insert(s.name);
        EXPECT_EQ(symMine, symWant) << name << " chord symbols at t " << at.t;
    }
    std::printf("[%s] %d clocks compared: view state %d differ, engraving %d differ, tuplets %d differ\n", name.c_str(),
                compared, stateBad, engBad, tupBad);
}

/** exportSnapshot of the C++ tracker equals what build_viewer exported from the Python tracker. */
auto checkExport(const std::string &name) -> void {
    const auto gold = leadsheet_fixtures::loadGolden(name);
    const auto view = loadView(name);
    ASSERT_TRUE(gold.ok && view.ok);
    TrackerFeeder f;
    for (const auto &n: gold.notes)
        f.addNote(n.id, n.on, n.off, n.pitch, n.vel);
    f.finishAll();
    const auto s = exportSnapshot(f.get());
    ASSERT_EQ(s.beats.size(), view.A.beats.size());
    for (size_t i = 0; i < s.beats.size(); ++i) {
        EXPECT_EQ(s.beats[i].t, view.A.beats[i].t);
        EXPECT_EQ(s.beats[i].commit, view.A.beats[i].commit);
    }
    ASSERT_EQ(s.melody.size(), view.A.melody.size());
    for (size_t i = 0; i < s.melody.size(); ++i) {
        const auto &a = s.melody[i];
        const auto &b = view.A.melody[i];
        EXPECT_EQ(std::tie(a.pitch, a.beat, a.num, a.den, a.commit), std::tie(b.pitch, b.beat, b.num, b.den, b.commit));
        EXPECT_EQ(a.hasQo, b.hasQo) << "melody " << i;
        if (a.hasQo && b.hasQo) {
            EXPECT_EQ(std::tie(a.qoNum, a.qoDen, a.qoCommit), std::tie(b.qoNum, b.qoDen, b.qoCommit)) << "melody " << i;
        }
    }
    ASSERT_EQ(s.chords.size(), view.A.chords.size());
    for (size_t i = 0; i < s.chords.size(); ++i)
        EXPECT_EQ(std::tie(s.chords[i].unit, s.chords[i].name, s.chords[i].commit),
                  std::tie(view.A.chords[i].unit, view.A.chords[i].name, view.A.chords[i].commit));
    ASSERT_EQ(s.meter.has_value(), view.A.meter.has_value());
}

auto chunkString(const std::vector<Chunk> &ch) -> std::string {
    std::string out;
    for (const auto &c: ch) {
        if (! out.empty())
            out += ' ';
        out += std::to_string(c.start) + ":" + std::to_string(c.len) + ":" + std::to_string(static_cast<int>(c.value)) + ":"
               + std::to_string(c.dots) + ":" + (c.triplet ? "1" : "0");
    }
    return out;
}

} // namespace

TEST(LeadSheetEngraving, viewStateAndEngravingMatchTheBrowserViewer) {
    for (const auto *name: {"synthetic", "oplog_1125_run0", "maestro_145", "maestro_150"})
        checkView(name);
}

TEST(LeadSheetEngraving, exportedSnapshotMatchesBuildViewer) {
    for (const auto *name: {"synthetic", "oplog_1125_run0", "maestro_145", "maestro_150"})
        checkExport(name);
}

TEST(LeadSheetEngraving, chunksMatchTheBrowserViewer) {
    std::ifstream in(leadsheet_fixtures::path("chunks.txt"));
    ASSERT_TRUE(in.good());
    std::string line;
    int n = 0, bad = 0;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string k, trips;
        int bpb = 0, a = 0, b = 0;
        s >> k >> bpb >> trips >> a >> b;
        std::string rest;
        std::getline(s, rest);
        if (! rest.empty() && rest[0] == ' ')
            rest.erase(0, 1);
        std::set<int> tset;
        if (trips != "-") {
            std::istringstream ts(trips);
            std::string x;
            while (std::getline(ts, x, ','))
                tset.insert(std::stoi(x));
        }
        const auto got = chunkString(chunks(a, b, bpb, [&](int beat) { return tset.count(beat) > 0; }));
        ++n;
        if (got != rest) {
            ++bad;
            ADD_FAILURE() << line << "\n   got " << got;
        }
    }
    std::printf("[chunks] %d cases, %d differ\n", n, bad);
    EXPECT_GT(n, 1000);
}

// ------------------------------------------------------------------ hand-made engraving cases

namespace {

auto oneBar(std::vector<LineNote> treble, std::vector<ChordMark> chords = {}, int bpb = 4) -> Engraving {
    ViewState st;
    st.treble = std::move(treble);
    st.chords = std::move(chords);
    st.bars = {{0, bpb}, {bpb * kTicksPerBeat, bpb}};
    st.cutoff = 2 * bpb * kTicksPerBeat;
    st.beatsPerBar = bpb;
    return engrave(st);
}

} // namespace

TEST(LeadSheetEngraving, eighthsAreBeamedInPairsPerBeat) {
    std::vector<LineNote> line;
    for (int i = 0; i < 8; ++i)
        line.push_back({i * 12, i * 12 + 12, 72 + (i % 3)});
    const auto e = oneBar(line);
    const auto &v = e.bars[0].treble;
    ASSERT_EQ(v.notes.size(), 8u);
    ASSERT_EQ(v.beams.size(), 4u);
    for (int b = 0; b < 4; ++b) {
        EXPECT_EQ(v.beams[static_cast<size_t>(b)].first, 2 * b);
        EXPECT_EQ(v.beams[static_cast<size_t>(b)].last, 2 * b + 1);
        EXPECT_EQ(v.beams[static_cast<size_t>(b)].stem, -1) << "C5 and above: stems down";
    }
}

TEST(LeadSheetEngraving, aRestBreaksTheBeam) {
    const auto e = oneBar({{0, 6, 60}, {12, 18, 62}, {18, 24, 64}});
    const auto &v = e.bars[0].treble;
    // 16th, 16th rest, 16th, 16th ... then the rest of the bar
    ASSERT_GE(v.notes.size(), 4u);
    EXPECT_EQ(v.notes[0].beam, -1) << "alone before the rest: a flag";
    EXPECT_TRUE(v.notes[1].rest);
    ASSERT_GE(v.beams.size(), 1u);
    EXPECT_EQ(v.beams[0].first, 2);
    EXPECT_EQ(v.beams[0].last, 3);
    EXPECT_EQ(v.beams[0].stem, 1) << "below the middle line: stems up";
}

TEST(LeadSheetEngraving, aDottedQuarterTiesAcrossTheBarline) {
    // F4 from beat 3.5 of bar 1 to beat 1.5 of bar 2 (4/4)
    const auto e = oneBar({{84, 108, 65}});
    ASSERT_FALSE(e.ties.empty());
    const auto &t = e.ties.back();
    EXPECT_EQ(t.from.bar, 0);
    EXPECT_EQ(t.to.bar, 1);
    EXPECT_EQ(t.to.index, 0);
}

TEST(LeadSheetEngraving, tripletsGetATupletPerBeat) {
    const auto e = oneBar({{0, 8, 67}, {8, 16, 69}, {16, 24, 71}, {24, 48, 72}});
    const auto &v = e.bars[0].treble;
    ASSERT_EQ(v.tuplets.size(), 1u);
    EXPECT_EQ(v.tuplets[0].first, 0);
    EXPECT_EQ(v.tuplets[0].last, 2);
    EXPECT_TRUE(v.tuplets[0].beamed);
    EXPECT_TRUE(v.notes[0].triplet && v.notes[0].value == NoteValue::Eighth);
}

TEST(LeadSheetEngraving, accidentalsResetPerBar) {
    // F#4 twice in bar 1 (one sharp), again in bar 2 (sharp again); C major: no key signature
    const auto e = oneBar({{0, 24, 66}, {24, 48, 66}, {96, 120, 66}});
    ASSERT_TRUE(e.bars[0].treble.notes[0].accidental.has_value());
    EXPECT_FALSE(e.bars[0].treble.notes[1].accidental.has_value());
    ASSERT_TRUE(e.bars[1].treble.notes[0].accidental.has_value());
    EXPECT_EQ(*e.bars[1].treble.notes[0].accidental, 1);
}

TEST(LeadSheetEngraving, keySignatureSpellingAndNaturals) {
    Key d; // D major: F# C#
    d.fifths = 2;
    d.tonic = 2;
    const auto ks = keySpelling(d);
    ASSERT_TRUE(ks.has_value());
    EXPECT_EQ(spellKey(66, *ks).acc, 1) << "F# in D major";
    EXPECT_EQ(spellKey(61, *ks).letter, 0) << "C# in D major";
    ViewState st;
    st.key = d;
    st.treble = {{0, 24, 66}, {24, 48, 65}, {48, 72, 66}};
    st.bars = {{0, 4}};
    st.cutoff = 96;
    const auto e = engrave(st);
    const auto &n = e.bars[0].treble.notes;
    EXPECT_FALSE(n[0].accidental.has_value()) << "F# is in the signature";
    ASSERT_TRUE(n[1].accidental.has_value());
    EXPECT_EQ(*n[1].accidental, 0) << "F natural";
    ASSERT_TRUE(n[2].accidental.has_value());
    EXPECT_EQ(*n[2].accidental, 1) << "F# again after the natural";
    Key dm = d; // D minor: Bb, raised C#
    dm.fifths = -1;
    dm.minor = true;
    const auto ksm = keySpelling(dm);
    EXPECT_EQ(spellKey(61, *ksm).letter, 0);
    EXPECT_EQ(spellKey(61, *ksm).acc, 1) << "C# (raised leading tone) in D minor";
    EXPECT_EQ(respell("A#m", ksm), "Bbm");
}

TEST(LeadSheetEngraving, keyFromScaleFit) {
    std::vector<NoteRow> rows;
    const int scale[7] = {66, 68, 70, 71, 73, 75, 77}; // F# major
    for (int i = 0; i < 28; ++i)
        rows.push_back({i, i * 50, 40, scale[i % 7]});
    const auto k = estimateKey(rows, 0, 2000);
    ASSERT_TRUE(k.has_value());
    EXPECT_EQ(k->fifths, 6);
    EXPECT_FALSE(k->minor);
}

TEST(LeadSheetView, aLookAheadPlacesTheNowbarBetweenCommittedBeats) {
    // Dec 5 2026: a speculative run commits beats past the clock; the nowbar follows the clock, not the horizon
    Snapshot A;
    for (int i = 0; i <= 20; ++i)
        A.beats.push_back({i * 50, i * 50 + 10});
    const std::vector<NoteRow> rows;
    const auto ahead = buildViewState(A, rows, std::nullopt, 1010.0, 525.0);
    ASSERT_TRUE(ahead.has_value());
    EXPECT_DOUBLE_EQ(ahead->nowTick, 10.5 * kTicksPerBeat);
    EXPECT_EQ(ahead->cutoff, 20 * kTicksPerBeat);
    EXPECT_GE(ahead->bars.back().start, 20 * kTicksPerBeat) << "bars reach the horizon";
    // without a clock: the prototype (the clock is t, extrapolated past the last committed beat)
    const auto plain = buildViewState(A, rows, std::nullopt, 1010.0);
    ASSERT_TRUE(plain.has_value());
    EXPECT_DOUBLE_EQ(plain->nowTick, 20.2 * kTicksPerBeat);
}

// Spelling by chord (Dec 6 2026): a note outside the key takes the spelling nearest the chord's root.
TEST(LeadSheetSpelling, AChromaticNoteIsSpelledNearTheChordsRoot) {
    const auto name = [](const Spelled &sp) {
        return std::string(1, "cdefgab"[sp.letter]) + (sp.acc > 0 ? "#" : sp.acc < 0 ? "b" : "");
    };
    const std::optional<KeySpelling> none;
    EXPECT_EQ(name(spellNearRoot(63, *rootFifths("F"), none)), "eb");   // over F (F7): Eb, not D#
    EXPECT_EQ(name(spellNearRoot(63, *rootFifths("B7"), none)), "d#");  // over B: D#
    EXPECT_EQ(name(spellNearRoot(68, *rootFifths("E"), none)), "g#");   // over E: G#
    EXPECT_EQ(name(spellNearRoot(70, *rootFifths("C7"), none)), "bb");  // over C7: Bb
    EXPECT_EQ(name(spellNearRoot(64, *rootFifths("F"), none)), "e");    // a natural stays
    EXPECT_EQ(spellNearRoot(63, *rootFifths("F"), none).oct, 4);
    // in G major: F# is in the key whatever the chord; Eb over F stays Eb
    Key g;
    g.fifths = 1;
    g.tonic = 7;
    const auto ks = keySpelling(g);
    ASSERT_TRUE(ks.has_value());
    EXPECT_EQ(name(spellNearRoot(66, *rootFifths("F"), ks)), "f#");
    EXPECT_EQ(name(spellNearRoot(63, *rootFifths("F"), ks)), "eb");
    EXPECT_EQ(*rootFifths("Eb"), -3);
    EXPECT_EQ(*rootFifths("F#m"), 6);
    EXPECT_FALSE(rootFifths("N.C.").has_value());
}


// Repeated notes (Dec 6 2026, the app): one pitch again with no rest between is one note; a rest keeps them apart.
TEST(LeadSheetView, RepeatedNotesWithNoRestBetweenAreMerged) {
    Snapshot A;
    for (int i = 0; i <= 12; ++i)
        A.beats.push_back({i * 50, i * 50 + 10});
    const auto mel = [&](int pitch, int beat, int releaseHalfBeats = -1) {
        Snapshot::Mel m;
        m.pitch = pitch;
        m.beat = beat;
        if (releaseHalfBeats >= 0) {
            m.hasQo = true;
            m.qoNum = releaseHalfBeats;
            m.qoDen = 2;
        }
        A.melody.push_back(m);
    };
    mel(76, 0);    // E5 E5 E5 (the last released at beat 2.5)
    mel(76, 1);
    mel(76, 2, 5);
    mel(79, 4);    // G5 G5 (released at 5.5)
    mel(79, 5, 11);
    mel(79, 7);    // G5 again after a rest
    const std::vector<NoteRow> rows;
    const auto plain = buildViewState(A, rows, std::nullopt, 600.0);
    ASSERT_TRUE(plain.has_value());
    EXPECT_EQ(plain->treble.size(), 6u) << "the prototype keeps every note";
    const auto merged = buildViewState(A, rows, std::nullopt, 600.0, std::nullopt, false, true);
    ASSERT_TRUE(merged.has_value());
    ASSERT_EQ(merged->treble.size(), 3u);
    EXPECT_EQ(merged->treble[0].pitch, 76);
    EXPECT_EQ(merged->treble[0].s, 0);
    EXPECT_EQ(merged->treble[0].e, 60); // to its release at beat 2.5
    EXPECT_EQ(merged->treble[1].pitch, 79);
    EXPECT_EQ(merged->treble[1].s, 96);
    EXPECT_EQ(merged->treble[1].e, 132);
    EXPECT_EQ(merged->treble[2].s, 168); // the rest keeps it apart
}

TEST(LeadSheetChords, onlyADominantSeventhKeepsItsSeven) {
    EXPECT_EQ(triadName("C7"), "C7");
    EXPECT_EQ(triadName("Bbmaj7"), "Bb");
    EXPECT_EQ(triadName("Am7"), "Am");
    EXPECT_EQ(triadName("B\xC3\xB8" "7"), "Bdim");
    EXPECT_EQ(triadName("G#dim7"), "G#dim");
    EXPECT_EQ(triadName("Ebm"), "Ebm");
    EXPECT_EQ(triadName("F"), "F");
}

TEST(LeadSheetChords, chordNamesGoOffAboveTwoChangesASecondAndComeBack) {
    std::vector<double> beats;
    for (int k = 0; k <= 40; ++k)
        beats.push_back(k * 50.0); // 2 beats a second
    std::vector<double> changes;
    for (int k = 0; k < 8; ++k)
        changes.push_back(k * 100.0); // 1 a second: 0..7 s
    for (int k = 0; k < 16; ++k)
        changes.push_back(800.0 + k * 25.0); // 4 a second: 8..12 s
    for (int k = 0; k < 6; ++k)
        changes.push_back(1300.0 + k * 100.0); // 1 a second again: 13..18 s
    const auto shown = chordRateShown(changes, beats);
    for (int k = 0; k < 8; ++k)
        EXPECT_TRUE(shown[static_cast<size_t>(k)]) << k;
    EXPECT_TRUE(shown[8]) << "one fast change is not yet a rate";
    EXPECT_FALSE(shown[23]) << "off while they change 4 a second";
    EXPECT_FALSE(shown[24]) << "still off right after: the last 3 s held over 4 changes";
    EXPECT_TRUE(shown[29]) << "back on once the rate is down";
}

} // namespace virtual_orch_test
