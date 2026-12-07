#include "VirtualOrch/leadsheet/LeadSheetEngraving.h"

#include "VirtualOrch/leadsheet/PyCompat.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace leadsheet {

namespace {

constexpr int TPB = kTicksPerBeat;

/** JavaScript's Math.round: half up (towards +infinity). */
auto jsRound(double x) -> int {
    const double f = std::floor(x);
    return static_cast<int>(x - f >= 0.5 ? f + 1.0 : f);
}

auto pc(int p) -> int {
    return ((p % 12) + 12) % 12;
}

auto pyRoundCs(double s) -> int32_t {
    return static_cast<int32_t>(py::round(s * 100.0));
}

constexpr int kNat[7] = {0, 2, 4, 5, 7, 9, 11}; // c d e f g a b
constexpr std::pair<int, int> kSharpTable[12] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 0}, {3, 0},
                                                 {3, 1}, {4, 0}, {4, 1}, {5, 0}, {5, 1}, {6, 0}};
constexpr std::pair<int, int> kFlatTable[12] = {{0, 0}, {1, -1}, {1, 0}, {2, -1}, {2, 0}, {3, 0},
                                                {4, -1}, {4, 0}, {5, -1}, {5, 0}, {6, -1}, {6, 0}};
constexpr int kSharpOrder[7] = {3, 0, 4, 1, 5, 2, 6}; // f c g d a e b
constexpr int kFlatOrder[7] = {6, 2, 5, 1, 4, 0, 3};  // b e a d g c f

constexpr double kKkMaj[12] = {6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88};
constexpr double kKkMin[12] = {6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17};

auto corr(const double *a, const double *b) -> double {
    double sa = a[0], sb = b[0];
    for (int i = 1; i < 12; ++i) {
        sa += a[i];
        sb += b[i];
    }
    const double ma = sa / 12, mb = sb / 12;
    double n = 0, da = 0, db = 0;
    for (int i = 0; i < 12; ++i) {
        n += (a[i] - ma) * (b[i] - mb);
        da += (a[i] - ma) * (a[i] - ma);
        db += (b[i] - mb) * (b[i] - mb);
    }
    return da != 0.0 && db != 0.0 ? n / std::sqrt(da * db) : 0.0;
}

auto valueTicks(NoteValue v) -> int {
    switch (v) {
    case NoteValue::Whole: return 96;
    case NoteValue::Half: return 48;
    case NoteValue::Quarter: return 24;
    case NoteValue::Eighth: return 12;
    case NoteValue::Sixteenth: return 6;
    case NoteValue::ThirtySecond: return 3;
    }
    return 24;
}

} // namespace

// ============================================================================ snapshot

auto exportSnapshot(const LeadSheetTracker &A) -> Snapshot {
    Snapshot s;
    const auto &beats = A.beats();
    for (size_t i = 0; i < beats.size(); ++i)
        s.beats.push_back({pyRoundCs(beats[i]), pyRoundCs(A.beatCommits()[i])});
    for (const auto &m: A.melody()) {
        Snapshot::Mel r;
        r.pitch = m.pitch;
        r.beat = m.beat;
        r.num = m.num;
        r.den = m.den;
        r.commit = pyRoundCs(m.tCommit);
        const auto *n = A.note(m.id);
        if (n != nullptr && n->off.has_value()) {
            const double off = *n->off;
            // searchsorted(beats, off, side="right") - 1
            const auto k = static_cast<long>(std::upper_bound(beats.begin(), beats.end(), off) - beats.begin()) - 1;
            if (k >= 0 && k < static_cast<long>(beats.size()) - 1 && k < static_cast<long>(A.grids().size())) {
                const auto ku = static_cast<size_t>(k);
                const double b0 = beats[ku], b1 = beats[ku + 1];
                const int g = A.grids()[ku];
                const int j = py::roundInt((off - b0) / (b1 - b0) * g);
                r.hasQo = true;
                r.qoNum = static_cast<int>(k) * g + j;
                r.qoDen = g;
                r.qoCommit = pyRoundCs(A.beatCommits()[ku + 1]);
            }
        }
        s.melody.push_back(r);
    }
    auto ch = A.chordCommits();
    std::stable_sort(ch.begin(), ch.end(), [](const ChordCommit &a, const ChordCommit &b) { return a.unit < b.unit; });
    for (const auto &c: ch) {
        auto nm = chords::name(c.state);
        if (! s.chords.empty() && s.chords.back().name == nm)
            continue;
        s.chords.push_back({c.unit, std::move(nm), pyRoundCs(c.tCommit)});
    }
    if (A.meter().has_value())
        s.meter = Snapshot::MeterInfo{A.meter()->beatsPerBar, A.meter()->downbeat, pyRoundCs(A.meter()->tCommit)};
    return s;
}

// ============================================================================ key

auto estimateKey(const std::vector<NoteRow> &rows, double t0, double t1) -> std::optional<Key> {
    double h[12] = {};
    int n = 0;
    for (const auto &r: rows) {
        if (r.onsetCs < t0 || r.onsetCs > t1)
            continue;
        h[pc(r.pitch)] += std::min(r.durCs, 100);
        ++n;
    }
    if (n < 12)
        return std::nullopt;
    double bestC = 0.0;
    int bestTonic = 0;
    bool bestMinor = false, have = false;
    for (int t = 0; t < 12; ++t) {
        for (const bool minor: {false, true}) {
            double prof[12];
            for (int i = 0; i < 12; ++i)
                prof[i] = (minor ? kKkMin : kKkMaj)[pc(i - t)];
            const double c = corr(h, prof);
            if (! have || c > bestC) {
                bestC = c;
                bestTonic = t;
                bestMinor = minor;
                have = true;
            }
        }
    }
    Key key;
    int f = 0;
    double fit = -1.0;
    // the signature: the 7-note scale holding the most sounding time; ties -> fewer accidentals
    for (const int s: {0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7}) {
        const int t = pc(s * 7);
        double v = 0.0;
        for (const int iv: {0, 2, 4, 5, 7, 9, 11})
            v += h[pc(t + iv)];
        key.fits[static_cast<size_t>(s + 7)] = v;
        if (v > fit * 1.005) {
            fit = v;
            f = s;
        }
    }
    const bool minor = bestMinor && pc((bestTonic + 3) * 7) == pc(f * 7);
    key.fifths = f;
    key.tonic = minor ? bestTonic : pc(f * 7);
    key.minor = minor;
    return key;
}

auto KeyTimeline::update(const std::vector<NoteRow> &rows, int32_t firstOnset, int32_t lastEnd, double nowCs) -> void {
    if (! started) {
        if (rows.empty())
            return;
        started = true;
        next = firstOnset + 3000.0;
    }
    while (next <= nowCs && next <= lastEnd + 500.0) {
        const double t = next;
        next += 500.0;
        const auto k = estimateKey(rows, t - 3000.0, t);
        if (! k.has_value())
            continue;
        if (! cur.has_value()) {
            cur = k;
        } else if (pc(k->fifths * 7) == pc(cur->fifths * 7)) {
            const int keep = cur->fifths;
            cur = k;
            cur->fifths = keep;
        } else if (k->fit(k->fifths) > 1.05 * k->fit(cur->fifths)) {
            std::vector<int> cands;
            for (const int a: {k->fifths, k->fifths + 12, k->fifths - 12})
                if (std::abs(a) <= 7)
                    cands.push_back(a);
            int f = cands.front();
            for (const int b: cands)
                if (std::abs(b - cur->fifths) < std::abs(f - cur->fifths))
                    f = b;
            cur = k;
            cur->fifths = f;
        }
    }
}

auto keySpelling(const std::optional<Key> &key) -> std::optional<KeySpelling> {
    if (! key.has_value() || (key->fifths == 0 && ! key->minor))
        return std::nullopt;
    KeySpelling ks;
    const int k = key->fifths;
    ks.fifths = k;
    for (int i = 0; i < std::abs(k); ++i)
        ks.acc[static_cast<size_t>(k > 0 ? kSharpOrder[i] : kFlatOrder[i])] = k > 0 ? 1 : -1;
    for (int p = 0; p < 12; ++p)
        ks.map[static_cast<size_t>(p)] = k >= 0 ? kSharpTable[p] : kFlatTable[p];
    for (int l = 0; l < 7; ++l)
        ks.map[static_cast<size_t>(pc(kNat[l] + ks.acc[static_cast<size_t>(l)]))] = {l, ks.acc[static_cast<size_t>(l)]};
    if (key->minor) { // the raised leading tone: one letter below the tonic, raised
        const int tl = ks.map[static_cast<size_t>(key->tonic)].first;
        const int ll = (tl + 6) % 7;
        const int a = ks.acc[static_cast<size_t>(ll)];
        if (a <= 0) // flat -> natural, natural -> sharp (a sharp letter has no raised form here)
            ks.map[static_cast<size_t>(pc(key->tonic - 1))] = {ll, a + 1};
    }
    return ks;
}

auto spell(int pitch, bool flats) -> Spelled {
    const auto &[l, a] = (flats ? kFlatTable : kSharpTable)[pc(pitch)];
    return {l, a, static_cast<int>(std::floor(pitch / 12.0)) - 1};
}

auto spellKey(int pitch, const KeySpelling &ks) -> Spelled {
    const auto &[l, a] = ks.map[static_cast<size_t>(pc(pitch))];
    // B# belongs to the octave below its pitch, Cb to the octave above
    const int shift = (l == 6 && a == 1) ? -1 : (l == 0 && a == -1) ? 1 : 0;
    return {l, a, static_cast<int>(std::floor(pitch / 12.0)) - 1 + shift};
}

auto rootFifths(const std::string &name) -> std::optional<int> {
    if (name.empty() || name[0] < 'A' || name[0] > 'G')
        return std::nullopt;
    static constexpr int kPos[7] = {3, 5, 0, 2, 4, -1, 1}; // A B C D E F G
    int pos = kPos[name[0] - 'A'];
    if (name.size() > 1 && name[1] == '#')
        pos += 7;
    else if (name.size() > 1 && name[1] == 'b')
        pos -= 7;
    return pos;
}

auto spellNearRoot(int pitch, int rootPos, const std::optional<KeySpelling> &ks) -> Spelled {
    static constexpr int kLetterPos[7] = {0, 2, 4, -1, 1, 3, 5}; // c d e f g a b
    const auto posOf = [](const std::pair<int, int> &la) { return kLetterPos[la.first] + 7 * la.second; };
    const int p = pc(pitch);
    if (ks.has_value()) {
        const auto &la = ks->map[static_cast<size_t>(p)];
        if (ks->acc[static_cast<size_t>(la.first)] == la.second)
            return spellKey(pitch, *ks); // in the key
    } else if (kSharpTable[p].second == 0) {
        return spell(pitch, false); // a natural
    }
    const auto &sharp = kSharpTable[p], &flat = kFlatTable[p];
    const int ds = std::abs(posOf(sharp) - rootPos), df = std::abs(posOf(flat) - rootPos);
    const bool flats = df < ds || (df == ds && ! (ks.has_value() && ks->fifths > 0));
    const auto &[l, a] = flats ? flat : sharp;
    return {l, a, static_cast<int>(std::floor(pitch / 12.0)) - 1};
}

/** buildViewState(chordSpelling): the chord name's root is a note of the key (true without a key: nothing to respell). */
static auto rootInKey(const std::string &name, const std::optional<KeySpelling> &ks) -> bool {
    if (! ks.has_value() || name.empty() || name[0] < 'A' || name[0] > 'G')
        return true;
    static constexpr int kLetterOf[7] = {5, 6, 0, 1, 2, 3, 4}; // A..G -> letter index (c = 0)
    const int acc = name.size() > 1 && name[1] == '#' ? 1 : name.size() > 1 && name[1] == 'b' ? -1 : 0;
    const auto &[l, a] = ks->map[static_cast<size_t>(pc(kNat[kLetterOf[name[0] - 'A']] + acc))];
    return ks->acc[static_cast<size_t>(l)] == a;
}

auto isFlatName(const std::string &name) -> bool {
    return name.size() >= 2 && name[1] == 'b';
}

auto respell(const std::string &name, const std::optional<KeySpelling> &ks) -> std::string {
    if (! ks.has_value() || name.empty() || name[0] < 'A' || name[0] > 'G')
        return name;
    static constexpr int kLetterOf[7] = {5, 6, 0, 1, 2, 3, 4}; // A..G -> letter index (c = 0)
    const int letter = kLetterOf[name[0] - 'A'];
    int acc = 0;
    size_t rest = 1;
    if (name.size() > 1 && (name[1] == 'b' || name[1] == '#')) {
        acc = name[1] == '#' ? 1 : -1;
        rest = 2;
    }
    const auto &[l, a] = ks->map[static_cast<size_t>(pc(kNat[letter] + acc))];
    static constexpr char kUpper[7] = {'C', 'D', 'E', 'F', 'G', 'A', 'B'};
    std::string out(1, kUpper[l]);
    if (a == 1)
        out += '#';
    else if (a == -1)
        out += 'b';
    return out + name.substr(rest);
}

// ============================================================================ view state

auto triadName(const std::string &name) -> std::string {
    const auto ends = [&](const std::string &suf) {
        return name.size() > suf.size() && name.compare(name.size() - suf.size(), suf.size(), suf) == 0;
    };
    const auto cut = [&](size_t n, const char *add) { return name.substr(0, name.size() - n) + add; };
    if (ends("dim7"))
        return cut(4, "dim");
    if (ends("\xC3\xB8" "7")) // ø7
        return cut(3, "dim");
    if (ends("maj7"))
        return cut(4, "");
    if (ends("m7"))
        return cut(2, "m");
    return name; // a dominant seventh stays (C7)
}

auto chordRateShown(const std::vector<double> &changeCs, const std::vector<double> &beatCs) -> std::vector<bool> {
    // the state at each change: decided at the beats (and at the change itself), from the changes before it
    std::vector<bool> out(changeCs.size(), true);
    bool fast = false;
    size_t lo = 0, hi = 0, bi = 0;
    const auto step = [&](double t) {
        while (hi < changeCs.size() && changeCs[hi] <= t)
            ++hi;
        while (lo < hi && changeCs[lo] <= t - kChordRateWindowCs)
            ++lo;
        const int n = static_cast<int>(hi - lo);
        if (! fast && n > kChordRateOn)
            fast = true;
        else if (fast && n <= kChordRateOff)
            fast = false;
    };
    for (size_t i = 0; i < changeCs.size(); ++i) {
        while (bi < beatCs.size() && beatCs[bi] < changeCs[i])
            step(beatCs[bi++]);
        step(changeCs[i]);
        out[i] = ! fast;
    }
    return out;
}

auto buildViewState(const Snapshot &A, const std::vector<NoteRow> &rows, const std::optional<Key> &key, double t,
                    std::optional<double> clockCs, bool chordSpelling, bool mergeRepeats, bool appChords)
    -> std::optional<ViewState> {
    std::vector<Snapshot::Beat> beats;
    for (const auto &b: A.beats)
        if (b.commit <= t)
            beats.push_back(b);
    const int nb = static_cast<int>(beats.size());
    if (nb < 2)
        return std::nullopt;
    ViewState st;
    int bpb = 4, db = 0;
    if (A.meter.has_value() && A.meter->commit <= t) {
        bpb = A.meter->beatsPerBar;
        db = A.meter->downbeat;
        st.provisional = false;
    }
    st.beatsPerBar = bpb;
    const int lastBeat = nb - 1;
    // the melody line
    std::vector<const Snapshot::Mel *> mel;
    for (const auto &m: A.melody)
        if (m.commit <= t)
            mel.push_back(&m);
    const auto startTick = [](const Snapshot::Mel &m) {
        return jsRound((static_cast<double>(m.beat) + static_cast<double>(m.num) / m.den) * TPB);
    };
    std::vector<LineNote> line;
    for (size_t i = 0; i < mel.size(); ++i) {
        const auto &m = *mel[i];
        const int s = startTick(m);
        int e = i + 1 < mel.size() ? startTick(*mel[i + 1]) : lastBeat * TPB;
        if (m.hasQo && m.qoCommit <= t) {
            const int qo = jsRound(static_cast<double>(m.qoNum) / m.qoDen * TPB);
            if (qo > s && qo < e)
                e = qo; // released: a rest until the next note of the line
        }
        if (e > s)
            line.push_back({s, e, m.pitch});
    }
    st.key = key;
    st.chordSpelling = chordSpelling;
    const auto ks = keySpelling(key);
    for (const auto &c: A.chords) {
        if (c.commit > t)
            continue;
        const int s = jsRound(c.unit / 2.0 * TPB);
        auto nm = chordSpelling && ! rootInKey(c.name, ks) ? c.name : respell(c.name, ks);
        if (appChords) // the app (Dec 6 2026): only a dominant seventh keeps its 7
            nm = triadName(nm);
        if (st.chords.empty() || st.chords.back().name != nm)
            st.chords.push_back({s, std::move(nm)});
    }
    if (appChords) {
        // chord names off while they change more than twice a second (the chords still spell the notes)
        std::vector<double> beatCs, changeCs;
        for (const auto &b: beats)
            beatCs.push_back(b.t);
        for (const auto &c: st.chords) {
            const int k = std::min(c.s / TPB, nb - 1);
            const double frac = static_cast<double>(c.s - k * TPB) / TPB;
            const double len = k + 1 < nb ? beatCs[static_cast<size_t>(k + 1)] - beatCs[static_cast<size_t>(k)]
                                          : (nb > 1 ? beatCs[static_cast<size_t>(nb - 1)] - beatCs[static_cast<size_t>(nb - 2)] : 50.0);
            changeCs.push_back(beatCs[static_cast<size_t>(k)] + frac * len);
        }
        const auto shown = chordRateShown(changeCs, beatCs);
        for (size_t i = 0; i < st.chords.size(); ++i)
            st.chords[i].shown = shown[i];
    }
    // the clock in beats: past the last committed beat, extrapolated at the last beat's length
    const double bl = beats[static_cast<size_t>(nb - 1)].t;
    const double per = std::max(10.0, bl - beats[static_cast<size_t>(nb - 2)].t);
    const auto beatAt = [&](double tc) { return lastBeat + (tc - bl) / per; };
    // the clock inside the committed beats (a speculative run's): between the two beats around it
    const auto clockBeat = [&](double tc) {
        if (tc >= bl)
            return beatAt(tc);
        if (tc <= beats[0].t)
            return (tc - beats[0].t) / std::max(10.0, static_cast<double>(beats[1].t - beats[0].t));
        const auto it = std::upper_bound(beats.begin(), beats.end(), tc, [](double x, const Snapshot::Beat &b) { return x < b.t; });
        const auto i = static_cast<size_t>(it - beats.begin()) - 1;
        return static_cast<double>(i) + (tc - beats[i].t) / std::max(1.0, static_cast<double>(beats[i + 1].t - beats[i].t));
    };
    const double nowBeat = clockCs.has_value() ? clockBeat(*clockCs) : beatAt(t);
    // heard after the last committed beat: the top note of each onset group (40 ms), not yet placed
    for (const auto &r: rows) {
        if (r.onsetCs <= bl || r.onsetCs > t)
            continue;
        if (! st.prov.empty() && r.onsetCs - st.prov.back().onsetCs <= 4) {
            st.prov.back().pitch = std::max(st.prov.back().pitch, r.pitch);
            continue;
        }
        st.prov.push_back({r.onsetCs, r.pitch, jsRound(beatAt(r.onsetCs) * TPB)});
    }
    // bars: downbeat db, bpb beats each; the 6 before the clock's bar, it, and the next
    const auto barOf = [&](double beat) { return static_cast<int>(std::floor((beat - db) / bpb)); };
    const int nowBar = barOf(nowBeat);
    const int lastBar = std::max(nowBar + 1, barOf(beatAt(t)) + 1); // a look-ahead's bars up to its horizon
    for (int k = std::max(barOf(0), nowBar - 6); k <= lastBar; ++k)
        st.bars.push_back({(db + k * bpb) * TPB, bpb});
    if (! st.bars.empty() && st.bars.front().start < 0) // the pickup bar
        st.bars.front() = {0, db != 0 ? db : bpb};
    // a rest shorter than half a beat between two melody notes is absorbed into the note before it
    for (size_t i = 0; i + 1 < line.size(); ++i) {
        const int gap = line[i + 1].s - line[i].e;
        if (gap > 0 && gap < TPB / 2)
            line[i].e = line[i + 1].s;
    }
    // repeated notes (the app, Dec 6 2026): one pitch again with no rest between -> one note
    if (mergeRepeats) {
        std::vector<LineNote> merged;
        for (const auto &m: line)
            if (! merged.empty() && merged.back().pitch == m.pitch && m.s <= merged.back().e)
                merged.back().e = std::max(merged.back().e, m.e);
            else
                merged.push_back(m);
        line = std::move(merged);
    }
    // the grand staff: to the bass staff below A3, back to the treble above D4
    bool low = false;
    for (const auto &m: line) {
        if (! low && m.pitch < 57)
            low = true;
        else if (low && m.pitch > 62)
            low = false;
        (low ? st.bass : st.treble).push_back(m);
    }
    st.cutoff = lastBeat * TPB;
    st.nowTick = nowBeat * TPB;
    return st;
}

// ============================================================================ engraving

auto chunks(int s, int e, int bpb, const std::function<bool(int)> &tripletBeat) -> std::vector<Chunk> {
    struct Row {
        int len;
        NoteValue v;
        int dots;
    };
    static constexpr Row kDuple[] = {{24, NoteValue::Quarter, 0}, {18, NoteValue::Eighth, 1}, {12, NoteValue::Eighth, 0},
                                     {9, NoteValue::Sixteenth, 1}, {6, NoteValue::Sixteenth, 0}, {3, NoteValue::ThirtySecond, 0}};
    static constexpr Row kTrip[] = {{16, NoteValue::Quarter, 0}, {8, NoteValue::Eighth, 0}, {4, NoteValue::Sixteenth, 0}};
    std::vector<Chunk> out;
    int x = s;
    while (x < e) {
        const int beatStart = (x / TPB) * TPB, beatEnd = beatStart + TPB;
        if (x == beatStart && e - x >= TPB && ! tripletBeat(x / TPB)) {
            // whole beats from a beat start
            const int r = e - x;
            Chunk c{x, TPB, NoteValue::Quarter, 0, false};
            if (x == 0 && r >= 4 * TPB && bpb >= 4) {
                c.len = 4 * TPB;
                c.value = NoteValue::Whole;
            } else if (x % (2 * TPB) == 0 && r >= 3 * TPB && (bpb == 3 || x == 0 || x == 2 * TPB)
                       && x + 3 * TPB <= bpb * TPB && bpb != 4) {
                c.len = 3 * TPB;
                c.value = NoteValue::Half;
                c.dots = 1;
            } else if (x % (2 * TPB) == 0 && r >= 2 * TPB && x + 2 * TPB <= bpb * TPB) {
                c.len = 2 * TPB;
                c.value = NoteValue::Half;
            }
            out.push_back(c);
            x += c.len;
            continue;
        }
        const int lim = std::min(e, beatEnd);
        const bool trip = tripletBeat(x / TPB);
        bool done = false;
        const Row *table = trip ? kTrip : kDuple;
        const int rows = trip ? 3 : 6;
        for (int i = 0; i < rows; ++i) {
            const auto &rw = table[i];
            if (rw.len > lim - x)
                continue;
            const int rel = x - beatStart;
            if (rw.dots && rel % (rw.len == 18 ? TPB : 12) != 0 && ! (rw.len == 9 && rel % 6 == 0))
                continue;
            if (! rw.dots && rw.len < TPB && rel % rw.len != 0)
                continue;
            out.push_back({x, rw.len, rw.v, rw.dots, trip});
            x += rw.len;
            done = true;
            break;
        }
        if (! done) { // fall back to the smallest unit
            const int len = std::max(1, std::min(lim - x, trip ? 4 : 3));
            out.push_back({x, len, trip ? NoteValue::Sixteenth : NoteValue::ThirtySecond, 0, trip});
            x += len;
        }
    }
    return out;
}

namespace {

struct Item {
    int s = 0, e = 0;
    int pitch = 0;
    bool rest = false, tiedIn = false, tiedOut = false;
};

struct Meta {
    bool rest = false;
    int itemIndex = 0;
    bool first = false, last = false;
};

struct BuiltVoice {
    Voice voice;
    std::vector<Meta> meta;
    std::vector<Item> items;
};

/** VexFlow's generateBeams (groups of a quarter, rests break beams) and stem directions. */
auto beamAndStem(Voice &v, bool bassStaff) -> void {
    auto &ns = v.notes;
    std::vector<std::vector<int>> groups;
    std::vector<int> cur;
    int currentTicks = 0;
    for (int i = 0; i < static_cast<int>(ns.size()); ++i) {
        const auto &n = ns[static_cast<size_t>(i)];
        std::vector<int> next;
        cur.push_back(i);
        int perGroup = TPB;
        int total = currentTicks;
        for (const int j: cur)
            total += ns[static_cast<size_t>(j)].len;
        const bool unbeamable = static_cast<int>(n.value) < 8;
        if (unbeamable && n.triplet)
            perGroup *= 2;
        if (total > perGroup) {
            if (! unbeamable) {
                cur.pop_back();
                next.push_back(i);
            }
            groups.push_back(cur);
            do {
                total -= TPB;
                currentTicks = total;
            } while (currentTicks >= TPB);
            cur = next;
        } else if (total == perGroup) {
            groups.push_back(cur);
            currentTicks = 0;
            cur = next;
        }
    }
    if (! cur.empty())
        groups.push_back(cur);
    for (const auto &g: groups) {
        if (g.size() < 2)
            continue;
        bool beamable = true;
        for (const int j: g) {
            const auto &n = ns[static_cast<size_t>(j)];
            const int intrinsic = valueTicks(n.value) * (n.dots ? 3 : 2) / 2;
            if (intrinsic >= TPB)
                beamable = false;
        }
        if (! beamable)
            continue;
        std::vector<int> run;
        const auto flush = [&] {
            if (run.size() >= 2) {
                BeamGroup b{run.front(), run.back(), 1};
                double lineSum = 0.0;
                for (const int j: run)
                    lineSum += staffLine(ns[static_cast<size_t>(j)].spelled.step(), bassStaff) - 3.0;
                b.stem = lineSum >= 0 ? -1 : 1;
                const int bi = static_cast<int>(v.beams.size());
                for (const int j: run) {
                    ns[static_cast<size_t>(j)].beam = bi;
                    ns[static_cast<size_t>(j)].stem = b.stem;
                }
                v.beams.push_back(b);
            }
            run.clear();
        };
        for (const int j: g) {
            const auto &n = ns[static_cast<size_t>(j)];
            if (n.rest || static_cast<int>(n.value) < 8)
                flush();
            else
                run.push_back(j);
        }
        flush();
    }
    for (auto &n: ns)
        if (! n.rest && n.beam < 0)
            n.stem = n.value == NoteValue::Whole ? 0 : (staffLine(n.spelled.step(), bassStaff) < 3.0 ? 1 : -1);
    for (auto &t: v.tuplets) {
        const int b = ns[static_cast<size_t>(t.first)].beam;
        t.beamed = b >= 0;
        for (int j = t.first; j <= t.last; ++j)
            t.beamed = t.beamed && ns[static_cast<size_t>(j)].beam == b;
    }
}

} // namespace

auto engrave(const ViewState &st) -> Engraving {
    Engraving out;
    out.ks = keySpelling(st.key);
    const auto &ks = out.ks;
    out.beatsPerBar = st.bars.empty() ? st.beatsPerBar : st.bars.back().bpb;
    const auto &chords = st.chords;
    struct Sym {
        NoteRef at;
        std::string name;
        int tick;
        bool onNote;
    };
    std::vector<Sym> symbols;
    struct Carry {
        std::optional<NoteRef> last;
        bool open = false;
    };
    Carry carry[2];

    for (int bi = 0; bi < static_cast<int>(st.bars.size()); ++bi) {
        const auto &bar = st.bars[static_cast<size_t>(bi)];
        EngravedBar eb;
        eb.start = bar.start;
        eb.bpb = bar.bpb;
        const int b0 = bar.start, b1 = bar.start + bar.bpb * TPB;
        const int end = std::min(b1, st.cutoff);
        if (end <= b0) {
            out.bars.push_back(std::move(eb));
            continue;
        }
        eb.hasNotes = true;
        const auto chordAt = [&](int t) -> const std::string * {
            const std::string *nm = nullptr;
            for (const auto &c: chords) {
                if (c.s <= t + b0)
                    nm = &c.name;
                else
                    break;
            }
            return nm;
        };
        std::vector<int> cuts;
        for (const auto &c: chords)
            if (c.s > b0 && c.s < end)
                cuts.push_back(c.s - b0);
        bool chordInBar = false;
        for (const auto &c: chords)
            chordInBar = chordInBar || (c.s >= b0 && c.s < b1);

        const auto build = [&](const std::vector<LineNote> &line, int staff) -> BuiltVoice {
            BuiltVoice bv;
            std::vector<Item> items;
            for (const auto &m: line) {
                if (m.e <= b0 || m.s >= end)
                    continue;
                items.push_back({std::max(m.s, b0) - b0, std::min(m.e, end) - b0, m.pitch, false, m.s < b0, m.e > b1});
            }
            std::stable_sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.s < b.s; });
            auto &filled = bv.items;
            int pos = 0;
            for (const auto &it: items) {
                if (it.s > pos)
                    filled.push_back({pos, it.s, 0, true, false, false});
                if (it.e > it.s)
                    filled.push_back(it);
                pos = std::max(pos, it.e);
            }
            if (pos < end - b0)
                filled.push_back({pos, end - b0, 0, true, false, false});
            const bool wholeRest = filled.size() == 1 && filled[0].rest && end == b1 && ! (staff == 0 && chordInBar);
            // triplet beats: some boundary in the beat is off the duple grid
            std::set<int> tripSet;
            for (const auto &f: filled)
                for (const int t: {f.s, f.e})
                    if (t % 3 != 0)
                        tripSet.insert(((t % (bar.bpb * TPB) == 0) ? t - 1 : t) / TPB);
            for (const int c: cuts) {
                if (c % 3 == 0)
                    continue;
                bool inNote = staff == 0;
                for (const auto &f: filled)
                    inNote = inNote || (! f.rest && f.s < c && c < f.e);
                if (inNote)
                    tripSet.insert(c / TPB);
            }
            const auto tripletBeat = [&](int k) { return tripSet.count(k) > 0; };
            std::map<int, int> accState; // step -> accidental assumed by the reader
            if (wholeRest) {
                EngravedNote n;
                n.tick = b0;
                n.len = end - b0;
                n.value = NoteValue::Whole;
                n.rest = n.wholeRest = true;
                bv.voice.notes.push_back(n);
                bv.meta.push_back({true, 0, true, true});
                return bv;
            }
            for (int fi = 0; fi < static_cast<int>(filled.size()); ++fi) {
                const auto &f = filled[static_cast<size_t>(fi)];
                std::vector<int> pts{f.s};
                if (! (f.rest && staff == 1))
                    for (const int c: cuts)
                        if (c > f.s && c < f.e)
                            pts.push_back(c);
                pts.push_back(f.e);
                for (size_t k = 0; k + 1 < pts.size(); ++k) {
                    const auto ch = chunks(pts[k], pts[k + 1], bar.bpb, tripletBeat);
                    for (size_t ci = 0; ci < ch.size(); ++ci) {
                        const auto &c = ch[ci];
                        EngravedNote n;
                        n.tick = b0 + c.start;
                        n.len = c.len;
                        n.value = c.value;
                        n.dots = c.dots;
                        n.triplet = c.triplet;
                        n.rest = f.rest;
                        if (f.rest) {
                            n.spelled = staff == 1 ? Spelled{1, 0, 3} : Spelled{6, 0, 4}; // d/3, b/4
                        } else {
                            n.pitch = f.pitch;
                            const auto *nm = chordAt(c.start);
                            const auto root = st.chordSpelling && nm != nullptr ? rootFifths(*nm) : std::nullopt;
                            if (root.has_value()) {
                                n.spelled = spellNearRoot(f.pitch, *root, ks);
                            } else if (ks.has_value()) {
                                n.spelled = spellKey(f.pitch, *ks);
                            } else {
                                n.spelled = spell(f.pitch, nm != nullptr && isFlatName(*nm));
                            }
                            const int keyName = n.spelled.step();
                            if (k == 0 && ci == 0 && ! f.tiedIn) {
                                // what the reader assumes: this bar's earlier accidental on the same line, else the key
                                const auto it = accState.find(keyName);
                                const int prevAcc = it != accState.end()
                                                        ? it->second
                                                        : (ks.has_value() ? ks->acc[static_cast<size_t>(n.spelled.letter)] : 0);
                                if (n.spelled.acc != prevAcc)
                                    n.accidental = n.spelled.acc;
                            }
                            accState[keyName] = n.spelled.acc;
                        }
                        const int idx = static_cast<int>(bv.voice.notes.size());
                        for (const auto &cm: chords)
                            if (cm.s - b0 == c.start) {
                                symbols.push_back({NoteRef{bi, staff, idx}, cm.name, b0 + c.start, ! f.rest});
                                break;
                            }
                        bv.voice.notes.push_back(n);
                        bv.meta.push_back({f.rest, fi, k == 0 && ci == 0, k + 2 == pts.size() && ci + 1 == ch.size()});
                    }
                }
            }
            // one 3:2 tuplet per triplet beat
            std::map<int, std::pair<int, int>> byBeat;
            for (int i = 0; i < static_cast<int>(bv.voice.notes.size()); ++i) {
                const auto &n = bv.voice.notes[static_cast<size_t>(i)];
                if (! n.triplet)
                    continue;
                const int beat = (n.tick - b0) / TPB;
                auto [it, inserted] = byBeat.try_emplace(beat, i, i);
                if (! inserted)
                    it->second.second = i;
            }
            for (const auto &[beat, r]: byBeat)
                bv.voice.tuplets.push_back({r.first, r.second, false});
            return bv;
        };

        auto V1 = build(st.treble, 0), V2 = build(st.bass, 1);
        // the first visible bar repeats the chord still in effect (as a lead sheet does at the start of a line)
        if (bi == 0 && ! V1.voice.notes.empty()) {
            bool atStart = false;
            for (const auto &c: chords)
                atStart = atStart || c.s == b0;
            const auto *held = atStart ? nullptr : chordAt(0);
            if (held != nullptr) {
                symbols.insert(symbols.begin(), Sym{NoteRef{bi, 0, 0}, *held, b0, ! V1.meta[0].rest});
                if (! V2.voice.notes.empty() && ! V2.meta[0].rest)
                    symbols.push_back({NoteRef{bi, 1, 0}, *held, b0, true});
            }
        }
        BuiltVoice *voices[2] = {&V1, &V2};
        for (int staff = 0; staff < 2; ++staff) {
            auto &V = *voices[staff];
            beamAndStem(V.voice, staff == 1);
            auto &cr = carry[staff];
            const int nn = static_cast<int>(V.voice.notes.size());
            for (int i = 0; i < nn; ++i) {
                const auto &m = V.meta[static_cast<size_t>(i)];
                if (m.rest)
                    continue;
                const auto &item = V.items[static_cast<size_t>(m.itemIndex)];
                if (i == 0 && item.tiedIn && cr.last.has_value() && cr.open)
                    out.ties.push_back({*cr.last, NoteRef{bi, staff, 0}});
                if (! m.last && i + 1 < nn)
                    out.ties.push_back({NoteRef{bi, staff, i}, NoteRef{bi, staff, i + 1}});
            }
            if (nn > 0) {
                const auto &lm = V.meta.back();
                cr.last = NoteRef{bi, staff, nn - 1};
                cr.open = ! lm.rest && V.items[static_cast<size_t>(lm.itemIndex)].tiedOut;
            }
        }
        eb.treble = std::move(V1.voice);
        eb.bass = std::move(V2.voice);
        out.bars.push_back(std::move(eb));
    }
    // chord names off while they change too fast (ChordMark::shown): the symbol of a hidden chord is dropped
    std::erase_if(symbols, [&](const Sym &sy) {
        const ChordMark *at = nullptr;
        for (const auto &c: chords)
            if (c.s <= sy.tick)
                at = &c;
        return at != nullptr && ! at->shown;
    });
    // one symbol per chord tick: on the staff whose note sounds there, else the first seen
    std::map<int, size_t> byTick;
    std::vector<Sym> uniq;
    for (const auto &sy: symbols) {
        const auto it = byTick.find(sy.tick);
        if (it == byTick.end()) {
            byTick.emplace(sy.tick, uniq.size());
            uniq.push_back(sy);
        } else if (sy.onNote && ! uniq[it->second].onNote) {
            uniq[it->second] = sy;
        }
    }
    std::stable_sort(uniq.begin(), uniq.end(), [](const Sym &a, const Sym &b) { return a.tick < b.tick; });
    for (const auto &sy: uniq)
        out.symbols.push_back({sy.tick, sy.name, sy.at});
    // heard, not yet placed: grey heads at their extrapolated beat
    for (const auto &pv: st.prov) {
        const bool bassStaff = pv.pitch < 60;
        const auto sp = ks.has_value() ? spellKey(pv.pitch, *ks) : spell(pv.pitch, false);
        out.prov.push_back({pv.tick, bassStaff, sp.step()});
    }
    return out;
}

} // namespace leadsheet
