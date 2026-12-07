#include "VirtualOrch/leadsheet/ChordTracker.h"

#include "VirtualOrch/leadsheet/PyCompat.h"

#include <algorithm>
#include <cmath>

namespace leadsheet::chords {

namespace {

struct QualityInfo {
    std::array<int, 4> intervals;
    int count;
    const char *suffix;
    const char *triad;
    bool seventh;
};

constexpr std::array<QualityInfo, kQualities> kInfo{{
    {{0, 4, 7, 0}, 3, "", "maj", false},
    {{0, 3, 7, 0}, 3, "m", "min", false},
    {{0, 3, 6, 0}, 3, "dim", "dim", false},
    {{0, 4, 8, 0}, 3, "+", "aug", false},
    {{0, 4, 7, 10}, 4, "7", "maj", true},
    {{0, 4, 7, 11}, 4, "maj7", "maj", true},
    {{0, 3, 7, 10}, 4, "m7", "min", true},
    {{0, 3, 6, 10}, 4, "\xC3\xB8" "7", "dim", true}, // ø7
    {{0, 3, 6, 9}, 4, "dim7", "dim", true},
}};

constexpr std::array<const char *, 12> kNamesSharp{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
constexpr std::array<const char *, 12> kNamesFlat{"C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"};

/** TEMPL[s][pc]: 1 when pc is a chord tone of state s. */
struct Templates {
    std::array<std::array<bool, 12>, kStates> t{};
    Templates() {
        for (int s = 0; s < kStates; ++s) {
            const auto &q = kInfo[static_cast<size_t>(s % kQualities)];
            for (int i = 0; i < q.count; ++i)
                t[static_cast<size_t>(s)][static_cast<size_t>((rootOf(s) + q.intervals[static_cast<size_t>(i)]) % 12)] = true;
        }
    }
};

auto templates() -> const Templates & {
    static const Templates t;
    return t;
}

auto sum12(const std::array<double, 12> &w) -> double {
    return py::pairwiseSum(w.data(), 12);
}

} // namespace

auto name(int state) -> std::string {
    const int r = rootOf(state);
    const auto &q = kInfo[static_cast<size_t>(state % kQualities)];
    const std::string triad = q.triad;
    const bool minor = triad == "min" || triad == "dim";
    const bool flats = (r == 1 || r == 3 || r == 8 || r == 10) && ! (minor && (r == 1 || r == 8));
    return std::string(flats ? kNamesFlat[static_cast<size_t>(r)] : kNamesSharp[static_cast<size_t>(r)]) + q.suffix;
}

auto triadClass(int state) -> const char * {
    return kInfo[static_cast<size_t>(state % kQualities)].triad;
}

auto unitProfile(const std::vector<SoundingNote> &notes, double u0, double u1) -> UnitProfile {
    UnitProfile out;
    const double len = u1 - u0;
    int low = -1;
    bool haveLow = false;
    for (const auto &n: notes) {
        const double ov = std::min(n.end, u1) - std::max(n.on, u0);
        if (ov <= 0.0)
            continue;
        out.w[static_cast<size_t>(((n.pitch % 12) + 12) % 12)] += ov / len;
        if (ov / len >= 0.3 && (! haveLow || n.pitch < low)) {
            low = n.pitch;
            haveLow = true;
        }
    }
    out.total = sum12(out.w);
    out.bassPc = haveLow ? ((low % 12) + 12) % 12 : -1;
    return out;
}

auto keyTones(const KeyContext &key) -> std::array<bool, 12> {
    std::array<bool, 12> in{};
    static constexpr std::array<int, 7> kMajor{0, 2, 4, 5, 7, 9, 11};
    static constexpr std::array<int, 8> kMinor{0, 2, 3, 5, 7, 8, 10, 11}; // natural minor + the raised seventh
    if (key.minor)
        for (const int iv: kMinor)
            in[static_cast<size_t>((key.tonic + iv) % 12)] = true;
    else
        for (const int iv: kMajor)
            in[static_cast<size_t>((key.tonic + iv) % 12)] = true;
    return in;
}

auto keyDistance(int state, const KeyContext &key) -> int {
    // per (relative-major tonic, state): 0..6 steps, computed once
    static const auto table = [] {
        std::array<std::array<int, kStates>, 12> d{};
        const auto pos = [](int pc) { return (pc * 7) % 12; }; // place on the circle of fifths
        static constexpr std::array<int, 7> kMajor{0, 2, 4, 5, 7, 9, 11};
        static constexpr std::array<int, 7> kHarm{0, 2, 3, 5, 7, 8, 11};
        for (int ref = 0; ref < 12; ++ref)
            for (int s = 0; s < kStates; ++s) {
                const auto &chord = templates().t[static_cast<size_t>(s)];
                int best = 6;
                for (int t = 0; t < 12; ++t) {
                    std::array<bool, 12> maj{}, harm{};
                    for (const int iv: kMajor)
                        maj[static_cast<size_t>((t + iv) % 12)] = true;
                    for (const int iv: kHarm) // the harmonic minor on t's relative minor
                        harm[static_cast<size_t>((t + 9 + iv) % 12)] = true;
                    bool inMaj = true, inHarm = true;
                    for (size_t pc = 0; pc < 12; ++pc)
                        if (chord[pc]) {
                            inMaj = inMaj && maj[pc];
                            inHarm = inHarm && harm[pc];
                        }
                    if (! inMaj && ! inHarm)
                        continue;
                    const int dd = std::abs(pos(t) - pos(ref));
                    best = std::min(best, std::min(dd, 12 - dd));
                }
                d[static_cast<size_t>(ref)][static_cast<size_t>(s)] = best;
            }
        return d;
    }();
    const int ref = key.minor ? (key.tonic + 3) % 12 : key.tonic;
    return table[static_cast<size_t>(ref)][static_cast<size_t>(state)];
}

auto emission(const UnitProfile &profile, const Params &p, const std::optional<KeyContext> &key) -> Scores {
    Scores sc{};
    if (profile.total < p.minSound)
        return sc;
    std::array<double, 12> wn{};
    for (size_t i = 0; i < 12; ++i)
        wn[i] = profile.w[i] / profile.total;
    const int bass = profile.bassPc;
    if (bass >= 0) {
        const double mx = *std::max_element(wn.begin(), wn.end());
        wn[static_cast<size_t>(bass)] += p.bassW * mx;
        const double s = sum12(wn);
        for (auto &x: wn)
            x /= s;
    }
    const auto &T = templates().t;
    std::array<bool, 12> present{};
    for (size_t i = 0; i < 12; ++i)
        present[i] = wn[i] > 0.04;
    const double scale = std::min(1.0, profile.total);
    const auto inKey = key.has_value() ? keyTones(*key) : std::array<bool, 12>{};
    for (int s = 0; s < kStates; ++s) {
        const auto su = static_cast<size_t>(s);
        double inside = 0.0;
        for (size_t i = 0; i < 12; ++i)
            if (T[su][i])
                inside += wn[i];
        const double outside = 1.0 - inside;
        double v = inside - p.lambda * outside;
        const auto &q = kInfo[static_cast<size_t>(s % kQualities)];
        const int r = rootOf(s);
        double miss = 0.0;
        for (int i = 0; i < q.count; ++i) {
            const int iv = q.intervals[static_cast<size_t>(i)];
            if (! present[static_cast<size_t>((r + iv) % 12)])
                miss += iv == 7 ? p.miss5 : p.miss;
        }
        v -= miss;
        if (q.seventh)
            v -= p.seventh;
        if (qualityOf(s) == Quality::Aug)
            v -= p.aug;
        if (bass >= 0) {
            if (T[su][static_cast<size_t>(bass)])
                v += p.bassIn;
            if (bass == r)
                v += p.bassRoot;
        }
        if (key.has_value()) {
            v -= p.keyStep * keyDistance(s, *key);
            if (qualityOf(s) == Quality::Dim)
                v -= p.keyDim;
            for (size_t i = 0; i < 12; ++i)
                if (T[su][i] && ! inKey[i] && ! present[i])
                    v -= p.keyUnheard;
        }
        sc[su] = v * scale;
    }
    return sc;
}

auto viterbi(const std::vector<Scores> &e, const std::vector<bool> &onBeat) -> std::vector<int> {
    const size_t n = e.size();
    if (n == 0)
        return {};
    Scores delta = e[0];
    std::vector<std::array<int16_t, kStates>> back(n);
    for (size_t k = 1; k < n; ++k) {
        const double c = changeCost(onBeat[k]);
        const auto best = py::argmax(delta.begin(), delta.end());
        const double move = delta[best] - c;
        for (size_t s = 0; s < static_cast<size_t>(kStates); ++s) {
            const bool take = move > delta[s];
            back[k][s] = static_cast<int16_t>(take ? best : s);
            delta[s] = (take ? move : delta[s]) + e[k][s];
        }
    }
    std::vector<int> path{static_cast<int>(py::argmax(delta.begin(), delta.end()))};
    for (size_t k = n - 1; k > 0; --k)
        path.push_back(back[k][static_cast<size_t>(path.back())]);
    std::reverse(path.begin(), path.end());
    return path;
}

auto segmentOffline(std::vector<SoundingNote> notes, double unit) -> std::vector<Segment> {
    if (notes.empty())
        return {};
    double t0 = 1e300, t1 = -1e300;
    for (const auto &n: notes) {
        t0 = std::min(t0, n.on);
        t1 = std::max(t1, n.end);
    }
    t0 = std::floor(t0);
    std::sort(notes.begin(), notes.end(), [](const SoundingNote &a, const SoundingNote &b) {
        if (a.on != b.on)
            return a.on < b.on;
        if (a.end != b.end)
            return a.end < b.end;
        return a.pitch < b.pitch;
    });
    std::vector<double> starts;
    for (size_t k = 0;; ++k) { // np.arange(t0, t1, unit)
        const double s = t0 + static_cast<double>(k) * unit;
        if (s >= t1)
            break;
        starts.push_back(s);
    }
    std::vector<Scores> E;
    std::vector<bool> empty, onBeat;
    size_t j0 = 0;
    for (const double u0: starts) {
        const double u1 = u0 + unit;
        while (j0 < notes.size() && notes[j0].on < u0 - 64)
            ++j0;
        std::vector<SoundingNote> win;
        for (size_t j = j0; j < notes.size(); ++j)
            if (notes[j].on < u1 && notes[j].end > u0)
                win.push_back(notes[j]);
        const auto prof = unitProfile(win, u0, u1);
        E.push_back(emission(prof));
        empty.push_back(prof.total < kParams.minSound);
        onBeat.push_back(std::abs(u0 - std::nearbyint(u0)) < 1e-6);
    }
    const auto path = viterbi(E, onBeat);
    std::vector<Segment> segs;
    for (size_t k = 0; k < path.size(); ++k) {
        if (segs.empty() && empty[k])
            continue;
        if (! segs.empty() && segs.back().state == path[k])
            segs.back().end = starts[k] + unit;
        else
            segs.push_back({starts[k], starts[k] + unit, path[k]});
    }
    return segs;
}

auto OnlineViterbi::traceBack(int fromState, int toUnit) const -> int {
    int s = fromState;
    for (int j = n - 1; j > toUnit; --j)
        s = backs[static_cast<size_t>(j - 1)][static_cast<size_t>(s)];
    return s;
}

auto OnlineViterbi::push(const Scores &e, bool onBeat) -> std::vector<Commit> {
    if (! started) {
        delta = e;
        started = true;
    } else {
        const double c = changeCost(onBeat);
        const auto best = py::argmax(delta.begin(), delta.end());
        const double move = delta[best] - c;
        std::array<int16_t, kStates> bk{};
        for (size_t s = 0; s < static_cast<size_t>(kStates); ++s) {
            const bool take = move > delta[s];
            bk[s] = static_cast<int16_t>(take ? best : s);
            delta[s] = (take ? move : delta[s]) + e[s];
        }
        backs.push_back(bk);
    }
    ++n;
    std::vector<Commit> out;
    while (n - static_cast<int>(committed.size()) > lag) {
        const int k = static_cast<int>(committed.size());
        const int s = traceBack(static_cast<int>(py::argmax(delta.begin(), delta.end())), k);
        committed.push_back(s);
        out.push_back({k, s});
        pin(k, s);
    }
    return out;
}

auto OnlineViterbi::pin(int k, int s) -> void {
    // keep only the paths through (k, s): states whose back-trace hits s at unit k
    for (int st = 0; st < kStates; ++st)
        if (traceBack(st, k) != s)
            delta[static_cast<size_t>(st)] = -1e9;
}

auto OnlineViterbi::flush() -> std::vector<Commit> {
    std::vector<Commit> out;
    if (! started)
        return out;
    int s = static_cast<int>(py::argmax(delta.begin(), delta.end()));
    std::vector<int> tail{s};
    for (int j = n - 1; j > static_cast<int>(committed.size()); --j) {
        s = backs[static_cast<size_t>(j - 1)][static_cast<size_t>(s)];
        tail.push_back(s);
    }
    for (auto it = tail.rbegin(); it != tail.rend(); ++it) {
        const int k = static_cast<int>(committed.size());
        committed.push_back(*it);
        out.push_back({k, *it});
    }
    return out;
}

} // namespace leadsheet::chords
