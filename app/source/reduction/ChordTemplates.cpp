#include "VirtualOrch/reduction/ChordTemplates.h"

#include <JuceHeader.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>

namespace {

/** A minimal scanner for the bank's "chords" array: [[[p, ...], dur, [mask, ...], n], ...] (integers only). */
struct Scanner {
    const char *s;
    const char *end;
    auto ws() -> void {
        while (s < end && (*s == ' ' || *s == '\n' || *s == '\r' || *s == '\t'))
            ++s;
    }
    auto eat(char c) -> bool {
        ws();
        if (s < end && *s == c) {
            ++s;
            return true;
        }
        return false;
    }
    auto peek() -> char {
        ws();
        return s < end ? *s : '\0';
    }
    auto integer(int64_t &v) -> bool {
        ws();
        bool neg = false;
        if (s < end && *s == '-') {
            neg = true;
            ++s;
        }
        if (s >= end || *s < '0' || *s > '9')
            return false;
        uint64_t x = 0;
        while (s < end && *s >= '0' && *s <= '9')
            x = x * 10 + static_cast<uint64_t>(*s++ - '0');
        if (s < end && (*s == '.' || *s == 'e' || *s == 'E'))
            return false; // the bank is integers only
        v = neg ? -static_cast<int64_t>(x) : static_cast<int64_t>(x);
        return true;
    }
    auto intList(std::vector<int64_t> &out) -> bool {
        out.clear();
        if (!eat('['))
            return false;
        if (eat(']'))
            return true;
        for (;;) {
            int64_t v = 0;
            if (!integer(v))
                return false;
            out.push_back(v);
            if (eat(']'))
                return true;
            if (!eat(','))
                return false;
        }
    }
};

/** The [ ... ] starting at `open` (a '['): the index just past its matching ']', or npos. */
auto matchBracket(const std::string &t, size_t open) -> size_t {
    int depth = 0;
    for (size_t i = open; i < t.size(); ++i) {
        if (t[i] == '[')
            ++depth;
        else if (t[i] == ']' && --depth == 0)
            return i + 1;
    }
    return std::string::npos;
}

} // namespace

auto ChordTemplates::unitRandom(uint64_t seed) -> double {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (1.0 / static_cast<double>(1ULL << 53));
}

auto ChordTemplates::loadFile(const std::string &path, std::string &error) -> bool {
    const juce::File f(path);
    if (!f.existsAsFile()) {
        error = "chord templates: no file " + path;
        return false;
    }
    std::unique_ptr<juce::InputStream> in = f.createInputStream();
    if (in == nullptr) {
        error = "chord templates: cannot open " + path;
        return false;
    }
    if (f.getFileExtension().equalsIgnoreCase(".gz"))
        in = std::make_unique<juce::GZIPDecompressorInputStream>(in.release(), true,
                                                                 juce::GZIPDecompressorInputStream::gzipFormat);
    juce::MemoryOutputStream mo;
    mo.writeFromInputStream(*in, -1);
    const std::string text(static_cast<const char *>(mo.getData()), mo.getDataSize());
    return loadJsonText(text, error);
}

auto ChordTemplates::loadJsonText(const std::string &text, std::string &error) -> bool {
    // the chords array (~10 MB) is scanned by hand; the rest (small) goes through juce::JSON with "chords": []
    const auto key = text.find("\"chords\"");
    if (key == std::string::npos) {
        error = "chord templates: no \"chords\"";
        return false;
    }
    const auto open = text.find('[', key);
    const auto close = open == std::string::npos ? std::string::npos : matchBracket(text, open);
    if (close == std::string::npos) {
        error = "chord templates: unterminated \"chords\"";
        return false;
    }
    const auto header = juce::JSON::parse(juce::String(text.substr(0, open)) + "[]" + juce::String(text.substr(close)));
    auto ints = [&](const juce::var &v, auto &out) -> bool {
        if (!v.isArray())
            return false;
        out.clear();
        for (const auto &x : *v.getArray())
            out.push_back(static_cast<typename std::decay_t<decltype(out)>::value_type>(static_cast<double>(x)));
        return true;
    };
    std::vector<int> local, los, his, programs;
    if (!ints(header["local_ids"], local) || !ints(header["programs"], programs) || !ints(header["ranges"]["lo"], los) || !ints(header["ranges"]["hi"], his) ||
        !ints(header["dur_edges_cs"], durEdges) || !ints(header["size_quantiles"], sizeQuantiles) ||
        local.size() != kPrograms || programs.size() != kPrograms || los.size() != kPrograms || his.size() != kPrograms || sizeQuantiles.size() != 5) {
        error = "chord templates: bad header (local_ids / ranges / dur_edges_cs / size_quantiles)";
        return false;
    }
    std::copy(local.begin(), local.end(), localId.begin());
    std::copy(programs.begin(), programs.end(), gm.begin());
    std::copy(los.begin(), los.end(), lo.begin());
    std::copy(his.begin(), his.end(), hi.begin());

    offset.clear();
    k.clear();
    dur.clear();
    pitch.clear();
    mask.clear();
    Scanner sc{text.data() + open, text.data() + close};
    std::vector<int64_t> ps, ms;
    sc.eat('[');
    if (!sc.eat(']')) {
        for (;;) {
            int64_t d = 0, n = 0;
            if (!sc.eat('[') || !sc.intList(ps) || !sc.eat(',') || !sc.integer(d) || !sc.eat(',') || !sc.intList(ms) ||
                !sc.eat(',') || !sc.integer(n) || !sc.eat(']') || ps.empty() || ps.size() != ms.size() || ps.size() > 255) {
                error = "chord templates: bad chord #" + std::to_string(k.size());
                return false;
            }
            offset.push_back(static_cast<int32_t>(pitch.size()));
            k.push_back(static_cast<uint8_t>(ps.size()));
            dur.push_back(static_cast<uint8_t>(d));
            for (size_t i = 0; i < ps.size(); ++i) {
                pitch.push_back(static_cast<int16_t>(ps[i]));
                mask.push_back(static_cast<uint64_t>(ms[i]));
            }
            if (sc.eat(']'))
                break;
            if (!sc.eat(',')) {
                error = "chord templates: bad separator after chord #" + std::to_string(k.size());
                return false;
            }
        }
    }
    index();
    return true;
}

auto ChordTemplates::index() -> void {
    const size_t n = k.size();
    chordSize.assign(n, 0.0);
    inst.assign(n, 0);
    byK.assign(256, {});
    for (size_t i = 0; i < n; ++i) {
        int hits = 0;
        uint32_t m = 0;
        for (int j = 0; j < k[i]; ++j) {
            const uint64_t h = mask[static_cast<size_t>(offset[i] + j)];
            hits += __builtin_popcountll(h);
            for (int pi = 0; pi < kPrograms; ++pi)
                if ((h >> (3 * pi)) & 7U)
                    m |= 1U << pi;
        }
        chordSize[i] = static_cast<double>(hits) / static_cast<double>(k[i]);
        inst[i] = m;
        byK[k[i]].push_back(static_cast<int32_t>(i));
    }
    bassK.assign(256, {});
    for (size_t kk = 0; kk < byK.size(); ++kk) {
        auto &v = byK[kk];
        std::stable_sort(v.begin(), v.end(), [&](int32_t a, int32_t b) { return pitch[offset[a]] < pitch[offset[b]]; });
        bassK[kk].reserve(v.size());
        for (const auto i : v)
            bassK[kk].push_back(pitch[static_cast<size_t>(offset[i])]);
    }
}

auto ChordTemplates::programMaskForLocalIds(const std::vector<int> &ids) const -> uint32_t {
    uint32_t m = 0;
    for (int pi = 0; pi < kPrograms; ++pi)
        if (std::find(ids.begin(), ids.end(), localId[static_cast<size_t>(pi)]) != ids.end())
            m |= 1U << pi;
    return m;
}

auto ChordTemplates::durBucket(int cs) const -> int {
    for (size_t i = 0; i < durEdges.size(); ++i)
        if (cs < durEdges[i])
            return static_cast<int>(i);
    return static_cast<int>(durEdges.size());
}

auto ChordTemplates::targetSize(int vel) const -> double {
    const auto &q = sizeQuantiles;
    const double x = std::max(0.0, std::min(1.0, static_cast<double>(vel - 30) / 90.0)) * 4;
    const int i = std::min(3, static_cast<int>(x));
    return q[static_cast<size_t>(i)] + (q[static_cast<size_t>(i + 1)] - q[static_cast<size_t>(i)]) * (x - i);
}

auto ChordTemplates::reduceK(const std::vector<int> &p) const -> std::vector<int> {
    const int maxK = params.maxK;
    if (static_cast<int>(p.size()) <= maxK || maxK < 3)
        return p;
    const std::vector<int> inner(p.begin() + 1, p.end() - 1);
    const double step = static_cast<double>(inner.size()) / (maxK - 2);
    std::vector<int> out{p.front()};
    for (int i = 0; i < maxK - 2; ++i)
        out.push_back(inner[static_cast<size_t>(static_cast<int>(i * step))]);
    out.push_back(p.back());
    return out;
}

auto ChordTemplates::align(const std::vector<int> &a, const int *b, int m, bool wantPairs) const -> Align {
    Align r;
    const int na = static_cast<int>(a.size());
    if (na == 1 || m == 1) {
        if (na == 1) {
            int j = 0;
            for (int x = 1; x < m; ++x)
                if (std::abs(b[x] - a[0]) < std::abs(b[j] - a[0]))
                    j = x;
            r.cost = params.wBass * std::abs(b[j] - a[0]) + params.unmatched * (m - 1);
            if (wantPairs)
                r.pairs = {{0, j}};
        } else {
            int i = 0;
            for (int x = 1; x < na; ++x)
                if (std::abs(a[static_cast<size_t>(x)] - b[0]) < std::abs(a[static_cast<size_t>(i)] - b[0]))
                    i = x;
            r.cost = params.wBass * std::abs(a[static_cast<size_t>(i)] - b[0]) + params.unmatched * (na - 1);
            if (wantPairs)
                r.pairs = {{i, 0}};
        }
        return r;
    }
    const double cost = params.wBass * std::abs(a.front() - b[0]) + params.wTop * std::abs(a.back() - b[m - 1]);
    const int n = na - 2, mm = m - 2;
    const int *ai = a.data() + 1;
    const int *bi = b + 1;
    constexpr double inf = std::numeric_limits<double>::infinity();
    const int w = mm + 1;
    std::vector<double> D(static_cast<size_t>((n + 1) * w), inf);
    auto at = [&](int i, int j) -> double & { return D[static_cast<size_t>(i * w + j)]; };
    at(0, 0) = 0.0;
    for (int i = 0; i <= n; ++i)
        for (int j = 0; j <= mm; ++j) {
            if (i < n && at(i, j) + params.unmatched < at(i + 1, j))
                at(i + 1, j) = at(i, j) + params.unmatched;
            if (j < mm && at(i, j) + params.unmatched < at(i, j + 1))
                at(i, j + 1) = at(i, j) + params.unmatched;
            if (i < n && j < mm) {
                const double c = at(i, j) + params.wInner * std::abs(ai[i] - bi[j]);
                if (c < at(i + 1, j + 1))
                    at(i + 1, j + 1) = c;
            }
        }
    r.cost = cost + at(n, mm);
    if (!wantPairs)
        return r;
    r.pairs = {{0, 0}, {na - 1, m - 1}};
    int i = n, j = mm;
    while (i > 0 || j > 0) {
        if (i > 0 && j > 0 &&
            std::abs(at(i, j) - (at(i - 1, j - 1) + params.wInner * std::abs(ai[i - 1] - bi[j - 1]))) < 1e-9) {
            r.pairs.emplace_back(i, j);
            --i;
            --j;
        } else if (i > 0 && std::abs(at(i, j) - (at(i - 1, j) + params.unmatched)) < 1e-9) {
            --i;
        } else {
            --j;
        }
    }
    std::sort(r.pairs.begin(), r.pairs.end());
    return r;
}

auto ChordTemplates::candidates(const std::vector<int> &q, uint32_t allowed) const -> std::vector<int32_t> {
    const int kq = static_cast<int>(q.size());
    std::vector<int> ks;
    for (const int kk : {kq, kq - 1, kq + 1})
        if (kk >= 1 && kk < static_cast<int>(byK.size()))
            ks.push_back(kk);
    std::vector<int32_t> out;
    for (const int win : params.prefilter) {
        out.clear();
        for (const int kk : ks) {
            const auto &idx = byK[static_cast<size_t>(kk)];
            const auto &bass = bassK[static_cast<size_t>(kk)];
            const auto b0 = std::lower_bound(bass.begin(), bass.end(), q.front() - win) - bass.begin();
            const auto b1 = std::upper_bound(bass.begin(), bass.end(), q.front() + win) - bass.begin();
            for (auto j = b0; j < b1; ++j) {
                const int32_t c = idx[static_cast<size_t>(j)];
                if ((inst[static_cast<size_t>(c)] & ~allowed) != 0)
                    continue; // uses a disabled instrument (not in the reference: all allowed there)
                const int top = pitch[static_cast<size_t>(offset[c] + k[c] - 1)];
                if (std::abs(top - q.back()) <= win)
                    out.push_back(c);
            }
        }
        if (static_cast<int>(out.size()) >= params.minCandidates)
            break;
    }
    if (static_cast<int>(out.size()) > params.maxCandidates) {
        auto key = [&](int32_t c) {
            return std::pair(std::abs(pitch[offset[c]] - q.front()) + std::abs(pitch[offset[c] + k[c] - 1] - q.back()), c);
        };
        std::partial_sort(out.begin(), out.begin() + params.maxCandidates, out.end(),
                          [&](int32_t a, int32_t b) { return key(a) < key(b); });
        out.resize(static_cast<size_t>(params.maxCandidates));
    }
    return out;
}

auto ChordTemplates::orchestrate(const std::vector<int> &pitchesIn, int vel, int durCs, uint64_t seed, State *state,
                                 uint32_t allowedPrograms) const -> Result {
    Result res;
    std::vector<int> full(pitchesIn);
    std::sort(full.begin(), full.end());
    full.erase(std::unique(full.begin(), full.end()), full.end());
    if (full.empty() || k.empty())
        return res;
    const auto q = reduceK(full);
    const int d = durBucket(durCs);
    const double ts = targetSize(vel + params.velocityOffset);

    struct Scored {
        double cost;
        int32_t i;
    };
    std::vector<Scored> scored;
    const auto cand = candidates(q, allowedPrograms);
    res.candidates = static_cast<int>(cand.size());
    scored.reserve(cand.size());
    std::vector<int> b;
    for (const int32_t i : cand) {
        b.assign(pitch.begin() + offset[i], pitch.begin() + offset[i] + k[i]);
        double cost = align(q, b.data(), k[i], false).cost;
        cost += params.wDur * std::abs(dur[i] - d) + params.wSize * std::abs(chordSize[i] - ts);
        if (state != nullptr) {
            if (state->prevInstruments != 0 && inst[i] == state->prevInstruments)
                cost -= params.sticky;
            if (std::find(state->recent.begin(), state->recent.end(), i) != state->recent.end())
                cost += params.repeat;
        }
        scored.push_back({cost, i});
    }
    if (scored.empty())
        return res;
    const auto m = std::min(scored.size(), static_cast<size_t>(std::max(1, params.topM)));
    std::partial_sort(scored.begin(), scored.begin() + static_cast<std::ptrdiff_t>(m), scored.end(),
                      [](const Scored &x, const Scored &y) { return std::pair(x.cost, x.i) < std::pair(y.cost, y.i); });
    std::vector<double> w(m);
    double sum = 0.0;
    for (size_t t = 0; t < m; ++t) {
        w[t] = std::exp(-(scored[t].cost - scored[0].cost) / params.tau);
        sum += w[t];
    }
    double u = unitRandom(seed) * sum;
    Scored pick = scored[m - 1];
    for (size_t t = 0; t < m; ++t) {
        u -= w[t];
        if (u <= 0) {
            pick = scored[t];
            break;
        }
    }
    const int32_t ti = pick.i;
    b.assign(pitch.begin() + offset[ti], pitch.begin() + offset[ti] + k[ti]);
    const auto al = align(q, b.data(), k[ti], true);
    res.templateIndex = ti;
    res.distance = pick.cost;

    // transfer: query note qi takes candidate note cj's (instrument, octave) hits, moved to qi's pitch
    res.query = q;
    res.partner.assign(q.size(), -1); // query index -> candidate index
    for (const auto &[qi, cj] : al.pairs)
        res.partner[static_cast<size_t>(qi)] = cj;
    for (const int p : full) {
        auto hits = transfer(ti, res.query, res.partner, p);
        for (const auto &h : hits)
            res.notes.push_back({localId[static_cast<size_t>(h.program)], h.pitch});
        res.perNote.emplace_back(p, std::move(hits));
    }
    std::sort(res.notes.begin(), res.notes.end());
    res.notes.erase(std::unique(res.notes.begin(), res.notes.end()), res.notes.end());
    if (state != nullptr) {
        state->prevInstruments = inst[static_cast<size_t>(ti)];
        state->recent.insert(state->recent.begin(), ti);
        if (static_cast<int>(state->recent.size()) > params.recent)
            state->recent.resize(static_cast<size_t>(std::max(0, params.recent)));
    }
    return res;
}

auto ChordTemplates::setParamsFromJson(const std::string &json, std::string &error) -> bool {
    const auto v = juce::JSON::parse(juce::String(json));
    if (!v.isObject()) {
        error = "chord template params: not a JSON object";
        return false;
    }
    auto num = [&](const char *key, double &out) {
        if (v.hasProperty(key))
            out = static_cast<double>(v[key]);
    };
    auto integer = [&](const char *key, int &out) {
        if (v.hasProperty(key))
            out = static_cast<int>(v[key]);
    };
    num("W_BASS", params.wBass);
    num("W_TOP", params.wTop);
    num("W_INNER", params.wInner);
    num("UNMATCHED", params.unmatched);
    num("W_DUR", params.wDur);
    num("W_SIZE", params.wSize);
    integer("MIN_CANDIDATES", params.minCandidates);
    integer("MAX_CANDIDATES", params.maxCandidates);
    integer("TOP_M", params.topM);
    num("TAU", params.tau);
    num("STICKY", params.sticky);
    num("REPEAT", params.repeat);
    integer("RECENT", params.recent);
    integer("MAX_K", params.maxK);
    integer("VELOCITY_OFFSET", params.velocityOffset);
    if (const auto *pf = v["PREFILTER"].getArray(); pf != nullptr && !pf->isEmpty()) {
        params.prefilter.clear();
        for (const auto &x : *pf)
            params.prefilter.push_back(static_cast<int>(x));
    }
    params.tau = std::max(1e-6, params.tau);
    params.maxK = std::max(3, params.maxK);
    return true;
}

auto ChordTemplates::transfer(int32_t ti, const std::vector<int> &q, const std::vector<int> &partner, int p) const
    -> std::vector<Hit> {
    std::vector<Hit> hits;
    if (q.empty() || ti < 0)
        return hits;
    size_t qi = 0;
    for (size_t x = 1; x < q.size(); ++x)
        if (std::abs(q[x] - p) < std::abs(q[qi] - p))
            qi = x;
    if (q[qi] != p || partner[qi] < 0) { // unmatched / dropped / new note: the nearest matched query note's partner
        int best = -1;
        for (size_t x = 0; x < q.size(); ++x)
            if (partner[x] >= 0 && (best < 0 || std::abs(q[x] - p) < std::abs(q[static_cast<size_t>(best)] - p)))
                best = static_cast<int>(x);
        if (best < 0)
            return hits;
        qi = static_cast<size_t>(best);
    }
    uint64_t h = mask[static_cast<size_t>(offset[static_cast<size_t>(ti)] + partner[qi])];
    for (int bit = 0; h != 0; ++bit, h >>= 1) {
        if ((h & 1U) == 0)
            continue;
        const int pi = bit / 3, delta = bit % 3 - 1;
        if (pi >= kPrograms)
            break;
        const int x = p + 12 * delta;
        const auto u = static_cast<size_t>(pi);
        if (lo[u] <= x && x <= hi[u])
            hits.push_back({pi, x});
        else if (lo[u] <= p && p <= hi[u]) // the octave doubling leaves the range: play it at the note's pitch
            hits.push_back({pi, p});
    }
    return hits;
}

auto ChordTemplates::extend(const Result &group, int pitch) const -> std::vector<Hit> {
    return transfer(group.templateIndex, group.query, group.partner, pitch);
}
