#include "VirtualOrch/reduction/R66Rules.h"

#include <array>
#include <bitset>
#include <cstdlib>
#include <set>

namespace R66 {
namespace {

auto bitCount(Pcs pcs) -> int32_t { return static_cast<int32_t>(std::bitset<12>(pcs).count()); }

auto rotate(const std::vector<int32_t> &xs, int32_t r) -> Pcs {
    Pcs m = 0;
    for (const int32_t x: xs)
        m = static_cast<Pcs>(m | pcBit(x + r));
    return m;
}

struct Tables {
    std::bitset<4096> chordSets; // r66_tok.CHORD_SETS
    std::bitset<4096> triDyads;  // r66_tok.TRI_DYADS
    std::bitset<4096> noMaj7;    // R89: r66_tok.THREE_OK + FOUR_OK + triads
    std::vector<std::vector<int32_t>> shapes;
    std::map<std::vector<int32_t>, int32_t> shapeOf;
    std::vector<ShapeN> shapeNs;
    std::map<std::pair<int32_t, int32_t>, int32_t> snId;

    Tables() {
        const std::vector<std::vector<int32_t>> sev{{0, 4, 7, 10}, {0, 3, 7, 10}, {0, 4, 7, 11}, {0, 3, 7, 11},
                                                    {0, 3, 6, 10}, {0, 3, 6, 9},  {0, 4, 8, 11}, {0, 5, 7, 10}};
        const std::vector<std::vector<int32_t>> tri{{0, 4, 7}, {0, 3, 7}, {0, 3, 6}, {0, 4, 8}, {0, 5, 7}};
        std::set<Pcs> sets;
        for (int32_t r = 0; r < 12; ++r) {
            for (const auto &t: tri) {
                sets.insert(rotate(t, r));
                for (size_t i = 0; i < t.size(); ++i) // TRI_DYADS: every 2-subset of every triad
                    for (size_t j = i + 1; j < t.size(); ++j)
                        triDyads.set(static_cast<Pcs>(pcBit(t[i] + r) | pcBit(t[j] + r)));
            }
            for (const auto &t: tri)
                noMaj7.set(rotate(t, r));
            for (size_t si = 0; si < sev.size(); ++si) {
                const Pcs f = rotate(sev[si], r);
                // R89: maj7, minor-major 7th and augmented maj7 (sev[2], sev[3], sev[6]) are not chords
                const bool maj7 = si == 2 || si == 3 || si == 6;
                sets.insert(f);
                if (! maj7)
                    noMaj7.set(f);
                for (int32_t drop = 0; drop < 12; ++drop) // the 3-subsets of a 4-class set
                    if ((f >> drop) & 1u) {
                        sets.insert(static_cast<Pcs>(f & ~(1u << drop)));
                        if (! maj7)
                            noMaj7.set(static_cast<Pcs>(f & ~(1u << drop)));
                    }
            }
        }
        for (int32_t a = 0; a < 12; ++a) {
            sets.insert(pcBit(a));
            for (int32_t b = a + 1; b < 12; ++b)
                sets.insert(static_cast<Pcs>(pcBit(a) | pcBit(b)));
        }
        std::set<std::vector<int32_t>> uniq;
        for (const Pcs s: sets) {
            chordSets.set(s);
            for (int32_t b = 0; b < 12; ++b) {
                if (! ((s >> b) & 1u))
                    continue;
                std::vector<int32_t> iv;
                for (int32_t x = 0; x < 12; ++x)
                    if (x != b && ((s >> x) & 1u))
                        iv.push_back(((x - b) % 12 + 12) % 12);
                std::sort(iv.begin(), iv.end());
                uniq.insert(iv);
            }
        }
        shapes.assign(uniq.begin(), uniq.end());
        std::stable_sort(shapes.begin(), shapes.end(), [](const auto &a, const auto &b) {
            if (a.size() != b.size())
                return a.size() < b.size();
            return a < b;
        });
        for (size_t i = 0; i < shapes.size(); ++i) {
            shapeOf[shapes[i]] = static_cast<int32_t>(i);
            for (int32_t n = static_cast<int32_t>(shapes[i].size()) + 1; n <= 12; ++n) {
                snId[{static_cast<int32_t>(i), n}] = kBaseVocab + static_cast<int32_t>(shapeNs.size());
                shapeNs.push_back({static_cast<int32_t>(i), n});
            }
        }
    }
};

auto tables() -> const Tables & {
    static const Tables t;
    return t;
}

auto shapePcs(int32_t b, int32_t shape) -> Pcs {
    Pcs m = pcBit(b);
    for (const int32_t x: tables().shapes[static_cast<size_t>(shape)])
        m = static_cast<Pcs>(m | pcBit(b + x));
    return m;
}

auto order(Kind k) -> int32_t {
    switch (k) {
        case Kind::Piano: return 0;
        case Kind::Chord: return 1;
        case Kind::Ped: return 2;
        case Kind::Mel: return 3;
        case Kind::None: return 4;
    }
    return 5;
}

auto mod12(int32_t x) -> int32_t { return ((x % 12) + 12) % 12; }

} // namespace

auto shapes() -> const std::vector<std::vector<int32_t>> & { return tables().shapes; }
auto shapeNs() -> const std::vector<ShapeN> & { return tables().shapeNs; }
auto shapeNId(int32_t shape, int32_t n) -> int32_t {
    const auto it = tables().snId.find({shape, n});
    return it == tables().snId.end() ? -1 : it->second;
}
auto noChord() -> int32_t { return kBaseVocab + static_cast<int32_t>(tables().shapeNs.size()); }
auto vocab() -> int32_t { return noChord() + 1; }
auto shapeIndex(const std::vector<int32_t> &intervals) -> int32_t {
    const auto it = tables().shapeOf.find(intervals);
    return it == tables().shapeOf.end() ? -1 : it->second;
}

auto isChord(Pcs pcs) -> bool {
    // SEVENTH3 (R79) + NOMAJ7 (R89): 2 classes inside a triad; 3 a triad or 3 notes of 7 / m7 / half-dim / dim7 /
    // 7sus4; 4 exactly one of those five; 5+ never
    const int32_t n = bitCount(pcs);
    if (n <= 1)
        return true;
    if (n == 2)
        return tables().triDyads.test(pcs);
    return tables().noMaj7.test(pcs);
}

auto pianoFit(Pcs orchestra, Pcs piano) -> bool {
    if (isChord(piano))
        return isChord(static_cast<Pcs>(piano | orchestra));
    for (int32_t x = 0; x < 12; ++x) {
        if (((piano >> x) & 1u) == 0)
            continue;
        const auto rest = static_cast<Pcs>(piano & ~pcBit(x));
        if (isChord(rest) && isChord(static_cast<Pcs>(rest | orchestra)))
            return true;
    }
    return false;
}

auto keyOf(const Event &e) -> int32_t { return e.kind == Kind::Piano ? e.t : e.t - kLead; }

auto before(const Event &a, const Event &b) -> bool {
    const auto k = [](const Event &e) {
        return std::array<int32_t, 4>{keyOf(e), order(e.kind), e.kind == Kind::Chord ? -e.d : 0, e.p};
    };
    return k(a) < k(b);
}

auto chordPcs(const Event &e) -> Pcs { return shapePcs(e.p, e.shape); }

auto isLone(const Event &e) -> bool {
    return e.kind == Kind::Chord && tables().shapes[static_cast<size_t>(e.shape)].empty() && (e.n == 1 || e.top == e.p);
}

auto voicing(const Event &e) -> std::vector<int32_t> {
    const int32_t b = e.p, top = e.top, n = e.n;
    if (n == 1 || top == b) {
        if (top == b)
            return n == 1 ? std::vector<int32_t>{b} : std::vector<int32_t>{b, b};
        return {b};
    }
    const Pcs pcs = chordPcs(e);
    std::vector<int32_t> cand;
    for (int32_t q = b + 1; q < top; ++q)
        if ((pcs >> mod12(q)) & 1u)
            cand.push_back(q);
    std::vector<int32_t> out{b};
    if (n > 2 && ! cand.empty()) {
        const auto len = static_cast<int32_t>(cand.size());
        const double step = static_cast<double>(len) / static_cast<double>(n - 1);
        std::set<int32_t> inner;
        for (int32_t j = 0; j < n - 2; ++j) {
            const int32_t at = step >= 1 ? static_cast<int32_t>(step * (j + 1)) - 1 : j % len;
            inner.insert(cand[static_cast<size_t>(std::min(len - 1, at))]);
        }
        out.insert(out.end(), inner.begin(), inner.end());
    }
    out.push_back(top);
    return out;
}

auto tokenCount(const Event &e) -> int32_t { return e.kind == Kind::Chord ? 6 : 3; }

auto appendTokens(const Event &e, int32_t off, std::vector<int64_t> &ids, std::vector<int64_t> &vels) -> void {
    const int32_t t = std::min(kMaxT, std::max(0, e.t - off));
    switch (e.kind) {
        case Kind::Chord:
            ids.insert(ids.end(), {t, kDurOffset + e.d, noteId(e.prog, e.p), t, shapeNId(e.shape, e.n), noteId(e.prog, e.top)});
            vels.insert(vels.end(), {0, 0, vlev(e.v), 0, 0, vlev(e.v)});
            break;
        case Kind::None:
            ids.insert(ids.end(), {t, noChord(), noteId(kOn, 0)});
            vels.insert(vels.end(), {0, 0, 0});
            break;
        default:
            ids.insert(ids.end(), {t, kDurOffset + (e.ctxD >= 0 ? e.ctxD : e.d), noteId(e.prog, e.p)});
            vels.insert(vels.end(), {0, 0, vlev(e.v)});
            break;
    }
}

namespace {

auto check(const Events &ev) -> int32_t {
    constexpr int32_t tol = 5;
    int32_t bad = 0;
    Events ch, ped, mel;
    for (const auto *e: ev) {
        if (e->kind == Kind::Chord)
            ch.push_back(e);
        else if (e->kind == Kind::Ped)
            ped.push_back(e);
        else if (e->kind == Kind::Mel)
            mel.push_back(e);
    }
    std::map<int32_t, int32_t> starts; // onset -> groups starting there
    for (const auto *e: ch) {
        ++starts[e->t];
        if (! isChord(chordPcs(*e)))
            ++bad;
    }
    for (const auto &[t, count]: starts) {
        if (count > 2)
            ++bad;
        Pcs snd = 0;
        for (const auto *e: ch)
            if ((e->t <= t && t < e->t + e->d - tol) || e->t == t)
                snd = static_cast<Pcs>(snd | chordPcs(*e));
        if (! isChord(snd))
            ++bad;
    }
    const auto byT = [](const Event *a, const Event *b) { return a->t < b->t; };
    std::stable_sort(ped.begin(), ped.end(), byT);
    for (size_t i = 0; i + 1 < ped.size(); ++i) {
        const auto *a = ped[i], *b = ped[i + 1];
        if (b->t < a->t + a->d - tol && mod12(a->p) != mod12(b->p))
            ++bad;
    }
    for (const auto *e: ped) {
        bool any = false, inChord = false;
        for (const auto *c: ch)
            if (c->t == e->t) {
                any = true;
                inChord = inChord || ((chordPcs(*c) >> mod12(e->p)) & 1u);
            }
        if (any && ! inChord)
            ++bad;
    }
    std::stable_sort(mel.begin(), mel.end(), byT);
    for (size_t i = 0; i + 1 < mel.size(); ++i) {
        const auto *a = mel[i], *b = mel[i + 1];
        if (b->t < a->t + a->d - tol && b->t != a->t)
            ++bad;
        else if (b->t - (a->t + a->d) <= 100 && std::abs(b->p - a->p) > 12)
            ++bad;
    }
    return bad;
}

} // namespace

auto violations(const Events &ev) -> int32_t {
    int32_t bad = check(ev);
    Events ch;
    for (const auto *e: ev)
        if (e->kind == Kind::Chord)
            ch.push_back(e);
    for (const auto *e: ch) {
        int32_t near = 0;
        bool partner = false;
        for (const auto *x: ch)
            if (std::abs(x->t - e->t) <= kOnsetTol) {
                ++near;
                if (x != e && ! isLone(*x))
                    partner = true;
            }
        if (near > 2)
            ++bad;
        if (isLone(*e) && ! e->fb && ! partner)
            ++bad;
    }
    return bad;
}

auto addsViolation(const Events &base, const Event &x) -> bool {
    Events with = base;
    with.push_back(&x);
    return violations(with) > violations(base);
}

auto chordState(const Events &ev, int32_t t) -> ChordState {
    ChordState s;
    for (const auto *e: ev) {
        if (e->kind != Kind::Chord)
            continue;
        if ((e->t <= t && t < e->t + e->d - 5) || e->t == t)
            s.pcs = static_cast<Pcs>(s.pcs | chordPcs(*e));
        if (std::abs(e->t - t) <= kOnsetTol)
            s.starts.push_back(e);
    }
    return s;
}

auto hasPartner(const Events &ev, int32_t t) -> bool {
    for (const auto *x: chordState(ev, t).starts)
        if (! isLone(*x))
            return true;
    return false;
}

auto allowedNotes(const Events &ev, int32_t t, int32_t lastKey, const std::vector<int32_t> &progs) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    const bool orchOk = t - kLead >= lastKey;
    const auto cs = chordState(ev, t);
    const Event *a = nullptr; // the latest melody note before t (the first of equals, as Python's max)
    bool melAtT = false;
    std::vector<const Event *> ped;
    Pcs stAny = 0;
    std::vector<Pcs> stPcs;
    bool pedAtT = false;
    for (const auto *e: ev) {
        if (e->kind == Kind::Mel) {
            if (e->t < t && (a == nullptr || e->t > a->t))
                a = e;
            melAtT = melAtT || e->t == t;
        } else if (e->kind == Kind::Ped) {
            if (e->t <= t && t < e->t + e->d - 5)
                ped.push_back(e);
            pedAtT = pedAtT || e->t == t;
        } else if (e->kind == Kind::Chord && e->t == t) {
            stPcs.push_back(chordPcs(*e));
            stAny = static_cast<Pcs>(stAny | chordPcs(*e));
        }
    }
    const bool melBlock = (a != nullptr && t < a->t + a->d - 5) || melAtT;
    const bool melNear = a != nullptr && t - (a->t + a->d) <= 100;
    for (const int32_t prog: progs) {
        if (prog != kPiano && ! orchOk)
            continue;
        if (prog == kMel && melBlock)
            continue;
        if ((prog == kOn || prog == kOff) && cs.starts.size() >= 2)
            continue;
        Pcs avoid = 0;
        bool melSemi = false;
        if (prog == kMel) { // MELSEMI
            Pcs ng = 0;
            bool anyNg = false;
            for (const auto *e: ev)
                if (e->kind == Kind::Chord && std::abs(e->t - t) <= kOnsetTol) {
                    anyNg = true;
                    ng = static_cast<Pcs>(ng | chordPcs(*e));
                }
            if (anyNg) {
                melSemi = true;
                avoid = static_cast<Pcs>(ng | cs.pcs);
                for (const auto *e: ped)
                    avoid = static_cast<Pcs>(avoid | pcBit(e->p));
                for (const auto *e: ev)
                    if (e->kind == Kind::Piano && std::abs(e->t - t) <= kOnsetTol)
                        avoid = static_cast<Pcs>(avoid | pcBit(e->p));
            }
        }
        for (int32_t p = 21; p <= 108; ++p) {
            if ((prog == kOn || prog == kOff) && ! isChord(static_cast<Pcs>(cs.pcs | pcBit(p))))
                continue;
            if (melSemi && avoid != 0) {
                const Pcs semis = static_cast<Pcs>(pcBit(p + 1) | pcBit(p - 1)); // (p - b) % 12 in (1, 11)
                if ((semis & avoid) != 0)
                    continue;
            }
            if (prog == kMel && melNear && std::abs(p - a->p) > 12)
                continue;
            if (prog == kPed) {
                if (pedAtT || (! ped.empty() && mod12(p) != mod12(ped.front()->p)))
                    continue;
                if (! stPcs.empty()) {
                    bool in = false;
                    for (const Pcs x: stPcs)
                        in = in || ((x >> mod12(p)) & 1u);
                    if (! in)
                        continue;
                }
            }
            out.push_back(noteId(prog, p));
        }
    }
    return out;
}

auto allowedShapes(const Events &ev, int32_t t, int32_t b) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    const auto cs = chordState(ev, t);
    bool partner = false;
    for (const auto *x: cs.starts)
        partner = partner || ! isLone(*x);
    const auto &sn = tables().shapeNs;
    for (size_t i = 0; i < sn.size(); ++i) {
        const bool empty = tables().shapes[static_cast<size_t>(sn[i].shape)].empty();
        if (empty && sn[i].n == 1 && ! partner)
            continue;
        if (isChord(static_cast<Pcs>(cs.pcs | shapePcs(b, sn[i].shape))))
            out.push_back(kBaseVocab + static_cast<int32_t>(i));
    }
    return out;
}

auto allowedTops(int32_t prog, int32_t b, int32_t shape, int32_t n, bool partner) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    const bool sh = ! tables().shapes[static_cast<size_t>(shape)].empty();
    const Pcs pcs = shapePcs(b, shape);
    for (int32_t p = b; p <= std::min(108, b + 48); ++p) {
        if (! sh && p == b && ! partner)
            continue;
        if (((pcs >> mod12(p)) & 1u) && (p > b || ! sh) && (sh || mod12(p) == mod12(b)) && ! (n >= 2 && sh && p == b))
            out.push_back(noteId(prog, p));
    }
    return out;
}

} // namespace R66
