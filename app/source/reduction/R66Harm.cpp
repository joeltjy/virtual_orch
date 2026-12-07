#include "VirtualOrch/reduction/R66Harm.h"

#include <algorithm>
#include <bitset>
#include <cstdlib>
#include <map>
#include <set>

namespace R66H {

using namespace R66;

namespace {

auto mod12(int32_t x) -> int32_t { return ((x % 12) + 12) % 12; }
auto bitCount(Pcs pcs) -> int32_t { return static_cast<int32_t>(std::bitset<12>(pcs).count()); }
auto semitoneOf(int32_t p, Pcs avoid) -> bool { return (static_cast<Pcs>(pcBit(p + 1) | pcBit(p - 1)) & avoid) != 0; }

auto shapePcsOf(int32_t b, int32_t shape) -> Pcs {
    Pcs m = pcBit(b);
    for (const int32_t x: shapes()[static_cast<size_t>(shape)])
        m = static_cast<Pcs>(m | pcBit(b + x));
    return m;
}

struct HarmTables {
    std::vector<Harmony> h;
    HarmTables() {
        // harm_label.QUAL, in order; HARMS = every distinct pitch-class set over the 12 roots
        struct Q {
            const char *name;
            std::vector<int32_t> iv;
        };
        const std::vector<Q> qual{{"", {0, 4, 7}},        {"m", {0, 3, 7}},         {"dim", {0, 3, 6}},
                                  {"aug", {0, 4, 8}},     {"sus4", {0, 5, 7}},      {"7", {0, 4, 7, 10}},
                                  {"m7", {0, 3, 7, 10}},  {"maj7", {0, 4, 7, 11}},  {"mM7", {0, 3, 7, 11}},
                                  {"m7b5", {0, 3, 6, 10}}, {"dim7", {0, 3, 6, 9}},  {"augM7", {0, 4, 8, 11}},
                                  {"7sus4", {0, 5, 7, 10}}};
        static const char *kNames[] = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"};
        std::set<Pcs> seen;
        for (size_t qi = 0; qi < qual.size(); ++qi)
            for (int32_t r = 0; r < 12; ++r) {
                Pcs pcs = 0;
                for (const int32_t x: qual[qi].iv)
                    pcs = static_cast<Pcs>(pcs | pcBit(r + x));
                if (! seen.insert(pcs).second)
                    continue;
                const std::string q = qual[qi].name;
                h.push_back({pcs, r, static_cast<int32_t>(qi), q == "maj7" || q == "mM7" || q == "augM7", std::string(kNames[r]) + q});
            }
    }
};

auto htables() -> const HarmTables & {
    static const HarmTables t;
    return t;
}

/** r66_tok.check (the "> 2 groups at one exact time" test stays 2, as in Python). */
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
    std::map<int32_t, int32_t> starts;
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

auto harmonies() -> const std::vector<Harmony> & { return htables().h; }

auto idHarm(int32_t id) -> std::pair<int32_t, int32_t> {
    const int32_t j = id - kHarmBase;
    return j >= kNH ? std::make_pair(kOff, j - kNH) : std::make_pair(kOn, j);
}

auto harmPcs(int32_t h) -> Pcs { return h >= 0 && h < kHarmonies ? harmonies()[static_cast<size_t>(h)].pcs : 0; }

auto harmName(int32_t h) -> std::string { return h >= 0 && h < kHarmonies ? harmonies()[static_cast<size_t>(h)].name : "none"; }

auto labelOf(Pcs pcs, int32_t bassPitch) -> int32_t {
    if (bitCount(pcs) <= 1)
        return kNone;
    int32_t best = kNone, bestExtra = 99;
    bool bestRoot = false;
    for (int32_t i = 0; i < kHarmonies; ++i) {
        const auto &h = harmonies()[static_cast<size_t>(i)];
        if ((h.pcs & pcs) != pcs)
            continue;
        const int32_t extra = bitCount(h.pcs) - bitCount(pcs);
        const bool root = h.root == mod12(bassPitch);
        if (extra < bestExtra || (extra == bestExtra && root && ! bestRoot)) {
            best = i;
            bestExtra = extra;
            bestRoot = root;
        }
    }
    return best;
}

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
        if (near > kMaxGroups)
            ++bad;
        if (isLone(*e) && ! e->fb && ! partner)
            ++bad;
    }
    // PEDONSET (R94): the pedal only starts on a group onset
    for (const auto *e: ev)
        if (e->kind == Kind::Ped) {
            bool on = false;
            for (const auto *x: ch)
                on = on || x->t == e->t;
            if (! on)
                ++bad;
        }
    return bad;
}

auto addsViolation(const Events &base, const Event &x) -> bool {
    Events with = base;
    with.push_back(&x);
    return R66H::violations(with) > R66H::violations(base);
}

auto harmAllowed(Pcs sounding) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    Pcs okPc = 0;
    for (int32_t pc = 0; pc < 12; ++pc)
        if (isChord(static_cast<Pcs>(sounding | pcBit(pc))))
            okPc = static_cast<Pcs>(okPc | pcBit(pc));
    for (int32_t i = 0; i < kHarmonies; ++i) {
        const auto &h = harmonies()[static_cast<size_t>(i)];
        if (h.maj7) // NOMAJ7
            continue;
        if ((h.pcs & okPc) != 0)
            out.push_back(i);
    }
    if (okPc != 0) // NOMONO is off
        out.push_back(kNone);
    return out;
}

auto allowedNotes(const Events &ev, int32_t t, int32_t lastKey, const std::vector<int32_t> &progs,
                  const std::vector<PianoKey> &keys, const std::vector<int32_t> &melHold,
                  const std::vector<int32_t> &pedHold, int32_t melCutMin) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    const bool orchOk = t - kLead >= lastKey;
    const auto cs = chordState(ev, t);
    const Event *a = nullptr; // the latest melody note before t (the first of equals, as Python's max)
    bool melAtT = false, pedAtT = false;
    std::vector<const Event *> ped;
    std::vector<Pcs> stPcs; // groups starting exactly at t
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
        }
    }
    // melCutMin >= 0 (v1.6 live): past melCutMin cs into the sounding note, a new one may start (and cuts it)
    const bool melBlock = (a != nullptr && t < a->t + a->d - 5 && (melCutMin < 0 || t < a->t + melCutMin)) || melAtT;
    const bool melNear = a != nullptr && t - (a->t + a->d) <= 100;
    // R96 (MELREG 2): melody in C4..C7, outside the piano's current register (keys down or struck within 5 cs) when the
    // room left on a side spans at least an octave
    int32_t prLo = 999, prHi = -1;
    Pcs keysNow = 0;
    for (const auto &k: keys)
        if (k.on <= t + kOnsetTol && k.off > t) {
            prLo = std::min(prLo, k.pitch);
            prHi = std::max(prHi, k.pitch);
            keysNow = static_cast<Pcs>(keysNow | pcBit(k.pitch));
        }
    std::vector<std::pair<int32_t, int32_t>> melRegions{{kMelLo, kMelHi}};
    if (prHi >= 0) {
        std::vector<std::pair<int32_t, int32_t>> rs;
        for (const auto &r: {std::make_pair(std::max(kMelLo, prHi + 1), kMelHi), std::make_pair(kMelLo, std::min(kMelHi, prLo - 1))})
            if (r.second - r.first >= 12)
                rs.push_back(r);
        if (! rs.empty())
            melRegions = rs;
    }
    const auto near = [](const std::vector<int32_t> &xs, int32_t x) {
        return std::any_of(xs.begin(), xs.end(), [&](int32_t y) { return std::abs(x - y) <= kOnsetTol; });
    };
    for (const int32_t prog: progs) {
        if (prog != kPiano && ! orchOk)
            continue;
        if (prog == kMel && melBlock)
            continue;
        if (prog == kMel && near(melHold, t))
            continue;
        if ((prog == kOn || prog == kOff) && static_cast<int32_t>(cs.starts.size()) >= kMaxGroups)
            continue;
        if (prog == kPed && (stPcs.empty() || near(pedHold, t))) // R94: only on a group onset
            continue;
        if (prog == kOn || prog == kOff) { // R100: the harmony first
            for (const int32_t h: harmAllowed(cs.pcs)) {
                // keys held (Joel, Dec 6 2026: B / F# over a held D#m made Bmaj7): an off-onset group fits the keys down
                // as an on-onset one fits the struck piano (pianoFit); on-onset groups are checked at their match
                if (prog == kOff && keysNow != 0 && h != kNone
                    && ! pianoFit(static_cast<Pcs>(harmPcs(h) | cs.pcs), keysNow))
                    continue;
                out.push_back(harmId(prog, h));
            }
            continue;
        }
        Pcs avoid = 0;
        bool hasAvoid = false;
        if (prog == kMel) {
            // MELSEMI (R82): at a group onset, no semitone from those groups, the sounding chord, the pedal, the piano struck
            Pcs ng = 0;
            bool anyNg = false;
            for (const auto *e: ev)
                if (e->kind == Kind::Chord && std::abs(e->t - t) <= kOnsetTol) {
                    anyNg = true;
                    ng = static_cast<Pcs>(ng | chordPcs(*e));
                }
            if (anyNg) {
                hasAvoid = true;
                avoid = static_cast<Pcs>(ng | cs.pcs);
                for (const auto *e: ped)
                    avoid = static_cast<Pcs>(avoid | pcBit(e->p));
                for (const auto *e: ev)
                    if (e->kind == Kind::Piano && std::abs(e->t - t) <= kOnsetTol)
                        avoid = static_cast<Pcs>(avoid | pcBit(e->p));
            }
            // MELSTART (R99): every melody start avoids the keys sounding then, every sounding group and the pedal
            hasAvoid = true;
            avoid = static_cast<Pcs>(avoid | keysNow | cs.pcs);
            for (const auto *e: ped)
                avoid = static_cast<Pcs>(avoid | pcBit(e->p));
        }
        std::vector<int32_t> far;
        int nMel = 0;
        for (int32_t p = 21; p <= 108; ++p) {
            if (prog == kMel && ! std::any_of(melRegions.begin(), melRegions.end(),
                                              [&](const auto &r) { return r.first <= p && p <= r.second; }))
                continue;
            if (hasAvoid && avoid != 0 && semitoneOf(p, avoid))
                continue;
            if (prog == kMel && a != nullptr && std::abs(p - a->p) > 12) { // R97: kept only if nothing nearer is allowed
                far.push_back(p);
                continue;
            }
            if (prog == kMel && melNear && std::abs(p - a->p) > 12)
                continue;
            if (prog == kPed) {
                if (pedAtT || (! ped.empty() && mod12(p) != mod12(ped.front()->p)))
                    continue;
                if (! stPcs.empty() && ! std::any_of(stPcs.begin(), stPcs.end(), [&](Pcs x) { return ((x >> mod12(p)) & 1u) != 0; }))
                    continue;
            }
            out.push_back(noteId(prog, p));
            nMel += prog == kMel ? 1 : 0;
        }
        if (prog == kMel && nMel == 0)
            for (const int32_t p: far)
                out.push_back(noteId(prog, p));
    }
    return out;
}

auto allowedBass(const Events &ev, int32_t t, int32_t prog, int32_t h) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    const auto cs = chordState(ev, t);
    const Pcs hp = harmPcs(h);
    for (int32_t p = 21; p <= 108; ++p)
        if ((h == kNone || ((hp >> mod12(p)) & 1u)) && isChord(static_cast<Pcs>(cs.pcs | pcBit(p))))
            out.push_back(noteId(prog, p));
    return out;
}

auto allowedShapes(const Events &ev, int32_t t, int32_t b, int32_t h) -> std::vector<int32_t> {
    std::vector<int32_t> out;
    const auto cs = chordState(ev, t);
    bool partner = false;
    for (const auto *x: cs.starts)
        partner = partner || ! isLone(*x);
    const bool harmTest = h >= 0 && h != kNone;
    const Pcs hp = harmPcs(h);
    const auto &sn = shapeNs();
    for (size_t i = 0; i < sn.size(); ++i) {
        const bool empty = shapes()[static_cast<size_t>(sn[i].shape)].empty();
        if (empty && sn[i].n == 1 && ! partner)
            continue;
        const Pcs pcs = shapePcsOf(b, sn[i].shape);
        if (harmTest && (pcs & hp) != pcs)
            continue;
        if (isChord(static_cast<Pcs>(cs.pcs | pcs)))
            out.push_back(kBaseVocab + static_cast<int32_t>(i));
    }
    return out;
}

auto appendTokens(const Event &e, int32_t off, std::vector<int64_t> &ids, std::vector<int64_t> &vels) -> void {
    const int32_t t = std::min(kMaxT, std::max(0, e.t - off));
    switch (e.kind) {
        case Kind::Chord: {
            const int32_t h = e.h >= 0 && e.h <= kNone ? e.h : kNone;
            ids.insert(ids.end(), {t, kDurOffset + std::max(kContextMinCs, e.d), harmId(e.prog, h), noteId(e.prog, e.p), shapeNId(e.shape, e.n),
                                   noteId(e.prog, e.top)});
            vels.insert(vels.end(), {0, 0, vlev(e.v), 0, 0, vlev(e.v)});
            break;
        }
        case Kind::None:
            ids.insert(ids.end(), {t, noChord(), noteId(kOn, 0)});
            vels.insert(vels.end(), {0, 0, 0});
            break;
        default:
            // the piano as written (kPianoDur); the orchestra never under kContextMinCs (a cut sounds, the context keeps 10)
            ids.insert(ids.end(), {t, kDurOffset + (e.kind == Kind::Piano ? e.d : std::max(kContextMinCs, e.d)), noteId(e.prog, e.p)});
            vels.insert(vels.end(), {0, 0, vlev(e.v)});
            break;
    }
}

} // namespace R66H
