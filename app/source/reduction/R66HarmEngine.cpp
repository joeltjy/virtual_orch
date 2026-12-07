#include "VirtualOrch/reduction/R66HarmEngine.h"

#include <algorithm>
#include <functional>
#include <chrono>
#include <cmath>
#include <set>

// Hybrid v1.6, model 2: a copy of R66::Engine (v1.5, Dec 5 2026) ported to the harmony-first model and samplingV1
// (R66Harm.h). v1.5's engine is untouched.

namespace R66 {

namespace {

auto msSince(std::chrono::steady_clock::time_point t0) -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/** The masked softmax over `allowed` (ids), in the same order. */
auto maskedSoftmax(const std::vector<float> &logits, const std::vector<int32_t> &allowed) -> std::vector<double> {
    std::vector<double> p(allowed.size(), 0.0);
    double peak = -1e300;
    for (const int32_t i: allowed)
        peak = std::max(peak, static_cast<double>(logits[static_cast<size_t>(i)]));
    double total = 0;
    for (size_t j = 0; j < allowed.size(); ++j) {
        p[j] = std::exp(static_cast<double>(logits[static_cast<size_t>(allowed[j])]) - peak);
        total += p[j];
    }
    for (auto &x: p)
        x /= total;
    return p;
}

auto pitchOf(int32_t noteToken) -> int32_t { return (noteToken - kNoteOffset) % 128; }
auto progOf(int32_t noteToken) -> int32_t { return (noteToken - kNoteOffset) / 128; }

auto describe(const Event &e) -> std::string;
auto softmaxMass(const std::vector<float> &l, const std::function<bool(int32_t)> &in) -> double;
auto progOfId(int32_t id) -> int32_t;

// probe JSON
auto jd(double x) -> std::string {
    char b[32];
    std::snprintf(b, sizeof b, "%.4g", x);
    return b;
}
auto jints(const std::vector<int32_t> &v) -> std::string {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i)
        s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}
auto kindName(Kind k) -> const char * {
    return k == Kind::Piano ? "piano" : k == Kind::Chord ? "chord" : k == Kind::Mel ? "mel" : k == Kind::Ped ? "ped" : "none";
}
/** A chord / melody candidate as JSON members. */
auto jEvent(const Event &e) -> std::string {
    std::string s = "\"kind\":\"" + std::string(kindName(e.kind)) + "\",\"t\":" + std::to_string(e.t) + ",\"d\":" + std::to_string(e.d)
                    + ",\"pitch\":" + std::to_string(e.p);
    if (e.kind == Kind::Chord)
        s += ",\"harm\":\"" + R66H::harmName(e.h) + "\",\"top\":" + std::to_string(e.top) + ",\"voicing\":" + jints(voicing(e));
    return s;
}
/** One softmax normaliser (max, sum of exp) of a logit row, so several probabilities share one pass. */
struct Softmax {
    float mx = 0.0f;
    double z = 0.0;
    explicit Softmax(const std::vector<float> &l) {
        mx = *std::max_element(l.begin(), l.end());
        for (const float x: l)
            z += std::exp(static_cast<double>(x - mx));
    }
    [[nodiscard]] auto p(const std::vector<float> &l, int32_t i) const -> double {
        return z > 0 && i >= 0 && static_cast<size_t>(i) < l.size() ? std::exp(static_cast<double>(l[static_cast<size_t>(i)] - mx)) / z
                                                                    : 0.0;
    }
};
/** The NOTE / HARM slot: the softmax mass of each kind, and the top allowed tokens. One pass over the vocabulary (the
 *  live log has it: Dec 6 2026, ~0.5 ms a pass over 56k tokens, so six passes per slot were too slow). */
auto jSlot(const std::vector<float> &l, const std::vector<int32_t> &allowed) -> std::string {
    std::vector<char> ok(l.size(), 0);
    for (const int32_t i: allowed)
        if (i >= 0 && static_cast<size_t>(i) < l.size())
            ok[static_cast<size_t>(i)] = 1;
    const float mx = *std::max_element(l.begin(), l.end());
    double z = 0, piano = 0, melOK = 0, melMasked = 0, chordOK = 0, chordMasked = 0, ped = 0;
    for (size_t k = 0; k < l.size(); ++k) {
        const double x = std::exp(static_cast<double>(l[k] - mx));
        z += x;
        const auto i = static_cast<int32_t>(k);
        if (R66H::isHarmToken(i)) {
            if (R66H::idHarm(i).first == kOn)
                (ok[k] ? chordOK : chordMasked) += x;
        } else {
            const int32_t prog = progOfId(i);
            if (prog == kPiano)
                piano += x;
            else if (prog == kMel)
                (ok[k] ? melOK : melMasked) += x;
            else if (prog == kPed)
                ped += x;
        }
    }
    const auto m = [&](double v) { return jd(z > 0 ? v / z : 0.0); };
    std::string s = "\"slot\":{\"piano\":" + m(piano) + ",\"melOK\":" + m(melOK) + ",\"melMasked\":" + m(melMasked)
                    + ",\"chordOK\":" + m(chordOK) + ",\"chordMasked\":" + m(chordMasked) + ",\"ped\":" + m(ped) + "}";
    // the top 6 allowed tokens (full softmax)
    std::vector<std::pair<double, int32_t>> top;
    for (const int32_t i: allowed)
        top.push_back({std::exp(static_cast<double>(l[static_cast<size_t>(i)] - mx)) / z, i});
    std::sort(top.begin(), top.end(), std::greater<>());
    s += ",\"options\":[";
    for (size_t i = 0; i < top.size() && i < 6; ++i) {
        const int32_t id = top[i].second;
        std::string lab;
        if (R66H::isHarmToken(id))
            lab = "chord " + R66H::harmName(R66H::idHarm(id).second);
        else
            lab = std::string(progOfId(id) == kPiano ? "piano " : progOfId(id) == kMel ? "mel " : progOfId(id) == kPed ? "ped " : "? ")
                  + std::to_string((id - kNoteOffset) % 128);
        s += std::string(i ? "," : "") + "[\"" + lab + "\"," + jd(top[i].first) + "]";
    }
    return s + "]";
}
} // namespace

// ------------------------------------------------------------------ context

auto HarmEngine::reset(int32_t nowCs) -> void {
    all.clear();
    ctx.clear();
    off = nowCs - 50;
    lastKey = nowCs;
    refused = 0;
    piano.clear();
    pianoQueue.clear();
    pianoArrivedMs.clear();
    openGroup.reset();
    held.clear();
    melHold.clear();
    melAfterAt.reset();
    pedHold.clear();
    pedAfterAt.reset();
    pending.reset();
    contTried.clear();
    mirrored.clear();
    groupTimes.clear();
    kv = {};
    fedIds.clear();
    fedVels.clear();
    lastLogits.clear();
    lastVel.clear();
    st = {};
    lastError.clear();
    melBias.reset();
}

auto HarmEngine::melodyLine(int32_t t) const -> DensePitchBias::MelodyPitchBias::Line {
    DensePitchBias::MelodyPitchBias::Line line;
    for (const auto &[id, x]: all)
        if (x.kind == Kind::Mel && x.t <= t)
            line.emplace_back(x.t, x.p);
    std::stable_sort(line.begin(), line.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    return line;
}

auto HarmEngine::melBiased(const std::vector<float> &l, int32_t t) -> std::vector<float> {
    auto b = l;
    if (melTau > 0.0f)
        (void) melBias.apply(b, static_cast<size_t>(kNoteOffset + 128 * kMel), melodyLine(t), t, melTau);
    return b;
}

auto HarmEngine::addEvent(Event e, bool inContext) -> int64_t {
    if (e.kind == Kind::Mel && melTau > 0.0f)
        melBias.count(melodyLine(e.t), e.t, melTau); // one melody note on the bias's ramp
    e.id = nextId++;
    const int64_t id = e.id;
    all[id] = e;
    if (inContext) {
        const auto at = std::upper_bound(ctx.begin(), ctx.end(), id, [this](int64_t a, int64_t b) {
            return before(all.at(a), all.at(b));
        });
        ctx.insert(at, id);
    }
    return id;
}

auto HarmEngine::melodyAround(int32_t t, int32_t gapCs) const -> bool {
    for (const auto &[id, x]: all)
        if (x.kind == Kind::Mel && x.t <= t && x.t + x.d >= t - gapCs)
            return true;
    return false;
}

auto HarmEngine::find(int64_t id) -> Event * {
    const auto it = all.find(id);
    return it == all.end() ? nullptr : &it->second;
}

auto HarmEngine::removeEvent(int64_t id) -> void {
    all.erase(id);
    ctx.erase(std::remove(ctx.begin(), ctx.end(), id), ctx.end());
}

auto HarmEngine::orchestra(bool excludeHeld) const -> Events {
    std::set<int64_t> heldIds;
    if (excludeHeld)
        for (const auto &h: held)
            heldIds.insert(h.e.id);
    Events out;
    for (const auto &[id, e]: all)
        if ((e.kind == Kind::Chord || e.kind == Kind::Mel || e.kind == Kind::Ped) && heldIds.count(id) == 0)
            out.push_back(&e);
    return out;
}

auto HarmEngine::window(int32_t t) const -> Events {
    // Every rule looks at most ~1 s back (a group / pedal / melody sounding, a melody leap within 1 s): older events
    // add the same count with and without a candidate.
    Events out;
    for (const auto &[id, e]: all)
        if (e.t + std::max(0, e.d) >= t - 300 || e.t >= t - 300)
            out.push_back(&e);
    return out;
}

auto HarmEngine::contextEvents() const -> std::vector<Event> {
    std::vector<Event> out;
    for (const auto id: ctx)
        out.push_back(all.at(id));
    return out;
}

auto HarmEngine::desiredTokens(std::vector<int64_t> &ids, std::vector<int64_t> &vels) const -> void {
    ids.assign(1, kAutoregress);
    vels.assign(1, 0);
    for (const auto id: ctx)
        R66H::appendTokens(all.at(id), off, ids, vels); // the harmony layout
}

auto HarmEngine::runModel(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> &vels, Kv &present,
                      std::vector<float> &logits, std::vector<float> &velLogits) -> bool {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = model->run(past, ids, vels, present, logits, velLogits);
    st.modelMs += msSince(t0);
    if (! ok)
        lastError = "R66 model: " + model->lastError;
    return ok;
}

auto HarmEngine::syncContext(int32_t nowCs) -> bool {
    if (model == nullptr) {
        lastError = "no R66 model";
        return false;
    }
    std::vector<int64_t> ids, vels;
    desiredTokens(ids, vels);
    // r66_replay Stream.reencode: above 1000 tokens keep the last ~600 tokens of whole events, rebased. Live also when
    // the clock nears the 9999 cs TIME range (a long rest), keeping the events of the last 50 s.
    const int32_t head = std::max(nowCs, lastKey);
    if (static_cast<int32_t>(ids.size()) > kSlideTokens || head - off > kMaxT - 1000) {
        int32_t n = 0;
        size_t first = ctx.size();
        while (first > 0) {
            const auto &e = all.at(ctx[first - 1]);
            n += tokenCount(e);
            if (n > kKeepTokens || keyOf(e) < head - 5000)
                break;
            --first;
        }
        ctx.erase(ctx.begin(), ctx.begin() + static_cast<std::ptrdiff_t>(first));
        off = ctx.empty() ? head - 50 : keyOf(all.at(ctx.front())) - 50;
        ++st.slides;
        desiredTokens(ids, vels);
    }
    size_t m = 0;
    while (m < ids.size() && m < fedIds.size() && ids[m] == fedIds[m] && vels[m] == fedVels[m])
        ++m;
    if (m == ids.size() && m == fedIds.size() && ! lastLogits.empty())
        return true;
    if (m == ids.size())
        --m; // shortened: re-run the last token for its logits
    model->cut(kv, static_cast<int32_t>(m));
    const std::vector<int64_t> feedIds(ids.begin() + static_cast<std::ptrdiff_t>(m), ids.end());
    const std::vector<int64_t> feedVels(vels.begin() + static_cast<std::ptrdiff_t>(m), vels.end());
    Kv present;
    if (! runModel(kv, feedIds, feedVels, present, lastLogits, lastVel))
        return false;
    if (feedIds.size() > 8)
        ++st.reencodes;
    kv = std::move(present);
    fedIds = std::move(ids);
    fedVels = std::move(vels);
    // forget what no rule reads any more
    for (auto it = all.begin(); it != all.end();) {
        const auto &e = it->second;
        if (e.t + std::max(0, e.d) < head - 3000 && std::find(ctx.begin(), ctx.end(), it->first) == ctx.end())
            it = all.erase(it);
        else
            ++it;
    }
    piano.erase(std::remove_if(piano.begin(), piano.end(), [&](const PianoNote &p) { return p.off < head - 3000; }), piano.end());
    if (groupTimes.size() > 64)
        groupTimes.erase(groupTimes.begin(), groupTimes.end() - 64);
    return true;
}

// ------------------------------------------------------------------ input

auto HarmEngine::noteOn(int32_t onsetCs, int32_t pitch, int32_t velocity) -> void {
    Event e;
    e.kind = Kind::Piano;
    e.t = onsetCs;
    e.d = kPianoDur;
    e.prog = kPiano;
    e.p = std::clamp(pitch, 21, 108);
    e.v = snapVel(velocity); // the 8 grid (piano velocities in model 2's context)
    pianoQueue.push_back(e);
    pianoArrivedMs.push_back(msClock ? msClock() : static_cast<double>(onsetCs) * 10.0);
    piano.push_back({onsetCs, INT32_MAX, e.p});
}

auto HarmEngine::noteOff(int32_t onsetCs, int32_t pitch, int32_t durationCs) -> void {
    for (auto &p: piano)
        if (p.on == onsetCs && p.pitch == std::clamp(pitch, 21, 108) && p.off == INT32_MAX) {
            p.off = onsetCs + std::max(1, durationCs);
            break;
        }
}

auto HarmEngine::mirror(int32_t onsetCs, int32_t durationCs, int32_t pitch, int32_t velocity, bool melody, int32_t externalId) -> void {
    mirrored.push_back({onsetCs, durationCs, std::clamp(pitch, 21, 108), snapVel(velocity), melody, externalId}); // the 8 grid
}

auto HarmEngine::flushMirrored(int32_t nowCs, bool everything) -> void {
    if (mirrored.empty())
        return;
    int32_t newest = INT32_MIN;
    for (const auto &n: mirrored)
        newest = std::max(newest, n.on);
    std::map<int32_t, std::vector<MirrorNote>> byOnset;
    std::vector<MirrorNote> keep;
    for (const auto &n: mirrored) {
        // an onset is complete once a later one exists or it has started (model 1 never adds to a past onset)
        if (everything || n.on < newest || n.on <= nowCs)
            byOnset[n.on].push_back(n);
        else
            keep.push_back(n);
    }
    mirrored = std::move(keep);
    for (auto &[on, notes]: byOnset) {
        std::vector<MirrorNote> acc;
        for (const auto &n: notes) {
            if (n.melody) {
                Event e;
                e.kind = Kind::Mel;
                e.t = on;
                e.d = std::clamp(n.dur, 1, 999);
                e.prog = kMel;
                e.p = n.pitch;
                e.v = n.vel;
                if (n.ext >= 0)
                    e.ext.push_back(n.ext);
                addEvent(e, true);
            } else {
                acc.push_back(n);
            }
        }
        if (acc.empty())
            continue;
        std::sort(acc.begin(), acc.end(), [](const auto &a, const auto &b) { return a.pitch < b.pitch; });
        // the onset's notes as one group if they form a chord; else the biggest chord from the bass up + lone notes
        std::vector<MirrorNote> group, rest;
        Pcs pcs = 0;
        for (const auto &n: acc) {
            const Pcs with = static_cast<Pcs>(pcs | pcBit(n.pitch));
            if (group.empty() || isChord(with)) {
                group.push_back(n);
                pcs = with;
            } else {
                rest.push_back(n);
            }
        }
        // 48 within 10 cs of a piano onset group (at its time), else 49 (r66_tok.events_of)
        int32_t at = on, prog = kOff;
        for (const int32_t g: groupTimes)
            if (std::abs(g - on) <= kOnTol && (prog == kOff || std::abs(g - on) < std::abs(at - on))) {
                at = g;
                prog = kOn;
            }
        const auto make = [&](const std::vector<MirrorNote> &ns) {
            const int32_t b = ns.front().pitch;
            std::set<int32_t> iv;
            int32_t d = 1, v = 0, top = b;
            for (const auto &n: ns) {
                if ((n.pitch - b) % 12 != 0)
                    iv.insert((n.pitch - b) % 12);
                d = std::max(d, n.dur);
                v = std::max(v, n.vel);
                top = std::max(top, n.pitch);
            }
            const int32_t shape = shapeIndex({iv.begin(), iv.end()});
            if (shape < 0)
                return;
            Event e;
            e.kind = Kind::Chord;
            e.t = at;
            e.d = std::clamp(d, 1, 999);
            e.prog = prog;
            e.p = b;
            e.top = top;
            e.shape = shape;
            e.n = std::min(12, std::max(static_cast<int32_t>(ns.size()), static_cast<int32_t>(iv.size()) + 1));
            e.v = v;
            e.h = R66H::labelOf(chordPcs(e), b); // model 1 wrote no harmony: the one that contains the group
            for (const auto &n: ns)
                if (n.ext >= 0)
                    e.ext.push_back(n.ext);
            addEvent(e, true);
        };
        make(group);
        for (const auto &n: rest)
            make({n});
    }
}

auto HarmEngine::takeInput(int32_t nowCs, Out &out) -> void {
    std::vector<size_t> order(pianoQueue.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pianoQueue[a].t < pianoQueue[b].t; });
    for (const size_t i: order) {
        const auto &p = pianoQueue[i];
        const double at = pianoArrivedMs[i];
        // the open group closes before a note that came after its quiet window, or past its span
        if (openGroup.has_value() && (at - openGroup->lastMs > groupQuietMs || p.t - openGroup->t > groupSpanCs)) {
            resolveGroup(*openGroup, out);
            openGroup.reset();
        }
        pianoArrived(p, at, out);
    }
    pianoQueue.clear();
    pianoArrivedMs.clear();
    // closed once no note has arrived for the quiet window
    const double nowMs = msClock ? msClock() : static_cast<double>(nowCs) * 10.0;
    if (openGroup.has_value() && nowMs - openGroup->lastMs >= groupQuietMs) {
        resolveGroup(*openGroup, out);
        openGroup.reset();
    }
}

auto HarmEngine::pianoArrived(const Event &p, double arrivedMs, Out & /*out*/) -> void {
    // the real piano note: a proposal decided after it is discarded
    if (pending.has_value() && pending->e.has_value() && keyOf(p) <= keyOf(*pending->e)) {
        ++st.rejects;
        probePianoT = p.t;
        probeProposal(*pending, "discarded: the piano came first");
        probePianoT = -1;
        pending.reset();
    } else if (pending.has_value() && ! pending->e.has_value()) {
        pending.reset();
    }
    lastKey = std::max(lastKey, p.t);
    // into the group; the context gets it when the group closes, at the group's onset
    if (! openGroup.has_value())
        openGroup = Group{p.t, {}, {}, arrivedMs};
    openGroup->pitches.push_back(p.p);
    openGroup->notes.push_back(p);
    openGroup->lastMs = std::max(openGroup->lastMs, arrivedMs);
}

// ------------------------------------------------------------------ piano onset groups

auto HarmEngine::resolveGroup(const Group &g, Out &out) -> void {
    const int32_t tp = g.t;
    for (Event e: g.notes) { // the group's notes, all at its onset (one chord in the context)
        e.t = tp;
        addEvent(e, true);
    }
    groupTimes.push_back(tp);
    if (probe) {
        std::vector<int32_t> ps(g.pitches.begin(), g.pitches.end());
        std::vector<int32_t> ons;
        for (const auto &n: g.notes)
            ons.push_back(n.t);
        // closedMs: how long after its last note arrived the group was resolved (the quiet window + a step still running)
        const double closedMs = msClock ? msClock() - g.lastMs : 0.0;
        probe("{\"ev\":\"group\",\"now\":" + std::to_string(probeNow) + ",\"closedMs\":" + jd(closedMs) + ",\"t\":" + std::to_string(tp) + ",\"pitches\":"
              + jints(ps) + ",\"onsets\":" + jints(ons) + ",\"drawing\":" + (resolving ? "true" : "false") + "}");
    }
    if (resolving == false) {
        // not drawing (absorb): the group is only remembered (mirrored chords near it are on-onset)
        return;
    }
    Pcs pcs = 0;
    std::set<int32_t> distinct;
    int32_t lowest = 127;
    for (const int32_t q: g.pitches) {
        pcs = static_cast<Pcs>(pcs | pcBit(q));
        distinct.insert(q);
        lowest = std::min(lowest, q);
    }
    const auto sndPcs = [&] {
        Pcs s = 0;
        for (const auto *x: orchestra(true))
            if (x->kind == Kind::Chord && ((x->t <= tp && tp < x->t + x->d - 5) || x->t == tp))
                s = static_cast<Pcs>(s | chordPcs(*x));
        return s;
    };
    const auto cut = [&](Event &x, int32_t d) {
        x.d = d;
        out.updates.push_back({x.id, x.t, d, x.ext});
    };
    // CUT_CLASH: carried groups (any earlier group) that clash with a struck group of >= 2 pitches end here
    if (distinct.size() >= 2) {
        std::vector<int64_t> carried;
        std::set<int64_t> heldIds;
        for (const auto &h: held)
            heldIds.insert(h.e.id);
        for (const auto &[id, x]: all)
            if (x.kind == Kind::Chord && heldIds.count(id) == 0 && x.t < tp && tp < x.t + x.d)
                carried.push_back(id);
        for (const auto id: carried) {
            auto &x = all.at(id);
            if (! pianoFit(chordPcs(x), pcs)) {
                cut(x, tp - x.t);
                ++st.cutClash;
            }
        }
        if (! pianoFit(sndPcs(), pcs))
            for (const auto id: carried) {
                auto &x = all.at(id);
                if (x.t + x.d > tp) {
                    cut(x, tp - x.t);
                    ++st.cutClash;
                }
            }
    }
    // R80 + R90: x + every group sounding fits the struck piano (pianoFit) at the onset and after each other group ends.
    // The piano is the group struck and the keys still held from before (Joel, Dec 6 2026: a left hand holding D#3 + A#3
    // under a right hand alternating F#4 / D#4 was not counted, and B + F# fitted the lone F#: Bmaj7)
    Pcs fitPcs = pcs;
    for (const auto &k: piano)
        if (k.on < tp && k.off > tp)
            fitPcs = static_cast<Pcs>(fitPcs | pcBit(k.pitch));
    const auto fits = [&](const Event &x) {
        Events oth;
        for (const auto *y: orchestra(true))
            if (y->kind == Kind::Chord && ((y->t <= tp && tp < y->t + y->d - 5) || y->t == tp))
                oth.push_back(y);
        const int32_t xe = tp + x.d;
        std::set<int32_t> taus{tp};
        for (const auto *y: oth)
            if (tp < y->t + y->d && xe - (y->t + y->d) > 5)
                taus.insert(y->t + y->d);
        for (const int32_t tau: taus) {
            Pcs sp = 0;
            for (const auto *y: oth)
                if (y->t + y->d > tau || (tau == tp && y->t == tp))
                    sp = static_cast<Pcs>(sp | chordPcs(*y));
            if (! pianoFit(static_cast<Pcs>(chordPcs(x) | sp), fitPcs))
                return false;
        }
        return true;
    };
    const auto badAt = [&](const Event &x) {
        Event at = x;
        at.t = tp;
        at.prog = kOn;
        return R66H::addsViolation(orchestra(true), at);
    };
    for (auto it = held.begin(); it != held.end();) {
        if (it->genKey + 10 > tp) {
            ++it;
            continue;
        }
        const Held h = *it;
        it = held.erase(it);
        removeEvent(h.e.id); // out before the checks: its copy at the old time would hide a violation
        // R85 + R100: the first candidate (rank order) with p(harmony) >= 0.1 that fits and adds no invariant break.
        // No doubling (--double 0): otherwise nothing plays.
        const Event *chosen = nullptr;
        bool fitUnderMinP = false;
        std::string candJ; // probe: every candidate, evaluated (the choice is the same: the first that passes)
        for (size_t r = 0; r < h.top.size(); ++r) {
            const double pr = r < h.topP.size() ? h.topP[r] : 0.0;
            const bool fit = fits(h.top[r]);
            const bool bad = fit || (probe && probeDetail) ? badAt(h.top[r]) : true;
            const bool ok = fit && ! bad;
            if (probe) {
                candJ += std::string(r ? "," : "") + "{\"p\":" + jd(pr) + "," + jEvent(h.top[r]) + ",\"fits\":"
                         + (fit ? "true" : "false") + ",\"invariant\":" + (bad ? "false" : "true");
                if (r < h.topMel.size() && h.topMel[r].has_value())
                    candJ += ",\"mel\":" + std::to_string(h.topMel[r]->p);
                candJ += "}";
            }
            if (ok && pr >= R66H::kMinP && chosen == nullptr) {
                chosen = &h.top[r];
                st.topkRank.push_back(static_cast<int>(r) + 1);
                if (! probe)
                    break;
            }
            fitUnderMinP = fitUnderMinP || (ok && chosen == nullptr);
        }
        std::string melOutcome = "none precomputed";
        if (chosen == nullptr) {
            ++st.dropNoCandidate;
            if (fitUnderMinP)
                ++st.dropMinP;
        }
        (void) lowest;
        bool melPlayed = false;
        if (chosen != nullptr) {
            Event ce = *chosen;
            ce.t = tp;
            ce.prog = kOn;
            ce.mine = true;
            const int64_t id = addEvent(ce, true);
            emit(all.at(id), out);
            if (! ce.fb)
                ++st.soundedHeld;
            // its precomputed melody (decoded with it before the piano came): the melody rules again with the piano
            // as played (the mask: register, semitones, holds; the invariants); refused: drawn after the match
            const auto r = static_cast<size_t>(chosen - h.top.data());
            if (r < h.topMel.size() && h.topMel[r].has_value()) {
                Event m = *h.topMel[r];
                m.t = tp;
                m.mine = true;
                const auto allowed = bounded(notesAllowed(window(tp), tp, tp - kLead, {kMel}));
                const bool inMask = std::find(allowed.begin(), allowed.end(), noteId(kMel, m.p)) != allowed.end();
                const auto mCut = inMask ? cutForMelody(m) : std::nullopt;
                const bool viol = inMask && R66H::addsViolation(orchestra(true), m);
                if (! inMask || viol)
                    undoMelCut(mCut);
                else
                    commitMelCut(mCut, out);
                if (trace) {
                    std::string ps;
                    for (const auto *x: window(tp))
                        if (x->kind == Kind::Piano && std::abs(x->t - tp) <= kOnsetTol)
                            ps += std::to_string(x->p) + ",";
                    std::string cs = "CTXM t=" + std::to_string(tp) + " |";
                    for (const int64_t id: ctx)
                        if (all.count(id) != 0)
                            cs += describe(all.at(id)) + "|";
                    trace(cs);
                    trace("MATCH t=" + std::to_string(tp) + " cand=" + std::to_string(r) + " bass=" + std::to_string(chosen->p)
                          + " top=" + std::to_string(chosen->top) + " piano=" + ps + " melody=" + std::to_string(m.p)
                          + (! inMask ? " -> refused: outside the melody mask" : viol ? " -> refused: invariant" : " -> played"));
                }
                melOutcome = ! inMask ? "refused: outside the melody mask (" + std::to_string(m.p) + ")"
                             : viol   ? "refused: invariant (" + std::to_string(m.p) + ")"
                                      : "played " + std::to_string(m.p);
                if (inMask && ! viol) {
                    const int64_t mid = addEvent(m, true);
                    emit(all.at(mid), out);
                    melPlayed = true;
                    ++st.melPre;
                } else {
                    ++st.melPreRefused;
                    melAfterAt = tp;
                }
            }
        }
        if (probe) {
            const auto chosenR = chosen != nullptr ? static_cast<int>(chosen - h.top.data()) : -1;
            probe("{\"ev\":\"match\",\"now\":" + std::to_string(probeNow) + ",\"t\":" + std::to_string(tp) + ",\"heldT\":"
                  + std::to_string(h.e.t) + ",\"chosen\":" + std::to_string(chosenR) + ",\"why\":\""
                  + (chosen != nullptr ? "fired" : fitUnderMinP ? "dropped: the fitting candidates are under p 0.1" : "dropped: no candidate fits")
                  + "\",\"melody\":\"" + melOutcome + "\",\"melWanted\":" + (h.melWanted ? "true" : "false") + ",\"cands\":[" + candJ
                  + "]}");
        }
        if (h.melWanted) {
            if (! melPlayed)
                melAfterAt = tp;
            unhold(h.e.t);
        }
        if (h.pedWanted) { // R94: the pedal is drawn at the onset, only if a chord plays there
            pedHold.erase(std::remove(pedHold.begin(), pedHold.end(), h.e.t), pedHold.end());
            if (chosen != nullptr)
                pedAfterAt = tp;
            else
                ++st.pedAfterNone;
        }
    }
    // MELSEMI + MELSTART (R82, R99): at every piano onset, a melody note within 5 cs that is a semitone from anything
    // sounding (groups, the piano struck or still down, the pedal) is dropped if not started; one already sounding is
    // left to MELSHIFT
    Pcs keys = 0; // keys still down (known live)
    for (const auto &k: piano)
        if (k.on < tp - 5 && k.off > tp)
            keys = static_cast<Pcs>(keys | pcBit(k.pitch));
    Pcs pedal = 0;
    for (const auto &[id, x]: all)
        if (x.kind == Kind::Ped && x.t <= tp && tp < x.t + x.d)
            pedal = static_cast<Pcs>(pedal | pcBit(x.p));
    {
        const Pcs avoid = static_cast<Pcs>(sndPcs() | pcs | keys | pedal);
        std::vector<int64_t> mel;
        for (const auto &[id, x]: all)
            if (x.kind == Kind::Mel && std::abs(x.t - tp) <= 5)
                mel.push_back(id);
        for (const auto id: mel) {
            auto &x = all.at(id);
            if ((static_cast<Pcs>(pcBit(x.p + 1) | pcBit(x.p - 1)) & avoid) == 0 || x.t < tp)
                continue; // started: MELSHIFT below
            out.updates.push_back({id, x.t, 0, x.ext});
            removeEvent(id);
            ++st.melSemiDrop;
        }
    }
    // MELSHIFT (R98): a melody note sounding over this onset that now clashes (a semitone from the piano struck or down,
    // a sounding group or the pedal) ends here; its rest moves to the nearest pitch that clashes with none of them (ties:
    // a pitch class of the sounding harmony first, then upward), within C4..C7 and an octave. R102: never a piece < 8 cs.
    {
        const Pcs avoid2 = static_cast<Pcs>(sndPcs() | pcs | keys | pedal);
        const Pcs harm2 = static_cast<Pcs>(sndPcs() | pcs | pedal);
        std::vector<int64_t> mel;
        for (const auto &[id, x]: all)
            if (x.kind == Kind::Mel && x.t < tp && x.t + x.d > tp + 5)
                mel.push_back(id);
        for (const auto id: mel) {
            auto &x = all.at(id);
            if ((static_cast<Pcs>(pcBit(x.p + 1) | pcBit(x.p - 1)) & avoid2) == 0)
                continue;
            const int32_t rest = x.t + x.d - tp;
            if (tp - x.t < R66H::kMelMin) {
                ++st.melShortKeep; // ending it here would leave a piece under 8 cs: kept as it is
                continue;
            }
            std::vector<int32_t> cands;
            if (rest >= R66H::kMelMin)
                for (int32_t q = std::max(R66H::kMelLo, x.p - 12); q <= std::min(R66H::kMelHi, x.p + 12); ++q)
                    if (q != x.p && (static_cast<Pcs>(pcBit(q + 1) | pcBit(q - 1)) & avoid2) == 0 && q >= pitchLo && q <= pitchHi)
                        cands.push_back(q);
            // a melody note already written after this one (R106 continuations, R104): the shifted rest stays within an
            // octave of it too (the leap rule across gaps <= 1 s)
            {
                const Event *next = nullptr;
                const int32_t end = x.t + x.d;
                for (const auto &[yid, y]: all)
                    if (y.kind == Kind::Mel && yid != id && end - 3 <= y.t && y.t <= end + 100 && (next == nullptr || y.t < next->t))
                        next = &y;
                if (next != nullptr)
                    std::erase_if(cands, [&](int32_t q) { return std::abs(q - next->p) > 12; });
            }
            cut(x, std::max(1, tp - x.t));
            if (cands.empty()) {
                ++st.melShiftCut;
                continue;
            }
            const int32_t from = x.p;
            const auto key = [&](int32_t q) {
                return std::make_tuple(std::abs(q - from), ((harm2 >> (((q % 12) + 12) % 12)) & 1u) == 0, q < from);
            };
            const int32_t q = *std::min_element(cands.begin(), cands.end(), [&](int32_t a, int32_t b) { return key(a) < key(b); });
            Event nx = x;
            nx.t = tp;
            nx.d = rest;
            nx.p = q;
            nx.mine = true;
            nx.ext.clear();
            const int64_t nid = addEvent(nx, true);
            emit(all.at(nid), out);
            ++st.melShift;
        }
    }
    // held chords with no onset 1 s after their own time (r66_replay: checked at every piano note)
    int32_t lastNote = tp;
    for (const auto &k: piano)
        if (k.on >= tp && k.on <= tp + kOnsetTol)
            lastNote = std::max(lastNote, k.on);
    for (auto it = held.begin(); it != held.end();) {
        if (lastNote > it->e.t + 100) {
            if (probe)
                probe("{\"ev\":\"expired\",\"now\":" + std::to_string(probeNow) + ",\"heldT\":" + std::to_string(it->e.t) + "}");
            ++st.dropNoOnset;
            unhold(it->e.t);
            removeEvent(it->e.id);
            it = held.erase(it);
        } else {
            ++it;
        }
    }
}

// ------------------------------------------------------------------ drawing

auto HarmEngine::nucleus(const std::vector<float> &logits, const std::vector<int32_t> &allowed, double topp) -> int32_t {
    if (allowed.empty())
        return -1;
    const auto p = maskedSoftmax(logits, allowed);
    std::vector<size_t> order(allowed.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return p[a] > p[b]; });
    double cum = 0, kept = 0;
    size_t keep = 0;
    for (; keep < order.size(); ++keep) {
        if (cum >= topp) // r66_replay.nucleus: keep while (cumsum - p) < topp
            break;
        cum += p[order[keep]];
        kept += p[order[keep]];
    }
    keep = std::max<size_t>(keep, 1);
    std::uniform_real_distribution<double> u(0.0, kept);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        r -= p[order[i]];
        if (r <= 0)
            return allowed[order[i]];
    }
    return allowed[order[keep - 1]];
}

auto HarmEngine::bounded(std::vector<int32_t> noteIds) const -> std::vector<int32_t> {
    if (pitchLo <= 21 && pitchHi >= 108)
        return noteIds;
    noteIds.erase(std::remove_if(noteIds.begin(), noteIds.end(),
                                 [&](int32_t id) {
                                     if (R66H::isHarmToken(id))
                                         return false; // a harmony: the bass / top are bounded at their own draws
                                     const int32_t p = pitchOf(id);
                                     return progOf(id) != kPiano && (p < pitchLo || p > pitchHi);
                                 }),
                  noteIds.end());
    return noteIds;
}

auto HarmEngine::unhold(int32_t t) -> void {
    const auto it = std::find(melHold.begin(), melHold.end(), t);
    if (it != melHold.end())
        melHold.erase(it);
}

auto HarmEngine::withoutHeldMelody(std::vector<int32_t> notes, int32_t t) const -> std::vector<int32_t> {
    // R86 MEL_HOLD: no melody within 5 cs of a held chord whose melody waits for the match
    bool hold = false;
    for (const int32_t x: melHold)
        hold = hold || std::abs(t - x) <= kOnsetTol;
    if (hold)
        notes.erase(std::remove_if(notes.begin(), notes.end(), [](int32_t id) { return progOf(id) == kMel; }), notes.end());
    return notes;
}

auto HarmEngine::notesAllowed(const Events &ev, int32_t t, int32_t lastKeyCs, const std::vector<int32_t> &progs) const
    -> std::vector<int32_t> {
    std::vector<R66H::PianoKey> keys;
    keys.reserve(piano.size());
    for (const auto &k: piano)
        keys.push_back({k.on, k.off, k.pitch});
    return R66H::allowedNotes(ev, t, lastKeyCs, progs, keys, melHold, pedHold, melCutMin);
}

auto HarmEngine::cutForMelody(const Event &e) -> std::optional<MelCut> {
    if (melCutMin < 0 || e.kind != Kind::Mel)
        return std::nullopt;
    for (auto &[id, x]: all)
        if (x.kind == Kind::Mel && x.t < e.t && e.t < x.t + x.d - 5 && e.t - x.t >= melCutMin) {
            MelCut c{id, x.d, x.ctxD};
            if (x.ctxD < 0)
                x.ctxD = x.d; // the tokens keep the length the model wrote
            x.d = e.t - x.t;
            return c;
        }
    return std::nullopt;
}

auto HarmEngine::undoMelCut(const std::optional<MelCut> &c) -> void {
    if (! c.has_value())
        return;
    if (Event *x = find(c->id)) {
        x->d = c->oldD;
        x->ctxD = c->oldCtxD;
    }
}

auto HarmEngine::commitMelCut(const std::optional<MelCut> &c, Out &out) -> void {
    if (! c.has_value())
        return;
    if (const Event *x = find(c->id)) {
        Update u{x->id, x->t, x->d, x->ext};
        u.keepContext = true;
        out.updates.push_back(std::move(u));
        ++st.melCut;
    }
}

auto HarmEngine::phraseMask(std::vector<int32_t> notes, const std::vector<float> &logits, int32_t t) -> std::vector<int32_t> {
    // R105: a melody note that would start a new phrase (no melody sounding in the last 30 cs) needs the model's
    // p(melody) at this slot >= 0.5 (summed over the allowed melody notes, softmax over the whole vocabulary)
    for (const auto &[id, x]: all)
        if (x.kind == Kind::Mel && x.t < t && x.t + x.d >= t - R66H::kPhraseGap)
            return notes;
    const auto isMel = [](int32_t id) { return ! R66H::isHarmToken(id) && id >= kNoteOffset && progOf(id) == kMel; };
    if (std::none_of(notes.begin(), notes.end(), isMel) || logits.empty())
        return notes;
    const float mx = *std::max_element(logits.begin(), logits.end());
    double z = 0, pm = 0;
    for (const float x: logits)
        z += std::exp(static_cast<double>(x - mx));
    for (const int32_t id: notes)
        if (isMel(id))
            pm += std::exp(static_cast<double>(logits[static_cast<size_t>(id)] - mx));
    if (pm / z >= (firstMelPending && firstMelPhr >= 0 ? firstMelPhr : melPhr)) // the first melody: its own threshold
        return notes;
    ++st.melPhrMasked;
    std::erase_if(notes, isMel);
    return notes;
}

auto HarmEngine::drawForced(int32_t tp, int32_t prog, double minPMel) -> std::optional<Event> {
    // r66_replay sample_event(force_t=tp, force_prog=prog, min_pmel): TIME fixed at the onset, the duration drawn (no
    // marker), the note masked to the program (R105 for a melody); with min_pmel, nothing unless p(those notes) >=
    // min_pmel (R106). Melody: R102 (>= 8 cs).
    const int32_t ti = tp - off;
    if (ti < 0 || ti > kMaxT)
        return std::nullopt;
    const auto ev = window(tp);
    Kv p1, p2;
    std::vector<float> l, v;
    if (! runModel(kv, {ti}, {0}, p1, l, v))
        return std::nullopt;
    const auto lDur = l;
    std::vector<int32_t> durs;
    for (int32_t d = kDurOffset + kContextMinCs; d < kDurOffset + 1000; ++d)
        durs.push_back(d);
    int32_t si = nucleus(l, durs, kTopP);
    if (! runModel(p1, {si}, {0}, p2, l, v))
        return std::nullopt;
    const auto preGate = bounded(notesAllowed(ev, tp, tp - kLead, {prog}));
    const auto notes = phraseMask(preGate, l, tp);
    lastForcedInfo.clear();
    if (probe && probeDetail)
        lastForcedInfo = jSlot(l, notes) + ",\"phraseGated\":" + (notes.empty() && ! preGate.empty() ? "true" : "false");
    if (notes.empty())
        return std::nullopt;
    if (minPMel > 0) {
        const float mx = *std::max_element(l.begin(), l.end());
        double z = 0, pn = 0;
        for (const float x: l)
            z += std::exp(static_cast<double>(x - mx));
        for (const int32_t id: notes)
            pn += std::exp(static_cast<double>(l[static_cast<size_t>(id)] - mx));
        if (pn / z < minPMel)
            return std::nullopt; // R106: the model does not want a melody note here
    }
    const int32_t ni = nucleus(prog == kMel ? melBiased(l, tp) : l, notes, kTopP); // melody: the pitch bias
    std::vector<int32_t> levels(kVelLevels);
    for (int32_t i = 0; i < kVelLevels; ++i)
        levels[static_cast<size_t>(i)] = i;
    const int32_t vl = nucleus(v, levels, 1.0) + 1;
    if (prog == kMel && si - kDurOffset < R66H::kMelMin) { // R102: redrawn from the same length distribution, >= 8 cs
        std::vector<int32_t> longer;
        for (int32_t d = kDurOffset + R66H::kMelMin; d < kDurOffset + 1000; ++d)
            longer.push_back(d);
        si = nucleus(lDur, longer, kTopP);
        ++st.melMinRedrawn;
    }
    Event e;
    e.kind = prog == kMel ? Kind::Mel : Kind::Ped;
    e.t = tp;
    e.d = si - kDurOffset;
    e.prog = prog;
    e.p = pitchOf(ni);
    e.v = (vl - 1) * 8 + 4;
    return e;
}

auto HarmEngine::drawAfter(int32_t tp, int32_t prog, Out &out) -> bool {
    // kept if it adds no invariant violation
    auto e = drawForced(tp, prog, 0.0);
    const auto cut = e.has_value() ? cutForMelody(*e) : std::nullopt;
    const bool viol = e.has_value() && R66H::addsViolation(orchestra(true), *e);
    if (viol || ! e.has_value())
        undoMelCut(cut);
    else
        commitMelCut(cut, out);
    if (probe)
        probe("{\"ev\":\"after\",\"now\":" + std::to_string(probeNow) + ",\"t\":" + std::to_string(tp) + ",\"prog\":\""
              + (prog == kMel ? "mel" : "ped") + "\",\"result\":\""
              + (! e.has_value() ? "nothing allowed / drawn" : viol ? "refused: invariant" : "played") + "\""
              + (e.has_value() ? ",\"pitch\":" + std::to_string(e->p) + ",\"d\":" + std::to_string(e->d) : "")
              + (lastForcedInfo.empty() ? "" : "," + lastForcedInfo) + "}");
    if (! e.has_value() || viol)
        return false;
    e->mine = true;
    const int64_t id = addEvent(*e, true);
    emit(all.at(id), out);
    return true;
}

auto HarmEngine::legatoExtend(const Event &e, Out &out) -> bool {
    // R104: a new melody note e that starts 1..30 cs after the previous melody note ends, while that note is still
    // sounding on the live clock, holds the previous note on until e starts, unless that adds an invariant violation
    Event *x = nullptr;
    for (auto &[id, y]: all)
        if (y.kind == Kind::Mel && y.t < e.t - 3 && (x == nullptr || y.t + y.d > x->t + x->d))
            x = &y;
    if (x == nullptr)
        return false;
    const int32_t te = x->t + x->d;
    if (! (0 < e.t - te && e.t - te <= R66H::kMelLegato && te > lastKey))
        return false;
    Events base;
    for (const auto *y: orchestra(true))
        if (y != x)
            base.push_back(y);
    Event longer = *x;
    longer.d = e.t - x->t;
    if (R66H::addsViolation(base, longer))
        return false;
    x->d = longer.d;
    out.updates.push_back({x->id, x->t, x->d, x->ext});
    ++st.melLegato;
    return true;
}

auto HarmEngine::tryContinuation() -> bool {
    // R106: the last melody note ends within the lead (te - 15 <= clock < te) and nothing follows it: the model is
    // offered a melody note at its end (or at clock + 15 cs when that is later; the note is held over to meet it),
    // kept only if p(melody) >= 0.5. Live it is a proposal decided at its key, so a piano note keyed first discards it
    // (r66_replay: "nothing follows" = no real piano event keyed before it).
    const Event *x = nullptr;
    for (const auto &[id, y]: all)
        if (y.kind == Kind::Mel && (x == nullptr || y.t + y.d > x->t + x->d))
            x = &y;
    if (x == nullptr)
        return false;
    const int32_t te = x->t + x->d;
    if (! (te - kLead <= lastKey && lastKey < te) || ! contTried.insert(x->id).second)
        return false;
    if (contTried.size() > 512)
        contTried.erase(contTried.begin());
    const int32_t tc = std::max(te, lastKey + kLead);
    const int64_t xid = x->id;
    auto e2 = drawForced(tc, kMel, melCont);
    if (! e2.has_value() && probe)
        probe("{\"ev\":\"cont\",\"now\":" + std::to_string(probeNow) + ",\"t\":" + std::to_string(tc) + ",\"of\":"
              + std::to_string(x->p) + ",\"result\":\"none: p(melody) < 0.5 or nothing allowed\""
              + (lastForcedInfo.empty() ? "" : "," + lastForcedInfo) + "}");
    if (! e2.has_value()) {
        ++st.melContNone;
        return false;
    }
    Proposal p;
    p.e = *e2;
    p.contOf = xid;
    p.info = lastForcedInfo;
    pending = p;
    return true;
}

auto HarmEngine::decideContinuation(Out &out) -> void {
    const Event e2 = *pending->e;
    const int64_t xid = pending->contOf;
    pending.reset();
    Event *x = find(xid);
    if (x == nullptr) {
        ++st.melContNone;
        return;
    }
    Events base;
    for (const auto *y: orchestra(true))
        if (y != x)
            base.push_back(y);
    Event longer = *x;
    if (e2.t > x->t + x->d)
        longer.d = e2.t - x->t;
    Events withX = base;
    withX.push_back(&longer);
    if (R66H::addsViolation(withX, e2) || R66H::addsViolation(base, longer)) {
        if (probe) {
            Proposal pr;
            pr.e = e2;
            pr.contOf = xid;
            probeProposal(pr, "continuation refused: invariant");
        }
        ++st.melContNone;
        return;
    }
    if (probe) {
        Proposal pr;
        pr.e = e2;
        pr.contOf = xid;
        probeProposal(pr, "continuation played");
    }
    if (longer.d != x->d) {
        x->d = longer.d;
        out.updates.push_back({x->id, x->t, x->d, x->ext});
    }
    Event in = e2;
    in.mine = true;
    const int64_t id = addEvent(in, true);
    emit(all.at(id), out);
    ++st.melCont; // the clock does not move (r66_replay: continue)
}

auto HarmEngine::propose(int32_t nowCs) -> Proposal {
    Proposal out;
    ++st.proposals;
    const int32_t lo = std::max(0, std::max(lastKey, nowCs) - off);
    std::vector<int32_t> times;
    for (int32_t t = lo; t <= kMaxT; ++t)
        times.push_back(t);
    const int32_t ti = nucleus(lastLogits, times, 1.0); // the full distribution on TIME
    if (ti < 0)
        return out;
    const int32_t t = ti + off;
    const auto ev = window(t);
    Kv p1, p2, p3, p4, p5;
    std::vector<float> l, v;
    if (! runModel(kv, {ti}, {0}, p1, l, v))
        return out;
    const auto lDur = l;
    std::vector<int32_t> durs;
    for (int32_t d = kDurOffset + kContextMinCs; d < kDurOffset + 1000; ++d)
        durs.push_back(d);
    bool markerOk = t - kLead >= lastKey;
    for (const auto *e: ev)
        markerOk = markerOk && ! ((e->kind == Kind::None || e->kind == Kind::Chord) && std::abs(e->t - t) <= kOnsetTol);
    if (markerOk)
        durs.push_back(noChord()); // one marker per onset, never next to a chord
    const int32_t si = nucleus(l, durs, kTopP);
    if (probe && probeDetail) {
        const Softmax sl(l);
        out.info = "\"pTime\":" + jd(Softmax(lastLogits).p(lastLogits, ti)) + ",\"pMarker\":"
                   + jd(markerOk ? sl.p(l, noChord()) : 0.0) + ",\"pDur\":" + jd(sl.p(l, si));
    }
    if (si == noChord()) {
        Event e;
        e.kind = Kind::None;
        e.t = t;
        e.prog = kOn;
        e.v = 0;
        out.e = e;
        return out;
    }
    int32_t d = si - kDurOffset;
    if (! runModel(p1, {si}, {0}, p2, l, v))
        return out;
    const auto progs = pedalOn ? std::vector<int32_t>{kPiano, kMel, kPed, kOn} : std::vector<int32_t>{kPiano, kMel, kOn};
    const auto notes = phraseMask(bounded(withoutHeldMelody(notesAllowed(ev, t, lastKey, progs), t)), l, t); // NO_OFF, R86, bounds, R105
    if (probe && probeDetail)
        out.info += "," + jSlot(l, notes);
    if (notes.empty())
        return out;
    const int32_t ni = nucleus(melBiased(l, t), notes, kTopP); // the melody pitch bias on the melody notes
    if (probe && probeDetail)
        out.info += ",\"pChosen\":" + jd(Softmax(l).p(l, ni));
    std::vector<int32_t> levels(kVelLevels);
    for (int32_t i = 0; i < kVelLevels; ++i)
        levels[static_cast<size_t>(i)] = i;
    const int32_t vl = nucleus(v, levels, 1.0) + 1; // the velocity head at the slot before NOTE / HARM, full distribution
    Event e;
    e.t = t;
    e.d = d;
    e.v = (vl - 1) * 8 + 4;
    if (R66H::isHarmToken(ni)) {
        // R100: the harmony, then the bass inside it, the shape inside it, the top
        const auto [prog, h] = R66H::idHarm(ni);
        if (prog == kOn) {
            // Joel, Dec 6 2026: an on-onset chord is only [TIME][DUR] + "a chord" here. At its key (t - 15 cs) the
            // top 8 branches are drawn from [TIME][DUR] (topkHarm, in decide), so they have the 15 cs to the onset;
            // a piano note keyed before it discards only these 3 calls, not the search
            e.kind = Kind::Chord;
            e.prog = kOn;
            e.h = h;
            out.e = e;
            out.atKey = true;
            return out;
        }
        if (! runModel(p2, {ni}, {vl}, p3, l, v))
            return out;
        const auto basses = bounded(R66H::allowedBass(ev, t, prog, h));
        const int32_t bi = nucleus(l, basses, kTopP);
        if (bi < 0)
            return out;
        const int32_t b = pitchOf(bi);
        if (! runModel(p3, {bi}, {0}, p4, l, v))
            return out;
        const auto shapesOk = R66H::allowedShapes(ev, t, b, h);
        const int32_t sni = nucleus(l, shapesOk, kTopP);
        if (sni < 0)
            return out;
        const auto sn = shapeNs()[static_cast<size_t>(sni - kBaseVocab)];
        if (! runModel(p4, {sni}, {0}, p5, l, v))
            return out;
        const auto tops = bounded(allowedTops(prog, b, sn.shape, sn.n, hasPartner(ev, t)));
        e.kind = Kind::Chord;
        e.prog = prog;
        e.p = b;
        e.h = h;
        e.shape = sn.shape;
        e.n = sn.n;
        e.top = tops.empty() ? b : pitchOf(nucleus(l, tops, kTopP));
        out.e = e;
        return out;
    }
    const int32_t prog = progOf(ni), p = pitchOf(ni);
    e.prog = prog;
    e.p = p;
    if (prog == kPiano) {
        e.kind = Kind::Piano;
        e.d = kPianoDur;
        e.v = 64;
        out.e = e;
        return out;
    }
    if (prog == kMel && d < R66H::kMelMin) { // R102: the length was drawn before "melody"; redrawn >= 8 cs
        std::vector<int32_t> longer;
        for (int32_t x = kDurOffset + R66H::kMelMin; x < kDurOffset + 1000; ++x)
            longer.push_back(x);
        d = nucleus(lDur, longer, kTopP) - kDurOffset;
        e.d = d;
        ++st.melMinRedrawn;
    }
    e.kind = prog == kMel ? Kind::Mel : Kind::Ped;
    out.e = e;
    return out;
}

auto HarmEngine::topkHarm(const Event &e) -> std::pair<std::vector<Event>, std::vector<double>> {
    // R100 topk_harm: the top 8 HARMONIES of the HARM slot (renormalized over the allowed harmony tokens), then one voicing
    // per harmony drawn inside it (bass, shape, top), batched over the harmonies: 4 model calls
    std::vector<Event> cands;
    std::vector<double> scores;
    const int32_t t = e.t;
    const int32_t ti = std::min(kMaxT, std::max(0, t - off));
    const auto ev = window(t);
    Kv p1;
    std::vector<float> l, v;
    if (! runModel(kv, {ti, kDurOffset + e.d}, {0, 0}, p1, l, v))
        return {};
    const auto harms = notesAllowed(ev, t, keyOf(e), {kOn}); // HARM ids (program 48)
    if (harms.empty())
        return {};
    const auto pm = maskedSoftmax(l, harms);
    std::vector<size_t> order(harms.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pm[a] > pm[b]; });
    struct Cand {
        int32_t id, h;
        double p;
        std::vector<int32_t> basses;
    };
    std::vector<Cand> cand;
    for (size_t r = 0; r < order.size() && r < static_cast<size_t>(kTopK); ++r) {
        if (pm[order[r]] <= 0)
            break;
        const int32_t id = harms[order[r]];
        const int32_t h = R66H::idHarm(id).second;
        auto bm = bounded(R66H::allowedBass(ev, t, kOn, h));
        if (! bm.empty())
            cand.push_back({id, h, pm[order[r]], std::move(bm)});
    }
    if (cand.empty())
        return {};
    const auto batch = [&](const std::vector<const Kv *> &pasts, const std::vector<int32_t> &tok, const std::vector<int64_t> &vel,
                           std::vector<Kv> *presents, std::vector<std::vector<float>> &logits) {
        std::vector<std::vector<int64_t>> ids, vels;
        for (size_t i = 0; i < tok.size(); ++i) {
            ids.push_back({tok[i]});
            vels.push_back({vel[i]});
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = model->runBranches(pasts, ids, vels, presents, logits);
        st.modelMs += msSince(t0);
        if (! ok)
            lastError = "R66 model (batched): " + model->lastError;
        return ok;
    };
    // call 2: each harmony token (with the chord's velocity level) -> its bass, drawn inside it
    std::vector<const Kv *> pasts(cand.size(), &p1);
    std::vector<int32_t> tok;
    std::vector<int64_t> vel;
    for (const auto &c: cand) {
        tok.push_back(c.id);
        vel.push_back(vlev(e.v));
    }
    std::vector<Kv> p2;
    std::vector<std::vector<float>> l2;
    if (! batch(pasts, tok, vel, &p2, l2))
        return {};
    std::vector<int32_t> bass(cand.size());
    for (size_t r = 0; r < cand.size(); ++r)
        bass[r] = nucleus(l2[r], cand[r].basses, kTopP);
    // call 3: the bass -> the shape, drawn inside the harmony
    std::vector<const Kv *> pasts3;
    for (auto &k: p2)
        pasts3.push_back(&k);
    std::vector<int64_t> zeros(cand.size(), 0);
    std::vector<Kv> p3;
    std::vector<std::vector<float>> l3;
    if (! batch(pasts3, bass, zeros, &p3, l3))
        return {};
    std::vector<int32_t> shp(cand.size(), -1);
    std::vector<size_t> rows;
    for (size_t r = 0; r < cand.size(); ++r) {
        const auto sm = R66H::allowedShapes(ev, t, pitchOf(bass[r]), cand[r].h);
        if (! sm.empty()) {
            shp[r] = nucleus(l3[r], sm, kTopP);
            rows.push_back(r);
        }
    }
    if (rows.empty())
        return {};
    // call 4: the shape -> the top note, drawn
    std::vector<const Kv *> pasts4;
    std::vector<int32_t> tok4;
    for (const size_t r: rows) {
        pasts4.push_back(&p3[r]);
        tok4.push_back(shp[r]);
    }
    std::vector<Kv> p4;
    std::vector<std::vector<float>> l4;
    if (! batch(pasts4, tok4, std::vector<int64_t>(rows.size(), 0), &p4, l4))
        return {};
    const bool partner = hasPartner(ev, t);
    std::vector<int32_t> topTok;
    for (size_t q = 0; q < rows.size(); ++q) {
        const size_t r = rows[q];
        const int32_t b = pitchOf(bass[r]);
        const auto sn = shapeNs()[static_cast<size_t>(shp[r] - kBaseVocab)];
        const auto tm = bounded(allowedTops(kOn, b, sn.shape, sn.n, partner));
        Event c = e;
        c.prog = kOn;
        c.p = b;
        c.h = cand[r].h;
        c.shape = sn.shape;
        c.n = sn.n;
        c.top = tm.empty() ? b : pitchOf(nucleus(l4[q], tm, kTopP));
        cands.push_back(c);
        scores.push_back(cand[r].p);
        topTok.push_back(noteId(kOn, c.top));
    }
    if (trace) {
        std::string cs = "CTX t=" + std::to_string(e.t) + " |";
        for (const int64_t id: ctx)
            if (all.count(id) != 0)
                cs += describe(all.at(id)) + "|";
        trace(cs);
    }
    lastTopMel = precomputeMelodies(e, cands, p4, topTok);
    return {cands, scores};
}

namespace {
auto softmaxMass(const std::vector<float> &l, const std::function<bool(int32_t)> &in) -> double {
    const float mx = *std::max_element(l.begin(), l.end());
    double z = 0, m = 0;
    for (size_t i = 0; i < l.size(); ++i) {
        const double x = std::exp(static_cast<double>(l[i] - mx));
        z += x;
        if (in(static_cast<int32_t>(i)))
            m += x;
    }
    return z > 0 ? m / z : 0.0;
}
auto describe(const Event &e) -> std::string {
    const char *k = e.kind == Kind::Piano ? "piano" : e.kind == Kind::Chord ? "chord" : e.kind == Kind::Mel ? "mel" : e.kind == Kind::Ped ? "ped" : "none";
    std::string s = std::to_string(e.t) + " " + k + " " + std::to_string(e.p);
    if (e.kind == Kind::Chord) {
        s += "/" + std::to_string(e.top) + " n" + std::to_string(e.n) + " [";
        for (const int32_t q: voicing(e))
            s += std::to_string(q) + " ";
        s += "]";
    }
    return s + " d" + std::to_string(e.d) + (e.mine ? " M" : "");
}
auto progOfId(int32_t id) -> int32_t { return id >= kNoteOffset && id < kNoteOffset + 128 * 64 ? (id - kNoteOffset) / 128 : -1; }
} // namespace

auto HarmEngine::precomputeMelodies(const Event &e, const std::vector<Event> &cands, const std::vector<Kv> &p4,
                                    const std::vector<int32_t> &topTok) -> std::vector<std::optional<Event>> {
    // Dec 6 2026: each candidate's branch is decoded on, batched, until it reaches a melody note at the chord's onset
    // or its next event is at a later onset: the melody depends on the chord, so each candidate gets its own, and the
    // matched one plays with its chord (no model call after the piano onset). Only the unfinished branches go on.
    std::vector<std::optional<Event>> mel(cands.size());
    if (cands.empty())
        return mel;
    const int32_t ti = std::min(kMaxT, std::max(0, e.t - off));
    const auto run = [&](const std::vector<const Kv *> &pasts, const std::vector<int64_t> &tok, const std::vector<int64_t> &vel,
                         std::vector<Kv> *presents, std::vector<std::vector<float>> &logits,
                         std::vector<std::vector<float>> *vl) {
        std::vector<std::vector<int64_t>> ids, vels;
        for (size_t i = 0; i < tok.size(); ++i) {
            ids.push_back({tok[i]});
            vels.push_back({vel[i]});
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = model->runBranches(pasts, ids, vels, presents, logits, vl);
        st.modelMs += msSince(t0);
        if (! ok)
            lastError = "R66 model (batched melody): " + model->lastError;
        return ok;
    };
    // call 5: each top note (its velocity level) -> the next TIME: this onset goes on, a later one ends the branch
    std::vector<const Kv *> pasts;
    std::vector<int64_t> tok, vel;
    for (size_t r = 0; r < cands.size(); ++r) {
        pasts.push_back(&p4[r]);
        tok.push_back(topTok[r]);
        vel.push_back(vlev(cands[r].v));
    }
    std::vector<Kv> p5;
    std::vector<std::vector<float>> l5;
    if (! run(pasts, tok, vel, &p5, l5, nullptr))
        return mel;
    std::vector<int32_t> times;
    for (int32_t x = ti; x <= kMaxT; ++x)
        times.push_back(x);
    std::vector<size_t> on;
    std::vector<double> pSame(cands.size(), 0.0);
    for (size_t r = 0; r < cands.size(); ++r) {
        if (trace)
            pSame[r] = softmaxMass(l5[r], [&](int32_t i) { return i == ti; });
        if (nucleus(l5[r], times, kTopP) == ti) {
            on.push_back(r);
        } else {
            ++st.melPreNone;
            if (trace)
                trace("PRE t=" + std::to_string(e.t) + " cand=" + std::to_string(r) + " bass=" + std::to_string(cands[r].p)
                      + " top=" + std::to_string(cands[r].top) + " pSameOnset=" + std::to_string(pSame[r]) + " -> next is a later onset");
        }
    }
    if (on.empty())
        return mel;
    // call 6: TIME (this onset) -> the duration
    pasts.clear();
    tok.clear();
    for (const size_t r: on) {
        pasts.push_back(&p5[r]);
        tok.push_back(ti);
    }
    std::vector<Kv> p6;
    std::vector<std::vector<float>> l6;
    if (! run(pasts, tok, std::vector<int64_t>(on.size(), 0), &p6, l6, nullptr))
        return mel;
    std::vector<int32_t> durs, longer;
    for (int32_t d = kDurOffset + kContextMinCs; d < kDurOffset + 1000; ++d) {
        durs.push_back(d);
        if (d >= kDurOffset + R66H::kMelMin)
            longer.push_back(d);
    }
    std::vector<int32_t> dur(on.size());
    for (size_t q = 0; q < on.size(); ++q)
        dur[q] = nucleus(l6[q], durs, kTopP);
    // call 7: the duration -> the note (and its velocity head): a melody note with the model's own probability of one
    pasts.clear();
    tok.clear();
    for (size_t q = 0; q < on.size(); ++q) {
        pasts.push_back(&p6[q]);
        tok.push_back(dur[q]);
    }
    std::vector<std::vector<float>> l7, v7;
    if (! run(pasts, tok, std::vector<int64_t>(on.size(), 0), nullptr, l7, &v7))
        return mel;
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<int32_t> levels(kVelLevels);
    for (int32_t i = 0; i < kVelLevels; ++i)
        levels[static_cast<size_t>(i)] = i;
    for (size_t q = 0; q < on.size(); ++q) {
        const size_t r = on[q];
        Events ev = window(e.t);
        ev.push_back(&cands[r]); // the melody sounds with its own chord
        const auto preGate = bounded(notesAllowed(ev, e.t, e.t - kLead, {kMel}));
        const auto notes = phraseMask(preGate, l7[q], e.t);
        std::string why;
        if (trace && notes.empty()) {
            bool hold = false, sounding = false;
            for (const int32_t x: melHold)
                hold = hold || std::abs(e.t - x) <= kOnsetTol;
            for (const auto *x: ev)
                if (x->kind == Kind::Mel && x->t <= e.t && e.t < x->t + x->d - 5)
                    sounding = true;
            why = ! preGate.empty() ? "phrase gate (R105: a new phrase needs p(melody) >= 0.5)"
                  : hold            ? "melody hold (R86)"
                  : sounding        ? "a melody still sounds"
                                    : "register / semitone rules";
        }
        std::string tl;
        if (trace) {
            const auto &l = l7[q];
            const auto isAllowed = [&](int32_t i) { return std::find(notes.begin(), notes.end(), i) != notes.end(); };
            const double mA = softmaxMass(l, isAllowed);
            const double mM = softmaxMass(l, [&](int32_t i) { return progOfId(i) == kMel && ! isAllowed(i); });
            const double mP = softmaxMass(l, [&](int32_t i) { return progOfId(i) == kPiano; });
            const double mC = softmaxMass(l, [&](int32_t i) { return progOfId(i) == kOn; });
            const double mO = 1.0 - mA - mM - mP - mC;
            tl = "PRE t=" + std::to_string(e.t) + " cand=" + std::to_string(r) + " bass=" + std::to_string(cands[r].p)
                 + " top=" + std::to_string(cands[r].top) + " pSameOnset=" + std::to_string(pSame[r])
                 + " next: melOK=" + std::to_string(mA) + " melMasked=" + std::to_string(mM) + " piano=" + std::to_string(mP)
                 + " chord=" + std::to_string(mC) + " other=" + std::to_string(mO);
        }
        if (notes.empty()) {
            ++st.melPreNone;
            if (trace)
                trace(tl + " -> no melody note allowed: " + why);
            continue;
        }
        const auto &l = l7[q];
        const float mx = *std::max_element(l.begin(), l.end());
        double z = 0, pm = 0;
        for (const float x: l)
            z += std::exp(static_cast<double>(x - mx));
        for (const int32_t id: notes)
            pm += std::exp(static_cast<double>(l[static_cast<size_t>(id)] - mx));
        if (unit(rng) >= pm / z) { // the model's next note here is not a melody note (a piano guess, another chord)
            ++st.melPreNone;
            if (trace)
                trace(tl + " -> no melody (drawn)");
            continue;
        }
        Event m;
        m.kind = Kind::Mel;
        m.t = e.t;
        m.prog = kMel;
        m.p = pitchOf(nucleus(melBiased(l, e.t), notes, kTopP)); // the melody pitch bias
        int32_t d = dur[q];
        if (d - kDurOffset < R66H::kMelMin) { // R102: redrawn from the same length distribution, >= 8 cs
            d = nucleus(l6[q], longer, kTopP);
            ++st.melMinRedrawn;
        }
        m.d = d - kDurOffset;
        const int32_t vl = q < v7.size() && ! v7[q].empty() ? nucleus(v7[q], levels, 1.0) + 1 : vlev(cands[r].v);
        m.v = (vl - 1) * 8 + 4;
        mel[r] = m;
        if (trace)
            trace(tl + " -> melody " + std::to_string(m.p));
    }
    return mel;
}

auto HarmEngine::emit(const Event &e, Out &out) -> void {
    if (e.kind == Kind::Chord) {
        std::set<int32_t> seen;
        const auto ps = voicing(e);
        for (const int32_t q: ps)
            if ((q >= pitchLo && q <= pitchHi) && seen.insert(q).second) // a voiced note outside the bounds is dropped (as v1.4)
                out.notes.push_back({e.id, e.kind, e.t, e.d, q, e.v, e.fb, static_cast<int32_t>(ps.size())});
    } else if (e.kind == Kind::Mel || e.kind == Kind::Ped) {
        out.notes.push_back({e.id, e.kind, e.t, e.d, e.p, e.v, false, 1});
    }
}

auto HarmEngine::decide(Out &out) -> void {
    if (! pending.has_value())
        return;
    if (! pending->e.has_value()) { // nothing allowed at the drawn time: the clock moves on 1 cs
        probeProposal(*pending, "nothing allowed at the drawn time");
        lastKey += 1;
        pending.reset();
        return;
    }
    if (pending->contOf >= 0) {
        decideContinuation(out);
        return;
    }
    const Event e = *pending->e;
    if (e.kind == Kind::Piano) {
        // the model expected the piano at e.t and nothing came by then: the clock moves to e.t
        probeProposal(*pending, "piano expected, none came: clock moves on");
        ++st.clockAdvances;
        lastKey = e.t > lastKey ? e.t : lastKey + 1;
        pending.reset();
        return;
    }
    if (e.kind == Kind::Chord && e.prog == kOn && pending->atKey) {
        // Joel, Dec 6 2026: at the key, the top 8 branches from [TIME][DUR] (harmony, bass, shape, top, then each
        // branch on to a melody note at its onset or the next onset). Nothing goes into the context: the stream waits
        // at the branch point until the match (the chosen branch goes in) or the drop; nothing is proposed meanwhile
        const auto t0 = std::chrono::steady_clock::now();
        const double m0 = st.modelMs;
        auto [top8, scores] = topkHarm(e);
        pending->searchMs = msSince(t0);
        st.topkMs += pending->searchMs;
        st.topkModelMs += st.modelMs - m0;
        ++st.topkCalls;
        pending->top = std::move(top8);
        pending->topP = std::move(scores);
        pending->topMel = std::move(lastTopMel);
        pending->topMel.resize(pending->top.size());
        lastKey = keyOf(e);
        if (pending->top.empty()) {
            probeProposal(*pending, "no branch allowed");
            ++st.dropNoCandidate;
            pending.reset();
            return;
        }
        probeProposal(*pending, "held: waits for the piano onset");
        ++st.held;
        Event h = e;
        h.id = 0; // not in the context (ids start at 1)
        held.push_back({h, keyOf(e), pending->top, pending->topP, pending->topMel});
        pending.reset();
        return;
    }
    if (e.kind == Kind::Mel) {
        // R86: a melody at a held chord's onset is not kept; it is drawn again once the chord is matched
        bool deferred = false;
        for (auto &h: held)
            if (std::abs(e.t - h.e.t) <= kOnsetTol) {
                h.melWanted = true;
                melHold.push_back(h.e.t);
                deferred = true;
            }
        if (deferred) {
            probeProposal(*pending, "melody deferred: drawn again after the held chord's match");
            ++st.melDeferred;
            pending.reset();
            return;
        }
    }
    if (e.kind == Kind::Ped) {
        // R94: a pedal at a held chord's onset waits for the match; drawn there only if a chord plays
        bool deferred = false;
        for (auto &h: held)
            if (std::abs(e.t - h.e.t) <= kOnsetTol) {
                h.pedWanted = true;
                pedHold.push_back(h.e.t);
                deferred = true;
            }
        if (deferred) {
            probeProposal(*pending, "pedal deferred to the match");
            ++st.pedDeferred;
            pending.reset();
            return;
        }
    }
    std::optional<MelCut> melCut;
    if ((e.kind == Kind::Mel || e.kind == Kind::Ped || e.kind == Kind::Chord) && ! (e.kind == Kind::Chord && e.prog == kOn)) {
        melCut = cutForMelody(e); // a melody note while another sounds: that one ends here (checked with the cut)
        // the final guard: never add an invariant violation (held on-onset chords are checked when they sound)
        if (R66H::addsViolation(orchestra(true), e)) {
            undoMelCut(melCut);
            probeProposal(*pending, "refused: adds an invariant violation");
            ++st.guard;
            if (++refused >= kMaxGuard) {
                lastKey += 1;
                refused = 0;
            }
            pending.reset();
            return;
        }
    }
    refused = 0;
    commitMelCut(melCut, out);
    if (e.kind == Kind::Mel && ! melCut.has_value())
        legatoExtend(e, out); // R104 (before the clock moves: the previous note must still sound)
    Event in = e;
    in.mine = true;
    const int64_t id = addEvent(in, true);
    lastKey = keyOf(e);
    probeProposal(*pending, e.kind == Kind::Chord && e.prog == kOn ? "held: waits for the piano onset"
                            : e.kind == Kind::None                 ? "no-chord marker"
                                                                   : "played");
    if (e.kind == Kind::Chord && e.prog == kOn) {
        ++st.held;
        held.push_back({all.at(id), keyOf(e), pending->top, pending->topP, pending->topMel});
    } else {
        emit(all.at(id), out);
    }
    pending.reset();
}

auto HarmEngine::probeProposal(const Proposal &p, const char *outcome) -> void {
    if (! probe)
        return;
    std::string s = "{\"ev\":\"proposal\",\"now\":" + std::to_string(probeNow) + ",\"outcome\":\"" + outcome + "\"";
    if (p.e.has_value())
        s += "," + jEvent(*p.e);
    if (! p.info.empty())
        s += "," + p.info;
    if (p.contOf >= 0)
        s += ",\"continuation\":true";
    if (! p.top.empty()) {
        s += ",\"cands\":[";
        for (size_t r = 0; r < p.top.size(); ++r) {
            s += std::string(r ? "," : "") + "{\"p\":" + jd(r < p.topP.size() ? p.topP[r] : 0.0) + "," + jEvent(p.top[r]);
            if (r < p.topMel.size() && p.topMel[r].has_value())
                s += ",\"mel\":" + std::to_string(p.topMel[r]->p);
            s += "}";
        }
        s += "]";
    }
    s += ",\"madeAt\":" + std::to_string(p.madeAt) + ",\"tookMs\":" + jd(p.tookMs);
    if (p.atKey)
        s += ",\"searchMs\":" + jd(p.searchMs);
    if (p.e.has_value())
        s += ",\"key\":" + std::to_string(keyOf(*p.e));
    if (probePianoT >= 0)
        s += ",\"pianoT\":" + std::to_string(probePianoT);
    probe(s + "}");
}

auto HarmEngine::step(int32_t nowCs) -> Out {
    Out out;
    probeNow = nowCs;
    resolving = true;
    flushMirrored(nowCs, true);
    takeInput(nowCs, out);
    // a matched chord (decided by its group, no model call) goes out now; the context sync and the next proposal
    // come in the next step (Dec 6 2026: they ran first, 4-36 ms before the chord left)
    if (! out.notes.empty())
        return out;
    if (! syncContext(nowCs))
        return out;
    if (pedAfterAt.has_value()) { // R94: the matched chord is in the context now; its pedal first (r66_replay's order)
        const int32_t tp = *pedAfterAt;
        pedAfterAt.reset();
        if (drawAfter(tp, kPed, out))
            ++st.pedAfter;
        else
            ++st.pedAfterNone;
        if (! syncContext(nowCs))
            return out;
    }
    if (melAfterAt.has_value()) { // R86: then the melody
        const int32_t tp = *melAfterAt;
        melAfterAt.reset();
        if (drawAfter(tp, kMel, out))
            ++st.melAfter;
        else
            ++st.melAfterNone;
        if (! syncContext(nowCs))
            return out;
    }
    if (openGroup.has_value()) // the group's held chords are resolved before anything else is drawn
        return out;
    // Joel, Dec 6 2026: while a chord is held the stream waits at its branch point: nothing is proposed (piano notes
    // keyed after it go into the context after it, and do not touch its branches). 1 s past its time with no
    // matching onset it is dropped, and proposing resumes
    for (auto it = held.begin(); it != held.end();) {
        if (nowCs > it->e.t + 100) {
            if (probe)
                probe("{\"ev\":\"expired\",\"now\":" + std::to_string(nowCs) + ",\"heldT\":" + std::to_string(it->e.t) + "}");
            ++st.dropNoOnset;
            unhold(it->e.t);
            it = held.erase(it);
        } else {
            ++it;
        }
    }
    if (! held.empty())
        return out;
    if (pending.has_value() && pending->e.has_value() && nowCs < keyOf(*pending->e))
        return out; // decided at its key
    if (! pending.has_value() && ! tryContinuation()) { // R106 first, as r66_replay's loop
        const auto t0 = std::chrono::steady_clock::now();
        pending = propose(nowCs);
        pending->madeAt = nowCs; // probe: when it was computed and how long that took
        pending->tookMs = msSince(t0);
    }
    if (pending.has_value() && pending->e.has_value() && nowCs < keyOf(*pending->e))
        return out;
    decide(out);
    syncContext(nowCs);
    return out;
}

auto HarmEngine::absorb(int32_t nowCs, bool syncModel) -> Out {
    Out out;
    probeNow = nowCs;
    resolving = false;
    flushMirrored(nowCs, false);
    takeInput(nowCs, out);
    if (syncModel)
        syncContext(nowCs);
    return out;
}

auto HarmEngine::interrupt() -> void {
    pending.reset();
    for (const auto &h: held)
        removeEvent(h.e.id);
    held.clear();
    melHold.clear();
    melAfterAt.reset();
    pedHold.clear();
    pedAfterAt.reset();
}

auto HarmEngine::dropGeneratedFrom(int32_t cutCs) -> void {
    interrupt();
    std::vector<int64_t> gone;
    int32_t lastPiano = INT32_MIN;
    for (const auto &[id, e]: all) {
        if (e.kind != Kind::Piano && e.t >= cutCs)
            gone.push_back(id);
        if (e.kind == Kind::Piano)
            lastPiano = std::max(lastPiano, e.t);
    }
    for (const auto id: gone)
        removeEvent(id);
    mirrored.erase(std::remove_if(mirrored.begin(), mirrored.end(), [&](const MirrorNote &n) { return n.on >= cutCs; }),
                   mirrored.end());
    lastKey = std::max(std::min(lastKey, cutCs), lastPiano);
}

auto HarmEngine::eventOfExternal(int32_t externalId) const -> int64_t {
    if (externalId < 0)
        return -1;
    for (const auto &[id, e]: all)
        if (std::find(e.ext.begin(), e.ext.end(), externalId) != e.ext.end())
            return id;
    return -1;
}

auto HarmEngine::externalsOf(int64_t eventId) const -> std::vector<int32_t> {
    const auto it = all.find(eventId);
    return it == all.end() ? std::vector<int32_t>{} : it->second.ext;
}

auto HarmEngine::shortenEventTo(int64_t eventId, int32_t endCs) -> bool {
    // as resolveGroup's cut: the duration changes in place and syncContext re-runs from the changed token
    for (const auto &h: held)
        if (h.e.id == eventId)
            return false; // not sent yet
    Event *e = find(eventId);
    if (e == nullptr || e->kind == Kind::Piano)
        return false;
    const int32_t d = std::clamp(endCs - e->t, 1, 999);
    if (d >= e->d)
        return false;
    e->d = d;
    return true;
}

} // namespace R66
