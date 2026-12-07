#include "VirtualOrch/reduction/R66Engine.h"

#include <chrono>
#include <cmath>
#include <set>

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

} // namespace

auto Model::runBranches(const std::vector<const Kv *> &pasts, const std::vector<std::vector<int64_t>> &ids,
                        const std::vector<std::vector<int64_t>> &vels, std::vector<Kv> *presents,
                        std::vector<std::vector<float>> &logits, std::vector<std::vector<float>> *velLogits) -> bool {
    logits.assign(pasts.size(), {});
    if (presents != nullptr)
        presents->assign(pasts.size(), {});
    if (velLogits != nullptr)
        velLogits->assign(pasts.size(), {});
    for (size_t i = 0; i < pasts.size(); ++i) {
        Kv present;
        std::vector<float> vel;
        if (! run(*pasts[i], ids[i], vels[i], present, logits[i], vel))
            return false;
        if (presents != nullptr)
            (*presents)[i] = std::move(present);
        if (velLogits != nullptr)
            (*velLogits)[i] = std::move(vel);
    }
    return true;
}

auto Model::cut(Kv &kv, int32_t rows) -> void { cutRows(kv, *this, rows); }

auto cutRows(Kv &kv, const Model &m, int32_t rows) -> void {
    if (rows >= kv.rows)
        return;
    rows = std::max(0, rows);
    const auto blocks = static_cast<size_t>(m.layers()) * static_cast<size_t>(m.heads());
    const auto d = static_cast<size_t>(m.headDim());
    if (! kv.key.empty() && kv.key.size() == blocks * static_cast<size_t>(kv.rows) * d) {
        for (auto *buf: {&kv.key, &kv.value}) {
            std::vector<float> out(blocks * static_cast<size_t>(rows) * d);
            for (size_t b = 0; b < blocks; ++b)
                std::copy_n(buf->data() + b * static_cast<size_t>(kv.rows) * d, static_cast<size_t>(rows) * d,
                            out.data() + b * static_cast<size_t>(rows) * d);
            *buf = std::move(out);
        }
    }
    kv.rows = rows;
}

// ------------------------------------------------------------------ context

auto Engine::reset(int32_t nowCs) -> void {
    all.clear();
    ctx.clear();
    off = nowCs - 50;
    lastKey = nowCs;
    refused = 0;
    piano.clear();
    pianoQueue.clear();
    openGroup.reset();
    held.clear();
    melHold.clear();
    melAfterAt.reset();
    pending.reset();
    mirrored.clear();
    groupTimes.clear();
    kv = {};
    fedIds.clear();
    fedVels.clear();
    lastLogits.clear();
    lastVel.clear();
    st = {};
    lastError.clear();
}

auto Engine::addEvent(Event e, bool inContext) -> int64_t {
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

auto Engine::find(int64_t id) -> Event * {
    const auto it = all.find(id);
    return it == all.end() ? nullptr : &it->second;
}

auto Engine::removeEvent(int64_t id) -> void {
    all.erase(id);
    ctx.erase(std::remove(ctx.begin(), ctx.end(), id), ctx.end());
}

auto Engine::orchestra(bool excludeHeld) const -> Events {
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

auto Engine::window(int32_t t) const -> Events {
    // Every rule looks at most ~1 s back (a group / pedal / melody sounding, a melody leap within 1 s): older events
    // add the same count with and without a candidate.
    Events out;
    for (const auto &[id, e]: all)
        if (e.t + std::max(0, e.d) >= t - 300 || e.t >= t - 300)
            out.push_back(&e);
    return out;
}

auto Engine::contextEvents() const -> std::vector<Event> {
    std::vector<Event> out;
    for (const auto id: ctx)
        out.push_back(all.at(id));
    return out;
}

auto Engine::desiredTokens(std::vector<int64_t> &ids, std::vector<int64_t> &vels) const -> void {
    ids.assign(1, kAutoregress);
    vels.assign(1, 0);
    for (const auto id: ctx)
        appendTokens(all.at(id), off, ids, vels);
}

auto Engine::runModel(const Kv &past, const std::vector<int64_t> &ids, const std::vector<int64_t> &vels, Kv &present,
                      std::vector<float> &logits, std::vector<float> &velLogits) -> bool {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = model->run(past, ids, vels, present, logits, velLogits);
    st.modelMs += msSince(t0);
    if (! ok)
        lastError = "R66 model: " + model->lastError;
    return ok;
}

auto Engine::syncContext(int32_t nowCs) -> bool {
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

auto Engine::noteOn(int32_t onsetCs, int32_t pitch, int32_t velocity) -> void {
    Event e;
    e.kind = Kind::Piano;
    e.t = onsetCs;
    e.d = kPianoDur;
    e.prog = kPiano;
    e.p = std::clamp(pitch, 21, 108);
    e.v = snapVel(velocity); // the 8 grid (piano velocities in model 2's context)
    pianoQueue.push_back(e);
    piano.push_back({onsetCs, INT32_MAX, e.p});
}

auto Engine::noteOff(int32_t onsetCs, int32_t pitch, int32_t durationCs) -> void {
    for (auto &p: piano)
        if (p.on == onsetCs && p.pitch == std::clamp(pitch, 21, 108) && p.off == INT32_MAX) {
            p.off = onsetCs + std::max(1, durationCs);
            break;
        }
}

auto Engine::mirror(int32_t onsetCs, int32_t durationCs, int32_t pitch, int32_t velocity, bool melody, int32_t externalId) -> void {
    mirrored.push_back({onsetCs, durationCs, std::clamp(pitch, 21, 108), snapVel(velocity), melody, externalId}); // the 8 grid
}

auto Engine::flushMirrored(int32_t nowCs, bool everything) -> void {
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

auto Engine::takeInput(int32_t nowCs, Out &out) -> void {
    std::stable_sort(pianoQueue.begin(), pianoQueue.end(), [](const Event &a, const Event &b) { return a.t < b.t; });
    for (const auto &p: pianoQueue) {
        if (openGroup.has_value() && p.t - openGroup->t > kOnsetTol) {
            resolveGroup(*openGroup, out);
            openGroup.reset();
        }
        pianoArrived(p, out);
    }
    pianoQueue.clear();
    // a group is complete 5 cs after its first note; 5 cs more for input that arrives late
    if (openGroup.has_value() && nowCs >= openGroup->t + 2 * kOnsetTol) {
        resolveGroup(*openGroup, out);
        openGroup.reset();
    }
}

auto Engine::pianoArrived(const Event &p, Out & /*out*/) -> void {
    // the real piano note: a proposal decided after it is discarded
    if (pending.has_value() && pending->e.has_value() && keyOf(p) <= keyOf(*pending->e)) {
        ++st.rejects;
        pending.reset();
    } else if (pending.has_value() && ! pending->e.has_value()) {
        pending.reset();
    }
    addEvent(p, true);
    lastKey = std::max(lastKey, p.t);
    if (openGroup.has_value())
        openGroup->pitches.push_back(p.p);
    else
        openGroup = Group{p.t, {p.p}};
}

// ------------------------------------------------------------------ piano onset groups

auto Engine::resolveGroup(const Group &g, Out &out) -> void {
    const int32_t tp = g.t;
    groupTimes.push_back(tp);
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
    // R80 + R90: x + every group sounding fits the struck piano (pianoFit) at the onset and after each other group ends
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
            if (! pianoFit(static_cast<Pcs>(chordPcs(x) | sp), pcs))
                return false;
        }
        return true;
    };
    const auto badAt = [&](const Event &x) {
        Event at = x;
        at.t = tp;
        at.prog = kOn;
        return addsViolation(orchestra(true), at);
    };
    for (auto it = held.begin(); it != held.end();) {
        if (it->genKey + 10 > tp) {
            ++it;
            continue;
        }
        const Held h = *it;
        it = held.erase(it);
        removeEvent(h.e.id); // out before the checks: its copy at the old time would hide a violation
        const Event *chosen = nullptr;
        for (size_t r = 0; r < h.top.size(); ++r)
            if (fits(h.top[r]) && ! badAt(h.top[r])) {
                chosen = &h.top[r];
                st.topkRank.push_back(static_cast<int>(r) + 1);
                break;
            }
        Event dbl;
        if (chosen == nullptr) {
            ++st.dropNoCandidate;
            // DOUBLE: the piano's lowest struck note, doubled (one per onset)
            dbl.kind = Kind::Chord;
            dbl.t = tp;
            dbl.d = h.e.d;
            dbl.prog = kOn;
            dbl.p = dbl.top = lowest;
            dbl.shape = 0;
            dbl.n = 1;
            dbl.v = h.e.v;
            dbl.fb = true;
            bool already = false;
            for (const auto &[id, x]: all)
                already = already || (x.fb && x.t == tp);
            if (already || lowest < pitchLo || lowest > pitchHi || ! fits(dbl) || badAt(dbl)) { // + preset bounds
                ++st.doubleRefused;
            } else {
                chosen = &dbl;
                ++st.doubled;
            }
        }
        if (chosen != nullptr) {
            Event ce = *chosen;
            ce.t = tp;
            ce.prog = kOn;
            ce.mine = true;
            const int64_t id = addEvent(ce, true);
            emit(all.at(id), out);
            if (! ce.fb)
                ++st.soundedHeld;
        }
        if (h.melWanted) {
            melAfterAt = tp;
            unhold(h.e.t);
        }
    }
    // MELSEMI: a melody note within 5 cs of a group starting here that is a semitone from anything sounding
    bool groupHere = false;
    for (const auto &[id, x]: all)
        groupHere = groupHere || (x.kind == Kind::Chord && x.t == tp);
    if (groupHere) {
        Pcs avoid = static_cast<Pcs>(sndPcs() | pcs);
        for (const auto &k: piano)
            if (k.on < tp - 5 && k.off > tp)
                avoid = static_cast<Pcs>(avoid | pcBit(k.pitch));
        for (const auto &[id, x]: all)
            if (x.kind == Kind::Ped && x.t <= tp && tp < x.t + x.d)
                avoid = static_cast<Pcs>(avoid | pcBit(x.p));
        std::vector<int64_t> mel;
        for (const auto &[id, x]: all)
            if (x.kind == Kind::Mel && std::abs(x.t - tp) <= 5)
                mel.push_back(id);
        for (const auto id: mel) {
            auto &x = all.at(id);
            if ((static_cast<Pcs>(pcBit(x.p + 1) | pcBit(x.p - 1)) & avoid) == 0)
                continue;
            if (x.t >= tp) {
                out.updates.push_back({id, x.t, 0, x.ext});
                removeEvent(id);
                ++st.melSemiDrop;
            } else {
                cut(x, std::max(1, tp - x.t));
                ++st.melSemiCut;
            }
        }
    }
    // held chords with no onset 1 s after their own time (r66_replay: checked at every piano note)
    int32_t lastNote = tp;
    for (const auto &k: piano)
        if (k.on >= tp && k.on <= tp + kOnsetTol)
            lastNote = std::max(lastNote, k.on);
    for (auto it = held.begin(); it != held.end();) {
        if (lastNote > it->e.t + 100) {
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

auto Engine::nucleus(const std::vector<float> &logits, const std::vector<int32_t> &allowed, double topp) -> int32_t {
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

auto Engine::bounded(std::vector<int32_t> noteIds) const -> std::vector<int32_t> {
    if (pitchLo <= 21 && pitchHi >= 108)
        return noteIds;
    noteIds.erase(std::remove_if(noteIds.begin(), noteIds.end(),
                                 [&](int32_t id) {
                                     const int32_t p = pitchOf(id);
                                     return progOf(id) != kPiano && (p < pitchLo || p > pitchHi);
                                 }),
                  noteIds.end());
    return noteIds;
}

auto Engine::unhold(int32_t t) -> void {
    const auto it = std::find(melHold.begin(), melHold.end(), t);
    if (it != melHold.end())
        melHold.erase(it);
}

auto Engine::withoutHeldMelody(std::vector<int32_t> notes, int32_t t) const -> std::vector<int32_t> {
    // R86 MEL_HOLD: no melody within 5 cs of a held chord whose melody waits for the match
    bool hold = false;
    for (const int32_t x: melHold)
        hold = hold || std::abs(t - x) <= kOnsetTol;
    if (hold)
        notes.erase(std::remove_if(notes.begin(), notes.end(), [](int32_t id) { return progOf(id) == kMel; }), notes.end());
    return notes;
}

auto Engine::drawMelodyAfter(int32_t tp, Out &out) -> void {
    // R86 (r66_replay sample_event(force_t=tp, force_prog=40)): TIME fixed at the onset, duration drawn (no marker),
    // the note masked to melody only; kept if it adds no invariant violation
    const int32_t ti = tp - off;
    if (ti < 0 || ti > kMaxT) {
        ++st.melAfterNone;
        return;
    }
    const auto ev = window(tp);
    Kv p1, p2;
    std::vector<float> l, v;
    if (! runModel(kv, {ti}, {0}, p1, l, v))
        return;
    std::vector<int32_t> durs;
    for (int32_t d = kDurOffset + 1; d < kDurOffset + 1000; ++d)
        durs.push_back(d);
    const int32_t si = nucleus(l, durs, kTopP);
    if (! runModel(p1, {si}, {0}, p2, l, v))
        return;
    const auto notes = bounded(withoutHeldMelody(allowedNotes(ev, tp, tp - kLead, {kMel}), tp));
    if (notes.empty()) {
        ++st.melAfterNone;
        return;
    }
    const int32_t ni = nucleus(l, notes, kTopP);
    std::vector<int32_t> levels(kVelLevels);
    for (int32_t i = 0; i < kVelLevels; ++i)
        levels[static_cast<size_t>(i)] = i;
    const int32_t vl = nucleus(v, levels, 1.0) + 1;
    Event e;
    e.kind = Kind::Mel;
    e.t = tp;
    e.d = si - kDurOffset;
    e.prog = kMel;
    e.p = pitchOf(ni);
    e.v = (vl - 1) * 8 + 4;
    if (addsViolation(orchestra(true), e)) {
        ++st.melAfterNone;
        return;
    }
    e.mine = true;
    const int64_t id = addEvent(e, true);
    emit(all.at(id), out);
    ++st.melAfter;
}

auto Engine::propose(int32_t nowCs) -> Proposal {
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
    Kv p1, p2, p3, p4;
    std::vector<float> l, v;
    if (! runModel(kv, {ti}, {0}, p1, l, v))
        return out;
    std::vector<int32_t> durs;
    for (int32_t d = kDurOffset + 1; d < kDurOffset + 1000; ++d)
        durs.push_back(d);
    bool markerOk = t - kLead >= lastKey;
    for (const auto *e: ev)
        markerOk = markerOk && ! ((e->kind == Kind::None || e->kind == Kind::Chord) && std::abs(e->t - t) <= kOnsetTol);
    if (markerOk)
        durs.push_back(noChord()); // one marker per onset, never next to a chord
    const int32_t si = nucleus(l, durs, kTopP);
    if (si == noChord()) {
        Event e;
        e.kind = Kind::None;
        e.t = t;
        e.prog = kOn;
        e.v = 0;
        out.e = e;
        return out;
    }
    const int32_t d = si - kDurOffset;
    if (! runModel(p1, {si}, {0}, p2, l, v))
        return out;
    const auto notes = bounded(withoutHeldMelody(allowedNotes(ev, t, lastKey, {kPiano, kMel, kPed, kOn}), t)); // NO_OFF, R86, preset bounds
    if (notes.empty())
        return out;
    const int32_t ni = nucleus(l, notes, kTopP);
    std::vector<int32_t> levels(kVelLevels);
    for (int32_t i = 0; i < kVelLevels; ++i)
        levels[static_cast<size_t>(i)] = i;
    const int32_t vl = nucleus(v, levels, 1.0) + 1; // the velocity head at the slot before NOTE, full distribution
    const int32_t prog = progOf(ni), p = pitchOf(ni);
    Event e;
    e.t = t;
    e.d = d;
    e.prog = prog;
    e.p = p;
    if (prog == kPiano) {
        e.kind = Kind::Piano;
        e.d = kPianoDur;
        e.v = 64;
        out.e = e;
        return out;
    }
    e.v = (vl - 1) * 8 + 4;
    if (prog == kMel || prog == kPed) {
        e.kind = prog == kMel ? Kind::Mel : Kind::Ped;
        out.e = e;
        return out;
    }
    if (! runModel(p2, {ni, ti}, {vl, 0}, p3, l, v))
        return out;
    const auto shapesOk = allowedShapes(ev, t, p);
    const int32_t sni = nucleus(l, shapesOk, kTopP);
    if (sni < 0)
        return out;
    const auto sn = shapeNs()[static_cast<size_t>(sni - kBaseVocab)];
    if (! runModel(p3, {sni}, {0}, p4, l, v))
        return out;
    const auto tops = bounded(allowedTops(prog, p, sn.shape, sn.n, hasPartner(ev, t)));
    const int32_t top = tops.empty() ? p : pitchOf(nucleus(l, tops, kTopP));
    e.kind = Kind::Chord;
    e.shape = sn.shape;
    e.n = sn.n;
    e.top = top;
    out.e = e;
    if (prog == kOn) {
        const auto t0 = std::chrono::steady_clock::now();
        auto [top8, scores] = topkPairs(e);
        st.topkMs += msSince(t0);
        out.top = std::move(top8);
        out.topP = std::move(scores);
    }
    return out;
}

auto Engine::topkPairs(const Event &e) -> std::pair<std::vector<Event>, std::vector<double>> {
    // R84: 1 pass to the bass slot -> the top 8 basses; 1 pass per bass -> SHAPE_N; the top 8 (bass, shape) pairs by
    // p(bass) x p(shape | bass) under the masks; 1 pass per pair -> the top note DRAWN (nucleus 0.95 after the masks)
    std::vector<Event> cands;
    std::vector<double> scores;
    const int32_t t = e.t;
    const int32_t ti = std::min(kMaxT, std::max(0, t - off));
    const auto ev = window(t);
    Kv p1;
    std::vector<float> l, v;
    if (! runModel(kv, {ti, kDurOffset + e.d}, {0, 0}, p1, l, v))
        return {};
    const auto notes = bounded(allowedNotes(ev, t, keyOf(e), {kOn}));
    if (notes.empty())
        return {};
    const auto pm = maskedSoftmax(l, notes);
    std::vector<size_t> order(notes.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pm[a] > pm[b]; });
    std::vector<size_t> basses;
    for (size_t r = 0; r < order.size() && basses.size() < static_cast<size_t>(kTopK); ++r)
        if (pm[order[r]] > 0)
            basses.push_back(order[r]);
    if (basses.empty())
        return {};
    std::vector<const Kv *> pasts(basses.size(), &p1);
    std::vector<std::vector<int64_t>> ids, vels;
    for (const size_t b: basses) {
        ids.push_back({notes[b], ti});
        vels.push_back({vlev(e.v), 0});
    }
    std::vector<Kv> p2;
    std::vector<std::vector<float>> l2;
    const auto t0 = std::chrono::steady_clock::now();
    if (! model->runBranches(pasts, ids, vels, &p2, l2)) {
        lastError = "R66 model (batched): " + model->lastError;
        return {};
    }
    st.modelMs += msSince(t0);
    struct Pair {
        double score;
        size_t bass; // index into basses
        int32_t sn;
    };
    std::vector<Pair> pairs;
    for (size_t i = 0; i < basses.size(); ++i) {
        const int32_t b = pitchOf(notes[basses[i]]);
        const auto sm = allowedShapes(ev, t, b);
        if (sm.empty())
            continue;
        const auto ps = maskedSoftmax(l2[i], sm);
        for (size_t j = 0; j < sm.size(); ++j)
            if (ps[j] > 0)
                pairs.push_back({pm[basses[i]] * ps[j], i, sm[j]});
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b) { return a.score > b.score; });
    if (pairs.size() > static_cast<size_t>(kTopK))
        pairs.resize(static_cast<size_t>(kTopK));
    const bool partner = hasPartner(ev, t);
    std::vector<const Kv *> pasts3;
    std::vector<std::vector<int64_t>> ids3, vels3;
    std::vector<std::vector<int32_t>> tops(pairs.size());
    std::vector<size_t> drawn;
    for (size_t k = 0; k < pairs.size(); ++k) {
        const auto sn = shapeNs()[static_cast<size_t>(pairs[k].sn - kBaseVocab)];
        tops[k] = bounded(allowedTops(kOn, pitchOf(notes[basses[pairs[k].bass]]), sn.shape, sn.n, partner));
        if (tops[k].empty())
            continue;
        pasts3.push_back(&p2[pairs[k].bass]);
        ids3.push_back({pairs[k].sn});
        vels3.push_back({0});
        drawn.push_back(k);
    }
    std::vector<std::vector<float>> l3;
    if (! pasts3.empty()) {
        const auto t1 = std::chrono::steady_clock::now();
        if (! model->runBranches(pasts3, ids3, vels3, nullptr, l3)) {
            lastError = "R66 model (batched): " + model->lastError;
            return {};
        }
        st.modelMs += msSince(t1);
    }
    std::vector<int32_t> topOf(pairs.size(), -1);
    for (size_t j = 0; j < drawn.size(); ++j)
        topOf[drawn[j]] = pitchOf(nucleus(l3[j], tops[drawn[j]], kTopP));
    for (size_t k = 0; k < pairs.size(); ++k) {
        const auto sn = shapeNs()[static_cast<size_t>(pairs[k].sn - kBaseVocab)];
        Event c = e;
        c.prog = kOn;
        c.p = pitchOf(notes[basses[pairs[k].bass]]);
        c.shape = sn.shape;
        c.n = sn.n;
        c.top = topOf[k] < 0 ? c.p : topOf[k];
        cands.push_back(c);
        scores.push_back(pairs[k].score);
    }
    return {cands, scores};
}

auto Engine::emit(const Event &e, Out &out) -> void {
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

auto Engine::decide(Out &out) -> void {
    if (! pending.has_value())
        return;
    if (! pending->e.has_value()) { // nothing allowed at the drawn time: the clock moves on 1 cs
        lastKey += 1;
        pending.reset();
        return;
    }
    const Event e = *pending->e;
    if (e.kind == Kind::Piano) {
        // the model expected the piano at e.t and nothing came by then: the clock moves to e.t
        ++st.clockAdvances;
        lastKey = e.t > lastKey ? e.t : lastKey + 1;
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
            ++st.melDeferred;
            pending.reset();
            return;
        }
    }
    if ((e.kind == Kind::Mel || e.kind == Kind::Ped || e.kind == Kind::Chord) && ! (e.kind == Kind::Chord && e.prog == kOn)) {
        // the final guard: never add an invariant violation (held on-onset chords are checked when they sound)
        if (addsViolation(orchestra(true), e)) {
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
    Event in = e;
    in.mine = true;
    const int64_t id = addEvent(in, true);
    lastKey = keyOf(e);
    if (e.kind == Kind::Chord && e.prog == kOn) {
        ++st.held;
        held.push_back({all.at(id), keyOf(e), pending->top});
    } else {
        emit(all.at(id), out);
    }
    pending.reset();
}

auto Engine::step(int32_t nowCs) -> Out {
    Out out;
    resolving = true;
    flushMirrored(nowCs, true);
    takeInput(nowCs, out);
    if (! syncContext(nowCs))
        return out;
    if (melAfterAt.has_value()) { // R86: the matched chord is in the context now
        const int32_t tp = *melAfterAt;
        melAfterAt.reset();
        drawMelodyAfter(tp, out);
        if (! syncContext(nowCs))
            return out;
    }
    if (openGroup.has_value()) // the group's held chords are resolved before anything else is drawn
        return out;
    if (pending.has_value() && pending->e.has_value() && nowCs < keyOf(*pending->e))
        return out; // decided at its key
    if (! pending.has_value())
        pending = propose(nowCs);
    if (pending.has_value() && pending->e.has_value() && nowCs < keyOf(*pending->e))
        return out;
    decide(out);
    syncContext(nowCs);
    return out;
}

auto Engine::absorb(int32_t nowCs, bool syncModel) -> Out {
    Out out;
    resolving = false;
    flushMirrored(nowCs, false);
    takeInput(nowCs, out);
    if (syncModel)
        syncContext(nowCs);
    return out;
}

auto Engine::interrupt() -> void {
    pending.reset();
    for (const auto &h: held)
        removeEvent(h.e.id);
    held.clear();
    melHold.clear();
    melAfterAt.reset();
}

auto Engine::dropGeneratedFrom(int32_t cutCs) -> void {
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

auto Engine::eventOfExternal(int32_t externalId) const -> int64_t {
    if (externalId < 0)
        return -1;
    for (const auto &[id, e]: all)
        if (std::find(e.ext.begin(), e.ext.end(), externalId) != e.ext.end())
            return id;
    return -1;
}

auto Engine::externalsOf(int64_t eventId) const -> std::vector<int32_t> {
    const auto it = all.find(eventId);
    return it == all.end() ? std::vector<int32_t>{} : it->second.ext;
}

auto Engine::shortenEventTo(int64_t eventId, int32_t endCs) -> bool {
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
