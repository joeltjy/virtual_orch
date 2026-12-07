#include "VirtualOrch/leadsheet/LeadSheetTracker.h"

#include "VirtualOrch/leadsheet/PyCompat.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace leadsheet {

namespace {

constexpr double kNeg = -1e18;

/** GRID_COST of the quantizer, in the prototype's dict order. */
constexpr int kQGrids[6] = {1, 2, 4, 3, 8, 6};
constexpr double kQGridCost[6] = {0.0, 0.015, 0.04, 0.05, 0.09, 0.08};

auto sq(double x) -> double {
    return x * x;
}

} // namespace

// ============================================================================ BeatDP2

BeatDP2::BeatDP2(const TrackerParams &p) : P(p), fps(p.fps) {
    onTol = std::max(1, py::roundInt(0.02 * fps));
    const int spread = static_cast<int>(0.03 * fps);
    for (int d = -spread; d <= spread; ++d)
        kern.emplace_back(d, std::exp(-0.5 * sq(static_cast<double>(d) / fps / 0.012)));
    for (int t = static_cast<int>(P.pMin * fps); t <= static_cast<int>(P.pMax * fps); ++t)
        taus.push_back(t);
    T = static_cast<int>(taus.size());
    for (const int t: taus)
        logTaus.push_back(std::log(static_cast<double>(t)));
    const auto Tu = static_cast<size_t>(T);
    pen.assign(Tu * Tu, 0.0);
    for (size_t i = 0; i < Tu; ++i)
        for (size_t j = 0; j < Tu; ++j)
            pen[i * Tu + j] = P.alpha2 * sq(std::abs(logTaus[i] - logTaus[j]));
    for (const int t: taus)
        prior.push_back(P.beta * sq(std::log2(static_cast<double>(t) / (P.priorP * fps))));
    O.assign(kRing, 0.0);
    C.assign(static_cast<size_t>(kRing) * Tu, kNeg);
    back.assign(static_cast<size_t>(kRing) * Tu, -1);
    ema.resize(static_cast<size_t>(kRing) * Tu);
    for (size_t r = 0; r < static_cast<size_t>(kRing); ++r)
        for (size_t i = 0; i < Tu; ++i)
            ema[r * Tu + i] = static_cast<double>(taus[i]);
    scratchRow.resize(Tu);
    scratchAwk.resize(Tu);
}

auto BeatDP2::addOnset(double t, double salience) -> void {
    const int f = py::roundInt(t * fps);
    onF.push_back(f);
    onS.push_back(salience);
    sals.emplace_back(t, salience);
    while (! sals.empty() && sals.front().first < t - P.tempoWin)
        sals.pop_front();
    std::vector<double> xs;
    xs.reserve(sals.size());
    for (const auto &s: sals)
        xs.push_back(s.second);
    meanSal = py::mean(xs);
    for (const auto &[d, w]: kern) {
        const int g = f + d;
        if (g >= done)
            O[slot(g)] += salience * w;
    }
}

auto BeatDP2::awkward(int f, double *out) -> void {
    std::fill(out, out + T, 0.0);
    const int lo = f - taus.back();
    size_t i = onF.size();
    while (i > 0 && onF[i - 1] > lo)
        --i;
    if (i == onF.size())
        return;
    const double denom = std::max(1e-6, meanSal);
    const auto Tu = static_cast<size_t>(T);
    std::vector<double> tot(6 * Tu, 0.0);
    bool any = false;
    for (size_t o = i; o < onF.size(); ++o) {
        const double w = onS[o] / denom;
        const double d = static_cast<double>(f - onF[o]);
        for (size_t ti = 0; ti < Tu; ++ti) {
            const double tau = static_cast<double>(taus[ti]);
            const double X = 1.0 - d / tau;
            if (! (d > onTol && X * tau > onTol))
                continue;
            any = true;
            for (size_t gi = 0; gi < 6; ++gi) {
                const double G = static_cast<double>(kGrids[gi]);
                const double v = X * G;
                const double err = std::abs(v - py::round(v)) / G + kGridCost[gi];
                tot[gi * Tu + ti] += err * w;
            }
        }
    }
    if (! any)
        return;
    for (size_t ti = 0; ti < Tu; ++ti) {
        double m = tot[ti];
        for (size_t gi = 1; gi < 6; ++gi)
            m = std::min(m, tot[gi * Tu + ti]);
        out[ti] = m;
    }
}

auto BeatDP2::row(int f, double *outC, int32_t *outBack, double *outEma) -> void {
    const auto Tu = static_cast<size_t>(T);
    const double lam = 1.0 / P.memN;
    const double mem = P.mem;
    for (size_t ti = 0; ti < Tu; ++ti) {
        outC[ti] = kNeg;
        outBack[ti] = -1;
        outEma[ti] = static_cast<double>(taus[ti]);
        const int g = f - taus[ti];
        if (g < 0 || g < done - kRing + 4 * fps)
            continue;
        const double tau = static_cast<double>(taus[ti]);
        const size_t gs = slot(g);
        if (hasAnchor) {
            if (g < anchorF)
                continue;
            if (g == anchorF) {
                const auto ak = static_cast<size_t>(anchorK);
                const double e = ema[gs * Tu + ak];
                outC[ti] = C[gs * Tu + ak] - pen[ti * Tu + ak] - mem * sq(std::log(tau / e));
                outBack[ti] = anchorK;
                outEma[ti] = (1 - lam) * e + lam * tau;
                continue;
            }
        }
        const double *crow = &C[gs * Tu];
        const double *erow = &ema[gs * Tu];
        const double *prow = &pen[ti * Tu];
        size_t k = 0;
        double best = 0.0;
        for (size_t j = 0; j < Tu; ++j) {
            double v = crow[j] - prow[j];
            if (mem > 0)
                v = v - mem * sq(std::log(tau / erow[j]));
            if (j == 0 || v > best) {
                best = v;
                k = j;
            }
        }
        outC[ti] = best;
        outBack[ti] = static_cast<int32_t>(k);
        outEma[ti] = (1 - lam) * erow[k] + lam * tau;
    }
    const double o = O[slot(f)];
    if (P.simple > 0)
        awkward(f, scratchAwk.data());
    for (size_t ti = 0; ti < Tu; ++ti) {
        double base = o - prior[ti] - P.beatCost * meanSal;
        if (P.binaryBeatW > 0 && tatumF > 0) { // binary beats: 2 or 4 times the onset spacing
            const double tau = static_cast<double>(taus[ti]);
            base -= P.binaryBeatW * std::min(sq(std::log2(tau / (2 * tatumF))), sq(std::log2(tau / (4 * tatumF))));
        }
        if (P.simple > 0)
            base = base - P.simple * scratchAwk[ti];
        double out = outC[ti];
        if (! hasAnchor && out < 0) { // a path may start anywhere before the first commit
            out = 0.0;
            outBack[ti] = -1;
        }
        outC[ti] = base + out;
    }
}

auto BeatDP2::compute(int f0, int f1) -> void {
    const auto Tu = static_cast<size_t>(T);
    std::vector<double> c(Tu), e(Tu);
    std::vector<int32_t> b(Tu);
    for (int f = f0; f < f1; ++f) {
        row(f, c.data(), b.data(), e.data());
        const size_t s = slot(f);
        std::copy(c.begin(), c.end(), C.begin() + static_cast<std::ptrdiff_t>(s * Tu));
        std::copy(b.begin(), b.end(), back.begin() + static_cast<std::ptrdiff_t>(s * Tu));
        std::copy(e.begin(), e.end(), ema.begin() + static_cast<std::ptrdiff_t>(s * Tu));
        O[slot(f + kRing / 2)] = 0.0; // free a slot far ahead (ring reuse)
    }
}

auto BeatDP2::update(double tFinal) -> std::vector<double> {
    const int F = static_cast<int>(tFinal * fps); // int(): toward zero
    if (F <= done)
        return {};
    if (F < P.inductS * fps)
        return {};
    if (P.binaryBeatW > 0) {
        // the most common spacing of onsets (50 ms bins up to 0.6 s) in the last 4 s; none below 6 of one spacing
        int h[13] = {0};
        for (size_t i = 1; i < onF.size(); ++i)
            if (onF[i - 1] >= F - 4 * fps && onF[i] <= F) {
                const int b = static_cast<int>(std::lround((onF[i] - onF[i - 1]) / (0.05 * fps)));
                if (b >= 1 && b <= 12)
                    ++h[b];
            }
        int best = 0;
        for (int b = 1; b <= 12; ++b)
            if (h[b] > h[best])
                best = b;
        tatumF = h[best] >= 6 ? best * 0.05 * fps : 0.0;
    }
    compute(done, F);
    done = F;
    const auto Tu = static_cast<size_t>(T);
    double best = kNeg;
    int bf = -1, bt = -1;
    const int lo = std::max(hasAnchor ? anchorF + 1 : 0, F - taus.back());
    for (int f = lo; f < F; ++f) {
        const double *r = &C[slot(f) * Tu];
        bool ok = false;
        size_t k = 0;
        double vk = 0.0;
        for (size_t ti = 0; ti < Tu; ++ti) {
            const bool fits = (F - f) < static_cast<double>(taus[ti]);
            ok = ok || fits;
            const double v = fits ? r[ti] : kNeg;
            if (ti == 0 || v > vk) {
                vk = v;
                k = ti;
            }
        }
        if (! ok)
            continue;
        if (vk > best) {
            best = vk;
            bf = f;
            bt = static_cast<int>(k);
        }
    }
    if (bf < 0)
        return {};
    std::vector<std::pair<int, int>> path;
    int f = bf, k = bt;
    while (k >= 0 && (! hasAnchor || f > anchorF)) {
        path.emplace_back(f, k);
        const int pk = back[slot(f) * Tu + static_cast<size_t>(k)];
        const int g = f - taus[static_cast<size_t>(k)];
        if (pk < 0 || g < 0)
            break;
        f = g;
        k = pk;
    }
    std::reverse(path.begin(), path.end());
    std::vector<double> out;
    const int limit = F - static_cast<int>(P.commitS * fps);
    for (const auto &[pf, pk]: path) {
        if (pf > limit)
            break;
        hasAnchor = true;
        anchorF = pf;
        anchorK = pk;
        out.push_back(static_cast<double>(pf) / fps);
    }
    if (! out.empty())
        compute(anchorF + 1, F);
    return out;
}

// ============================================================================ LeadSheetTracker

LeadSheetTracker::LeadSheetTracker(const TrackerParams &p) : P(p), tracker(p), vit(p.chordLag) {}

auto LeadSheetTracker::note(int64_t id) const -> const NoteState * {
    const auto it = notes.find(id);
    return it == notes.end() ? nullptr : &it->second;
}

auto LeadSheetTracker::noteOn(double t, int64_t id, int pitch, int velocity) -> void {
    advance(t);
    notes[id] = NoteState{t, std::nullopt, pitch, velocity};
    pos[id] = order.size();
    order.push_back(id);
    if (open.has_value() && t - open->t <= P.clusterS) {
        open->ids.push_back(id);
    } else {
        closeOpen();
        open = Cluster{};
        open->t = t;
        open->ids = {id};
    }
}

auto LeadSheetTracker::noteOff(double t, int64_t id) -> void {
    advance(t);
    const auto it = notes.find(id);
    if (it != notes.end())
        it->second.off = t;
}

auto LeadSheetTracker::closeOpen() -> void {
    if (! open.has_value())
        return;
    clusters.push_back(std::move(*open));
    open.reset();
}

auto LeadSheetTracker::advance(double t) -> void {
    nowS = t;
    if (open.has_value() && t - open->t > P.clusterS)
        closeOpen();
    while (undecided < clusters.size() && clusters[undecided].decided)
        ++undecided;
    for (size_t i = undecided; i < clusters.size(); ++i)
        if (! clusters[i].decided && t >= clusters[i].t + P.skyLag)
            decideSky(clusters[i]);
    while (fedCount < clusters.size()) {
        auto &c = clusters[fedCount];
        if (t < c.t + P.salLag)
            break;
        c.sal = salience(c, t);
        c.fed = true;
        ++fedCount;
        tracker.addOnset(c.t, c.sal);
    }
    for (const double b: tracker.update(t - P.salLag)) {
        beatTimes.push_back(b);
        beatCommit.push_back(t);
        onBeatCommitted(t);
    }
}

auto LeadSheetTracker::salience(const Cluster &c, double t) const -> double {
    double vel = -1e300, dur = -1e300;
    int lowest = 1 << 30;
    for (const auto id: c.ids) {
        const auto &n = noteRef(id);
        vel = std::max(vel, static_cast<double>(n.velocity));
        lowest = std::min(lowest, n.pitch);
        dur = std::max(dur, std::min(n.off.value_or(t), c.t + P.salLag) - n.on);
    }
    vel = vel / 100.0;
    // relative to the lowest note of the last LOW_WIN s (clusters are in time order)
    int floor = 1 << 30;
    bool any = false;
    auto it = std::lower_bound(clusters.begin(), clusters.end(), c.t - P.lowWin,
                               [](const Cluster &d, double x) { return d.t < x; });
    for (; it != clusters.end() && it->t <= c.t; ++it) {
        int m = 1 << 30;
        for (const auto id: it->ids)
            m = std::min(m, noteRef(id).pitch);
        floor = std::min(floor, m);
        any = true;
    }
    if (! any)
        floor = lowest;
    const double low = std::max(0.0, 1.0 - static_cast<double>(lowest - floor) / 12.0);
    return P.salVel * vel + P.salLow * low + P.salDur * std::min(1.0, dur / P.salLag)
           + P.salN * std::log2(1.0 + static_cast<double>(c.ids.size()));
}

auto LeadSheetTracker::orderFrom(double lo) -> size_t {
    size_t k = loHint;
    while (k < order.size() && noteRef(order[k]).on < lo)
        ++k;
    loHint = k;
    return k;
}

auto LeadSheetTracker::decideSky(Cluster &c) -> void {
    c.decided = true;
    int64_t top = c.ids.front();
    for (const auto id: c.ids)
        if (noteRef(id).pitch > noteRef(top).pitch)
            top = id;
    const int tp = noteRef(top).pitch;
    const double t0 = c.t;
    for (size_t k = orderFrom(t0 - 4.0); k < order.size(); ++k) {
        const auto &n = noteRef(order[k]);
        if (n.on >= t0 - 1e-9)
            break;
        if (n.pitch <= tp)
            continue;
        // still held SKY_LAG after the new onset (released later, or not yet): covers it
        if (! n.off.has_value() || *n.off > t0 + P.skyLag - 1e-9)
            return;
    }
    // register: far below the recent melody (and the melody has not paused) = accompaniment
    int recentMax = -1;
    const size_t from = skyIds.size() > 8 ? skyIds.size() - 8 : 0;
    for (size_t i = from; i < skyIds.size(); ++i) {
        const auto &n = noteRef(skyIds[i]);
        if (n.on >= t0 - P.skyWin)
            recentMax = std::max(recentMax, n.pitch);
    }
    if (recentMax >= 0 && tp < recentMax - P.skyJump)
        return;
    c.sky = top;
    skyIds.push_back(top);
}

auto LeadSheetTracker::slotOwner(double tc, int k) const -> bool {
    const auto ku = static_cast<size_t>(k);
    const double b0 = beatTimes[ku], b1 = beatTimes[ku + 1];
    const double L = b1 - b0;
    const double half = 0.5 / 8;
    const double start = b0 - (k > 0 ? half * (b0 - beatTimes[ku - 1]) : half * L);
    return start <= tc && tc < b1 - half * L;
}

auto LeadSheetTracker::slotTime(int beat, int num, int den) const -> double {
    const auto bu = static_cast<size_t>(beat);
    if (bu + 1 >= beatTimes.size())
        return beatTimes[bu];
    return beatTimes[bu] + (beatTimes[bu + 1] - beatTimes[bu]) * num / den;
}

auto LeadSheetTracker::grid(const std::vector<double> &positions, const std::vector<double> &wts) const -> int {
    if (positions.empty())
        return 1;
    int best = 1;
    double bc = 1e9;
    double wsum = 0.0;
    for (const double w: wts)
        wsum += w;
    for (size_t gi = 0; gi < 6; ++gi) {
        const int g = kQGrids[gi];
        const double gd = static_cast<double>(g);
        double e = 0.0;
        std::set<int> slots;
        for (size_t i = 0; i < positions.size(); ++i) {
            const double v = positions[i] * gd;
            e += wts[i] * std::abs(v - py::round(v)) / gd;
            slots.insert(py::roundInt(v));
        }
        e /= wsum;
        const auto coll = static_cast<double>(positions.size() - slots.size());
        double c = e + kQGridCost[gi] + 0.05 * coll;
        if (! gridSizes.empty() && g == gridSizes.back())
            c -= P.gridKeep;
        if (c < bc) {
            best = g;
            bc = c;
        }
    }
    return best;
}

auto LeadSheetTracker::sounding(double lo, double hi, double t, double beatLen) -> std::vector<chords::SoundingNote> {
    std::vector<chords::SoundingNote> out;
    for (size_t k = orderFrom(lo); k < order.size(); ++k) {
        const auto &n = noteRef(order[k]);
        if (n.on >= hi)
            continue; // (onset order: the rest are later too, but keep the prototype's filter)
        const double off = n.off.value_or(t);
        std::optional<double> nxt;
        for (size_t j = pos.at(order[k]) + 1; j < order.size(); ++j) {
            const auto &m = noteRef(order[j]);
            if (m.on > n.on + P.fillCap * beatLen)
                break;
            if (m.on > n.on + 0.06 && std::abs(m.pitch - n.pitch) <= P.fillR) {
                nxt = m.on;
                break;
            }
        }
        const double cap = n.on + P.fillCap * beatLen;
        const double end = std::max(off, std::min({nxt.value_or(cap), cap, t}));
        out.push_back({n.on, end, n.pitch});
    }
    return out;
}

auto LeadSheetTracker::onBeatCommitted(double t) -> void {
    const int k = static_cast<int>(beatTimes.size()) - 2; // interval [beats[k], beats[k+1]) is complete
    if (k < 0)
        return;
    const auto ku = static_cast<size_t>(k);
    const double b0 = beatTimes[ku], b1 = beatTimes[ku + 1];
    const double L = b1 - b0;
    // onsets of this interval (an onset just before b0 that rounds up was taken by interval k-1)
    const double searchFrom = b0 - 0.0625 * std::max(L, k > 0 ? b0 - beatTimes[ku - 1] : L) - 1e-9;
    auto it = std::lower_bound(clusters.begin(), clusters.end(), searchFrom,
                               [](const Cluster &d, double x) { return d.t < x; });
    std::vector<const Cluster *> cl;
    for (; it != clusters.end() && it->t < b1; ++it)
        if (slotOwner(it->t, k))
            cl.push_back(&*it);
    std::vector<double> positions, wts;
    for (const auto *c: cl) {
        positions.push_back((c->t - b0) / L);
        wts.push_back(c->sky.has_value() ? 2.0 : 1.0);
    }
    const int g = grid(positions, wts);
    gridSizes.push_back(g);
    for (size_t i = 0; i < cl.size(); ++i) {
        const auto *c = cl[i];
        if (! c->sky.has_value())
            continue;
        const int j = py::roundInt(positions[i] * g);
        int beat = k, num = j, den = g;
        if (j >= g) {
            beat = k + 1;
            num = 0;
            den = 1;
        }
        const int64_t nid = *c->sky;
        const auto &n = noteRef(nid);
        MelodyNote rec{nid, n.pitch, beat, num, den, t, n.on};
        if (! melodyNotes.empty()) {
            const auto &prev = melodyNotes.back();
            // q = beat + num / den, compared exactly
            const int64_t lhs = (static_cast<int64_t>(prev.beat) * prev.den + prev.num) * den;
            const int64_t rhs = (static_cast<int64_t>(beat) * den + num) * prev.den;
            if (lhs >= rhs) {
                // two skyline onsets on one slot: keep the one nearer the slot time
                const double tq = slotTime(beat, num, den);
                if (lhs == rhs && std::abs(n.on - tq) < std::abs(prev.on - tq))
                    melodyNotes.back() = rec;
                continue;
            }
        }
        melodyNotes.push_back(rec);
    }
    // chords: two half-beat units, on "sounding" note lengths
    const auto snd = sounding(b0 - 4.0, b1, t, L);
    const double halves[2][2] = {{b0, b0 + L / 2}, {b0 + L / 2, b1}};
    for (int h = 0; h < 2; ++h) {
        const double u0 = halves[h][0], u1 = halves[h][1];
        const bool ob = h == 0;
        std::vector<chords::SoundingNote> win;
        for (const auto &x: snd)
            if (x.on < u1 && x.end > u0)
                win.push_back(x);
        const auto prof = chords::unitProfile(win, u0, u1);
        units.push_back({u0, u1, ob, prof.total < chords::kParams.minSound});
        for (const auto &cm: vit.push(chords::emission(prof, chords::kParams, chordKey), ob)) {
            const auto &u = units[static_cast<size_t>(cm.unit)];
            chordList.push_back({cm.unit, u.start, u.end, cm.state, t});
        }
    }
    decideMeter(t);
}

auto LeadSheetTracker::decideMeter(double t) -> void {
    if (meterValue.has_value() || beatTimes.size() < static_cast<size_t>(P.meterAfter + 2))
        return;
    const size_t n = beatTimes.size() - 1;
    std::vector<double> ev(n, 0.0);
    // chord changes on the beat
    std::optional<int> last;
    for (const auto &c: chordList) {
        if (c.unit % 2 == 0 && last.has_value() && c.state != *last)
            ev[std::min(n - 1, static_cast<size_t>(c.unit / 2))] += 1.0;
        last = c.state;
    }
    // salient (low / loud) onsets on the beat
    for (const auto &c: clusters) {
        for (size_t k = 0; k < n; ++k) {
            if (std::abs(c.t - beatTimes[k]) < 0.06) {
                int mn = 1 << 30;
                for (const auto id: c.ids)
                    mn = std::min(mn, noteRef(id).pitch);
                ev[k] += 0.3 * c.sal + (mn < 52 ? 0.4 : 0.0);
                break;
            }
        }
    }
    Meter best{4, 0, t};
    double bs = -1e9;
    const double all = py::pairwiseSum(ev.data(), n) / static_cast<double>(n);
    for (const int m: {4, 3}) {
        for (int ph = 0; ph < m; ++ph) {
            const auto mu = static_cast<size_t>(m), phu = static_cast<size_t>(ph);
            const size_t cnt = (n - phu + mu - 1) / mu;
            double s = py::pairwiseSum(ev.data() + phu, cnt, mu) / static_cast<double>(cnt) - all;
            s += m == 4 ? 0.02 : 0.0;
            if (s > bs) {
                best = {m, ph, t};
                bs = s;
            }
        }
    }
    meterValue = best;
}

auto LeadSheetTracker::finish(double t) -> void {
    advance(t + 5.0);
    for (const auto &cm: vit.flush()) {
        const auto &u = units[static_cast<size_t>(cm.unit)];
        chordList.push_back({cm.unit, u.start, u.end, cm.state, t + 5.0});
    }
}

// ============================================================================ TrackerFeeder

auto TrackerFeeder::clampLate(double t) const -> double {
    return std::max(t, std::max(tk, lastEvent));
}

auto TrackerFeeder::noteOn(int64_t id, double on, int pitch, int velocity) -> void {
    on = clampLate(on);
    onsets[id] = on;
    pending.insert(Event{on, 1, seq++, id, pitch, velocity});
}

auto TrackerFeeder::noteOff(int64_t id, double off) -> void {
    const auto it = onsets.find(id);
    if (it != onsets.end()) {
        off = std::max(off, it->second + 0.01);
        onsets.erase(it);
    }
    off = clampLate(off);
    pending.insert(Event{off, 0, seq++, id, 0, 0});
}

auto TrackerFeeder::setKey(double t, std::optional<chords::KeyContext> key) -> void {
    pending.insert(Event{clampLate(t), 2, seq++, 0, key.has_value() ? key->tonic : -1, key.has_value() && key->minor ? 1 : 0});
}

auto TrackerFeeder::fire(const Event &e) -> void {
    while (tk + 0.02 < e.t) {
        tk += 0.02;
        tracker.advance(tk);
    }
    if (e.kind == 2)
        tracker.setKey(e.pitch >= 0 ? std::optional<chords::KeyContext>{chords::KeyContext{e.pitch, e.velocity != 0}}
                                    : std::nullopt);
    else if (e.kind == 1)
        tracker.noteOn(e.t, e.id, e.pitch, e.velocity);
    else
        tracker.noteOff(e.t, e.id);
    lastEvent = e.t;
}

auto TrackerFeeder::advanceTo(double now) -> void {
    while (! pending.empty() && pending.begin()->t <= now) {
        const Event e = *pending.begin();
        pending.erase(pending.begin());
        fire(e);
    }
    while (tk + 0.02 < now) {
        tk += 0.02;
        tracker.advance(tk);
    }
}

auto TrackerFeeder::finishAll() -> void {
    while (! pending.empty()) {
        const Event e = *pending.begin();
        pending.erase(pending.begin());
        fire(e);
    }
    tracker.finish(lastEvent > -1e299 ? lastEvent : 0.0);
}

} // namespace leadsheet
