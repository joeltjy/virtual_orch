#include "VirtualOrch/reduction/GroupTokenEngine.h"

#include "VirtualOrch/reduction/ChordTheory.h"
#include "VirtualOrch/reduction/TdOnsetBias.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <string_view>

namespace {

auto markChord(std::vector<GroupTokenEngine::OutNote> notes) -> std::vector<GroupTokenEngine::OutNote> {
    for (auto &n: notes)
        n.fromChord = true;
    return notes;
}


constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr int32_t kPianoLow = 21;
constexpr int32_t kPianoHigh = 108;
constexpr int32_t kMaxChord = 12;

struct Range {
    int32_t lo;
    int32_t hi; // exclusive
    int32_t step;
};

auto msSince(std::chrono::steady_clock::time_point t0) -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

auto argmaxIn(const float *logits, int32_t lo, int32_t hi, int32_t step) -> int32_t {
    int32_t best = lo;
    float bestV = kNegInf;
    for (int32_t t = lo; t < hi; t += step)
        if (logits[t] > bestV) {
            bestV = logits[t];
            best = t;
        }
    return best;
}

} // namespace

namespace {
auto steadyUs() -> int64_t {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
} // namespace

auto GroupTokenEngine::q5(int32_t d) -> int32_t {
    const int32_t q = 5 * static_cast<int32_t>(std::lround(static_cast<double>(d) / 5.0));
    return std::clamp(q, 5, 995);
}

auto GroupTokenEngine::q8(int32_t v) -> int32_t {
    const int32_t q = 8 * static_cast<int32_t>(std::lround(static_cast<double>(v) / 8.0));
    return std::clamp(q, 0, 120);
}

GroupTokenEngine::GroupTokenEngine() : rng(0) {}
GroupTokenEngine::~GroupTokenEngine() = default;

auto GroupTokenEngine::setBackend(StreamingKv::Backend *backendIn) -> void {
    backend = backendIn;
    cache = backend != nullptr ? std::make_unique<StreamingKv::CommittedScratchCache>(*backend) : nullptr;
    if (cache != nullptr)
        cache->reuseScratchOnCommit = true;
}

auto GroupTokenEngine::setSettings(const Settings &s) -> void {
    const bool reseed = s.seed != cfg.seed;
    cfg = s;
    if (reseed)
        rng.seed(cfg.seed);
}

auto GroupTokenEngine::melodyLine() const -> DensePitchBias::MelodyPitchBias::Line {
    DensePitchBias::MelodyPitchBias::Line line;
    for (const auto &it: items)
        if (it.melody)
            line.emplace_back(it.onsetCs, it.pitch);
    std::stable_sort(line.begin(), line.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    return line;
}

auto GroupTokenEngine::reset(int32_t startCs) -> void {
    pitchScheduler.reset();
    melodyBias.reset();
    durationScheduler.reset();
    items.clear();
    before.clear();
    cur = {};
    baseCs = 0;
    nowCs = startCs;
    startedAtCs = startCs;
    started = true;
    pending.reset();
    group.reset();
    inbox.clear();
    offs.clear();
    keysDown.clear();
    dropPrecompute();
    cancelFrom = INT32_MAX;
    releasedDurations.clear();
    fireLeft.reset();
    mirrored.clear();
    freeLine.clear();
    st = {};
    rng.seed(cfg.seed);
    if (cache != nullptr)
        cache->reset();
    stepRing.clear();
    pianoArrivals.clear();
    closedGroup.reset();
    lastFireOnsetCs = lastGroupOnsetCs = INT32_MIN;
    clockSetUs = 0;
}

auto GroupTokenEngine::noteOn(int32_t onsetCs, int32_t pitch, int32_t velocity, int64_t landedUs) -> void {
    lastPianoVelocity = std::clamp(velocity, 1, 127);
    inbox.push_back({onsetCs, std::clamp(pitch, kPianoLow, kPianoHigh), std::clamp(velocity, 1, 127), -1, landedUs});
    keysDown.push_back({onsetCs, std::clamp(pitch, kPianoLow, kPianoHigh)});
}

auto GroupTokenEngine::noteOff(int32_t onsetCs, int32_t pitch, int32_t durationCs) -> void {
    offs.push_back({onsetCs, std::clamp(pitch, kPianoLow, kPianoHigh), std::max(durationCs, 1)});
    const auto key = std::make_pair(onsetCs, std::clamp(pitch, kPianoLow, kPianoHigh));
    if (const auto it = std::find(keysDown.begin(), keysDown.end(), key); it != keysDown.end())
        keysDown.erase(it);
}

auto GroupTokenEngine::takeCancelFrom(int32_t soundingCs) -> int32_t {
    const int32_t c = cancelFrom;
    cancelFrom = INT32_MAX;
    if (c != INT32_MAX)
        settleCutFreeNotes(std::max(soundingCs, nowCs));
    return c;
}

auto GroupTokenEngine::rel(int32_t absCs) const -> int32_t {
    return std::clamp(absCs - baseCs, 0, kOnsetMax);
}

auto GroupTokenEngine::event(const char *what, int32_t at, int32_t a, int32_t b, std::string text) -> void {
    if (onEvent)
        onEvent(Event{what, at, a, b, std::move(text)});
}

auto GroupTokenEngine::tokens() const -> std::vector<int32_t> {
    std::vector<int32_t> out;
    out.reserve(items.size() * 4);
    for (const auto &it: items) {
        switch (it.kind) {
            case Kind::Piano:
                out.insert(out.end(), {rel(it.onsetCs), it.durUnknown ? kDurUnknown : kDur0 + q5(it.durationCs),
                                       kPiano0 + it.pitch, kVel0 + q8(it.velocity)});
                break;
            case Kind::Chord: // v1.4 block: [SDUR][BASS][SHAPE x N][SVEL], or [SDUR][PITCH][SVEL] (a single note)
                out.insert(out.end(), {kDur0 + std::max(kContextMinCs, q5(it.durationCs)), kOrch0 + it.pitch}); // the grids; >= 100 ms
                if (it.shape >= 0)
                    out.push_back(shape0() + it.shape);
                out.push_back(kVel0 + q8(it.velocity));
                break;
            case Kind::Late:
                out.push_back(it.token);
                break;
            case Kind::Orch: // a quad, or a group [onset][dur][BASS][SHAPE x N]([TOP])[vel]; v1.6: melody 11256 + p
                out.insert(out.end(), {rel(it.onsetCs), kDur0 + std::max(kContextMinCs, q5(it.durationCs)), (it.melody ? kMel0 : kOrch0) + it.pitch});
                if (it.shape >= 0)
                    out.push_back(shape0() + it.shape);
                if (it.shape >= 0 && it.top >= 0)
                    out.push_back(kOrch0 + it.top);
                out.push_back(kVel0 + q8(it.velocity));
                break;
            case Kind::Wait:
            case Kind::Count:
                out.push_back(it.token);
                break;
            case Kind::Expired:
                out.push_back(expiredToken());
                break;
        }
    }
    return out;
}

auto GroupTokenEngine::committedLen() const -> size_t {
    // Everything before the first item that may still change: a held piano note (its duration),
    // a provisional WAIT (removed at expiry) or a generated note that has not started (a piano onset
    // may cut it).
    size_t len = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &it = items[i];
        const bool mutableItem = (it.kind == Kind::Piano && it.held) || it.provisional
                                 || (it.kind == Kind::Orch && it.onsetCs > nowCs)
                                 || (cfg.waitTopK > 1 && pending.has_value() && i >= pending->waitItem);
        if (mutableItem)
            return len;
        len += width(it);
    }
    return len;
}

auto GroupTokenEngine::logitsFor(const std::vector<int32_t> &desired) -> const std::vector<float> * {
    if (cache == nullptr || desired.empty())
        return nullptr;
    const auto &logits = cache->logitsAfter(desired, std::min(committedLen(), desired.size()));
    if (logits.size() < static_cast<size_t>(vocab())) {
        lastError = "model returned no usable logits (vocab " + std::to_string(logits.size()) + ")";
        return nullptr;
    }
    return &logits;
}

auto GroupTokenEngine::pickFrom(std::vector<float> scores, float temperature) -> int32_t {
    // temperature -> top-p -> draw (the Python sampler's order after the mask and min-p)
    const float t = std::max(temperature, 1e-4f);
    float peak = kNegInf;
    for (const float s: scores)
        peak = std::max(peak, s);
    if (! std::isfinite(peak))
        return -1;
    std::vector<std::pair<double, int32_t>> probs;
    double total = 0;
    for (size_t i = 0; i < scores.size(); ++i)
        if (std::isfinite(scores[i])) {
            const double p = std::exp(static_cast<double>((scores[i] - peak) / t));
            probs.emplace_back(p, static_cast<int32_t>(i));
            total += p;
        }
    std::sort(probs.begin(), probs.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    double cum = 0;
    size_t keep = 0;
    for (; keep < probs.size(); ++keep) {
        const double p = probs[keep].first / total;
        if (cum > static_cast<double>(onsetPickTopP >= 0.0f ? onsetPickTopP : cfg.topP))
            break;
        cum += p;
    }
    keep = std::max<size_t>(keep, 1);
    double kept = 0;
    for (size_t i = 0; i < keep; ++i)
        kept += probs[i].first;
    std::uniform_real_distribution<double> u(0.0, kept);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        r -= probs[i].first;
        if (r <= 0)
            return probs[i].second;
    }
    return probs[keep - 1].second;
}

auto GroupTokenEngine::samplingProbs(const std::vector<float> &scores, float temperature) const
    -> std::vector<float> {
    // as pickFrom: softmax at the temperature, then the smallest top set whose mass exceeds top-p
    std::vector<float> out(scores.size(), 0.0f);
    const float t = std::max(temperature, 1e-4f);
    float peak = kNegInf;
    for (const float x: scores)
        peak = std::max(peak, x);
    if (! std::isfinite(peak))
        return out;
    std::vector<std::pair<double, int32_t>> probs;
    double total = 0;
    for (size_t i = 0; i < scores.size(); ++i)
        if (std::isfinite(scores[i])) {
            const double p = std::exp(static_cast<double>((scores[i] - peak) / t));
            probs.emplace_back(p, static_cast<int32_t>(i));
            total += p;
        }
    std::sort(probs.begin(), probs.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    double cum = 0;
    size_t keep = 0;
    for (; keep < probs.size(); ++keep) {
        if (cum > static_cast<double>(onsetPickTopP >= 0.0f ? onsetPickTopP : cfg.topP))
            break;
        cum += probs[keep].first / total;
    }
    keep = std::max<size_t>(keep, 1);
    double kept = 0;
    for (size_t i = 0; i < keep; ++i)
        kept += probs[i].first;
    for (size_t i = 0; i < keep; ++i)
        out[static_cast<size_t>(probs[i].second)] = static_cast<float>(probs[i].first / kept);
    return out;
}

auto GroupTokenEngine::pick(const std::vector<float> &logits,
                                 const std::vector<std::pair<int32_t, int32_t>> &ranges, float temperature,
                                 float minP, int32_t step) -> int32_t {
    std::vector<float> scores(logits.size(), kNegInf);
    float peak = kNegInf;
    for (const auto &[lo, hi]: ranges)
        for (int32_t t = std::max(lo, 0); t < std::min(hi, static_cast<int32_t>(logits.size())); t += step) {
            scores[static_cast<size_t>(t)] = logits[static_cast<size_t>(t)];
            peak = std::max(peak, logits[static_cast<size_t>(t)]);
        }
    if (minP > 0 && std::isfinite(peak)) {
        // min-p on the raw (masked) distribution: p_i >= minP * p_max  <=>  l_i >= l_max + ln(minP)
        const float cut = peak + std::log(minP);
        for (auto &s: scores)
            if (s < cut)
                s = kNegInf;
    }
    if (! logDraws || ! recordDraws)
        return pickFrom(std::move(scores), temperature);
    const auto ps = samplingProbs(scores, temperature);
    const int32_t token = pickFrom(scores, temperature);
    const int32_t first = ranges.empty() ? 0 : ranges.front().first;
    const char *name = first >= shape0() && first < shape0() + GroupChord::kShapes ? "shape"
                       : chordMode() && first >= kLate0 && first < kDurUnknown ? "late"
                       : chordMode() && first >= kK0 && first < kChordExpired  ? "k"
                       : first >= kCount0 && first < kExpired ? "count"
                       : first >= kVel0 && first < kWait0   ? "vel"
                       : first >= kOrch0 && first < kVel0   ? "pitch"
                       : first >= kDur0 && first < kPiano0  ? "dur"
                                                            : "onset";
    const auto pm = OpLogDraw::softmax(logits.data(), logits.size());
    OpLogDraw::Draw d;
    d.name = name;
    d.chosen = token;
    d.p = token >= 0 ? ps[static_cast<size_t>(token)] : 0.0f;
    d.pModel = token >= 0 ? pm[static_cast<size_t>(token)] : 0.0f;
    std::vector<int32_t> idx;
    for (size_t i = 0; i < ps.size(); ++i)
        if (ps[i] > 0.0f)
            idx.push_back(static_cast<int32_t>(i));
    const size_t k = std::min<size_t>(10, idx.size());
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(),
                      [&](int32_t a, int32_t b) { return ps[static_cast<size_t>(a)] > ps[static_cast<size_t>(b)]; });
    for (size_t j = 0; j < k; ++j)
        d.top.push_back({idx[j], ps[static_cast<size_t>(idx[j])], pm[static_cast<size_t>(idx[j])]});
    if (std::string_view(name) == "onset") { // the model's own top 10 over the whole vocabulary, masked or not
        std::vector<int32_t> all(pm.size());
        std::iota(all.begin(), all.end(), 0);
        const size_t n = std::min<size_t>(10, all.size());
        std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(n), all.end(),
                          [&](int32_t a, int32_t b) { return pm[static_cast<size_t>(a)] > pm[static_cast<size_t>(b)]; });
        for (size_t j = 0; j < n; ++j)
            d.fullTop.push_back({all[j], ps[static_cast<size_t>(all[j])], pm[static_cast<size_t>(all[j])]});
    }
    drawLog.push_back(std::move(d));
    return token;
}

auto GroupTokenEngine::realGapOffset(int32_t loRel) const -> int32_t {
    // from the last orchestra onset before the earliest legal new onset to the cell before it (c = t - ref >= 1)
    int32_t lastOrch = INT32_MIN;
    for (const auto &it: items)
        if (it.kind == Kind::Orch && it.onsetCs < loRel + baseCs)
            lastOrch = std::max(lastOrch, it.onsetCs);
    return lastOrch == INT32_MIN ? 0 : std::max(0, loRel - 1 + baseCs - lastOrch);
}

auto GroupTokenEngine::applyTdGamma(std::vector<float> &logits, int32_t loRel, int32_t hiRel) -> void {
    const float gamma = *cfg.tdGamma;
    const float temp = std::max(cfg.onsetTemperature, 1e-4f);
    const int32_t first = std::max(loRel, 0);
    const int32_t last = std::min(hiRel, static_cast<int32_t>(logits.size()) - 1);
    if (first > last)
        return;
    const int32_t ref = loRel - 1; // c = t - ref >= 1: the earliest legal new onset is one step on
    const auto lse = [&] {
        float peak = kNegInf;
        for (int32_t t = first; t <= last; ++t)
            peak = std::max(peak, logits[static_cast<size_t>(t)]);
        if (! std::isfinite(peak))
            return kNegInf;
        double sum = 0.0;
        for (int32_t t = first; t <= last; ++t)
            if (std::isfinite(logits[static_cast<size_t>(t)]))
                sum += std::exp(static_cast<double>((logits[static_cast<size_t>(t)] - peak) / temp));
        return peak / temp + static_cast<float>(std::log(sum));
    };
    const float before = lse();
    if (! std::isfinite(before))
        return;
    if (cfg.gammaLogTilt) {
        // DensitySplit iteration 6: -gamma log2(gap / target gap), gap = the real time since the last orchestra onset
        int32_t lastOrchOnset = INT32_MIN;
        for (const auto &it: items)
            if (it.kind == Kind::Orch && it.onsetCs < loRel + baseCs)
                lastOrchOnset = std::max(lastOrchOnset, it.onsetCs);
        const int32_t off = lastOrchOnset == INT32_MIN ? 0 : std::max(0, ref + baseCs - lastOrchOnset);
        const double target = 200.0 / std::max(1, cfg.tdLevel);
        std::vector<double> base, gaps, tilt;
        for (int32_t t = first; t <= last; ++t) {
            const double gap = static_cast<double>(t - ref + off);
            const double w = -std::log2(gap / target);
            auto &l = logits[static_cast<size_t>(t)];
            if (std::isfinite(l)) {
                l += gamma * static_cast<float>(w);
                base.push_back(l);
                gaps.push_back(gap);
                tilt.push_back(w);
            }
        }
        const float after = lse();
        if (std::isfinite(after)) {
            const float restore = temp * (before - after);
            for (int32_t t = first; t <= last; ++t)
                logits[static_cast<size_t>(t)] += restore;
        }
        if (! base.empty()) { // E[gap | new onset] at each offset of gamma
            std::vector<double> l(base.size());
            for (int i = 0; i < DensitySplit::kCurveN; ++i) {
                const double d = DensitySplit::curveDelta(i);
                for (size_t j = 0; j < base.size(); ++j)
                    l[j] = base[j] + d * tilt[j];
                const auto ps = DensitySplit::samplingProbs(l, temp, 0.0, cfg.topP);
                double e = 0.0;
                for (size_t j = 0; j < ps.size(); ++j)
                    e += ps[j] * gaps[j];
                gapCurveSum[static_cast<size_t>(i)] += e;
            }
            ++gapCurveDraws;
        }
        return;
    }
    if (cfg.targetGapCs > 0.0f) {
        // OD v2: the kernel on the real gap over the target gap
        const int32_t off = realGapOffset(loRel);
        for (int32_t t = first; t <= last; ++t)
            logits[static_cast<size_t>(t)] += gamma * TdOnsetBias::kernelGap(gamma, cfg.targetGapCs, t - ref + off);
    } else {
        for (int32_t t = first; t <= last; ++t)
            logits[static_cast<size_t>(t)] += gamma * TdOnsetBias::kernelFor(gamma, cfg.tdLevel, t - ref);
    }
    const float after = lse();
    if (std::isfinite(after)) {
        const float restore = temp * (before - after);
        for (int32_t t = first; t <= last; ++t)
            logits[static_cast<size_t>(t)] += restore;
    }

    // Sensitivity over these onsets, gaps measured from the last orchestra onset before them.
    int32_t lastOrch = INT32_MIN;
    for (const auto &it: items)
        if (it.kind == Kind::Orch && it.onsetCs < loRel + baseCs)
            lastOrch = std::max(lastOrch, it.onsetCs);
    const int32_t offset = lastOrch == INT32_MIN ? 0 : std::max(0, ref + baseCs - lastOrch);
    std::vector<float> scores(static_cast<size_t>(last - ref + 1), kNegInf); // index c; c = 0 left out
    for (int32_t t = first; t <= last; ++t)
        scores[static_cast<size_t>(t - ref)] = logits[static_cast<size_t>(t)];
    if (const auto s = TdOnsetBias::sensitivity(scores, 0, offset, cfg.tdLevel, temp, gamma, cfg.targetGapCs)) {
        sensitivitySum += *s;
        ++sensitivityDraws;
    }
}

auto GroupTokenEngine::applyTdDurationTaper(std::vector<float> &logits) const -> void {
    if (! cfg.tdDurationTaper || cfg.tdLevel <= 1)
        return;
    for (int32_t d = std::max(cfg.minDurationCs, 1); d <= cfg.maxDurationCs; ++d) {
        const auto i = static_cast<size_t>(kDur0 + d);
        if (i < logits.size() && std::isfinite(logits[i]))
            logits[i] += TdOnsetBias::shift(cfg.tdLevel, d);
    }
}

auto GroupTokenEngine::orchestraHistory() const -> std::vector<int32_t> {
    std::vector<int32_t> quads;
    quads.reserve(items.size() * 4);
    for (const auto &it: items)
        if (it.kind == Kind::Orch || it.kind == Kind::Chord) { // chord mode: a chord block counts as its bass note
            quads.push_back(it.onsetCs);
            quads.push_back(static_cast<int32_t>(DenseVocab::DurOffset) + std::clamp(it.durationCs, 1, 995));
            quads.push_back(static_cast<int32_t>(DenseVocab::NoteOffset) + DenseConfig::MaxPitch * 1 + it.pitch);
            quads.push_back(static_cast<int32_t>(DenseVocab::VelocityOffset) + it.velocity);
        }
    return quads;
}

auto GroupTokenEngine::orchestraHistoryDecoded() const -> std::vector<int32_t> {
    std::vector<int32_t> quads;
    quads.reserve(items.size() * 8);
    static const GroupChord::VoicingBankV4 none;
    const auto bank = GroupChord::sharedBank();
    for (const auto &it: items) {
        if (it.kind != Kind::Orch && it.kind != Kind::Chord)
            continue;
        std::vector<int32_t> pitches{it.pitch};
        if (it.shape >= 0) // a group: its notes, voiced by the bank (a fixed seed per group: the same notes each time)
            pitches = (bank ? *bank : none)
                          .decode(it.pitch, it.shape, static_cast<uint64_t>(it.onsetCs) * 131u + static_cast<uint64_t>(it.pitch),
                                  cfg.pitchHigh); // within the register, as played (GroupChord::expand)
        for (const int32_t p: pitches) {
            quads.push_back(it.onsetCs);
            quads.push_back(static_cast<int32_t>(DenseVocab::DurOffset) + std::clamp(it.durationCs, 1, 995));
            quads.push_back(static_cast<int32_t>(DenseVocab::NoteOffset) + DenseConfig::MaxPitch * 1 + std::clamp(p, 0, 127));
            quads.push_back(static_cast<int32_t>(DenseVocab::VelocityOffset) + it.velocity);
        }
    }
    return quads;
}

auto GroupTokenEngine::applyShapeBias(std::vector<float> &logits, int32_t bassPitch, int32_t onsetCs) const -> void {
    const int32_t s0 = shape0();
    if (cfg.sizeBias != 0.0f) {
        // the floor (leverMinShare): a positive size bias only on the shapes the model itself gives that share of the step
        // (its own probabilities over every shape and the single-note velocities, before the bias and the veto's masks)
        std::vector<float> own;
        if (cfg.sizeBias > 0.0f && cfg.sizeMinShare > 0.0f) {
            auto ranges = velocityRanges();
            ranges.push_back(allShapes());
            own = rangeProbs(logits, ranges, 1.0f, 0.0f);
        }
        for (int32_t off = 0; off < GroupChord::kShapes; ++off) {
            const auto id = static_cast<size_t>(s0 + off);
            if (id >= logits.size() || ! std::isfinite(logits[id]))
                continue;
            if (! own.empty() && (id >= own.size() || own[id] < cfg.sizeMinShare))
                continue; // the model does not want this group enough to be pushed into it
            logits[id] += cfg.sizeBias * (cfg.sizeBiasLog ? std::log2(static_cast<float>(GroupChord::shape(off).n))
                                                          : static_cast<float>(GroupChord::shape(off).n - 1));
        }
    }
    if (! cfg.pitchBias)
        return;
    // the pitch bias's shift of every orchestra pitch here (a copy of the scheduler: nothing is counted)
    std::vector<float> probe(logits.size(), 0.0f);
    auto scheduler = pitchScheduler;
    applyPitchBias(probe, {}, onsetCs, scheduler);
    const auto shift = [&](int32_t p) {
        const auto id = static_cast<size_t>(kOrch0 + std::clamp(p, 0, 127));
        return id < probe.size() ? probe[id] : 0.0f;
    };
    float base = 0.0f;
    for (int32_t iv = 1; iv < 12; ++iv)
        base += shift(bassPitch + iv) / 11.0f;
    for (int32_t off = 0; off < GroupChord::kShapes; ++off) {
        const auto id = static_cast<size_t>(s0 + off);
        if (id >= logits.size() || ! std::isfinite(logits[id]))
            continue;
        const auto &iv = GroupChord::shape(off).intervals;
        float sum = 0.0f;
        int n = 0;
        for (const int32_t x: iv)
            if (x != 0) {
                sum += shift(bassPitch + x);
                ++n;
            }
        if (n > 0)
            logits[id] += sum / static_cast<float>(n) - base;
    }
}

auto GroupTokenEngine::clampToRegister(int32_t &lo, int32_t &hi) const -> bool {
    lo = std::max(lo, cfg.pitchLow);
    hi = std::min(hi, cfg.pitchHigh);
    return lo <= hi;
}

auto GroupTokenEngine::rangeProbs(const std::vector<float> &logits,
                                  const std::vector<std::pair<int32_t, int32_t>> &ranges, float temperature,
                                  float minP, int32_t step) const -> std::vector<float> {
    // as pick(): the ranges, min-p on the masked logits, then the temperature / top-p of pickFrom
    std::vector<float> scores(logits.size(), kNegInf);
    float peak = kNegInf;
    for (const auto &[lo, hi]: ranges)
        for (int32_t t = std::max(lo, 0); t < std::min(hi, static_cast<int32_t>(logits.size())); t += step) {
            scores[static_cast<size_t>(t)] = logits[static_cast<size_t>(t)];
            peak = std::max(peak, logits[static_cast<size_t>(t)]);
        }
    if (minP > 0 && std::isfinite(peak)) {
        const float cut = peak + std::log(minP);
        for (auto &x: scores)
            if (x < cut)
                x = kNegInf;
    }
    return samplingProbs(scores, temperature);
}

auto GroupTokenEngine::countShapeDraw(const std::vector<float> &probs, float temperature) -> void {
    const int32_t s0 = shape0();
    double mass = 0.0, mean = 0.0, sq = 0.0, lg = 0.0, nlg = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const double p = probs[i];
        if (p <= 0.0)
            continue;
        const auto id = static_cast<int32_t>(i);
        const double n = id >= s0 && id < s0 + GroupChord::kShapes ? GroupChord::shape(id - s0).n : 1.0;
        mass += p;
        mean += p * n;
        sq += p * n * n;
        lg += p * std::log2(n);
        nlg += p * n * std::log2(n);
    }
    if (mass <= 0.0)
        return;
    mean /= mass;
    // dE[N]/dx under the bias's form at this temperature: Cov(N, log2 N) (tilt) or Var(N) (x (N - 1)), / temperature
    const double cov = cfg.sizeBiasLog ? nlg / mass - mean * (lg / mass) : sq / mass - mean * mean;
    sizeVarSum += std::max(0.0, cov) / std::max(static_cast<double>(temperature), 1e-3);
    sizeMeanSum += mean;
    ++sizeDraws;
}

auto GroupTokenEngine::countShapeReach(const std::vector<float> &logits,
                                       const std::vector<std::pair<int32_t, int32_t>> &ranges) -> void {
    if (cfg.minP <= 0.0f)
        return;
    const int32_t s0 = shape0();
    float peak = kNegInf;
    for (const auto &[lo, hi]: ranges)
        for (int32_t t = std::max(lo, 0); t < std::min(hi, static_cast<int32_t>(logits.size())); ++t)
            peak = std::max(peak, logits[static_cast<size_t>(t)]);
    if (! std::isfinite(peak))
        return;
    // halfway into the min-p set, so a group is not only kept but drawn now and then
    const double need = peak + 0.5 * std::log(static_cast<double>(cfg.minP));
    double best = 1e9;
    for (int32_t off = 0; off < GroupChord::kShapes; ++off) {
        const auto id = static_cast<size_t>(s0 + off);
        if (id >= logits.size() || ! std::isfinite(logits[id]))
            continue;
        const double gap = need - logits[id];
        if (gap <= 0.0) {
            best = 0.0;
            break;
        }
        best = std::min(best, gap / std::log2(static_cast<double>(GroupChord::shape(off).n)));
    }
    if (best < 1e8)
        sizeReaches.push_back(best);
}

auto GroupTokenEngine::countSizeCurve(const std::vector<float> &logits,
                                      const std::vector<std::pair<int32_t, int32_t>> &ranges, int32_t bassPitch) -> void {
    const int32_t s0 = shape0();
    // a group counts the notes that play on this bass: its voicing within the register (GroupChord::expand drops the
    // notes above the top), not its N; the lever's tilt stays x log2 N (the token's own N)
    static const GroupChord::VoicingBankV4 none;
    const auto bank = GroupChord::sharedBank();
    const auto played = [&](int32_t offset) -> double {
        if (bassPitch < 0)
            return GroupChord::shape(offset).n;
        const auto pitches = (bank ? *bank : none)
                                 .decode(bassPitch, offset, static_cast<uint64_t>(bassPitch) * 131u + static_cast<uint64_t>(offset),
                                         std::max(bassPitch, cfg.pitchHigh));
        return static_cast<double>(std::max<size_t>(pitches.size(), 1));
    };
    std::vector<double> base, tilt, n;
    for (const auto &[lo, hi]: ranges)
        for (int32_t t = std::max(lo, 0); t < std::min(hi, static_cast<int32_t>(logits.size())); ++t) {
            const float l = logits[static_cast<size_t>(t)];
            if (! std::isfinite(l))
                continue;
            const bool group = t >= s0 && t < s0 + GroupChord::kShapes;
            const double size = group ? GroupChord::shape(t - s0).n : 1.0;
            base.push_back(l);
            n.push_back(group ? played(t - s0) : 1.0);
            // the lever's form: x log2 N (sizeBiasLog) or x (N - 1) on the groups, 0 on a plain note
            tilt.push_back(group ? (cfg.sizeBiasLog ? std::log2(size) : size - 1.0) : 0.0);
        }
    if (base.empty())
        return;
    std::vector<double> l(base.size());
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        const double d = DensitySplit::curveDelta(i);
        for (size_t j = 0; j < base.size(); ++j)
            l[j] = base[j] + d * tilt[j];
        const auto ps = DensitySplit::samplingProbs(l, cfg.otherTemperature, cfg.minP, cfg.topP);
        double e = 0.0;
        for (size_t j = 0; j < ps.size(); ++j)
            e += ps[j] * n[j];
        sizeCurveSum[static_cast<size_t>(i)] += e;
    }
    ++sizeCurveDraws;
}

auto GroupTokenEngine::countSameCurve(const std::vector<float> &logits,
                                      const std::vector<std::pair<int32_t, int32_t>> &ranges, int32_t sameToken) -> void {
    std::vector<double> base;
    int same = -1;
    for (const auto &[lo, hi]: ranges)
        for (int32_t t = std::max(lo, 0); t < std::min(hi, static_cast<int32_t>(logits.size())); ++t) {
            const float l = logits[static_cast<size_t>(t)];
            if (! std::isfinite(l))
                continue;
            if (t == sameToken)
                same = static_cast<int>(base.size());
            base.push_back(l);
        }
    if (same < 0)
        return;
    std::vector<double> l = base;
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        l[static_cast<size_t>(same)] = base[static_cast<size_t>(same)] + DensitySplit::curveDelta(i);
        const auto ps = DensitySplit::samplingProbs(l, cfg.onsetTemperature, 0.0, cfg.topP); // onsets: no min-p
        sameCurveSum[static_cast<size_t>(i)] += ps[static_cast<size_t>(same)];
    }
    ++sameCurveDraws;
}

auto GroupTokenEngine::applyDurationTilt(std::vector<float> &logits, int32_t lo, int32_t hi, bool count) -> void {
    std::vector<double> base, ds, tilt;
    for (int32_t id = std::max(lo, 0); id < std::min(hi, static_cast<int32_t>(logits.size())); id += 5) {
        auto &l = logits[static_cast<size_t>(id)];
        if (! std::isfinite(l))
            continue;
        const double d = static_cast<double>(id - kDur0);
        const double w = std::log2(std::max(d, 1.0) / 10.0);
        l += cfg.durationTilt * static_cast<float>(w);
        base.push_back(l);
        ds.push_back(d);
        tilt.push_back(w);
    }
    if (! count || base.empty())
        return;
    std::vector<double> l(base.size());
    for (int i = 0; i < DensitySplit::kCurveN; ++i) {
        const double dd = DensitySplit::curveDelta(i);
        for (size_t j = 0; j < base.size(); ++j)
            l[j] = base[j] + dd * tilt[j];
        // as drawn: the duration draws' own temperature / min-p (pickDuration)
        const auto ps = DensitySplit::samplingProbs(l, cfg.durationTemperature.value_or(cfg.otherTemperature),
                                                    cfg.durationMinP.value_or(cfg.minP), cfg.topP);
        double e = 0.0;
        for (size_t j = 0; j < ps.size(); ++j)
            e += ps[j] * ds[j];
        durCurveSum[static_cast<size_t>(i)] += e;
    }
    ++durCurveDraws;
}

auto GroupTokenEngine::takeSplitStats() -> SplitStats {
    SplitStats out;
    out.onsetDraws = pSameDraws;
    out.shapeDraws = sizeDraws;
    if (pSameDraws > 0) {
        out.pSame = pSameSum / pSameDraws;
        out.betaSlope = betaSlopeSum / pSameDraws;
    }
    if (sizeDraws > 0 && sizeMeanSum > 0.0)
        out.sizeSlope = sizeVarSum / sizeMeanSum;
    if (sizeCurveDraws > 0) {
        DensitySplit::Curve c{};
        for (size_t i = 0; i < c.size(); ++i)
            c[i] = sizeCurveSum[i] / sizeCurveDraws;
        out.sizeCurve = c;
    }
    if (sameCurveDraws > 0) {
        DensitySplit::Curve c{};
        for (size_t i = 0; i < c.size(); ++i)
            c[i] = sameCurveSum[i] / sameCurveDraws;
        out.sameCurve = c;
        out.sameDraws = sameCurveDraws;
    }
    if (gapCurveDraws > 0) {
        DensitySplit::Curve c{};
        for (size_t i = 0; i < c.size(); ++i)
            c[i] = gapCurveSum[i] / gapCurveDraws;
        out.gapCurve = c;
        out.gapDraws = gapCurveDraws;
    }
    if (durCurveDraws > 0) {
        DensitySplit::Curve c{};
        for (size_t i = 0; i < c.size(); ++i)
            c[i] = durCurveSum[i] / durCurveDraws;
        out.durCurve = c;
    }
    durCurveSum = {};
    durCurveDraws = 0;
    gapCurveSum = {};
    gapCurveDraws = 0;
    sizeCurveSum = {};
    sameCurveSum = {};
    sizeCurveDraws = sameCurveDraws = 0;
    if (! sizeReaches.empty()) {
        std::nth_element(sizeReaches.begin(), sizeReaches.begin() + static_cast<std::ptrdiff_t>(sizeReaches.size() / 2),
                         sizeReaches.end());
        out.sizeReach = sizeReaches[sizeReaches.size() / 2];
        sizeReaches.clear();
    }
    pSameSum = 0.0;
    betaSlopeSum = 0.0;
    pSameDraws = 0;
    sizeVarSum = sizeMeanSum = 0.0;
    sizeDraws = 0;
    return out;
}

auto GroupTokenEngine::takeSensitivity() -> std::pair<std::optional<double>, int> {
    const int draws = sensitivityDraws;
    const std::optional<double> mean = draws > 0 ? std::optional<double>(sensitivitySum / draws) : std::nullopt;
    sensitivitySum = 0.0;
    sensitivityDraws = 0;
    return {mean, draws};
}

// ---------------------------------------------------------------- stream

auto GroupTokenEngine::append(const Item &item) -> void {
    // chord mode ([DUR?] rule, B3f 3b): a model-written unit after a piano quad fixes its [DUR?]
    if (chordMode() && item.kind != Kind::Piano && item.kind != Kind::Expired)
        freezeUnknownDurations();
    before.push_back(cur);
    items.push_back(item);
}

auto GroupTokenEngine::freezeUnknownDurations() -> void {
    for (auto &it: items)
        if (it.kind == Kind::Piano && it.held && it.durUnknown)
            it.held = false;
}

auto GroupTokenEngine::truncateTo(size_t index) -> void {
    if (index >= items.size())
        return;
    cur = before[index];
    items.resize(index);
    before.resize(index);
    if (pending.has_value() && pending->waitItem >= index) {
        pending.reset();
        dropPrecompute();
    }
}

auto GroupTokenEngine::reappend(std::vector<Item> tail) -> void {
    const bool split = cfg.melodySplit;
    std::stable_sort(tail.begin(), tail.end(), [split](const Item &a, const Item &b) {
        if (a.onsetCs != b.onsetCs)
            return a.onsetCs < b.onsetCs;
        if (split && a.kind == Kind::Orch && b.kind == Kind::Orch) // v1.6 cont: melody ascending, then accompaniment by bass
            return a.melody != b.melody ? a.melody : a.pitch < b.pitch;
        return a.kind == Kind::Piano && b.kind != Kind::Piano;
    });
    int32_t pianoOnset = INT32_MIN;
    int pianoAtOnset = 0;
    for (const auto &it: tail) {
        if (it.kind == Kind::Piano) {
            append(it);
            pianoAtOnset = it.onsetCs == pianoOnset ? pianoAtOnset + 1 : 1;
            pianoOnset = it.onsetCs;
            cur.clockCs = std::max(cur.clockCs, it.onsetCs);
            cur.floorCs = std::max(cur.floorCs, it.onsetCs);
            cur.exclHiCs = cfg.continuation ? it.onsetCs - 1
                         : chordMode()      ? (pianoAtOnset >= 2 ? it.onsetCs : it.onsetCs - 1) // as closeGroup
                                            : it.onsetCs + kMergeCs;
            cur.chordOnCs = INT32_MIN;
            cur.chordCount = 0;
            cur.lastPianoCs = std::max(cur.lastPianoCs, it.onsetCs);
            cur.afterExpired = false;
            cur.chainK = 0; // a piano onset ends a re-wait chain
        } else if (it.kind == Kind::Chord) {
            // a chord block: nothing else is drawn at its onset (its notes are all in the block)
            append(it);
            cur.clockCs = std::max(cur.clockCs, it.onsetCs);
            cur.floorCs = std::max(cur.floorCs, it.onsetCs);
            cur.chordOnCs = INT32_MIN;
            cur.chordCount = 0;
            cur.exclHiCs = it.onsetCs + kMergeCs;
        } else if (it.kind == Kind::Orch) {
            append(it);
            const bool same = cur.chordOnCs == it.onsetCs;
            cur.chordCount = same ? cur.chordCount + 1 : 1;
            cur.lastOrchPitch = it.pitch;
            if (split) {
                if (! same)
                    cur.melHi = cur.accHi = -1;
                (it.melody ? cur.melHi : cur.accHi) = std::max(it.melody ? cur.melHi : cur.accHi, it.pitch);
            }
            cur.clockCs = std::max(cur.clockCs, it.onsetCs);
            cur.floorCs = std::max(cur.floorCs, it.onsetCs);
            cur.chordOnCs = it.onsetCs;
            cur.exclHiCs = it.onsetCs + gap();
        }
    }
}

auto GroupTokenEngine::takeAfter(int32_t onsetCs) -> std::vector<Item> {
    for (size_t i = 0; i < items.size(); ++i)
        if (isEvent(items[i].kind) && items[i].onsetCs > onsetCs) {
            std::vector<Item> tail(items.begin() + static_cast<std::ptrdiff_t>(i), items.end());
            truncateTo(i);
            return tail;
        }
    return {};
}

auto GroupTokenEngine::cutFuture(int32_t pianoOnsetCs) -> void {
    // Jam: a generated note that has not started and lies at or after (piano onset - 5) goes, with
    // everything written after it (the sampler's "the piano goes first, redraw" rule). Edit: only those
    // editKeepCs or more after the onset. Accompaniment: none.
    if (cfg.inputCut == Settings::InputCut::Accompaniment)
        return;
    if (absorbing && cfg.keepSentWhileAbsorbing)
        return; // v1.6: the other model sent these notes and they play; they stay (closeGroup keeps the onset order)
    const int32_t from = cfg.inputCut == Settings::InputCut::Edit ? pianoOnsetCs + cfg.editKeepCs : pianoOnsetCs - gap();
    mirrored.erase(std::remove_if(mirrored.begin(), mirrored.end(), [&](const auto &n) { return n.onsetCs > nowCs && n.onsetCs >= from; }),
                   mirrored.end());
    for (size_t i = 0; i < items.size(); ++i) {
        const auto &it = items[i];
        if (it.kind == Kind::Orch && it.onsetCs > nowCs && it.onsetCs >= from) {
            int cut = 0;
            for (size_t j = i; j < items.size(); ++j)
                cut += items[j].kind == Kind::Orch ? 1 : 0;
            cancelFrom = std::min(cancelFrom, it.onsetCs);
            for (auto &n: freeLine) // settled at takeCancelFrom (with the playback clock) or absorb
                n.cut = n.cut || n.onsetCs >= it.onsetCs;
            st.cutNotes += cut;
            st.orchestraNotes -= cut;
            event("cut", nowCs, it.onsetCs, cut, "piano at " + std::to_string(pianoOnsetCs) + " came first");
            truncateTo(i);
            // the transformer's lower bound (the newest generated onset) was set before this cut: until it
            // is recomputed, no later than now, or the next draw lands where the cut notes were
            cfg.minOnsetCs = std::min(cfg.minOnsetCs, nowCs);
            return;
        }
    }
}

auto GroupTokenEngine::writePianoNotes(std::vector<PianoNote> notes) -> void {
    if (notes.empty())
        return;
    const int32_t head = notes.front().onsetCs;
    std::stable_sort(notes.begin(), notes.end(), [](const auto &a, const auto &b) { return a.pitch < b.pitch; });
    if (items.empty())
        baseCs = head; // training lines start at onset 0
    for (const auto &n: notes) {
        Item it;
        it.kind = Kind::Piano;
        it.onsetCs = head;
        it.pitch = n.pitch;
        it.velocity = n.velocity;
        const bool down = n.durationCs < 0;
        if (chordMode()) {
            // [DUR?] at key-down; the release may still replace it (applyInput) until a model-written unit follows
            it.durUnknown = down;
            it.held = down;
            it.durationCs = down ? 0 : std::max(5, n.onsetCs + n.durationCs - head);
            append(it);
            continue;
        }
        if (! down)
            it.durationCs = std::max(5, n.onsetCs + n.durationCs - head);
        else if (cfg.rewriteHeldDurations)
            it.durationCs = estimatedDuration(nowCs - n.onsetCs); // a typical length until its note-off
        else
            it.durationCs = estimatedDuration(nowCs - n.onsetCs);
        it.held = down && cfg.rewriteHeldDurations;
        append(it);
    }
}

auto GroupTokenEngine::estimatedDuration(int32_t heldSoFar) const -> int32_t {
    int32_t est = 30;
    if (! releasedDurations.empty()) {
        auto d = releasedDurations;
        std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
        est = d[d.size() / 2];
    }
    return std::clamp(std::max(est, heldSoFar), 5, 995);
}

auto GroupTokenEngine::commitLongHolds() -> void {
    if (chordMode())
        return; // [DUR?] replaces the hold commit (B3f 3b)
    // a key still down after holdCommitCs is committed with the time it has been down (it stops being
    // rewritten, so the KV cache's scratch tail stays short)
    for (auto &it: items)
        if (it.kind == Kind::Piano && it.held && nowCs - it.onsetCs > cfg.holdCommitCs) {
            it.held = false;
            it.durationCs = std::max(it.durationCs, nowCs - it.onsetCs);
        }
}

// ---------------------------------------------------------------- input

auto GroupTokenEngine::applyInput() -> std::vector<OutNote> {
    std::vector<OutNote> out;
    // A key released before its note was applied (the input came in a backlog): the release
    // goes onto the waiting note itself. Otherwise it found nothing below and was dropped, and
    // the note was written as held for as long as it had been waiting (up to 995 cs).
    for (auto off = offs.begin(); off != offs.end();) {
        const auto &[onset, pitch, dur] = *off;
        auto waiting = std::find_if(inbox.begin(), inbox.end(), [&](const PianoNote &n) {
            return n.durationCs < 0 && n.pitch == pitch && n.onsetCs == onset;
        });
        if (waiting == inbox.end()) {
            ++off;
            continue;
        }
        waiting->durationCs = dur;
        releasedDurations.push_back(dur);
        if (releasedDurations.size() > 16)
            releasedDurations.erase(releasedDurations.begin());
        off = offs.erase(off);
    }
    for (const auto &[onset, pitch, dur]: offs) {
        releasedDurations.push_back(dur);
        if (releasedDurations.size() > 16)
            releasedDurations.erase(releasedDurations.begin());
        bool done = false;
        if (group.has_value())
            for (auto &n: group->notes)
                if (! done && n.durationCs < 0 && n.pitch == pitch && n.onsetCs == onset) {
                    n.durationCs = dur;
                    done = true;
                }
        for (auto it = items.rbegin(); ! done && it != items.rend(); ++it)
            if (it->kind == Kind::Piano && it->held && it->pitch == pitch && onset >= it->onsetCs
                && onset - it->onsetCs <= kMergeCs) {
                it->durationCs = std::max(5, onset + dur - it->onsetCs);
                it->held = false;
                it->durUnknown = false; // chord mode: nothing model-written after it yet, the real duration goes in
                done = true;
            }
    }
    offs.clear();

    auto arrived = std::move(inbox);
    inbox.clear();
    // (notes of a new group that arrive while a fire's stack is decoded are kept in the inbox)
    std::stable_sort(arrived.begin(), arrived.end(), [](const auto &a, const auto &b) { return a.onsetCs < b.onsetCs; });
    for (const auto &n: arrived)
        notePianoArrival(n); // RT_WAIT_LAG (a note kept in the inbox below counts once)
    for (const auto &n: arrived) {
        // an open group takes the onset's notes: within the close time, or (mergeLateNotes) the training merge, e.g. while
        // a fired block is still decoded and the group cannot close yet
        if (group.has_value() && n.onsetCs - group->headCs <= (cfg.mergeLateNotes && ! cfg.continuation ? kMergeCs : closeAfterCs(*group))) {
            group->notes.push_back(n);
            continue;
        }
        if (! group.has_value() && ! fireLeft.has_value() && closedGroup.has_value() && n.onsetCs >= closedGroup->g.headCs
            && n.onsetCs - closedGroup->g.headCs <= kMergeCs) {
            auto m = mergeLateNote(n); // the training merge: still the closed group's onset
            out.insert(out.end(), m.begin(), m.end());
            continue;
        }
        if (group.has_value() && group->firePending) {
            auto f = markChord(fireChord()); // chord mode: every piano note of the onset that came in is written first
            out.insert(out.end(), f.begin(), f.end());
        }
        if (fireLeft.has_value()) {
            inbox.push_back(n); // the stack of the current fire is finished first (training order)
            continue;
        }
        if (group.has_value()) {
            auto closed = closeGroup();
            out.insert(out.end(), closed.begin(), closed.end());
        }
        auto fired = onGroupHead(n);
        out.insert(out.end(), fired.begin(), fired.end());
    }
    if (group.has_value() && group->firePending) {
        auto f = markChord(fireChord());
        out.insert(out.end(), f.begin(), f.end());
    }
    return out;
}

auto GroupTokenEngine::onGroupHead(const PianoNote &head) -> std::vector<OutNote> {
    std::vector<OutNote> out;
    closedGroup.reset(); // a new onset: the last group takes no more notes
    cutFuture(head.onsetCs);
    if (pending.has_value() && head.onsetCs > pending->hi(pending->provisional)) {
        auto e = expire(head.onsetCs); // its window closed before this onset
        out.insert(out.end(), e.begin(), e.end());
        cutFuture(head.onsetCs); // a legato note written at the expiry may now be in the future
    }
    group = OpenGroup{head.onsetCs, {head}, false};
    if (pending.has_value()) {
        const auto length = pending->provisional ? std::optional<int32_t>(pending->d) : pending->match(head.onsetCs);
        if (head.onsetCs < pending->lo() || ! length.has_value()) {
            ++st.earlyPiano;
            event("early", head.onsetCs, head.pitch, pending->lo(),
                  head.onsetCs < pending->lo() ? "piano before the WAIT window: ordinary input"
                                               : "piano between the likely WAIT lengths: ordinary input");
            if (cfg.dropWaitOnsets > 0 && head.onsetCs < pending->lo()) {
                if (head.onsetCs - pending->lastEarlyCs > kMergeCs) { // keys within 5 cs: one onset
                    ++pending->earlyOnsets;
                    pending->lastEarlyCs = head.onsetCs;
                }
                if (pending->earlyOnsets >= cfg.dropWaitOnsets && head.onsetCs - pending->refCs >= cfg.dropWaitAfterCs) {
                    // the piano played through it: the WAIT and its K go (the piano notes written since stay), and
                    // model 2 draws again once this onset's group closes
                    const size_t from = pending->waitItem;
                    size_t to = from;
                    while (to < items.size() && (items[to].kind == Kind::Wait || items[to].kind == Kind::Count))
                        ++to;
                    event("dropwait", head.onsetCs, pending->d, pending->earlyOnsets,
                          "WAIT " + std::to_string(pending->d) + " from " + std::to_string(pending->refCs) + " dropped after "
                              + std::to_string(pending->earlyOnsets) + " piano onsets / "
                              + std::to_string(head.onsetCs - pending->refCs) + " cs");
                    items.erase(items.begin() + static_cast<std::ptrdiff_t>(from), items.begin() + static_cast<std::ptrdiff_t>(to));
                    before.erase(before.begin() + static_cast<std::ptrdiff_t>(from), before.begin() + static_cast<std::ptrdiff_t>(to));
                    pending.reset();
                    dropPrecompute();
                    ++st.waitsDropped;
                    return out;
                }
            }
        } else {
            if (*length != pending->d) {
                // one of the model's most likely lengths: the WAIT is rewritten to it, then fires
                event("snap", head.onsetCs, pending->d, *length, "WAIT rewritten to a top-" + std::to_string(cfg.waitTopK) + " length");
                items[pending->waitItem].token = waitToken(*length);
                pending->d = *length;
                ++st.waitSnaps;
            }
            group->fired = true;
            if (chordMode()) {
                group->firePending = true; // the block goes after all the onset's piano notes (applyInput)
            } else {
                group->written = 1;
                auto f = fire(head);
                out.insert(out.end(), f.begin(), f.end());
            }
        }
    }
    return out;
}

auto GroupTokenEngine::closeGroup() -> std::vector<OutNote> {
    std::vector<OutNote> out;
    if (! group.has_value())
        return out;
    const int32_t closedAfter = closeAfterCs(*group);
    auto g = std::move(*group);
    group.reset();
    ++st.pianoGroups;
    const bool keep = cfg.mergeLateNotes && ! cfg.continuation && closedAfter < kMergeCs; // simultaneous only
    closedGroup.reset();
    const auto remember = [&](size_t start) {
        if (keep)
            closedGroup = ClosedGroup{g, start, items.size()};
    };
    if (g.fired) {
        const size_t start = items.size();
        // the fired piano notes and the stack are written; the rest of the chord follows them
        std::vector<PianoNote> rest(g.notes.begin() + static_cast<std::ptrdiff_t>(std::min(g.written, g.notes.size())),
                                    g.notes.end());
        if (! rest.empty()) {
            for (auto &n: rest)
                n.onsetCs = g.headCs;
            writePianoNotes(rest);
        }
        if (isLine() && ! items.empty()) {
            // the note fired onto the piano onset gets its provisional WAIT after the chord
            for (auto it = items.rbegin(); it != items.rend(); ++it)
                if (it->kind == Kind::Orch) {
                    addProvisionalWait(OutNote{it->onsetCs, it->durationCs, it->pitch, it->velocity});
                    break;
                }
        }
        event("piano", g.headCs, static_cast<int32_t>(g.notes.size()), 1, "rest of the fired chord");
        remember(start);
        return out;
    }
    std::vector<PianoNote> notes = g.notes;
    for (auto &n: notes) {
        if (n.durationCs >= 0)
            n.durationCs = n.onsetCs + n.durationCs - g.headCs; // end time kept
        n.onsetCs = g.headCs;
    }
    // Notes kept after this onset (Edit / Accompaniment, or the other model's) are written after it.
    const auto later = takeAfter(g.headCs);
    const size_t start = items.size();
    writePianoNotes(notes);
    if (later.empty())
        remember(start); // (notes kept after the onset: no late merge)
    cur.clockCs = std::max(cur.clockCs, g.headCs);
    cur.floorCs = std::max(cur.floorCs, g.headCs);
    lastGroupOnsetCs = g.headCs;
    // model 2: nothing within 5 cs after a piano onset; model 1 and the chord-token model 2 (B3f 1g: joint onsets
    // without a WAIT are in its training data): the orchestra may share it
    // chord mode: a single piano note's onset may be shared (training: orchestra quads after the FIRST piano quad of a
    // joint onset without a WAIT); after a group of 2+ notes, the next plain onset is later (training never has
    // orchestra quads after several piano quads of one onset; with them the model stacked 8-12-note clusters)
    cur.exclHiCs = cfg.continuation ? g.headCs - 1
                 : chordMode()      ? (notes.size() >= 2 ? g.headCs : g.headCs - 1)
                                    : g.headCs + kMergeCs;
    cur.chordOnCs = INT32_MIN;
    cur.chordCount = 0;
    cur.lastPianoCs = g.headCs;
    cur.afterExpired = false;
    cur.chainK = 0; // a piano onset ends a re-wait chain
    reappend(later);
    event("piano", g.headCs, static_cast<int32_t>(notes.size()));
    // A pending WAIT's anticipation is NOT restarted by this (early) piano group: live, restarting on every
    // group of a dense passage never lets it finish; branches from a slightly older context still serve.
    return out;
}

auto GroupTokenEngine::mergeLateNote(const PianoNote &n) -> std::vector<OutNote> {
    std::vector<OutNote> out;
    auto c = std::move(*closedGroup);
    closedGroup.reset();
    // the oldest item from which everything can go: the WAIT family and generated notes that have not started
    size_t r = items.size();
    while (r > c.endIdx) {
        const auto &it = items[r - 1];
        const bool generated = it.kind == Kind::Orch || it.kind == Kind::Chord;
        if (isEvent(it.kind) && ! (generated && it.onsetCs > nowCs))
            break;
        --r;
    }
    const bool full = ! c.partial && r <= c.endIdx;
    const size_t cutAt = full ? c.startIdx : r;
    // generated notes that go: cancelled downstream (as cutFuture)
    int cut = 0;
    int32_t cutFrom = INT32_MAX;
    for (size_t i = cutAt; i < items.size(); ++i)
        if (items[i].kind == Kind::Orch || items[i].kind == Kind::Chord) {
            ++cut;
            cutFrom = std::min(cutFrom, items[i].onsetCs);
        }
    if (cut > 0) {
        cancelFrom = std::min(cancelFrom, cutFrom);
        for (auto &f: freeLine)
            f.cut = f.cut || f.onsetCs >= cutFrom;
        st.cutNotes += cut;
        st.orchestraNotes -= cut;
        cfg.minOnsetCs = std::min(cfg.minOnsetCs, nowCs);
    }
    const bool hadWait = pending.has_value() && pending->waitItem >= cutAt;
    truncateTo(cutAt);
    ++st.lateMerges;
    const std::string what = std::string(full ? "group rewritten" : "written after a note already playing")
                             + (hadWait ? ", WAIT rolled back" : "") + (cut > 0 ? ", " + std::to_string(cut) + " notes cut" : "");
    event("merge", c.g.headCs, n.pitch, n.onsetCs - c.g.headCs, what);
    if (full) {
        // the group again, with the note: written as a kMergeCs close writes it (onsets snapped, pitch order)
        c.g.notes.push_back(n);
        group = std::move(c.g);
        auto closed = closeGroup(); // remembers it again: a later note of the onset may still come
        out.insert(out.end(), closed.begin(), closed.end());
        return out;
    }
    PianoNote m = n;
    if (m.durationCs >= 0)
        m.durationCs = m.onsetCs + m.durationCs - c.g.headCs; // end time kept
    m.onsetCs = c.g.headCs;                                    // snapped to the group's onset
    writePianoNotes({m});
    const int32_t head = c.g.headCs;
    cur.clockCs = std::max(cur.clockCs, head);
    cur.floorCs = std::max(cur.floorCs, head);
    if (chordMode())
        cur.exclHiCs = std::max(cur.exclHiCs, head); // 2+ notes at the onset: the next plain onset is later
    cur.lastPianoCs = std::max(cur.lastPianoCs, head);
    c.g.notes.push_back(n);
    c.endIdx = items.size();
    c.partial = true; // a further late note goes after this one
    closedGroup = std::move(c);
    return out;
}

// ---------------------------------------------------------------- WAIT state machine

auto GroupTokenEngine::fire(const PianoNote &head) -> std::vector<OutNote> {
    std::vector<OutNote> out;
    const auto p = *pending;
    ++st.fires;
    scoreAnticipation(head.pitch);
    const auto t0 = std::chrono::steady_clock::now();
    fireFromKey = head.landedUs >= 0;
    fireFromUs = fireFromKey ? head.landedUs
                             : std::chrono::duration_cast<std::chrono::microseconds>(t0.time_since_epoch()).count();

    PianoNote first = head;
    writePianoNotes({first});
    if (p.provisional && p.waitItem + 1 < items.size()) {
        items[p.waitItem].provisional = false; // a fired WAIT stays
        items[p.waitItem + 1].provisional = false;
    }

    // A branch for this pitch serves the notes it has finished (all k when the precompute is complete);
    // the rest are decoded now, after them.
    // A pitch outside the top 5 takes the rank-1 branch (branches are in rank order), as if the
    // pianist had played the most likely note: its notes are ready, nothing is decoded on the spot.
    const Branch *branch = nullptr;
    bool substituted = false;
    if (pre.has_value() && ! pre->failed) {
        for (const auto &b: pre->branches)
            if (b.pitch == head.pitch)
                branch = &b;
        if (branch == nullptr && cfg.outsideTopFiveAsRankOne && ! pre->branches.empty()) {
            branch = &pre->branches.front();
            substituted = true;
        }
    }
    // a polyphony cap (monophonic: 1) limits the stack, whatever COUNT said
    const int32_t k = cfg.maxFireNotes > 0 ? std::min(p.k, cfg.maxFireNotes) : p.k;
    int32_t ready = 0;
    if (branch != nullptr)
        for (const auto &n: branch->notes)
            if (n[1] > 0 && n[2] > 0 && ready < k)
                ++ready;

    cur.clockCs = cur.floorCs = head.onsetCs;
    lastFireOnsetCs = head.onsetCs;
    int32_t minPitch = isLine() ? cfg.bandLow : kPianoLow;
    for (int32_t j = 0; j < ready; ++j) {
        const auto &[dur, pitch, vel] = branch->notes[static_cast<size_t>(j)];
        Item it;
        it.kind = Kind::Orch;
        it.onsetCs = head.onsetCs;
        it.durationCs = dur;
        it.pitch = pitch;
        it.velocity = vel;
        append(it);
        out.push_back({head.onsetCs, dur, pitch, vel, true});
        minPitch = std::min(pitch + 1, kPianoHigh);
    }
    countCommittedForBias(head.onsetCs, ready); // the branch's notes are committed now
    if (ready == k) {
        ++st.precomputeHits;
        event("hit", head.onsetCs, head.pitch, p.k,
              substituted ? "not in the top 5: the rank-1 branch (" + std::to_string(branch->pitch) + ") played"
                          : "precomputed branch played");
    } else {
        if (ready > 0)
            ++st.precomputePartial;
        // the remaining notes are decoded one per step (each is played as soon as it exists; input is
        // handled in between); the rest of the chord is written after the last of them
        fireLeft = FireLeft{head.onsetCs, k - ready, minPitch};
        ++st.fireDecoded;
        event("miss", head.onsetCs, head.pitch, p.k,
              branch == nullptr ? (pre.has_value() && ! pre->pianoProbs.empty() ? "not in the top 5" : "no anticipation yet")
                                : "branch had " + std::to_string(ready) + " of " + std::to_string(p.k) + " notes");
    }
    st.orchestraNotes += static_cast<int>(out.size());
    event("fire", head.onsetCs, p.k, static_cast<int32_t>(out.size()));
    firePlaced = static_cast<int32_t>(out.size());
    if (! fireLeft.has_value())
        firePlacedEvent(head.onsetCs, ready == k);
    cur.exclHiCs = head.onsetCs + kMergeCs;
    cur.chordOnCs = INT32_MIN;
    cur.chordCount = 0;
    cur.lastOrchPitch = out.empty() ? -1 : out.back().pitch;
    cur.lastPianoCs = head.onsetCs;
    cur.afterExpired = false;
    cur.chainK = 0; // a piano onset ends a re-wait chain
    pending.reset();
    dropPrecompute();
    return out;
}

auto GroupTokenEngine::firePlacedEvent(int32_t onsetCs, bool precomputed) -> void {
    const int64_t nowUs =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const int64_t us = std::max<int64_t>(0, nowUs - fireFromUs);
    event("placed", onsetCs, firePlaced, static_cast<int32_t>(std::min<int64_t>(us, INT32_MAX)),
          std::string(precomputed ? "precomputed" : "decoded") + (fireFromKey ? "|key" : "|fire"));
}

auto GroupTokenEngine::expire(std::optional<int32_t> arrivalCs) -> std::vector<OutNote> {
    std::vector<OutNote> out;
    if (! pending.has_value())
        return out;
    if (chordMode() && ! pending->provisional)
        return closeChordWindow(arrivalCs);
    const auto p = *pending;
    pending.reset();
    dropPrecompute();
    if (p.provisional) {
        // line modes: the provisional WAIT / COUNT leave the context (no EXPIRED)
        const int32_t end = p.refCs + p.d;
        removeProvisionalWait(p.waitItem);
        ++st.removed;
        event("removed", end, p.d, 0, "no piano by the note's end");
        if (cfg.mode == Mode::LineLegato && end >= nowCs - cfg.lagGuardCs)
            return noteAt(end);
        if (cfg.mode == Mode::LineLegato) {
            // the engine is behind (the note ended lagGuardCs ago): no fill in the past, the line goes on from now
            ++st.lagSkips;
            event("lag", nowCs, end, nowCs - end, "legato fill skipped: the engine is behind");
            cur.freeFloorCs = nowCs;
            return out;
        }
        cur.freeFloorCs = end;
        return out;
    }
    const int32_t at = p.hi(false);
    Item it;
    it.kind = Kind::Expired;
    it.onsetCs = at;
    append(it);
    ++st.expired;
    cur.clockCs = std::max(cur.clockCs, at);
    cur.floorCs = std::max(cur.floorCs, at);
    cur.exclHiCs = cur.floorCs - 1;
    cur.chordOnCs = INT32_MIN;
    cur.freeFloorCs = at;
    cur.afterExpired = true;
    event("expired", at, p.d, p.k);
    return out;
}

auto GroupTokenEngine::removeProvisionalWait(size_t index) -> void {
    if (index + 1 >= items.size() || ! items[index].provisional)
        return;
    items.erase(items.begin() + static_cast<std::ptrdiff_t>(index),
                items.begin() + static_cast<std::ptrdiff_t>(index + 2));
    before.erase(before.begin() + static_cast<std::ptrdiff_t>(index),
                 before.begin() + static_cast<std::ptrdiff_t>(index + 2));
}

auto GroupTokenEngine::addProvisionalWait(const OutNote &note) -> void {
    const int32_t x = quantizeWait(note.durationCs);
    Item w;
    w.kind = Kind::Wait;
    w.onsetCs = note.onsetCs;
    w.token = waitToken(x);
    w.provisional = true;
    const size_t at = items.size();
    append(w);
    Item c;
    c.kind = Kind::Count;
    c.onsetCs = note.onsetCs;
    c.token = countToken(1);
    c.provisional = true;
    append(c);
    pending = Pending{note.onsetCs, x, 1, true, at};
    ++st.waitsProvisional;
    event("provisional", note.onsetCs, x, 1);
    startPrecompute();
}

auto GroupTokenEngine::applyDurationBias(std::vector<float> &logits, const std::vector<int32_t> &history,
                                             int32_t onsetCs, DenseDurationBias::DurationTauScheduler &scheduler) const
    -> void {
    if (cfg.coarseDurationBins) {
        const auto window = DenseDurationBias::collectCoarseDurationWindowAt(history, onsetCs, 1);
        const auto taus = scheduler.evaluate(onsetCs, window.uniqueBins, window.uniqueMoves, cfg.durationTau,
                                             cfg.durationTauPrime, true);
        DenseDurationBias::applyCoarseDurationLogitsBias(logits, window, taus.tau, taus.tauPrime);
        return;
    }
    const auto window = DenseDurationBias::collectDurationWindowAt(history, onsetCs, -1, 1);
    const auto taus = scheduler.evaluate(onsetCs, window.uniqueDurations, window.uniqueDeltas, cfg.durationTau,
                                         cfg.durationTauPrime, true);
    DenseDurationBias::applyDurationLogitsBias(logits, window, taus.tau, taus.tauPrime);
}

auto GroupTokenEngine::applyPitchBias(std::vector<float> &logits, const std::vector<int32_t> & /*history*/,
                                          int32_t onsetCs, DensePitchBias::PitchTauScheduler &scheduler) const
    -> void {
    // v1.4 (Nov 26 2026): the statistics count every note of every group (decoded), not just its bass
    const auto window = DensePitchBias::collectPitchWindowAt(orchestraHistoryDecoded(), onsetCs, -1);
    const auto taus = scheduler.evaluate(onsetCs, window.uniquePitches, window.uniqueDeltas, cfg.pitchTau,
                                         cfg.pitchTauPrime, true);
    DensePitchBias::applyNoteLogitsBias(logits, window, taus.tau, taus.tauPrime);
}

auto GroupTokenEngine::countCommittedForBias(int32_t onsetCs, int notes) -> void {
    if (! cfg.durationBias && ! cfg.pitchBias)
        return;
    // as drawBody: each note's τ is evaluated on the history before it, then the note is committed
    const auto history = orchestraHistory();
    const size_t committed = history.size() / 4;
    for (int j = 0; j < notes && static_cast<size_t>(j) < committed; ++j) {
        const std::vector<int32_t> before(history.begin(),
                                          history.end() - static_cast<std::ptrdiff_t>(4 * (notes - j)));
        if (cfg.durationBias) {
            std::vector<float> none; // the τ only: applyDurationBias on no logits is a no-op past the evaluate
            applyDurationBias(none, before, onsetCs, durationScheduler);
        }
        if (cfg.pitchBias) {
            const auto w = DensePitchBias::collectPitchWindowAt(before, onsetCs, -1);
            (void) pitchScheduler.evaluate(onsetCs, w.uniquePitches, w.uniqueDeltas, cfg.pitchTau, cfg.pitchTauPrime,
                                           true);
        }
    }
}

auto GroupTokenEngine::drawBody(int32_t onsetCs, int32_t minPitch, bool pianoAllowed, bool stacked, bool freeNote)
    -> std::optional<OutNote> {
    drewPianoPitch = false;
    drewForcedChordNote = false;
    auto desired = tokens();
    desired.push_back(rel(onsetCs));
    const auto *l1 = logitsFor(desired);
    if (l1 == nullptr)
        return std::nullopt;
    std::vector<int32_t> history;
    if (cfg.durationBias || cfg.pitchBias)
        history = orchestraHistory();
    std::vector<float> biased;
    if (cfg.durationBias) {
        biased = *l1;
        applyDurationBias(biased, history, onsetCs, durationScheduler);
        l1 = &biased;
    }
    if (cfg.tdDurationTaper && cfg.tdLevel > 1) {
        if (l1 != &biased)
            biased = *l1;
        applyTdDurationTaper(biased);
        l1 = &biased;
    }
    // a melody note's length without the length lever (Joel, Dec 6 2026: OD / CD act on the accompaniment only); the
    // duration comes before the pitch says melody, so it is redrawn from these if the note is one
    std::vector<float> untilted;
    if (cfg.chordBeta.has_value()) { // DensitySplit: alpha's length lever (and its curve)
        if (l1 != &biased)
            biased = *l1;
        if (cfg.melodySplit && cfg.durationTilt != 0.0f)
            untilted = biased;
        applyDurationTilt(biased, kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1, true);
        l1 = &biased;
    }
    const int32_t dur = pickDuration(*l1, {{kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1}});
    if (dur < 0)
        return std::nullopt;
    desired.push_back(dur);
    int32_t lo = std::max(minPitch, kPianoLow);
    int32_t hi = kPianoHigh;
    if (isLine()) {
        lo = std::max(lo, cfg.bandLow);
        hi = std::min(hi, cfg.bandHigh);
    }
    if (! clampToRegister(lo, hi))
        return std::nullopt; // a chord stacked up to the top of the register: no further note
    const auto *l2 = logitsFor(desired);
    if (l2 == nullptr)
        return std::nullopt;
    const auto *raw2 = l2; // the model's own pitch step, before the pitch bias (the forced-chord-note rule)
    if (cfg.pitchBias) {
        biased = *l2;
        applyPitchBias(biased, history, onsetCs, pitchScheduler);
        l2 = &biased;
    }
    std::vector<std::pair<int32_t, int32_t>> pitchRanges{{kOrch0 + lo, kOrch0 + hi + 1}};
    if (cfg.melodySplit && cfg.continuation && freeNote) {
        // v1.6 cont: melody above the onset's last melody note (none after accompaniment), accompaniment above its last bass
        pitchRanges.clear();
        if (cur.accHi < 0 && std::max(lo, cur.melHi + 1) <= hi)
            pitchRanges.push_back({kMel0 + std::max(lo, cur.melHi + 1), kMel0 + hi + 1});
        if (std::max(lo, cur.accHi + 1) <= hi)
            pitchRanges.push_back({kOrch0 + std::max(lo, cur.accHi + 1), kOrch0 + hi + 1});
        if (pitchRanges.empty())
            return std::nullopt;
    }
    // the melody-only pitch bias (Dec 6 2026): on the melody notes' logits, their total kept
    DensePitchBias::MelodyPitchBias::Line melLine;
    if (cfg.melodySplit && cfg.continuation && freeNote && cfg.melodyPitchTau > 0.0f) {
        melLine = melodyLine();
        if (l2 != &biased)
            biased = *l2;
        (void) melodyBias.apply(biased, static_cast<size_t>(kMel0), melLine, onsetCs, cfg.melodyPitchTau);
        l2 = &biased;
    }
    if (pianoAllowed)
        pitchRanges.push_back({kPiano0 + kPianoLow, kPiano0 + kPianoHigh + 1}); // the model may want a piano note
    pitchRanges = withoutPcs(pitchRanges, avoidPcs); // a fire / give-up: the veto
    // the forced-chord-note rule (v1.1 / v1.2, Nov 27 2026 for v1.4): an item stacked on the chord's onset whose
    // allowed pitches hold less than minChordNoteShare of the model's own pitch distribution (raw logits, before the
    // register mask and the pitch bias) is not drawn: the model does not want another item here, the mask would force it
    if (stacked && cfg.minChordNoteShare > 0.0f
        && ForcedChordNote::share(*raw2, pitchRanges, {{kOrch0, kOrch0 + 128}, {kPiano0, kPiano0 + 128}})
               < cfg.minChordNoteShare) {
        drewForcedChordNote = true;
        return std::nullopt;
    }
    const int32_t note = pick(*l2, pitchRanges, cfg.otherTemperature, cfg.minP);
    if (note < 0)
        return std::nullopt;
    if (note >= kPiano0 && note < kOrch0) {
        drewPianoPitch = true; // nothing is written (the caller drops the onset and duration)
        return std::nullopt;
    }
    const bool melodyNote = note >= kMel0 && note < kMel0 + 128;
    if (melodyNote && cfg.melodyPitchTau > 0.0f)
        melodyBias.count(melLine.empty() ? melodyLine() : melLine, onsetCs, cfg.melodyPitchTau); // one on the ramp
    if (melodyNote) { // v1.6 cont: a melody note is never grouped: its velocity
        int32_t melDur = dur;
        if (! untilted.empty()) { // its length without the length lever
            const int32_t d2 = pickDuration(untilted, {{kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1}});
            if (d2 >= 0 && d2 != dur) {
                melDur = d2;
                desired.back() = melDur; // [onset][dur][melody pitch]: the context gets the length it plays
            }
        }
        desired.push_back(note);
        const auto *lv = logitsFor(desired);
        if (lv == nullptr)
            return std::nullopt;
        const int32_t v = pick(*lv, {{kVel0 + 8, kVel0 + 121}}, cfg.otherTemperature, cfg.minP, 8);
        if (v < 0)
            return std::nullopt;
        OutNote m{onsetCs, melDur - kDur0, note - kMel0, v - kVel0, false};
        m.melody = true;
        return m;
    }
    desired.push_back(note);
    const auto *l3 = logitsFor(desired);
    if (l3 == nullptr)
        return std::nullopt;
    // v1.4: a velocity (a single note; 8..120, 0 would be a note-off in the app) or a SHAPE x N (a group on this
    // bass), then the group's velocity. No groups in the line modes or under a one-note chord cap.
    auto ranges3 = velocityRanges();
    const bool groupsOk = ! isLine() && cfg.maxChordNotes > 1 && ! (cfg.freeMonophonic && freeNote); // a mono line: no group
    if (groupsOk) {
        const auto shapes = withoutShapes({allShapes()}, note - kOrch0, avoidPcs);
        ranges3.insert(ranges3.begin(), shapes.begin(), shapes.end());
    }
    std::vector<float> shaped;
    if (cfg.sizeBias != 0.0f || cfg.pitchBias) { // the size and pitch bias on the SHAPE x N tokens
        shaped = *l3;
        applyShapeBias(shaped, note - kOrch0, onsetCs);
        l3 = &shaped;
    }
    if (cfg.chordBeta.has_value() && groupsOk) // DensitySplit: alpha's slope (shapes drawable)
    {
        countShapeDraw(rangeProbs(*l3, ranges3, cfg.otherTemperature, cfg.minP), cfg.otherTemperature);
        countShapeReach(*l3, ranges3);
        countSizeCurve(*l3, ranges3, note - kOrch0); // N as played on this bass (the register cap)
    }
    const int32_t x = pick(*l3, ranges3, cfg.otherTemperature, cfg.minP);
    if (x < 0)
        return std::nullopt;
    int32_t shape = -1;
    int32_t vel = x;
    int32_t top = -1;
    if (x >= shape0() && x < shape0() + GroupChord::kShapes) {
        shape = x - shape0();
        desired.push_back(x);
        const auto *l4 = logitsFor(desired);
        if (l4 == nullptr)
            return std::nullopt;
        if (cfg.groupTop && cfg.continuation) {
            // v1.6 cont_r5: TOP, masked to the bass-top spans the bank has for this SHAPE x N (else the shape's pitch
            // classes up to 3 octaves above the bass); never above 108 or the register
            const int32_t b = note - kOrch0;
            const int32_t ceiling = std::min(kPianoHigh, cfg.pitchHigh);
            std::vector<std::pair<int32_t, int32_t>> tops;
            const auto spans = cfg.topBank != nullptr ? cfg.topBank->spans(shape) : std::vector<int32_t>{};
            for (const int32_t sp: spans)
                if (sp > 0 && b + sp <= ceiling)
                    tops.push_back({kOrch0 + b + sp, kOrch0 + b + sp + 1});
            if (tops.empty()) {
                const uint16_t pcs = GroupChord::pitchClassMask(b, shape);
                for (int32_t q = b + 1; q <= std::min(ceiling, b + 36); ++q)
                    if ((pcs >> (q % 12)) & 1u)
                        tops.push_back({kOrch0 + q, kOrch0 + q + 1});
            }
            if (tops.empty())
                return std::nullopt;
            const int32_t tt = pick(*l4, tops, cfg.otherTemperature, cfg.minP);
            if (tt < 0)
                return std::nullopt;
            top = tt - kOrch0;
            desired.push_back(tt);
            l4 = logitsFor(desired);
            if (l4 == nullptr)
                return std::nullopt;
        }
        vel = pick(*l4, {{kVel0 + 8, kVel0 + 121}}, cfg.otherTemperature, cfg.minP, 8);
        if (vel < 0)
            return std::nullopt;
    }
    int32_t durCs = dur - kDur0;
    if (cfg.melodySplit && cfg.capAboveMelody) {
        // capAboveMelody: above the melody line, end with its note (the item's own context tokens take the cut length)
        const Item *line = nullptr;
        for (const auto &it: items)
            if (it.melody && it.onsetCs <= onsetCs && onsetCs - it.onsetCs <= kMelodyLineCs
                && (line == nullptr || it.onsetCs >= line->onsetCs))
                line = &it;
        const int32_t itemTop = top >= 0 ? top : note - kOrch0;
        if (line != nullptr && itemTop > line->pitch) {
            const int32_t cap = std::max(cfg.minDurationCs, line->onsetCs + line->durationCs - onsetCs);
            if (durCs > cap) {
                durCs = cap;
                ++st.cappedAboveMelody;
            }
        }
    }
    OutNote out{onsetCs, durCs, note - kOrch0, vel - kVel0, false};
    out.shape = shape;
    out.top = top;
    return out;
}

auto GroupTokenEngine::velocityRanges() -> std::vector<std::pair<int32_t, int32_t>> {
    std::vector<std::pair<int32_t, int32_t>> r;
    for (int32_t v = 8; v <= 120; v += 8)
        r.push_back({kVel0 + v, kVel0 + v + 1});
    return r;
}

auto GroupTokenEngine::shapeRanges(int32_t k) const -> std::vector<std::pair<int32_t, int32_t>> {
    std::vector<std::pair<int32_t, int32_t>> r;
    for (const int32_t off: GroupChord::offsetsWithPitchClasses(k))
        r.push_back({shape0() + off, shape0() + off + 1});
    return r;
}

auto GroupTokenEngine::noteAt(int32_t onsetCs) -> std::vector<OutNote> {
    std::vector<OutNote> out;
    auto note = drawBody(onsetCs, cfg.bandLow);
    if (! note.has_value())
        return out;
    note->draws = std::move(drawLog);
    drawLog.clear();
    Item it;
    it.kind = Kind::Orch;
    it.onsetCs = onsetCs;
    it.durationCs = note->durationCs;
    it.pitch = note->pitch;
    it.velocity = note->velocity;
    it.shape = note->shape;
    append(it);
    ++st.orchestraNotes;
    cur.clockCs = std::max(cur.clockCs, onsetCs);
    cur.freeFloorCs = INT32_MIN;
    out.push_back(*note);
    event("orch", onsetCs, note->pitch, note->durationCs);
    addProvisionalWait(*note);
    return out;
}

auto GroupTokenEngine::drawEvent() -> std::vector<OutNote> {
    std::vector<OutNote> out;
    drawLog.clear();
    // RT_WAIT_LAG: the draw's start and the cache's counters
    const int64_t drawStartUs = steadyUs();
    const int lagCalls = cache != nullptr ? cache->backendCalls() : 0;
    const int lagRollbacks = cache != nullptr ? cache->rollbacks() : 0;
    const int lagRebuilds = cache != nullptr ? cache->rebuilds() : 0;
    const int64_t lagFed = cache != nullptr ? static_cast<int64_t>(cache->committedFed()) : 0;
    double countLogitsMs = 0;
    const bool line = isLine();
    int32_t lo = 0;
    if (line)
        lo = std::max({cur.clockCs, cur.freeFloorCs, cur.lastPianoCs == INT32_MIN ? INT32_MIN : cur.lastPianoCs + kMergeCs + 1, nowCs});
    else
        lo = std::max({cur.floorCs, cur.exclHiCs == INT32_MIN ? INT32_MIN : cur.exclHiCs + 1, nowCs});
    lo = std::max(lo, cfg.minOnsetCs); // the polyphony cap
    if (cfg.freeMonophonic && ! line)
        lo = std::max(lo, freeLineEndCs()); // the free line: no overlap with a free note still sounding
    if (lo - baseCs > kOnsetMax)
        return out; // past the end of the onset window: wait until the base moves on (maybeShrinkContext);
                    // clamped, every further note was stacked on onset 9999
    int32_t hi = std::max(lo, nowCs + cfg.maxAheadCs);
    if (cfg.maxGapCs > 0) // DensitySplit: no new onset more than maxGapCs after the last one (or now)
        hi = std::min(hi, std::max(lo, std::max(cur.clockCs, nowCs) + cfg.maxGapCs));
    const int32_t loRel = rel(lo);
    const int32_t hiRel = std::min(kOnsetMax, std::max(loRel, hi - baseCs));
    std::vector<std::pair<int32_t, int32_t>> ranges{{loRel, hiRel + 1}};
    const bool chordOk = ! line && ! cfg.freeMonophonic && cur.chordOnCs != INT32_MIN && cur.chordOnCs >= nowCs - cfg.chordLateCs
                         && cur.chordOnCs >= cfg.minOnsetCs && cur.chordOnCs < lo
                         && (cfg.melodySplit ? cur.accHi < std::min(kPianoHigh, cfg.pitchHigh)
                                             : (! cfg.ascendingChords || cur.lastOrchPitch <= std::min(kPianoHigh, cfg.pitchHigh)))
                         && cur.chordCount < std::min(cfg.maxChordNotes, kMaxChord);
    if (chordOk)
        ranges.push_back({rel(cur.chordOnCs), rel(cur.chordOnCs) + 1});
    // chord mode: [EXPIRED] then a WAIT was drawn, so the next token is that WAIT (with the same K, as in training)
    bool chain = chordMode() && cur.chainK != 0;
    bool waitInRanges = false; // the WAIT range is ranges.back()
    const bool waitOk = cfg.mode != Mode::LineLegato && ! cfg.continuation
                        && (chain || ! (cfg.noWaitAfterExpiry && cur.afterExpired));
    if (waitOk) {
        // only WAITs whose window has not already passed: ref + d + 6 > now (chord mode: and >= the 6 cs floor)
        int32_t dMin = std::max(kGrid, nowCs + 1 - cur.clockCs - cfg.fireWindowCs);
        if (chordMode()) {
            dMin = std::max(dMin, chain && plusOf(cur.chainK) ? kWaitFloorPlus : kWaitFloor);
            // the per-note minimum: the chain's own K, else the smallest chord (one note)
            dMin = std::max(dMin, cfg.waitMinBaseCs + cfg.waitMinPerNoteCs * (chain ? notesOf(cur.chainK) : 1));
        }
        if (dMin <= maxWait()) {
            if (chain)
                ranges.clear(); // the chain: a WAIT only
            ranges.push_back({waitToken(((dMin + kGrid - 1) / kGrid) * kGrid), waitToken(maxWait()) + 1});
            waitInRanges = true;
        } else if (chain) {
            cur.chainK = 0; // the engine is too far behind for any chained WAIT: the model draws freely
            chain = false;
        }
    }
    const auto toks = tokens();
    const auto *logits = logitsFor(toks);
    const double onsetLogitsMs = static_cast<double>(steadyUs() - drawStartUs) / 1000.0;
    if (logits == nullptr)
        return out;
    const auto *ownLogits = logits; // the model's own, before any bias (the CD levers' floor)
    std::vector<float> shifted;
    const bool gammaOn = cfg.tdGamma.has_value() && cfg.tdLevel >= 1;
    const bool betaOn = cfg.chordBeta.has_value() && chordOk; // DensitySplit: beta in place of the chord shift
    const bool chordShiftOn = ! cfg.chordBeta.has_value() && cfg.logitTd && chordOk && cfg.tdLevel > 1;
    if (gammaOn || cfg.onsetGapBias || cfg.shortGap || chordShiftOn || betaOn) {
        shifted = *logits;
        if (cfg.onsetGapBias) {
            const auto window = DenseOnsetGapBias::collectOnsetGapWindow(orchestraHistory(), std::max(nowCs, cur.clockCs), -1);
            DenseOnsetGapBias::applyOnsetLogitsBias(shifted, window, cfg.onsetGapTau, baseCs);
        }
        if (cfg.shortGap)
            for (int32_t t = std::max(loRel, 0); t <= hiRel && t < static_cast<int32_t>(shifted.size()); ++t)
                if (std::isfinite(shifted[static_cast<size_t>(t)]))
                    shifted[static_cast<size_t>(t)] += TdOnsetBias::shortGapPenalty(t - (loRel - 1));
        if (gammaOn)
            applyTdGamma(shifted, loRel, hiRel);
        if (chordShiftOn) {
            auto &chord = shifted[static_cast<size_t>(rel(cur.chordOnCs))];
            if (std::isfinite(chord))
                chord += TdOnsetBias::chordShift(cfg.tdLevel, cur.chordCount);
        }
        if (betaOn) {
            auto &chord = shifted[static_cast<size_t>(rel(cur.chordOnCs))];
            // the floor (leverMinShare): a positive beta only when the model itself gives stacking that share
            bool wanted = true;
            if (*cfg.chordBeta > 0.0f && cfg.leverMinShare > 0.0f) {
                const auto own = rangeProbs(*ownLogits, ranges, 1.0f, 0.0f);
                const auto at = static_cast<size_t>(rel(cur.chordOnCs));
                wanted = at < own.size() && own[at] >= cfg.leverMinShare;
            }
            if (std::isfinite(chord) && wanted)
                chord += *cfg.chordBeta;
        }
        logits = &shifted;
    }
    if (cfg.guardGapHiCs > 0 && ! line) {
        // OD v2's runaway guard: a new onset only at a real gap in [lo, hi]; stacking (the chord cell) untouched.
        // With nothing drawable in the range, only the drawable onset nearest to it is kept.
        if (logits != &shifted) {
            shifted = *logits;
            logits = &shifted;
        }
        const int32_t off = realGapOffset(loRel);
        const int32_t ref = loRel - 1;
        const int32_t top = std::min(hiRel, static_cast<int32_t>(shifted.size()) - 1);
        bool anyIn = false;
        int32_t nearest = -1, nearestDist = INT32_MAX;
        for (int32_t t = std::max(loRel, 0); t <= top; ++t) {
            if (! std::isfinite(shifted[static_cast<size_t>(t)]))
                continue;
            const int32_t g = t - ref + off;
            const int32_t dist = g < cfg.guardGapLoCs ? cfg.guardGapLoCs - g : g > cfg.guardGapHiCs ? g - cfg.guardGapHiCs : 0;
            if (dist == 0)
                anyIn = true;
            if (dist < nearestDist) {
                nearestDist = dist;
                nearest = t;
            }
        }
        for (int32_t t = std::max(loRel, 0); t <= top; ++t) {
            const int32_t g = t - ref + off;
            const bool in = g >= cfg.guardGapLoCs && g <= cfg.guardGapHiCs;
            if (anyIn ? ! in : t != nearest)
                shifted[static_cast<size_t>(t)] = kNegInf;
        }
    }
    if (cfg.waitCeiling > 0.0f && cfg.waitCeiling < 1.0f && waitInRanges && ! chain && ranges.size() > 1) {
        // WAIT's share of WAIT + onsets at the sampling temperature (plain softmax: the 0.98 nucleus would drop every
        // onset when WAIT is near-certain); above the ceiling, every WAIT logit is shifted by T ln a,
        // a = c po / ((1 - c) pw), so the share is c (within-family ratios unchanged)
        const float temp = std::max(cfg.onsetTemperature, 1e-4f);
        const auto [w0, w1] = ranges.back();
        const auto n = static_cast<int32_t>(logits->size());
        float peak = kNegInf;
        for (const auto &[lo, hi]: ranges)
            for (int32_t i = std::max(lo, 0); i < std::min(hi, n); ++i)
                peak = std::max(peak, (*logits)[static_cast<size_t>(i)]);
        double pw = 0, po = 0;
        if (std::isfinite(peak))
            for (const auto &[lo, hi]: ranges)
                for (int32_t i = std::max(lo, 0); i < std::min(hi, n); ++i) {
                    const float x = (*logits)[static_cast<size_t>(i)];
                    if (! std::isfinite(x))
                        continue;
                    const double e = std::exp(static_cast<double>((x - peak) / temp));
                    (i >= w0 && i < w1 ? pw : po) += e;
                }
        const double c = cfg.waitCeiling;
        if (po > 0 && pw > c * (pw + po)) {
            if (logits != &shifted) {
                shifted = *logits;
                logits = &shifted;
            }
            const auto delta = static_cast<float>(temp * std::log(c * po / ((1.0 - c) * pw)));
            for (int32_t i = std::max(w0, 0); i < std::min(w1, static_cast<int32_t>(shifted.size())); ++i)
                if (std::isfinite(shifted[static_cast<size_t>(i)]))
                    shifted[static_cast<size_t>(i)] += delta;
            ++st.waitCeilingCuts;
        }
    }
    if (cfg.chordBeta.has_value() && ! line && ! betaOn)
        ++sameCurveDraws; // iteration 9: no stacking possible at this draw: P(same onset) 0 at every offset
    if (betaOn) { // beta's slope: P(same onset) as drawn
        countSameCurve(*logits, ranges, rel(cur.chordOnCs));
        const auto ps = rangeProbs(*logits, ranges, cfg.onsetTemperature, 0.0f);
        const auto at = static_cast<size_t>(rel(cur.chordOnCs));
        if (at < ps.size()) {
            pSameSum += ps[at];
            // B = 1 / (1 - p): d ln B / d beta = p / temperature (the bias is added before the temperature)
            betaSlopeSum += ps[at] / std::max(static_cast<double>(cfg.onsetTemperature), 1e-3);
            ++pSameDraws;
        }
    }
    int32_t t = pickOnset(*logits, ranges);
    if (cfg.minWaitCs > 0 && waitOk && t >= kWait0 && t < kCount0 && waitValue(t) < cfg.minWaitCs) {
        // A WAIT under the minimum: the orchestra plays instead. The longer WAITs keep the probability the
        // model gave them. The note goes at the onset the WAIT predicted for the pianist (the event before it
        // + d, within the onsets allowed now; only duration, pitch and velocity are drawn), or, with
        // shortWaitRedraw, at an onset redrawn from the orchestra onsets (ranges.back() is the WAIT range).
        const int32_t d = waitValue(t);
        ++st.shortWaitsReplaced;
        if (cfg.shortWaitRedraw) {
            auto onsets = ranges;
            onsets.pop_back();
            t = onsets.empty() ? -1 : pick(*logits, onsets, cfg.onsetTemperature, 0.0f);
        } else {
            t = std::clamp(rel(cur.clockCs + d), loRel, hiRel);
        }
        event("short", cur.clockCs, d, t < 0 ? -1 : t + baseCs,
              cfg.shortWaitRedraw ? "WAIT under the minimum: an orchestra onset redrawn instead"
                                  : "WAIT under the minimum: an orchestra note at its predicted onset instead");
    }
    if (t < 0) {
        lastError = "nothing to draw at the onset step";
        return out;
    }
    if (t >= kWait0 && t < kCount0) {
        const int32_t d = waitValue(t);
        // the model's most likely WAIT lengths (of those still possible), read before the COUNT step
        // reuses the logits buffer: the top K (the drawn one aside) are also accepted, and the top 3
        // with their probabilities go to the log
        std::vector<int32_t> alts;
        std::string topText;
        {
            const auto [wLo, wHi] = ranges.back();
            std::vector<std::pair<float, int32_t>> byP;
            for (int32_t x = wLo; x < wHi && x < static_cast<int32_t>(logits->size()); ++x)
                if (std::isfinite((*logits)[static_cast<size_t>(x)]) && waitValue(x) >= cfg.minWaitCs)
                    byP.push_back({(*logits)[static_cast<size_t>(x)], x});
            std::sort(byP.begin(), byP.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            if (cfg.waitTopK > 1)
                for (size_t r = 0; r < byP.size() && r < static_cast<size_t>(cfg.waitTopK); ++r)
                    if (waitValue(byP[r].second) != d)
                        alts.push_back(waitValue(byP[r].second));
            double total = 0;
            for (const auto &[lg, x]: byP)
                total += std::exp(static_cast<double>(lg - byP.front().first));
            topText = "top 3:";
            for (size_t r = 0; r < byP.size() && r < 3; ++r) {
                const double pr = std::exp(static_cast<double>(byP[r].first - byP.front().first)) / total;
                topText += " " + std::to_string(waitValue(byP[r].second)) + " ("
                           + std::to_string(static_cast<int>(std::lround(pr * 100))) + "%)";
            }
        }
        const size_t at = items.size();
        Item w;
        w.kind = Kind::Wait;
        w.onsetCs = cur.clockCs;
        w.token = t;
        append(w);
        int32_t k = 1;
        if (line) {
            Item c; // line B: COUNT forced to 1
            c.kind = Kind::Count;
            c.onsetCs = cur.clockCs;
            c.token = countToken(1);
            append(c);
        } else if (chordMode()) {
            // [K k,+1]: the chain repeats its K; otherwise drawn, with the leftover (+1) masked under its 12 cs floor
            int32_t c = cur.chainK;
            if (c == 0) {
                const int64_t kT0 = steadyUs();
                const auto *lc = logitsFor(tokens());
                countLogitsMs = static_cast<double>(steadyUs() - kT0) / 1000.0;
                if (lc == nullptr)
                    return out;
                // the K tokens this WAIT allows: the leftover under its 12 cs floor, and the per-note minimum
                // (waitMinBaseCs + waitMinPerNoteCs x the chord's notes <= d)
                std::vector<std::pair<int32_t, int32_t>> kRanges;
                for (int32_t tok = kK0; tok < kK0 + 8; ++tok)
                    if (! (plusOf(tok) && d < kWaitFloorPlus) && cfg.waitMinBaseCs + cfg.waitMinPerNoteCs * notesOf(tok) <= d)
                        kRanges.push_back({tok, tok + 1});
                if (kRanges.empty())
                    kRanges.push_back({kK0, kK0 + 1}); // nothing fits: one note (the WAIT floor keeps this rare)
                c = pick(*lc, kRanges, cfg.onsetTemperature, 0.0f);
                if (c < 0)
                    return out;
            } else {
                ++st.chains;
            }
            cur.chainK = 0;
            k = kOf(c);
            Item ci;
            ci.kind = Kind::Count;
            ci.onsetCs = cur.clockCs;
            ci.token = c;
            append(ci);
            const int32_t floor = std::max(plusOf(c) ? kWaitFloorPlus : kWaitFloor,
                                           cfg.waitMinBaseCs + cfg.waitMinPerNoteCs * notesOf(c)); // + the per-note minimum
            alts.erase(std::remove_if(alts.begin(), alts.end(), [floor](int32_t a) { return a < floor; }), alts.end());
        } else {
            auto desired = tokens();
            const int64_t kT0 = steadyUs();
            const auto *lc = logitsFor(desired);
            countLogitsMs = static_cast<double>(steadyUs() - kT0) / 1000.0;
            if (lc == nullptr)
                return out;
            const int32_t c = pick(*lc, {{kCount0, kExpired}}, cfg.onsetTemperature, 0.0f);
            k = c - kCount0 + 1;
            Item ci;
            ci.kind = Kind::Count;
            ci.onsetCs = cur.clockCs;
            ci.token = c;
            append(ci);
        }
        pending = Pending{cur.clockCs, d, k, false, at};
        pending->alts = std::move(alts);
        pending->win = cfg.fireWindowCs;
        if (chordMode()) {
            pending->kToken = items.back().token;
            pending->plus = plusOf(pending->kToken);
        }
        ++st.waitsDrawn;
        if (d >= 10)
            ++st.waitsGe10;
        waitDraws = std::move(drawLog);
        drawLog.clear();
        recordWaitLag(drawStartUs, lagCalls, lagRollbacks, lagRebuilds, lagFed, onsetLogitsMs, countLogitsMs, d, k,
                      chain);
        event("wait", cur.clockCs, d, k, topText);
        startPrecompute();
        return out;
    }
    const int32_t onset = t + baseCs;
    if (line)
        return noteAt(onset);
    const bool same = chordOk && onset == cur.chordOnCs;
    // chord mode: a plain note's pitch step also allows piano pitches. r2b's training order for joint onsets without
    // a WAIT is [first piano quad][orchestra quads][other piano quads], so after a piano group the model often wants
    // another piano note; masked to orchestra pitches (ascending within the onset) it walked up the scale into a
    // 12-note cluster. A piano pitch drops the onset and duration, and the next plain onset is strictly later.
    // the free mono line (freeMonophonic): C#4 and up (PolyphonyCap::kMonoLowestPitch), while the register reaches it
    const int32_t freeFloor = cfg.freeMonophonic && cfg.pitchHigh >= 61 ? 61 : kPianoLow;
    if (cfg.melodySplit && ! same)
        cur.melHi = cur.accHi = -1; // v1.6 cont: a new onset
    auto note = drawBody(onset, std::max(same && cfg.ascendingChords ? cur.lastOrchPitch : kPianoLow, freeFloor), chordMode(),
                         same, true);
    if (! note.has_value()) {
        if (drewForcedChordNote) {
            drawLog.clear();
            cur.exclHiCs = std::max(cur.exclHiCs, onset);
            cur.chordOnCs = INT32_MIN; // the chord is done: the next item is later
            cur.chordCount = 0;
            event("drop", onset, cur.lastOrchPitch, 0, "stacked item: the model gave the allowed pitches < min share");
            return out;
        }
        if (drewPianoPitch) {
            drawLog.clear();
            ++st.pianoPitchDrops;
            cur.exclHiCs = std::max(cur.exclHiCs, onset);
            if (cur.chordOnCs != INT32_MIN && cur.chordOnCs <= onset) {
                cur.chordOnCs = INT32_MIN; // no stacking onto this (or an earlier) onset either
                cur.chordCount = 0;
            }
            event("drop", onset, 0, 0, "piano pitch drawn for a plain note: nothing written");
        }
        return out;
    }
    note->draws = std::move(drawLog);
    drawLog.clear();
    Item it;
    it.kind = Kind::Orch;
    it.onsetCs = onset;
    it.durationCs = note->durationCs;
    it.pitch = note->pitch;
    it.velocity = note->velocity;
    it.shape = note->shape;
    it.melody = note->melody;
    it.top = note->top;
    append(it);
    ++st.orchestraNotes;
    if (cfg.melodySplit)
        (note->melody ? cur.melHi : cur.accHi) = note->pitch;
    cur.chordCount = same ? cur.chordCount + 1 : 1;
    cur.lastOrchPitch = note->pitch;
    cur.clockCs = cur.floorCs = cur.chordOnCs = onset;
    if (cfg.freeMonophonic) {
        std::erase_if(freeLine, [this](const auto &n) { return n.endCs <= nowCs; }); // over: no bound
        freeLine.push_back({onset, onset + std::max(1, note->durationCs)});
    }
    cur.exclHiCs = onset + gap();
    event("orch", onset, note->pitch, note->durationCs);
    out.push_back(*note);
    return out;
}

// ---------------------------------------------------------------- chord-token mode (m2c)

auto GroupTokenEngine::bassRanges(uint16_t mask, int32_t lo, int32_t hi) -> std::vector<std::pair<int32_t, int32_t>> {
    std::vector<std::pair<int32_t, int32_t>> r;
    for (int32_t p = lo; p <= hi; ++p)
        if ((mask >> (((p % 12) + 12) % 12)) & 1u)
            r.push_back({kOrch0 + p, kOrch0 + p + 1});
    if (r.empty())
        r.push_back({kOrch0 + lo, kOrch0 + hi + 1}); // none of the chord's pitch classes in the register: any pitch
    return r;
}

auto GroupTokenEngine::blockMask(const std::vector<int32_t> &block) const -> uint16_t {
    if (block.size() < 3)
        return 0;
    const int32_t bass = block[1] - kOrch0;
    if (block.size() >= 4 && block[2] >= shape0() && block[2] < shape0() + GroupChord::kShapes)
        return GroupChord::pitchClassMask(bass, block[2] - shape0());
    return static_cast<uint16_t>(1u << (((bass % 12) + 12) % 12));
}

auto GroupTokenEngine::clashMask() const -> uint16_t {
    uint32_t down = 0;
    for (const auto &[on, pitch]: keysDown)
        down |= 1u << (((pitch % 12) + 12) % 12);
    const uint32_t near = ((down << 1) | (down >> 11) | (down >> 1) | (down << 11)) & 0xFFFu;
    return static_cast<uint16_t>(near & ~down);
}

auto GroupTokenEngine::withoutPcs(const std::vector<std::pair<int32_t, int32_t>> &ranges, uint16_t avoid)
    -> std::vector<std::pair<int32_t, int32_t>> {
    if (avoid == 0)
        return ranges;
    std::vector<std::pair<int32_t, int32_t>> out;
    for (const auto &[lo, hi]: ranges)
        for (int32_t t = lo; t < hi; ++t) {
            const bool orch = t >= kOrch0 && t < kOrch0 + 128;
            if (orch && ((avoid >> ((t - kOrch0) % 12)) & 1u))
                continue;
            if (! out.empty() && out.back().second == t)
                out.back().second = t + 1;
            else
                out.push_back({t, t + 1});
        }
    return out;
}

auto GroupTokenEngine::withoutShapes(const std::vector<std::pair<int32_t, int32_t>> &ranges, int32_t bassPitch,
                                     uint16_t avoid) const -> std::vector<std::pair<int32_t, int32_t>> {
    if (avoid == 0)
        return ranges;
    std::vector<std::pair<int32_t, int32_t>> out;
    for (const auto &[lo, hi]: ranges)
        for (int32_t t = lo; t < hi; ++t) {
            const bool shape = t >= shape0() && t < shape0() + GroupChord::kShapes;
            if (shape && (GroupChord::pitchClassMask(bassPitch, t - shape0()) & avoid) != 0)
                continue;
            if (! out.empty() && out.back().second == t)
                out.back().second = t + 1;
            else
                out.push_back({t, t + 1});
        }
    return out;
}

auto GroupTokenEngine::decodeBlock(std::vector<int32_t> desired, int32_t k, int32_t onsetCs, int32_t firstDur,
                                   uint16_t inferMask) -> std::vector<int32_t> {
    std::vector<int32_t> block;
    if (firstDur >= 0) {
        block.push_back(firstDur); // already in the context (a give-up's SDUR, drawn after [EXPIRED])
        desired.push_back(firstDur);
    }
    // SDUR and BASS take the duration / pitch bias as a decoded note's duration and pitch (the engine's schedulers:
    // this block is committed)
    const auto history = cfg.durationBias || cfg.pitchBias ? orchestraHistory() : std::vector<int32_t>{};
    const auto next = [&](const std::vector<std::pair<int32_t, int32_t>> &ranges, int32_t step, int bias = 0) -> int32_t {
        const auto *l = logitsFor(desired);
        if (l == nullptr)
            return -1;
        std::vector<float> biased;
        if ((bias == 1 && cfg.durationBias) || (bias == 2 && cfg.pitchBias)) {
            biased = *l;
            if (bias == 1)
                applyDurationBias(biased, history, onsetCs, durationScheduler);
            else
                applyPitchBias(biased, history, onsetCs, pitchScheduler);
            l = &biased;
        }
        if (bias == 3 && (cfg.sizeBias != 0.0f || cfg.pitchBias) && block.size() >= 2) { // SHAPE: over the drawn BASS
            if (l != &biased)
                biased = *l;
            applyShapeBias(biased, block.back() - kOrch0, onsetCs);
            l = &biased;
        }
        if (bias == 1 && cfg.chordBeta.has_value() && cfg.durationTilt != 0.0f) { // SDUR: the length lever too
            if (l != &biased)
                biased = *l;
            applyDurationTilt(biased, kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1, false);
            l = &biased;
        }
        if (bias == 1 && cfg.tdDurationTaper && cfg.tdLevel > 1) { // SDUR, as drawBody's duration
            if (l != &biased)
                biased = *l;
            applyTdDurationTaper(biased);
            l = &biased;
        }
        const int32_t t = bias == 1 ? pickDuration(*l, ranges) : pick(*l, ranges, cfg.otherTemperature, cfg.minP, step);
        if (t < 0)
            return -1;
        block.push_back(t);
        desired.push_back(t);
        return t;
    };
    int32_t lo = kPianoLow;
    int32_t hi = kPianoHigh;
    clampToRegister(lo, hi);
    lo = std::min(lo, hi);
    if (firstDur < 0 && next({{kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1}}, 5, 1) < 0)
        return {};
    // BASS: any pitch in the register (training: the main item's lowest note); inferred: the chord's pitch classes
    const auto bassR = inferMask != 0 ? bassRanges(inferMask, lo, hi) : std::vector<std::pair<int32_t, int32_t>>{{kOrch0 + lo, kOrch0 + hi + 1}};
    const int32_t bass = next(withoutPcs(bassR, avoidPcs), 1, 2); // the veto: no bass against a key down
    if (bass < 0)
        return {};
    // SHAPE x N with k pitch classes (or a single note when k = 1), or the inferred chord's shape over this bass
    std::vector<std::pair<int32_t, int32_t>> shapeR;
    bool single = k == 1;
    if (inferMask != 0) {
        const int32_t b = (bass - kOrch0) % 12;
        std::vector<int32_t> iv;
        for (int pc = 0; pc < 12; ++pc)
            if ((inferMask >> pc) & 1u)
                iv.push_back(((pc - b) % 12 + 12) % 12);
        std::sort(iv.begin(), iv.end());
        if (iv.size() == 1) {
            single = true; // a unison / octave: a single note or a monad
        } else {
            single = false;
        }
        for (const int32_t off: GroupChord::offsetsWithPitchClasses(static_cast<int32_t>(iv.size())))
            if (GroupChord::shape(off).intervals == iv)
                shapeR.push_back({shape0() + off, shape0() + off + 1});
    }
    if (shapeR.empty() && ! (inferMask != 0 && single))
        shapeR = shapeRanges(k);
    shapeR = withoutShapes(shapeR, bass - kOrch0, avoidPcs); // the veto: no group with a pitch class against a key down
    if (shapeR.empty())
        single = true; // nothing left: the bass alone
    auto ranges = shapeR;
    if (single)
        for (const auto &v: velocityRanges())
            ranges.push_back(v);
    const int32_t x = next(ranges, 1, 3);
    if (x < 0)
        return {};
    if (x >= shape0() && x < shape0() + GroupChord::kShapes && next({{kVel0 + 8, kVel0 + 121}}, 8) < 0)
        return {};
    return block;
}

auto GroupTokenEngine::writeBlock(const std::vector<int32_t> &block, int32_t onsetCs, int32_t playCs,
                                  int32_t already, bool precomputed) -> std::vector<OutNote> {
    std::vector<OutNote> out;
    if (block.size() < 3)
        return out;
    Item it;
    it.kind = Kind::Chord;
    it.onsetCs = onsetCs;
    it.durationCs = block[0] - kDur0;
    it.pitch = block[1] - kOrch0;
    const bool group = block.size() >= 4;
    it.shape = group ? block[2] - shape0() : -1;
    it.velocity = block.back() - kVel0;
    append(it);
    ++st.chordBlocks;
    // nothing plain at the block's onset (fire, inference or give-up): only its leftover sits at T in training
    cur.exclHiCs = std::max(cur.exclHiCs, onsetCs + kMergeCs);
    cur.chordOnCs = INT32_MIN;
    cur.chordCount = 0;
    // v1.4: the block goes out as ONE note (the bass) carrying its SHAPE x N; the OT / playback decode it. Under a
    // one-note polyphony cap (monophonic) only the bass plays.
    const bool capped = cfg.maxFireNotes > 0 && cfg.maxFireNotes - already <= 1;
    if (cfg.maxFireNotes <= 0 || already < cfg.maxFireNotes) {
        OutNote n{playCs, it.durationCs, it.pitch, std::clamp(it.velocity, 8, 120), precomputed};
        n.fromChord = true;
        n.shape = capped ? -1 : it.shape;
        n.draws = std::move(drawLog);
        out.push_back(std::move(n));
    }
    drawLog.clear();
    st.orchestraNotes += static_cast<int>(out.size());
    event("chord", onsetCs, static_cast<int32_t>(out.size()), group ? GroupChord::shape(it.shape).n : 1,
          group ? GroupChord::label(it.pitch, it.shape) : "single " + std::to_string(it.pitch));
    cur.clockCs = std::max(cur.clockCs, onsetCs);
    cur.floorCs = std::max(cur.floorCs, onsetCs);
    cur.chordOnCs = INT32_MIN;
    cur.chordCount = 0;
    cur.exclHiCs = onsetCs + kMergeCs;
    cur.lastOrchPitch = it.pitch;
    return out;
}

auto GroupTokenEngine::estimatedKey(int32_t atCs) const -> int32_t {
    const auto w = keyWeights(atCs);
    if (std::all_of(w.begin(), w.end(), [](double x) { return x <= 0.0; }))
        return -1;
    const auto key = ChordTheory::estimateKey(w);
    return key.tonic + (key.minor ? 12 : 0);
}

auto GroupTokenEngine::keyWeights(int32_t atCs) const -> std::array<double, 12> {
    std::array<double, 12> w{};
    constexpr int32_t kKeyWindowCs = 800; // the last ~8 s
    for (const auto &it: items) {
        if (it.onsetCs < atCs - kKeyWindowCs || it.onsetCs > atCs)
            continue;
        if (it.kind != Kind::Piano && it.kind != Kind::Orch && it.kind != Kind::Chord)
            continue;
        const int32_t dur = it.durUnknown ? std::max(5, nowCs - it.onsetCs) : std::max(5, it.durationCs);
        const double weight = std::min(dur, kKeyWindowCs);
        if (it.kind != Kind::Piano && it.shape >= 0) {
            const auto m = GroupChord::pitchClassMask(it.pitch, it.shape); // a group: each of its pitch classes
            for (int pc = 0; pc < 12; ++pc)
                if ((m >> pc) & 1u)
                    w[static_cast<size_t>(pc)] += weight;
        } else {
            w[static_cast<size_t>(((it.pitch % 12) + 12) % 12)] += weight;
        }
    }
    return w;
}

auto GroupTokenEngine::fireChord() -> std::vector<OutNote> {
    std::vector<OutNote> out;
    const auto p = *pending;
    auto &g = *group;
    g.firePending = false;
    g.written = g.notes.size();
    const PianoNote head = g.notes.front();
    ++st.fires;
    scoreAnticipation(head.pitch);
    const auto t0 = std::chrono::steady_clock::now();
    fireFromKey = head.landedUs >= 0;
    fireFromUs = fireFromKey ? head.landedUs
                             : std::chrono::duration_cast<std::chrono::microseconds>(t0.time_since_epoch()).count();

    // every piano note of the onset, each [DUR?] (training: they still sound at the block), frozen
    drawLog.clear();
    std::vector<PianoNote> notes = g.notes;
    std::vector<int32_t> pitches;
    int32_t lowest = kPianoHigh;
    for (auto &n: notes) {
        n.onsetCs = g.headCs;
        n.durationCs = -1;
        pitches.push_back(n.pitch);
        lowest = std::min(lowest, n.pitch);
    }
    const size_t from = items.size();
    writePianoNotes(notes);
    for (size_t i = from; i < items.size(); ++i)
        items[i].held = false;
    // the chord also has the keys still down from just before the onset (kSplitChordCs): a chord the 5 cs merge split.
    // Only for the match / inference; they were written at their own onset.
    std::vector<int32_t> chordPitches = pitches;
    std::string split;
    for (const auto &[on, pitch]: keysDown)
        if (on < g.headCs && g.headCs - on <= kSplitChordCs) {
            chordPitches.push_back(pitch);
            lowest = std::min(lowest, pitch);
            split += " " + std::to_string(pitch);
        }
    const auto piano = ChordTheory::maskOf(chordPitches);
    // THE VETO (Nov 29 2026): nothing of the fire a semitone from any piano key down, however long it has been down
    // (a carry-over is not part of the chord, but it still sounds), unless the piano plays that pitch class too
    const uint16_t avoid = clashMask();
    const auto clashes = [&](const Branch &b) {
        if ((blockMask(b.block) & avoid) != 0)
            return true;
        return p.plus && ! b.notes.empty() && ((avoid >> ((std::get<1>(b.notes.front()) % 12 + 12) % 12)) & 1u) != 0;
    };

    // MATCH RULE: the piano pitch classes with a candidate's (its bass + shape) form a triad, a seventh or < 3
    const Branch *branch = nullptr;
    if (pre.has_value() && pre->complete)
        for (const auto &b: pre->branches) {
            if (b.block.size() < 3 || clashes(b))
                continue;
            if (ChordTheory::recognized(static_cast<ChordTheory::Pcs>(piano | blockMask(b.block)))
                && (branch == nullptr || b.score > branch->score))
                branch = &b;
        }
    // every precomputed guess, for the oplog / sample viewer (Nov 29 2026): the anticipated piano pitch, the block decoded
    // after it, its score, whether the match rule accepts it with the piano played, and which one plays
    if (pre.has_value() && pre->complete) {
        std::string text;
        for (const auto &b: pre->branches) {
            const bool clash = b.block.size() >= 3 && clashes(b);
            const bool ok = ! clash && b.block.size() >= 3 && ChordTheory::recognized(static_cast<ChordTheory::Pcs>(piano | blockMask(b.block)));
            const std::string label = b.block.size() >= 4   ? GroupChord::label(b.block[1] - kOrch0, b.block[2] - shape0())
                                      : b.block.size() >= 2 ? "single " + std::to_string(b.block[1] - kOrch0)
                                                            : std::string("(no block)");
            char score[32];
            std::snprintf(score, sizeof score, "%.4g", b.score);
            text += (text.empty() ? "" : "; ") + std::string("guess ") + std::to_string(b.pitch) + " -> " + label + " (score "
                    + score + (clash ? ", clashes with a key down" : ok ? ", matches" : ", no match") + (&b == branch ? ", PLAYED" : "") + ")";
        }
        event("branches", head.onsetCs, head.pitch, static_cast<int32_t>(pre->branches.size()), text);
    }
    cur.clockCs = cur.floorCs = head.onsetCs;
    lastFireOnsetCs = head.onsetCs;
    fireNotesOut = 0;
    firePlaced = 0;
    std::string names;
    for (const int32_t x: pitches)
        names += " " + std::to_string(x);
    if (! split.empty())
        names += " (+ still down from just before:" + split + ")";
    if (branch != nullptr) {
        auto block = writeBlock(branch->block, head.onsetCs, head.onsetCs, 0, true);
        fireNotesOut += static_cast<int32_t>(block.size());
        out.insert(out.end(), block.begin(), block.end());
        if (p.plus && ! branch->notes.empty()) {
            const auto &[dur, pitch, vel] = branch->notes.front();
            Item it;
            it.kind = Kind::Orch;
            it.onsetCs = head.onsetCs;
            it.durationCs = dur;
            it.pitch = pitch;
            it.velocity = vel;
            append(it);
            if (cfg.maxFireNotes <= 0 || fireNotesOut < cfg.maxFireNotes) {
                OutNote n{head.onsetCs, dur, pitch, vel, true};
                n.fromChord = true;
                out.push_back(n);
                ++fireNotesOut;
                ++st.orchestraNotes;
            }
        }
        countCommittedForBias(head.onsetCs, p.plus && ! branch->notes.empty() ? 2 : 1); // block (+ leftover) committed
        ++st.precomputeHits;
        ++st.chordMatched;
        const int32_t bass = branch->block[1] - kOrch0;
        event("hit", head.onsetCs, head.pitch, p.k,
              "piano" + names + ": candidate "
                  + (branch->block.size() >= 4 ? GroupChord::label(bass, branch->block[2] - shape0())
                                               : "single " + std::to_string(bass))
                  + " matches");
    } else {
        // INFERENCE RULE: the chord from the piano notes; BASS and SHAPE are masked to it, the model picks the rest
        const auto inf = ChordTheory::infer(piano, lowest, p.k, keyWeights(head.onsetCs), avoid);
        ++st.inferSteps[static_cast<size_t>(std::clamp(inf.step, 0, 4))];
        FireLeft f{head.onsetCs, 0, kPianoLow, true, true, p.plus, p.k, false, -1};
        f.inferMask = ChordTheory::chordMask(inf.chord.type, inf.chord.root);
        fireLeft = f;
        ++st.fireDecoded;
        event("miss", head.onsetCs, head.pitch, p.k,
              std::string(pre.has_value() && pre->complete ? "no candidate matches" : "precompute not finished")
                  + "; piano" + names + ": inferred pitch-class mask " + std::to_string(f.inferMask) + " (step "
                  + std::to_string(inf.step) + ")"
                  + (avoid != 0 ? ", avoiding pitch-class mask " + std::to_string(avoid) : std::string()));
    }
    event("fire", head.onsetCs, p.k, static_cast<int32_t>(out.size()));
    firePlaced = static_cast<int32_t>(out.size());
    if (! fireLeft.has_value())
        firePlacedEvent(head.onsetCs, true);
    cur.exclHiCs = head.onsetCs + kMergeCs; // everything of this onset is in the block
    cur.chordOnCs = INT32_MIN;
    cur.chordCount = 0;
    cur.lastPianoCs = head.onsetCs;
    cur.afterExpired = false;
    cur.chainK = 0;
    pending.reset();
    dropPrecompute();
    return out;
}

auto GroupTokenEngine::fireChordStep() -> std::vector<OutNote> {
    std::vector<OutNote> out;
    auto &f = *fireLeft;
    const auto t0 = std::chrono::steady_clock::now();
    drawLog.clear();
    const int32_t playCs = f.noPiano ? std::max(nowCs, f.onsetCs) : f.onsetCs;
    bool failed = false;
    avoidPcs = clashMask(); // the veto, against the keys down now
    struct Off {
        uint16_t &m;
        ~Off() { m = 0; }
    } off{avoidPcs};
    if (f.needBlock) {
        const auto block = decodeBlock(tokens(), f.k, f.onsetCs, f.firstDur, f.inferMask);
        if (block.empty()) {
            failed = true;
        } else {
            out = writeBlock(block, f.onsetCs, playCs, fireNotesOut, false);
            fireNotesOut += static_cast<int32_t>(out.size());
        }
        f.needBlock = false;
    } else if (f.needLeftover) {
        // the leftover item: onset forced to the block's onset, then duration, pitch, velocity (or a group)
        auto note = drawBody(f.onsetCs, kPianoLow);
        if (note.has_value()) {
            note->draws = std::move(drawLog);
            drawLog.clear();
            Item it;
            it.kind = Kind::Orch;
            it.onsetCs = f.onsetCs;
            it.durationCs = note->durationCs;
            it.pitch = note->pitch;
            it.velocity = note->velocity;
            it.shape = note->shape;
            append(it);
            if (cfg.maxFireNotes <= 0 || fireNotesOut < cfg.maxFireNotes) {
                note->onsetCs = playCs;
                note->fromChord = true;
                out.push_back(*note);
                ++fireNotesOut;
                ++st.orchestraNotes;
            }
        } else {
            failed = true;
        }
        f.needLeftover = false;
    }
    st.fireDecodeMsTotal += msSince(t0);
    firePlaced += static_cast<int32_t>(out.size());
    if (failed || (! f.needBlock && ! f.needLeftover)) {
        if (! f.noPiano)
            firePlacedEvent(f.onsetCs, false);
        fireLeft.reset();
    }
    return out;
}

auto GroupTokenEngine::closeChordWindow(std::optional<int32_t> arrivalCs) -> std::vector<OutNote> {
    std::vector<OutNote> out;
    auto p = *pending;
    const int32_t close = p.hi(false);
    const auto writeExpired = [&] {
        Item it;
        it.kind = Kind::Expired;
        it.onsetCs = close;
        append(it);
        ++st.expired;
        cur.clockCs = std::max(cur.clockCs, close);
        cur.floorCs = std::max(cur.floorCs, close);
        cur.exclHiCs = cur.floorCs - 1;
        cur.chordOnCs = INT32_MIN;
        cur.freeFloorCs = close;
    };
    // 1. [LATE d] or [EXPIRED], drawn by the model (no LATE after maxLates). LATE d = the time from the close to the
    // piano's arrival: a piano onset already known to be past the close sets it (as training's true remaining
    // delay); otherwise the LATEs whose window has not passed yet (close + d + win > now) are allowed.
    const int32_t lateMax = std::clamp(cfg.maxLateCs, kGrid, kLateMax); // Nov 29 2026: the longest a LATE waits
    int32_t tok = kChordExpired;
    bool forced = false;
    bool chose = false;
    if (p.lates < cfg.maxLates) {
        if (arrivalCs.has_value() && *arrivalCs - close <= lateMax + p.win) {
            tok = lateToken(std::clamp(*arrivalCs - close, kGrid, lateMax));
            forced = true;
        } else {
            std::vector<std::pair<int32_t, int32_t>> ranges{{kChordExpired, kChordExpired + 1}};
            const int32_t dMin = std::max(kGrid, nowCs + 1 - close - p.win);
            if (dMin <= lateMax)
                ranges.push_back({lateToken(((dMin + kGrid - 1) / kGrid) * kGrid), kLate0 + lateMax / kGrid});
            const auto *l = logitsFor(tokens());
            if (l == nullptr)
                return out;
            tok = pick(*l, ranges, cfg.onsetTemperature, 0.0f);
            if (tok < 0)
                tok = kChordExpired;
            chose = true;
        }
    }
    if (tok != kChordExpired) {
        // a forced LATE (the piano onset is already known): the precomputed candidates are kept and matched against it
        // (Nov 29 2026: restarting the precompute here turned every forced LATE into a miss decoded live); they match
        // by pitch classes, so the LATE token in the context does not change them
        if (! forced)
            dropPrecompute();
        Item it;
        it.kind = Kind::Late;
        it.onsetCs = close;
        it.token = tok;
        append(it);
        ++st.lates;
        st.lateForced += forced ? 1 : 0;
        p.refCs = close;
        p.d = lateValue(tok);
        p.alts.clear();
        p.lates += 1;
        p.isLate = true;
        p.floorLo = close; // the window starts no earlier than the close
        p.anyOnset = cfg.lateAnyOnset;
        p.anyOnsetHi = close + lateMax + p.win; // no later than maxLateCs after the close
        pending = p;
        event("late", close, p.d, p.k,
              std::string(forced ? "d from the piano onset already in" : "d sampled")
                  + (p.anyOnset ? "; the next piano onset fires" : ""));
        if (! forced || ! pre.has_value())
            startPrecompute(); // the context gained the LATE and the target moved
        return out;
    }
    pending.reset();
    dropPrecompute();
    writeExpired();
    st.expiredChosen += chose ? 1 : 0;
    // 2. after [EXPIRED]: a WAIT (re-wait, same K) or the block's SDUR (give up; v1.4: the block starts with SDUR).
    // Only the choice is taken here: on a WAIT, drawEvent draws the WAIT from the same logits within the WAIT
    // range, with the WAITs whose window has passed by then masked.
    std::vector<std::pair<int32_t, int32_t>> ranges{{kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1}};
    const int32_t waitFloor = p.plus ? kWaitFloorPlus : kWaitFloor;
    const int32_t wMin = std::max({kGrid, waitFloor, nowCs + 1 - close - cfg.fireWindowCs});
    if (wMin <= maxWait())
        ranges.push_back({waitToken(((wMin + kGrid - 1) / kGrid) * kGrid), waitToken(maxWait()) + 1});
    int32_t next = -1;
    if (const auto *l = logitsFor(tokens()); l != nullptr)
        next = pick(*l, ranges, cfg.onsetTemperature, 0.0f);
    if (next >= kWait0 && next < kCount0) {
        cur.chainK = p.kToken;
        event("expired", close, p.d, p.k,
              "after " + std::to_string(p.lates) + " LATE: WAIT drawn, re-wait with the same K");
        return out;
    }
    // give up: the SDUR drawn (or, if the draw failed, drawn again by decodeBlock), then BASS/SHAPE/SVEL (+ leftover)
    cur.afterExpired = true;
    ++st.giveUps;
    event("expired", close, p.d, p.k, "after " + std::to_string(p.lates) + " LATE: SDUR drawn, the chord plays alone");
    fireNotesOut = 0;
    firePlaced = 0;
    fireLeft = FireLeft{close, 0, kPianoLow, true, true, p.plus, p.k, true, next >= kDur0 && next < kPiano0 ? next : -1};
    return out;
}

// ---------------------------------------------------------------- anticipation

auto GroupTokenEngine::startPrecompute() -> void {
    if (! pending.has_value())
        return;
    dropPrecompute();
    pre = Precompute{};
    pre->targetCs = pending->refCs + pending->d;
    pre->k = pending->k;
    pre->plus = pending->plus;
    ++st.precomputeStarted;
}

auto GroupTokenEngine::precomputeComplete() const -> bool { return pre.has_value() && pre->complete; }

auto GroupTokenEngine::anticipatedPitches() const -> std::vector<int32_t> {
    std::vector<int32_t> out;
    if (pre.has_value())
        for (const auto &b: pre->branches)
            out.push_back(b.pitch);
    return out;
}

auto GroupTokenEngine::scoreAnticipation(int32_t pitch) -> void {
    if (! pre.has_value() || pre->pianoProbs.size() != 88 || pitch < kPianoLow || pitch > kPianoHigh)
        return;
    const float pa = pre->pianoProbs[static_cast<size_t>(pitch - kPianoLow)];
    int rank = 1;
    for (const float x: pre->pianoProbs)
        rank += x > pa ? 1 : 0;
    ++st.anticipated;
    st.antTop1 += rank == 1 ? 1 : 0;
    st.antTop5 += rank <= 5 ? 1 : 0;
    event("anticipate", nowCs, pitch, rank);
}

auto GroupTokenEngine::dropPrecompute() -> void {
    if (pre.has_value() && ! pre->complete && ! pre->failed) {
        const auto &pc = *pre;
        precomputeTrace = {false, true, pc.targetCs, pc.k, pc.plus, pc.calls, pc.ms,
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pc.started).count(),
                           pc.inputMs, pc.callMs, pc.gapMs, pc.phase0};
        ++precomputeTraceSeq;
    }
    pre.reset();
}

auto GroupTokenEngine::precomputeStep() -> void {
    // the branches' draws are not the notes that will play (a fire places one branch): not logged
    struct NoDrawLog {
        bool &flag;
        explicit NoDrawLog(bool &f) : flag(f) { flag = false; }
        ~NoDrawLog() { flag = true; }
    } noDrawLog(recordDraws);
    auto &pc = *pre;
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t T = rel(pc.targetCs);
    // the trace: the gap before this call, and (at the scope's end, or in finish) the call itself
    pc.gapMs.push_back(std::chrono::duration<double, std::milli>(t0 - (pc.anyCall ? pc.lastEnd : pc.started)).count());
    pc.anyCall = true;
    struct CallTimer {
        Precompute &pc;
        std::chrono::steady_clock::time_point t0;
        bool done = false;
        auto close() -> void {
            if (done)
                return;
            done = true;
            pc.lastEnd = std::chrono::steady_clock::now();
            pc.callMs.push_back(std::chrono::duration<double, std::milli>(pc.lastEnd - t0).count());
        }
        ~CallTimer() { close(); }
    } callTimer{pc, t0};
    auto finish = [&](bool ok) {
        callTimer.close();
        precomputeTrace = {ok, false, pc.targetCs, pc.k, pc.plus, pc.calls, pc.ms + msSince(t0),
                           std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pc.started).count(),
                           pc.inputMs, pc.callMs, pc.gapMs, pc.phase0};
        ++precomputeTraceSeq;
        pc.ms += msSince(t0);
        pc.complete = ok;
        pc.failed = ! ok;
        if (ok) {
            ++st.precomputeCompleted;
            st.precomputeMsTotal += pc.ms;
        }
        char text[96];
        std::snprintf(text, sizeof text, "%s: %d %s x 5 branches, %d calls, %.1f ms inference, %.1f ms wall",
                      ok ? "precompute done" : "precompute failed", pc.k,
                      chordMode() ? (pc.plus ? "pc chord block + leftover" : "pc chord block") : "notes", pc.calls, pc.ms,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pc.started).count());
        event("precomputed", pc.targetCs, pc.k, ok ? 1 : 0, text);
    };
    const auto dims = backend->dims();
    if (pc.phase == 0) {
        // One batch-1 call on a copy of the KV state (the cache is left as it is): the target onset T and the
        // duration the piano note will be written with (the held-key estimate) -> the 88 piano keys.
        using SC = std::chrono::steady_clock;
        const auto ms = [](SC::time_point a, SC::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto &p0 = pc.phase0;
        p0.ran = true;
        const auto toks = tokens();
        p0.tokens = static_cast<int64_t>(toks.size());
        p0.committed = static_cast<int64_t>(std::min(committedLen(), toks.size()));
        p0.fedBefore = static_cast<int64_t>(cache->committedFed());
        const int cacheCallsBefore = cache->backendCalls();
        const int rollbacksBefore = cache->rollbacks(), rebuildsBefore = cache->rebuilds();
        const auto a = SC::now();
        const auto *state = cache->stateAfter(toks, std::min(committedLen(), toks.size()));
        const auto b = SC::now();
        p0.stateMs = ms(a, b);
        p0.cacheCalls = cache->backendCalls() - cacheCallsBefore;
        p0.cacheRollbacks = cache->rollbacks() - rollbacksBefore;
        p0.cacheRebuilds = cache->rebuilds() - rebuildsBefore;
        p0.fedAfter = static_cast<int64_t>(cache->committedFed());
        if (state == nullptr)
            return finish(false);
        StreamingKv::State s = *state;
        const auto c = SC::now();
        p0.copyMs = ms(b, c);
        p0.rows = s.rows;
        pc.durationCs = estimatedDuration(0);
        StreamingKv::evictForIncoming(s, dims, 2);
        const auto d = SC::now();
        p0.evictMs = ms(c, d);
        std::vector<float> lv;
        ++pc.calls;
        // chord mode: the target piano quad is always written with [DUR?] (a chord block follows it at once)
        const int32_t durTok = chordMode() ? kDurUnknown : kDur0 + q5(pc.durationCs);
        const bool ran = backend->run(s, {T, durTok}, pc.state, lv);
        const auto e = SC::now();
        p0.runMs = ms(d, e);
        struct PostTimer {
            double &out;
            SC::time_point t0;
            ~PostTimer() { out = std::chrono::duration<double, std::milli>(SC::now() - t0).count(); }
        } postTimer{p0.postMs, e};
        if (! ran || lv.size() < static_cast<size_t>(vocab()))
            return finish(false);
        float peak = kNegInf;
        for (int32_t p = kPianoLow; p <= kPianoHigh; ++p)
            peak = std::max(peak, lv[static_cast<size_t>(kPiano0 + p)]);
        pc.pianoProbs.assign(88, 0.0f);
        double total = 0;
        for (int32_t p = kPianoLow; p <= kPianoHigh; ++p) {
            const double e = std::exp(static_cast<double>(lv[static_cast<size_t>(kPiano0 + p)] - peak));
            pc.pianoProbs[static_cast<size_t>(p - kPianoLow)] = static_cast<float>(e);
            total += e;
        }
        for (auto &x: pc.pianoProbs)
            x = static_cast<float>(x / total);
        std::vector<int32_t> order(88);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kBranches, order.end(), [&](int32_t a, int32_t b) {
            return pc.pianoProbs[static_cast<size_t>(a)] > pc.pianoProbs[static_cast<size_t>(b)];
        });
        pc.branches.clear();
        std::string text;
        for (int i = 0; i < kBranches; ++i) {
            pc.branches.push_back(Branch{kPianoLow + order[static_cast<size_t>(i)], q8(lastPianoVelocity), {}});
            text += std::to_string(pc.branches.back().pitch) + " ";
        }
        event("anticipate", pc.targetCs, pc.durationCs, 0, "top 5: " + text);
        ++pc.phase;
        pc.ms += msSince(t0);
        if (! cfg.precompute)
            pc.failed = true; // anticipation only: no branches decoded
        return;
    }
    // Batched branches, one call per step:
    //   phase 1: tile, feed [piano pitch, piano velocity (the pianist's last), T]  -> duration
    //   then per orchestra note: [duration] -> pitch, [pitch] -> velocity, and [velocity, T] -> next duration
    std::vector<int64_t> feed;
    if (pc.phase == 1) {
        const bool tiled = StreamingKv::tileState(pc.state, dims, kBranches, pc.kv);
        if (! chordMode())
            pc.state = {}; // chord mode tiles it again for the chord candidates
        if (! tiled)
            return finish(false);
        for (const auto &b: pc.branches) {
            if (chordMode())
                feed.insert(feed.end(), {kPiano0 + b.pitch, kVel0 + b.velocity}); // -> the block's SDUR
            else
                feed.insert(feed.end(), {kPiano0 + b.pitch, kVel0 + b.velocity, T});
        }
    } else if (chordMode()) {
        // v1.4 group mode: per branch (its anticipated piano pitch already fed), the whole block, stage by stage:
        //   0 SDUR, 1 BASS, 2 SHAPE x N (k pitch classes) or, when k = 1, a velocity (a single note), 3 SVEL after a
        //   SHAPE, then the leftover (fed [.., T]): 4 duration, 5 pitch, 6 velocity (a single note).
        // The single-vs-group choice (k = 1) is made once for every branch (summed over them, weighted by
        // p(pitch)), so all branches feed the same number of tokens per batched call. score = p(pitch) p(BASS) p(SHAPE).
        const auto V = static_cast<size_t>(vocab());
        if (pc.logits.size() < V * kBranches)
            return finish(false);
        if (pc.phase == 2) {
            pc.stages = {0, 1, 2};
            for (auto &b: pc.branches) {
                b.block.clear();
                b.notes.clear();
                b.score = pc.pianoProbs[static_cast<size_t>(b.pitch - kPianoLow)];
            }
        }
        if (pc.stages.empty())
            return finish(true);
        const int stage = pc.stages.front();
        pc.stages.erase(pc.stages.begin());
        const auto row = [&](int b) {
            return std::vector<float>(pc.logits.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * V),
                                      pc.logits.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b + 1) * V));
        };
        const auto probOf = [](const std::vector<float> &lg, const std::vector<std::pair<int32_t, int32_t>> &ranges,
                               int32_t tok) -> double {
            float peak = kNegInf;
            for (const auto &[lo, hi]: ranges)
                for (int32_t t = lo; t < hi; ++t)
                    peak = std::max(peak, lg[static_cast<size_t>(t)]);
            double total = 0, mine = 0;
            for (const auto &[lo, hi]: ranges)
                for (int32_t t = lo; t < hi; ++t)
                    if (std::isfinite(lg[static_cast<size_t>(t)])) {
                        const double e = std::exp(static_cast<double>(lg[static_cast<size_t>(t)] - peak));
                        total += e;
                        mine += t == tok ? e : 0.0;
                    }
            return total > 0 ? mine / total : 0.0;
        };
        const bool biasDur = (stage == 0 || stage == 4) && cfg.durationBias;
        const bool biasPitch = (stage == 1 || stage == 5) && cfg.pitchBias;
        const auto history = biasDur || biasPitch ? orchestraHistory() : std::vector<int32_t>{};
        int32_t lo = kPianoLow;
        int32_t hi = kPianoHigh;
        clampToRegister(lo, hi);
        lo = std::min(lo, hi);
        std::vector<std::pair<int32_t, int32_t>> ranges;
        bool groupChoice = true;
        if (stage == 0 || stage == 4) {
            ranges = {{kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1}};
        } else if (stage == 1 || stage == 5) {
            ranges = {{kOrch0 + lo, kOrch0 + hi + 1}};
        } else if (stage == 2) {
            if (pc.k == 1) { // a single note or a monad: decided once
                auto both = shapeRanges(1);
                const auto vr = velocityRanges();
                both.insert(both.end(), vr.begin(), vr.end());
                double pShape = 0, pVel = 0;
                for (int b = 0; b < kBranches; ++b) {
                    const auto lg = row(b);
                    const double w = pc.branches[static_cast<size_t>(b)].score;
                    for (const auto &[a, z]: shapeRanges(1))
                        for (int32_t t = a; t < z; ++t)
                            pShape += w * probOf(lg, both, t);
                    for (const auto &[a, z]: vr)
                        pVel += w * probOf(lg, both, a);
                }
                groupChoice = pShape > pVel;
            }
            ranges = groupChoice ? shapeRanges(pc.k) : velocityRanges();
        } else { // 3 SVEL, 6 the leftover's velocity
            ranges = {{kVel0 + 8, kVel0 + 121}};
        }
        const int32_t step = (stage == 0 || stage == 4) ? 5 : ((stage == 3 || stage == 6) ? 8 : 1);
        for (int b = 0; b < kBranches; ++b) {
            auto &br = pc.branches[static_cast<size_t>(b)];
            auto lg = row(b);
            if (biasDur) {
                auto scheduler = durationScheduler;
                applyDurationBias(lg, history, pc.targetCs, scheduler);
            } else if (biasPitch) {
                auto scheduler = pitchScheduler;
                applyPitchBias(lg, history, pc.targetCs, scheduler);
            }
            if (stage == 0 || stage == 4)
                applyTdDurationTaper(lg); // no-op unless tapering
            const int32_t tok = (stage == 0 || stage == 4) ? pickDuration(lg, ranges)
                                                           : pick(lg, ranges, cfg.otherTemperature, cfg.minP, step);
            if (tok < 0)
                return finish(false);
            if (stage == 1 || stage == 2)
                br.score *= probOf(lg, ranges, tok);
            if (stage <= 3)
                br.block.push_back(tok);
            else if (stage == 4)
                br.notes.push_back({tok - kDur0, 0, 0});
            else if (stage == 5)
                br.notes.back()[1] = tok - kOrch0;
            else
                br.notes.back()[2] = tok - kVel0;
            // the leftover's onset T follows the block's last token
            const bool blockDone = stage == 3 || (stage == 2 && ! groupChoice);
            if (blockDone && pc.plus)
                feed.insert(feed.end(), {tok, T});
            else
                feed.push_back(tok);
        }
        if (stage == 2 && groupChoice)
            pc.stages.insert(pc.stages.begin(), 3); // SVEL after the SHAPE
        const bool blockDone = stage == 3 || (stage == 2 && ! groupChoice);
        if (blockDone) {
            if (! pc.plus)
                return finish(true); // every branch has its block: nothing more to feed
            pc.stages = {4, 5, 6};
        }
        if (stage == 6)
            return finish(true);
        if (pc.phase == 2) {
            std::string text;
            for (const auto &b: pc.branches)
                text += std::to_string(b.pitch) + " ";
            event("candidates", pc.targetCs, pc.k, 0, "one block per anticipated pitch: " + text);
        }
    } else {
        const auto V = static_cast<size_t>(kVocab);
        if (pc.logits.size() < V * kBranches)
            return finish(false);
        const int r = (pc.phase - 2) % 3; // what the last logits predict: 0 duration, 1 pitch, 2 velocity
        // The duration / pitch biases as at a decoded fire, from the committed orchestra notes only: a branch's
        // own notes are not committed (most branches are never played), so they change neither the
        // statistics nor the τ schedulers (copies here; countCommittedForBias counts them at the fire).
        const bool biasDur = r == 0 && cfg.durationBias;
        const bool biasPitch = r == 1 && cfg.pitchBias;
        std::vector<int32_t> history;
        if (biasDur || biasPitch)
            history = orchestraHistory();
        for (int b = 0; b < kBranches; ++b) {
            auto &br = pc.branches[static_cast<size_t>(b)];
            const auto row = static_cast<size_t>(b);
            std::vector<float> lg(pc.logits.begin() + static_cast<std::ptrdiff_t>(row * V),
                                  pc.logits.begin() + static_cast<std::ptrdiff_t>((row + 1) * V));
            if (biasDur) {
                auto scheduler = durationScheduler;
                applyDurationBias(lg, history, pc.targetCs, scheduler);
            } else if (biasPitch) {
                auto scheduler = pitchScheduler;
                applyPitchBias(lg, history, pc.targetCs, scheduler);
            }
            if (r == 0)
                applyTdDurationTaper(lg);
            if (r == 0) {
                const int32_t tok = pickDuration(lg, {{kDur0 + cfg.minDurationCs, kDur0 + cfg.maxDurationCs + 1}});
                br.notes.push_back({tok - kDur0, 0, 0});
                feed.push_back(tok);
            } else if (r == 1) {
                int32_t lo = br.notes.size() > 1 ? std::min(br.notes[br.notes.size() - 2][1] + 1, kPianoHigh)
                                                 : (isLine() ? cfg.bandLow : kPianoLow);
                int32_t hi = kPianoHigh;
                if (isLine()) {
                    lo = std::max(lo, cfg.bandLow);
                    hi = std::min(hi, cfg.bandHigh);
                }
                clampToRegister(lo, hi);
                lo = std::min(lo, hi);
                const int32_t tok = pick(lg, {{kOrch0 + lo, kOrch0 + hi + 1}}, cfg.otherTemperature, cfg.minP);
                br.notes.back()[1] = tok - kOrch0;
                feed.push_back(tok);
            } else {
                const int32_t tok = pick(lg, {{kVel0 + 8, kVel0 + 121}}, cfg.otherTemperature, cfg.minP, 8);
                br.notes.back()[2] = tok - kVel0;
                feed.insert(feed.end(), {tok, T});
            }
        }
        if (r == 2 && static_cast<int32_t>(pc.branches.front().notes.size()) >= pc.k)
            return finish(true); // the last velocity completes every branch: nothing more to feed
    }
    const int perBranch = static_cast<int>(feed.size()) / kBranches;
    StreamingKv::evictBatchForIncoming(pc.kv, dims, perBranch);
    StreamingKv::BatchState next;
    ++pc.calls;
    if (! backend->runBatched(pc.kv, feed, next, pc.logits))
        return finish(false);
    pc.kv = std::move(next);
    ++pc.phase;
    pc.ms += msSince(t0);
}

// ---------------------------------------------------------------- context window

auto GroupTokenEngine::maybeShrinkContext() -> void {
    // Onsets are written relative to baseCs and must stay below kOnsetMax: when the clock nears that
    // (a sparse context, a long pause), the base moves on and events older than 60 s go, as the legacy
    // stream rebases. Without it, onsets were clamped to 9999 about 100 s after the base.
    if (! items.empty() && nowCs + std::min(cfg.maxAheadCs, 1000) - baseCs > kOnsetMax - 200) {
        size_t cut = items.size();
        for (size_t i = 0; i < items.size(); ++i)
            if (isEvent(items[i].kind) && items[i].onsetCs >= nowCs - 6000) {
                cut = i;
                break;
            }
        if (pending.has_value() && cut > pending->waitItem) {
            pending.reset();
            dropPrecompute();
        }
        if (cut >= items.size()) {
            items.clear();
            before.clear();
            baseCs = nowCs;
        } else if (cut > 0) {
            baseCs = items[cut].onsetCs;
            items.erase(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(cut));
            before.erase(before.begin(), before.begin() + static_cast<std::ptrdiff_t>(cut));
            if (pending.has_value())
                pending->waitItem -= cut;
        } else {
            baseCs = items.front().onsetCs; // everything is recent: the base is the oldest event
        }
        if (cache != nullptr)
            cache->reset();
        ++st.contextRebuilds;
        return;
    }
    size_t total = 0;
    for (const auto &it: items)
        total += width(it);
    if (total <= cfg.maxTokens)
        return;
    // the prefill that follows a cut is the costliest call: not while a WAIT is pending (unless the context
    // is 25% over the limit)
    if (pending.has_value() && total <= cfg.maxTokens + cfg.maxTokens / 4)
        return;
    // drop the oldest items: keep <= keepTokens, starting on an event (piano / orchestra quad), never
    // past the pending WAIT (then the latest event boundary before it)
    const size_t limit = pending.has_value() ? std::min(pending->waitItem, items.size()) : items.size();
    size_t keep = total;
    size_t cut = 0;
    size_t fallback = 0;
    for (size_t i = 0; i < limit; ++i) {
        const auto &it = items[i];
        const bool boundary = isEvent(it.kind);
        if (boundary && i > 0) {
            if (keep <= cfg.keepTokens) {
                cut = i;
                break;
            }
            fallback = i;
        }
        keep -= width(it);
    }
    if (cut == 0)
        cut = fallback;
    if (cut == 0)
        return;
    baseCs = items[cut].onsetCs;
    items.erase(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(cut));
    before.erase(before.begin(), before.begin() + static_cast<std::ptrdiff_t>(cut));
    if (pending.has_value())
        pending->waitItem -= cut;
    if (cache != nullptr)
        cache->reset();
    ++st.contextRebuilds;
    if (pre.has_value())
        startPrecompute(); // its context changed
}

// ---------------------------------------------------------------- hybrid support

auto GroupTokenEngine::mirrorNote(const OutNote &note) -> void { mirrored.push_back(note); }

auto GroupTokenEngine::applyMirrored() -> void {
    if (mirrored.empty() || items.empty())
        return;
    // the other model's notes go in at their onsets, among what is written (the legacy Hybrid's order)
    int32_t first = INT32_MAX;
    std::vector<Item> add;
    for (const auto &n: mirrored) {
        Item it;
        it.kind = Kind::Orch;
        it.onsetCs = n.onsetCs;
        it.durationCs = q5(n.durationCs);
        it.pitch = std::clamp(n.pitch, kPianoLow, kPianoHigh);
        it.velocity = std::clamp(8 * ((n.velocity + 4) / 8), 8, 120);
        it.shape = n.shape; // v1.4: the other model's group stays a group (the same SHAPE x N offset)
        it.melody = cfg.melodySplit && n.melody;
        it.top = cfg.groupTop && n.shape >= 0 ? n.top : -1;
        add.push_back(it);
        first = std::min(first, n.onsetCs);
    }
    mirrored.clear();
    auto tail = takeAfter(first);
    tail.insert(tail.end(), add.begin(), add.end());
    reappend(std::move(tail));
}

auto GroupTokenEngine::interrupt() -> void {
    // The pending WAIT / COUNT leave the context: neither fired nor EXPIRED, they would stay unanswered,
    // which no training line has (a model-drawn one too, not only a line mode's provisional one).
    if (pending.has_value() && chordMode()) {
        // the WAIT, its K and any LATEs written for it (piano notes between them stay)
        for (size_t i = items.size(); i-- > pending->waitItem;)
            if (items[i].kind == Kind::Wait || items[i].kind == Kind::Count || items[i].kind == Kind::Late) {
                items.erase(items.begin() + static_cast<std::ptrdiff_t>(i));
                before.erase(before.begin() + static_cast<std::ptrdiff_t>(i));
            }
    } else if (pending.has_value()) {
        const size_t i = pending->waitItem;
        if (i + 1 < items.size() && items[i].kind == Kind::Wait && items[i + 1].kind == Kind::Count) {
            items.erase(items.begin() + static_cast<std::ptrdiff_t>(i), items.begin() + static_cast<std::ptrdiff_t>(i + 2));
            before.erase(before.begin() + static_cast<std::ptrdiff_t>(i), before.begin() + static_cast<std::ptrdiff_t>(i + 2));
        }
    }
    pending.reset();
    dropPrecompute();
    fireLeft.reset();
}

auto GroupTokenEngine::freeLineEndCs() const -> int32_t {
    int32_t end = INT32_MIN;
    for (const auto &n: freeLine)
        end = std::max(end, n.endCs); // a note cut but not yet settled still bounds: it may be sounding
    return end;
}

auto GroupTokenEngine::dropFreeLineFrom(int32_t fromCs, int32_t soundingCs) -> void {
    std::erase_if(freeLine, [&](const auto &n) { return n.onsetCs >= fromCs && n.onsetCs > soundingCs; });
}

auto GroupTokenEngine::settleCutFreeNotes(int32_t soundingCs) -> void {
    std::erase_if(freeLine, [&](const auto &n) { return n.cut && n.onsetCs > soundingCs; });
    for (auto &n: freeLine)
        n.cut = false;
}

auto GroupTokenEngine::dropGeneratedFrom(int32_t cutCs, int32_t soundingCs) -> void {
    dropFreeLineFrom(cutCs, soundingCs == INT32_MIN ? nowCs : std::max(soundingCs, nowCs));
    mirrored.erase(std::remove_if(mirrored.begin(), mirrored.end(), [cutCs](const auto &n) { return n.onsetCs >= cutCs; }),
                   mirrored.end());
    // Only the orchestra notes from the cut on go; piano notes after it are written back (the legacy rewind).
    const auto generated = [cutCs](const Item &it) {
        return (it.kind == Kind::Orch || it.kind == Kind::Chord) && it.onsetCs >= cutCs;
    };
    for (size_t i = 0; i < items.size(); ++i)
        if (generated(items[i])) {
            std::vector<Item> tail(items.begin() + static_cast<std::ptrdiff_t>(i), items.end());
            truncateTo(i);
            tail.erase(std::remove_if(tail.begin(), tail.end(), generated), tail.end());
            reappend(std::move(tail));
            return;
        }
}

auto GroupTokenEngine::absorb(int32_t stepNowCs) -> void {
    absorbing = true;
    nowCs = stepNowCs;
    if (! started)
        return;
    stepStartUs = steadyUs();
    stepClockBefore = cur.clockCs;
    struct End {
        GroupTokenEngine &e;
        ~End() { e.endStep(StepKind::Absorb); }
    } const end{*this};
    applyInput();
    applyMirrored();
    commitLongHolds();
    if (group.has_value() && nowCs >= group->headCs + closeAfterCs(*group))
        closeGroup();
    maybeShrinkContext();
    if (cancelFrom != INT32_MAX)
        settleCutFreeNotes(nowCs);
    cancelFrom = INT32_MAX; // the drawing model reports cuts
}

// ---------------------------------------------------------------- main step

auto GroupTokenEngine::endStep(StepKind kind) -> void {
    const int64_t end = steadyUs();
    if (cur.clockCs != stepClockBefore)
        clockSetUs = end;
    stepRing.push_back({stepStartUs, static_cast<double>(end - stepStartUs) / 1000.0, nowCs, kind});
    if (stepRing.size() > 1024)
        stepRing.erase(stepRing.begin(), stepRing.begin() + 256);
}

auto GroupTokenEngine::notePianoArrival(const PianoNote &n) -> void {
    for (auto it = pianoArrivals.rbegin(); it != pianoArrivals.rend(); ++it)
        if (n.onsetCs >= it->onsetCs && n.onsetCs - it->onsetCs <= (cfg.mergeLateNotes ? kMergeCs : cfg.groupCloseCs)) {
            ++it->notes;
            if (n.landedUs >= 0 && (it->landedUs < 0 || n.landedUs < it->landedUs))
                it->landedUs = n.landedUs;
            return;
        }
    pianoArrivals.push_back({n.onsetCs, n.landedUs, steadyUs(), 1});
    if (pianoArrivals.size() > 64)
        pianoArrivals.erase(pianoArrivals.begin(), pianoArrivals.begin() + 16);
}

auto GroupTokenEngine::recordWaitLag(int64_t drawStartUs, int callsBefore, int rollbacksBefore, int rebuildsBefore,
                                     int64_t fedBefore, double onsetLogitsMs, double countLogitsMs, int32_t d, int32_t k,
                                     bool chain) -> void {
    WaitLagTrace t;
    t.refCs = cur.clockCs;
    t.nowCs = nowCs;
    t.d = d;
    t.k = k;
    t.chain = chain;
    t.ref = t.refCs == lastFireOnsetCs ? "fire" : t.refCs == lastGroupOnsetCs ? "piano" : "orch";
    const auto ms = [&](int64_t from) { return static_cast<double>(drawStartUs - from) / 1000.0; };
    const PianoArrival *arrival = nullptr;
    for (const auto &a: pianoArrivals)
        if (a.onsetCs == t.refCs)
            arrival = &a;
    if (arrival != nullptr) {
        t.pianoNotes = arrival->notes;
        if (arrival->landedUs >= 0)
            t.keyMs = ms(arrival->landedUs);
        t.seenMs = ms(arrival->seenUs);
    }
    t.setInSameStep = cur.clockCs != stepClockBefore;
    t.setMs = ms(t.setInSameStep ? stepStartUs : clockSetUs);
    const int64_t from = arrival != nullptr ? (arrival->landedUs >= 0 ? arrival->landedUs : arrival->seenUs)
                                            : (t.setInSameStep ? stepStartUs : clockSetUs);
    double inSteps = 0;
    for (const auto &r: stepRing)
        if (r.startUs >= from) {
            ++t.steps;
            t.kindMs[static_cast<size_t>(r.kind)] += r.ms;
            ++t.kindSteps[static_cast<size_t>(r.kind)];
            inSteps += r.ms;
        }
    t.sameStepMs = ms(stepStartUs);
    t.outsideMs = std::max(0.0, ms(from) - inSteps - t.sameStepMs);
    t.drawMs = static_cast<double>(steadyUs() - drawStartUs) / 1000.0;
    t.onsetLogitsMs = onsetLogitsMs;
    t.countLogitsMs = countLogitsMs;
    if (cache != nullptr) {
        t.cacheCalls = cache->backendCalls() - callsBefore;
        t.cacheRollbacks = cache->rollbacks() - rollbacksBefore;
        t.cacheRebuilds = cache->rebuilds() - rebuildsBefore;
    }
    t.fedBefore = fedBefore;
    t.fromUs = from;
    t.drawStartUs = drawStartUs;
    t.tokens = static_cast<int64_t>(tokens().size());
    t.committed = static_cast<int64_t>(committedLen());
    waitLagTrace = std::move(t);
    ++waitLagTraceSeq;
}

auto GroupTokenEngine::step(int32_t stepNowCs) -> std::vector<OutNote> {
    stepStartUs = steadyUs();
    stepClockBefore = cur.clockCs;
    StepKind kind = StepKind::Idle;
    auto out = stepBody(stepNowCs, kind);
    endStep(kind);
    return out;
}

auto GroupTokenEngine::stepBody(int32_t stepNowCs, StepKind &kind) -> std::vector<OutNote> {
    const auto stepT0 = std::chrono::steady_clock::now();
    absorbing = false;
    nowCs = stepNowCs;
    std::vector<OutNote> out;
    if (! started || backend == nullptr)
        return out;
    out = applyInput();
    applyMirrored();
    commitLongHolds();
    if (! out.empty())
        kind = StepKind::Input;
    if (fireLeft.has_value() && fireLeft->chord && out.empty()) {
        kind = StepKind::Fire;
        return markChord(fireChordStep()); // the chord block, then the leftover, of a fire or a give-up
    }
    if (fireLeft.has_value() && out.empty()) {
        kind = StepKind::Fire;
        // the next stacked note of a fire
        const auto t0 = std::chrono::steady_clock::now();
        drawLog.clear();
        auto note = drawBody(fireLeft->onsetCs, fireLeft->minPitch);
        st.fireDecodeMsTotal += msSince(t0);
        if (note.has_value()) {
            note->draws = std::move(drawLog);
            drawLog.clear();
            Item it;
            it.kind = Kind::Orch;
            it.onsetCs = fireLeft->onsetCs;
            it.durationCs = note->durationCs;
            it.pitch = note->pitch;
            it.velocity = note->velocity;
            append(it);
            ++st.orchestraNotes;
            cur.lastOrchPitch = note->pitch;
            fireLeft->minPitch = std::min(note->pitch + 1, kPianoHigh);
            out.push_back(*note);
        }
        if (note.has_value())
            ++firePlaced;
        if (! note.has_value() || --fireLeft->left <= 0) {
            firePlacedEvent(fireLeft->onsetCs, false);
            fireLeft.reset();
        }
        return out;
    }
    if (group.has_value() && ! fireLeft.has_value() && nowCs >= group->headCs + closeAfterCs(*group)) {
        auto c = closeGroup();
        out.insert(out.end(), c.begin(), c.end());
        if (kind == StepKind::Idle)
            kind = StepKind::Close;
    }
    if (pending.has_value() && ! group.has_value()
        && nowCs > pending->hi(pending->provisional) + (pending->provisional ? 0 : cfg.expiryGraceCs)) {
        kind = StepKind::Close;
        auto e = expire();
        out.insert(out.end(), e.begin(), e.end());
        if (fireLeft.has_value() && fireLeft->chord) {
            // chord mode, given up: the chord block (and leftover) right away, before anything else is drawn
            auto c = markChord(fireChordStep());
            out.insert(out.end(), c.begin(), c.end());
            maybeShrinkContext();
            return out;
        }
    }
    if (! out.empty()) {
        maybeShrinkContext();
        return out;
    }
    if (pending.has_value()) {
        if (pre.has_value() && ! pre->complete && ! pre->failed) {
            pre->inputMs += msSince(stepT0); // this step's work before the call (the input, the mirrored notes)
            kind = StepKind::Precompute;
            precomputeStep();
        }
        return out;
    }
    if (group.has_value() || items.empty()) {
        if (group.has_value() && kind == StepKind::Idle)
            kind = StepKind::GroupOpen;
        return out; // a piano group is still being collected / no context yet
    }
    if (! isLine() && cur.clockCs > nowCs + cfg.drawAheadCs)
        return out; // far enough ahead
    if (cfg.startDelayCs > 0 && nowCs < startedAtCs + cfg.startDelayCs)
        return out; // the start delay: the piano only, nothing drawn yet
    kind = StepKind::Draw;
    out = drawEvent();
    maybeShrinkContext();
    return out;
}

// ---------------------------------------------------------------- Hybrid v1.6 (model 1)

auto GroupTokenEngine::pickOnset(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges)
    -> int32_t {
    onsetPickTopP = cfg.onsetTopP.has_value() ? *cfg.onsetTopP : -1.0f;
    struct Restore {
        float &x;
        ~Restore() { x = -1.0f; }
    } const restore{onsetPickTopP};
    return pick(logits, ranges, cfg.onsetTemperature, 0.0f);
}

auto GroupTokenEngine::shortenOrchestraNote(int32_t onsetCs, int32_t pitch, int32_t durationCs, bool longer) -> bool {
    const int32_t d = std::max(1, durationCs);
    bool found = false;
    const auto changes = [&](int32_t was) { return d < was || (longer && d > was); }; // longer: v1.6 R104 legato
    for (auto &n: mirrored)
        if (n.onsetCs == onsetCs && n.pitch == pitch && changes(n.durationCs)) {
            n.durationCs = d;
            found = true;
        }
    // an item in the middle of the context changes: the KV cache rolls back to it (CommittedScratchCache)
    for (auto &it: items)
        if ((it.kind == Kind::Orch || it.kind == Kind::Chord) && it.onsetCs == onsetCs && it.pitch == pitch
            && changes(it.durationCs)) {
            it.durationCs = std::max(kContextMinCs, (d / 5) * 5); // the 5 cs grid, floored; never under 100 ms
            found = true;
        }
    return found;
}
