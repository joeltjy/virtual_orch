// cont_ref: an independent sampler for v1.6's model 1 (cont_r5), outside the app's GroupTokenEngine, to tell what the
// model does on its own from what the app's engine adds. Only the ONNX call is shared (StreamingKv::OnnxBackend).
//
//   cont_ref --model cont_r5.onnx --prompt piano.txt --out notes.txt [--secs 25] [--seed 1]
//
// Rules, from rt_continuation_v16_cont_r5_step1400.md and docs/v1.6_continuation_docs.md (cont_sample.py's style):
//   tokens [onset][dur][pitch][vel]; onset = cs from the first prompt note (0..9999), dur 10000 + cs (5..995),
//   piano 11000 + p, accompaniment 11128 + p, melody 11256 + p, vel 11640 + v (v8 grid, 8..120);
//   an accompaniment chord is [onset][dur][BASS][SHAPE 11768..12095][TOP 11128 + highest][vel]; a plain
//   accompaniment note has no SHAPE (after BASS: SHAPE or vel);
//   per onset: melody (ascending) before accompaniment (ascending basses); no melody after accompaniment;
//   onset >= the last onset, at temperature 1 (no min-p); every other step min-p 0.05 then temperature 1.
// Not applied (the app's extras): the bank's TOP spans, register bounds, OD / CD, 12-note cap.
// piano.txt: "onset dur pitch vel" per line (cs). notes.txt: "onset dur pitch vel kind" (kind mel / acc / grp).

#include "VirtualOrch/reduction/StreamingKvCache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kDur0 = 10000, kPiano0 = 11000, kOrch0 = 11128, kMel0 = 11256, kVel0 = 11640, kShape0 = 11768,
              kShapeEnd = 12096;

struct Sampler {
    StreamingKv::OnnxBackend &model;
    StreamingKv::State kv;
    std::vector<float> logits;
    std::mt19937_64 rng;
    explicit Sampler(StreamingKv::OnnxBackend &m, uint64_t seed) : model(m), rng(seed) {}

    auto feed(const std::vector<int64_t> &ids) -> bool {
        // in chunks, evicting first (RoPE positions are cache slots)
        for (size_t i = 0; i < ids.size(); i += 64) {
            const std::vector<int64_t> part(ids.begin() + static_cast<long>(i), ids.begin() + static_cast<long>(std::min(ids.size(), i + 64)));
            StreamingKv::evictForIncoming(kv, model.dims(), static_cast<int>(part.size()));
            StreamingKv::State next;
            if (! model.run(kv, part, next, logits)) {
                std::cerr << model.lastError << "\n";
                return false;
            }
            kv = std::move(next);
        }
        return true;
    }
    /** cont_sample.pick: mask, min-p (vs the masked max), temperature 1. */
    auto pick(const std::vector<int> &allowed, double minP) -> int {
        double mx = -1e300;
        for (const int id: allowed)
            mx = std::max(mx, static_cast<double>(logits[static_cast<size_t>(id)]));
        std::vector<double> p(allowed.size());
        double z = 0;
        for (size_t i = 0; i < allowed.size(); ++i)
            z += p[i] = std::exp(static_cast<double>(logits[static_cast<size_t>(allowed[i])]) - mx);
        double pmax = 0;
        for (auto &x: p)
            pmax = std::max(pmax, x /= z);
        if (minP > 0)
            for (auto &x: p)
                if (x < minP * pmax)
                    x = 0;
        std::discrete_distribution<size_t> d(p.begin(), p.end());
        return allowed[d(rng)];
    }
};

auto range(int lo, int hi, int step = 1) -> std::vector<int> {
    std::vector<int> v;
    for (int i = lo; i < hi; i += step)
        v.push_back(i);
    return v;
}

} // namespace

int main(int argc, char **argv) {
    std::string modelPath, promptPath, outPath;
    double secs = 25;
    uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") modelPath = v;
        else if (k == "--prompt") promptPath = v;
        else if (k == "--out") outPath = v;
        else if (k == "--secs") secs = std::stod(v);
        else if (k == "--seed") seed = std::stoull(v);
    }
    if (modelPath.empty() || promptPath.empty() || outPath.empty()) {
        std::cerr << "usage: cont_ref --model M.onnx --prompt piano.txt --out notes.txt [--secs 25] [--seed 1]\n";
        return 2;
    }
    StreamingKv::OnnxBackend model;
    std::string error;
    if (! model.init(modelPath.c_str(), error)) {
        std::cerr << error << "\n";
        return 1;
    }
    struct N { int on, dur, pitch, vel; };
    std::vector<N> piano;
    {
        std::ifstream in(promptPath);
        N n{};
        while (in >> n.on >> n.dur >> n.pitch >> n.vel)
            piano.push_back(n);
    }
    std::sort(piano.begin(), piano.end(), [](const N &a, const N &b) { return a.on != b.on ? a.on < b.on : a.pitch < b.pitch; });
    const int base = piano.front().on;
    std::vector<int64_t> prompt;
    int lastOn = 0;
    for (const auto &n: piano) {
        lastOn = std::clamp(n.on - base, 0, 9999);
        const int v = std::clamp((n.vel + 4) / 8 * 8, 8, 120);
        prompt.insert(prompt.end(), {lastOn, kDur0 + std::clamp((n.dur + 2) / 5 * 5, 5, 995), kPiano0 + n.pitch, kVel0 + v});
    }
    Sampler s(model, seed);
    if (! s.feed(prompt))
        return 1;
    const int end = lastOn + static_cast<int>(secs * 100);
    const auto vels = range(kVel0 + 8, kVel0 + 121, 8);
    const auto durs = range(kDur0 + 5, kDur0 + 996);
    std::ofstream out(outPath);
    int melHi = -1, accHi = -1, cur = lastOn, notes = 0;
    while (true) {
        const int on = s.pick(range(cur, 10000), 0.0); // onset: temperature 1, no min-p
        if (on > end)
            break;
        if (on != cur)
            melHi = accHi = -1;
        cur = on;
        if (! s.feed({on}))
            return 1;
        const int dur = s.pick(durs, 0.05);
        if (! s.feed({dur}))
            return 1;
        std::vector<int> pitches;
        if (accHi < 0)
            for (int p = std::max(21, melHi + 1); p <= 108; ++p)
                pitches.push_back(kMel0 + p);
        for (int p = std::max(21, accHi + 1); p <= 108; ++p)
            pitches.push_back(kOrch0 + p);
        if (pitches.empty())
            continue;
        const int pt = s.pick(pitches, 0.05);
        if (! s.feed({pt}))
            return 1;
        const bool mel = pt >= kMel0;
        const int p = pt - (mel ? kMel0 : kOrch0);
        const char *kind = mel ? "mel" : "acc";
        int top = -1;
        if (! mel) {
            std::vector<int> next = range(kShape0, kShapeEnd);
            next.insert(next.end(), vels.begin(), vels.end());
            const int x = s.pick(next, 0.05);
            if (x >= kShape0) { // a group: SHAPE, then TOP above the bass
                if (! s.feed({x}))
                    return 1;
                top = s.pick(range(kOrch0 + p + 1, kOrch0 + 128), 0.05) - kOrch0;
                if (! s.feed({kOrch0 + top}))
                    return 1;
                kind = "grp";
            } else {
                if (! s.feed({x}))
                    return 1;
                out << on + base << " " << dur - kDur0 << " " << p << " " << x - kVel0 << " " << kind << "\n";
                accHi = p;
                ++notes;
                continue;
            }
        }
        const int v = s.pick(vels, 0.05);
        if (! s.feed({v}))
            return 1;
        out << on + base << " " << dur - kDur0 << " " << p << " " << v - kVel0 << " " << kind << (top >= 0 ? " top " + std::to_string(top) : "") << "\n";
        (mel ? melHi : accHi) = p;
        ++notes;
    }
    std::printf("%d notes\n", notes);
    return 0;
}
