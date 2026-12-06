// Hybrid v1.5: R66::Engine (model 2) driven through a piano window with the real ONNX model, outside the app:
// a simulated clock, the piano notes fed when the clock reaches them (r66_replay.replay's honest loop, live).
//   g++ -std=c++17 -O2 -I app/include -I $ORT/include tools/r66_engine_replay.cpp app/source/reduction/R66Rules.cpp \
//       app/source/reduction/R66Engine.cpp app/source/reduction/R66OnnxModel.cpp -L $ORT/lib -lonnxruntime -o r66_replay
//   ./r66_replay MODEL.onnx PIANO.txt OUT.txt [seed] [threads] [realtime 0/1]
// PIANO.txt: "on off pitch velocity" per line (cs). OUT.txt: N id kind on dur pitch vel fb / U id onset dur / stats.
// realtime 1: the clock advances by the time the model calls take (as live); 0: one cs per idle step.
#include "VirtualOrch/reduction/R66Engine.h"
#include "VirtualOrch/reduction/R66OnnxModel.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    if (argc < 4) {
        std::cerr << "usage: r66_replay MODEL.onnx PIANO.txt OUT.txt [seed] [threads] [realtime]\n";
        return 2;
    }
    const uint64_t seed = argc > 4 ? std::stoull(argv[4]) : 0;
    const int threads = argc > 5 ? std::stoi(argv[5]) : 4;
    const bool realtime = argc > 6 && std::stoi(argv[6]) != 0;
    R66::OnnxModel model;
    std::string error;
    if (! model.init(argv[1], error, threads, false)) { // the CPU only (no GPU jobs on shared login machines)
        std::cerr << error << "\n";
        return 1;
    }
    struct P {
        int32_t on, off, pitch, vel;
    };
    std::vector<P> piano;
    {
        std::ifstream in(argv[2]);
        P p{};
        while (in >> p.on >> p.off >> p.pitch >> p.vel)
            piano.push_back(p);
    }
    std::sort(piano.begin(), piano.end(), [](const P &a, const P &b) { return a.on < b.on; });
    if (piano.empty())
        return 1;
    R66::Engine engine;
    engine.setModel(&model);
    engine.setSeed(seed);
    const int32_t start = piano.front().on - 50;
    const int32_t end = std::max_element(piano.begin(), piano.end(), [](const P &a, const P &b) { return a.off < b.off; })->off + 100;
    engine.reset(start);
    std::ofstream out(argv[3]);
    size_t next = 0;
    int32_t now = start;
    double lag = 0; // realtime: cs owed by model calls
    int steps = 0;
    const auto t0 = std::chrono::steady_clock::now();
    while (now < end) {
        while (next < piano.size() && piano[next].on <= now) {
            engine.noteOn(piano[next].on, piano[next].pitch, piano[next].vel);
            engine.noteOff(piano[next].on, piano[next].pitch, std::max(1, piano[next].off - piano[next].on));
            ++next;
        }
        const int before = engine.stats().proposals;
        const auto s0 = std::chrono::steady_clock::now();
        const auto o = engine.step(now);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
        ++steps;
        if (! engine.lastError.empty()) {
            std::cerr << "error at " << now << ": " << engine.lastError << "\n";
            return 1;
        }
        for (const auto &n: o.notes)
            out << "N " << n.eventId << " " << static_cast<int>(n.kind) << " " << n.onsetCs << " " << n.durationCs << " "
                << n.pitch << " " << n.velocity << " " << (n.fallback ? 1 : 0) << " " << now << "\n";
        for (const auto &u: o.updates)
            out << "U " << u.eventId << " " << u.onsetCs << " " << u.durationCs << " " << now << "\n";
        if (realtime) {
            lag += ms / 10.0;
            const auto adv = static_cast<int32_t>(lag);
            lag -= adv;
            now += std::max(adv, engine.stats().proposals == before ? 1 : 0);
        } else if (engine.stats().proposals == before) {
            now += 1;
        }
    }
    const auto &st = engine.stats();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    out << "S steps " << steps << " proposals " << st.proposals << " rejects " << st.rejects << " clock_adv "
        << st.clockAdvances << " guard " << st.guard << " held " << st.held << " sounded_held " << st.soundedHeld
        << " drop_nocand " << st.dropNoCandidate << " drop_noonset " << st.dropNoOnset << " doubled " << st.doubled
        << " double_refused " << st.doubleRefused << " cut_clash " << st.cutClash << " mel_semi_drop " << st.melSemiDrop
        << " mel_semi_cut " << st.melSemiCut << " reencodes " << st.reencodes << " slides " << st.slides << " model_ms "
        << st.modelMs << " topk_ms " << st.topkMs << " wall_s " << wall << " seconds " << (end - start) / 100.0 << "\n";
    std::cerr << "done: " << st.proposals << " proposals, " << wall << " s for " << (end - start) / 100.0 << " s of music\n";
    return 0;
}
