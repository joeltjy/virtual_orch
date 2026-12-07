// r66_probe: replay a session's piano through v1.6's model 2 (R66::HarmEngine + the real ONNX model) and write every
// decision with its probabilities (HarmEngine::probe) for tools/r66_probe/viewer.html.
//
//   r66_probe --oplog oplog.jsonl.gz --out probe.jsonl [--model PATH.onnx] [--seed 1] [--quiet-ms 30] [--cpu] [--realtime]
//
// The oplog gives the keys (KEY_DOWN / KEY_UP, ms and cs), which model was on (RT_HYBRID), the pedal cuts (RT_CUT)
// and model 1's notes (RT_NOTE of an m1 RT_DRAW), mirrored into model 2's context as the app does. Model 2 steps
// while it was on and absorbs otherwise. The clock is the oplog's, the model is treated as instant (live, a model
// call takes time), so the replay's draws are model 2's choices on what was played, not a copy of the live run.
// Output (JSON lines): the probe's records, plus {"ev":"key"}, {"ev":"note"} (an emitted note), {"ev":"update"},
// {"ev":"live"} (model 2's notes in the live run, from its RT_DRAWs) and {"ev":"span"} (model 2 on).

#include <JuceHeader.h>

#include "VirtualOrch/reduction/R66Harm.h"
#include "VirtualOrch/reduction/R66HarmEngine.h"
#include "VirtualOrch/reduction/R66OnnxModel.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>

namespace {

struct Rec {
    double ms = 0;
    int32_t cs = 0;
    juce::var v;
};

auto arg(const juce::StringArray &a, const juce::String &k, const juce::String &def = {}) -> juce::String {
    const int i = a.indexOf(k);
    return i >= 0 && i + 1 < a.size() ? a[i + 1] : def;
}

auto kindName(R66::Kind k) -> const char * {
    return k == R66::Kind::Chord ? "chord" : k == R66::Kind::Mel ? "mel" : k == R66::Kind::Ped ? "ped" : "other";
}

} // namespace

int main(int argc, char **argv) {
    juce::ScopedJuceInitialiser_GUI juce;
    juce::StringArray a;
    for (int i = 1; i < argc; ++i)
        a.add(argv[i]);
    const auto oplogPath = arg(a, "--oplog");
    const auto outPath = arg(a, "--out");
    if (oplogPath.isEmpty() || outPath.isEmpty()) {
        std::printf("usage: r66_probe --oplog oplog.jsonl.gz --out probe.jsonl [--model PATH.onnx] [--seed 1] [--quiet-ms 30] [--cpu]\n");
        return 2;
    }
    const auto modelPath = arg(a, "--model",
                               juce::File::getSpecialLocation(juce::File::userDocumentsDirectory)
                                   .getChildFile("virtual_orch_models/rt_simultaneous_v16_harmfirst_pdmx_small_fp16.onnx")
                                   .getFullPathName());
    const auto seed = static_cast<uint64_t>(arg(a, "--seed", "1").getLargeIntValue());
    const double quietMs = arg(a, "--quiet-ms", "30").getDoubleValue();
    // --realtime: the clock also moves by what each model step takes (as live: a proposal still being computed when
    // the key comes is late); without it the model is instant
    const bool realtime = a.contains("--realtime");
    const bool cpu = a.contains("--cpu");
    const double extraStepMs = arg(a, "--step-ms", "0").getDoubleValue(); // --realtime: each step also takes this long (a slow GPU) // the app may hold the GPU (its batched calls then fail for memory)

    // ---- the oplog
    std::vector<Rec> recs;
    {
        juce::FileInputStream fin{juce::File{oplogPath}};
        if (! fin.openedOk()) {
            std::printf("cannot open %s\n", oplogPath.toRawUTF8());
            return 1;
        }
        juce::GZIPDecompressorInputStream gz(&fin, false, juce::GZIPDecompressorInputStream::gzipFormat);
        while (! gz.isExhausted()) {
            const auto line = gz.readNextLine();
            if (line.isEmpty())
                continue;
            const auto v = juce::JSON::parse(line);
            if (! v.isObject())
                continue;
            const auto op = v["op"].toString();
            if (op == "KEY_DOWN" || op == "KEY_UP" || op == "RT_HYBRID" || op == "RT_CUT" || op == "RT_NOTE" || op == "RT_DRAW"
                || op == "RUN_START")
                recs.push_back({static_cast<double>(v["t"]), static_cast<int>(v["clock"]), v});
        }
    }
    std::set<juce::String> m1, m2;
    for (const auto &r: recs)
        if (r.v["op"].toString() == "RT_DRAW")
            (r.v["model"].toString() == "m2" ? m2 : m1).insert(r.v["r"].toString());
    double t0 = -1;
    for (const auto &r: recs)
        if (r.v["op"].toString() == "RUN_START")
            t0 = r.ms; // clock 0 (the last run start)
    if (t0 < 0) {
        std::printf("no RUN_START\n");
        return 1;
    }
    std::vector<Rec> ev;
    for (const auto &r: recs)
        if (r.ms >= t0 && r.v["op"].toString() != "RUN_START")
            ev.push_back(r);
    std::stable_sort(ev.begin(), ev.end(), [](const Rec &x, const Rec &y) { return x.ms < y.ms; });

    std::ofstream out(outPath.toStdString());
    const auto line = [&](const std::string &s) { out << s << "\n"; };

    // ---- model 2
    R66::OnnxModel model;
    std::string error;
    if (! model.init(modelPath.toStdString(), error, 0, ! cpu, R66H::kVocab)) {
        std::printf("model: %s\n", error.c_str());
        return 1;
    }
    R66::HarmEngine engine;
    engine.setModel(&model);
    engine.setSeed(seed);
    engine.setPedal(false);
    engine.setMelPhrase(arg(a, "--melphr", "0.3").getDoubleValue()); // the app's "model2MelPhrase"
    engine.setMelCont(arg(a, "--melcont", "1.1").getDoubleValue());  // the app's "model2MelCont" (1.1 = off)
    engine.setGroupTiming(quietMs, 10);
    double wall = t0;
    engine.msClock = [&] { return wall; };
    engine.probe = line;
    engine.reset(0);

    std::map<int, std::pair<int32_t, int32_t>> down; // pitch -> (onset cs, vel)
    std::map<int64_t, std::pair<int32_t, int32_t>> sent; // event id -> (onset, dur)
    bool m2On = false;
    int32_t m2From = 0;
    size_t i = 0;
    const double end = ev.empty() ? t0 : ev.back().ms + 3000;
    int lastPct = -1;
    double stepMs = 0.0;
    for (wall = t0; wall <= end; wall += 2.0 + (realtime ? stepMs : 0.0)) {
        const auto cs = static_cast<int32_t>(std::floor((wall - t0) / 10.0));
        for (; i < ev.size() && ev[i].ms <= wall; ++i) {
            const auto &v = ev[i].v;
            const auto op = v["op"].toString();
            if (op == "KEY_DOWN") {
                const int p = v["pitch"], vel = v["vel"];
                down[p] = {ev[i].cs, vel};
                engine.noteOn(ev[i].cs, p, vel);
            } else if (op == "KEY_UP") {
                const int p = v["pitch"];
                if (down.count(p) != 0) {
                    const auto [on, vel] = down[p];
                    const int32_t d = std::max(1, ev[i].cs - on);
                    engine.noteOff(on, p, d);
                    line("{\"ev\":\"key\",\"t\":" + std::to_string(on) + ",\"d\":" + std::to_string(d) + ",\"pitch\":"
                         + std::to_string(p) + ",\"vel\":" + std::to_string(vel) + "}");
                    down.erase(p);
                }
            } else if (op == "RT_HYBRID") {
                const bool on = v["model"].toString() == "m2";
                if (on && ! m2On)
                    m2From = ev[i].cs;
                if (! on && m2On) {
                    engine.interrupt();
                    line("{\"ev\":\"span\",\"from\":" + std::to_string(m2From) + ",\"to\":" + std::to_string(ev[i].cs) + "}");
                }
                m2On = on;
            } else if (op == "RT_CUT") {
                engine.dropGeneratedFrom(static_cast<int>(v["from"]));
            } else if (op == "RT_NOTE") {
                const auto r = v["r"].toString();
                if (! m2On && (m1.count(r) != 0 || v["model"].toString().isEmpty() || v["model"].toString() == "m1"))
                    engine.mirror(v["onset"], v["dur"], v["pitch"], v["vel"], false, -1);
            } else if (op == "RT_DRAW" && v["model"].toString() == "m2") {
                line("{\"ev\":\"live\",\"t\":" + std::to_string(static_cast<int>(v["onset"])) + ",\"d\":"
                     + std::to_string(static_cast<int>(v["dur"])) + ",\"pitch\":" + std::to_string(static_cast<int>(v["pitch"]))
                     + ",\"kind\":\"" + v["kind"].toString().toStdString() + "\"}");
            }
        }
        const auto tStep = std::chrono::steady_clock::now();
        const auto o = m2On ? engine.step(cs) : engine.absorb(cs, true);
        stepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStep).count();
        if (m2On && extraStepMs > 0.0 && stepMs > 0.5)
            stepMs += extraStepMs; // a step that ran the model
        if (m2On && realtime && stepMs > 0.5)
            line("{\"ev\":\"step\",\"now\":" + std::to_string(cs) + ",\"ms\":" + std::to_string(stepMs) + "}");
        for (const auto &n: o.notes) {
            sent[n.eventId] = {n.onsetCs, n.durationCs};
            line("{\"ev\":\"note\",\"now\":" + std::to_string(cs) + ",\"id\":" + std::to_string(n.eventId) + ",\"kind\":\""
                 + kindName(n.kind) + "\",\"t\":" + std::to_string(n.onsetCs) + ",\"d\":" + std::to_string(n.durationCs)
                 + ",\"pitch\":" + std::to_string(n.pitch) + ",\"vel\":" + std::to_string(n.velocity) + "}");
        }
        for (const auto &u: o.updates)
            if (u.external.empty())
                line("{\"ev\":\"update\",\"now\":" + std::to_string(cs) + ",\"id\":" + std::to_string(u.eventId) + ",\"t\":"
                     + std::to_string(u.onsetCs) + ",\"d\":" + std::to_string(u.durationCs) + "}");
        if (! engine.lastError.empty()) {
            std::printf("engine: %s\n", engine.lastError.c_str());
            engine.lastError.clear();
        }
        const int pct = static_cast<int>(100.0 * (wall - t0) / std::max(1.0, end - t0));
        if (pct / 10 != lastPct / 10) {
            std::printf("%d%%\n", pct);
            std::fflush(stdout);
            lastPct = pct;
        }
    }
    if (m2On)
        line("{\"ev\":\"span\",\"from\":" + std::to_string(m2From) + ",\"to\":" + std::to_string(static_cast<int>((end - t0) / 10)) + "}");
    const auto &st = engine.stats();
    std::printf("proposals %d held %d sounded %d dropNoCandidate %d dropMinP %d melPre %d melAfter %d cutClash %d\n", st.proposals,
                st.held, st.soundedHeld, st.dropNoCandidate, st.dropMinP, st.melPre, st.melAfter, st.cutClash);
    std::printf("melCont %d melContNone %d\n", st.melCont, st.melContNone);
    std::printf("model_ms %.0f topk_calls %d topk_ms %.0f topk_model_ms %.0f\n", st.modelMs, st.topkCalls, st.topkMs, st.topkModelMs);
    out.close();
    std::fflush(stdout);
    std::_Exit(0); // as sample_render: skip the ONNX / JUCE teardown (it crashed at exit)
}
