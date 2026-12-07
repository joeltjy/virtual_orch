// sample_render: play a piano MIDI file into the real app pipeline (reduction RT + orchestration OT + playback),
// headless and in real time, with a version's preset and the viewer's settings, and write the operation log.
// The sample viewer (tools/sample_viewer) runs it on every Generate and reads the RT notes, the OT notes, the
// MIDI out and every draw's top 10 from the oplog.
//
//   sample_render --app APP_DIR --system v1.1|v1.2|v1.2_r4|v1.3|v1.4 --input piano.mid --oplog out.jsonl.gz
//                 [--models DIR] [--mode simultaneous|continuation] [--prompt-s 5] [--seconds 15]
//                 [--tail-s 3] [--settings settings.json]
//
// APP_DIR: the repo's app/ folder (presets/version*.json, the model configs hybrid_v*.json).
// --models: the ONNX folder (default ~/Documents/virtual_orch_models, as the app).
// simultaneous: the whole input is played; the run ends --tail-s after its last note. The first --prompt-s are the
//               piano's alone: no model draws before then (both listen).
// continuation: only the notes that start in the first --prompt-s are played (cut at --prompt-s), then the piano is
//   silent for --seconds: the hybrid's model 1 (piano-silent side) continues from the cut (it draws nothing before
//   it: setSilentStartDelayMs). Model 2 is kept off (its start delay
//   is set past the end), so everything the orchestra plays is model 1's.
// --settings (JSON, all optional): {"logitAdjustments": {...preset format...}, "td": 8..128 | "auto",
//   "outputTemperatures": [a, b, c], "startDelayMs": n, "orchestrationMode": "jam" | "accompaniment",
//   "instruments": [OT instrument ids] (default: the Grand preset's), "moodPreset": "Solemn" ... (instruments, TD,
//   register; overrides "td" and "instruments"), "presetRegisterMix": bool (unused since the presets set pitch bounds; the viewer no longer sends it), "forceTd": bool (a preset with "td" over its
//   own), "tdSlope": "estimated" (option B, default) | "legacy", "tdSplit": bool (v1.4 OD / CD, default true), "odTarget": n and "cdTarget": x (set OD / CD directly: over the TD and the preset; 0 = from the TD), "outerVoicesOutward": bool, "oneInstrumentPerOctave": bool, "sustainPedal": bool (send the file's CC64:
//   the app reads the pianos' pedal as its pause pedal; default false)}
//
// Progress goes to stdout (unbuffered). Exit 0 when the oplog was written.

#include <JuceHeader.h>
#include "VirtualOrch/reduction/ChordTemplates.h"

#include "VirtualOrch/DensitySplit.h"
#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/MoodPresets.h"
#include "VirtualOrch/RegisterMix.h"
#include "VirtualOrch/reduction/TdController.h"
#include "VirtualOrch/OpLog.h"
#include "VirtualOrch/SessionLog.h"
#include "VirtualOrch/TemporalDensity.h"
#include "VirtualOrch/CurrentKey.h"
#include "VirtualOrch/UserSettings.h"
#include "VirtualOrch/reduction/InformativeWaitReductionTransformer.h"

#include <chrono>
#include <cstdio>
#include <deque>
#include <functional>
#include <mutex>
#include <set>
#include <thread>

namespace {

class NullOutput : public OutputProcessor {
public:
    void send(NoteOnEvent) override {}
    void send(NoteOffEvent) override {}
};

struct InputEvent {
    double ms;
    juce::MidiMessage message;
};

auto fail(const juce::String &why) -> int {
    std::printf("error: %s\n", why.toRawUTF8());
    std::fflush(stdout);
    std::_Exit(2);
}

auto parseFile(const juce::File &f) -> juce::var {
    if (! f.existsAsFile())
        fail("missing " + f.getFullPathName());
    auto v = juce::JSON::parse(f);
    if (! v.isObject())
        fail("cannot parse " + f.getFullPathName());
    return v;
}

/** Overlay b's properties on a (one level deep for objects, as the preset's logitAdjustments.model). */
auto merge(juce::var a, const juce::var &b) -> juce::var {
    if (! b.isObject())
        return a;
    if (! a.isObject())
        a = juce::var(new juce::DynamicObject());
    for (const auto &p: b.getDynamicObject()->getProperties()) {
        if (p.value.isObject() && a[p.name].isObject())
            a.getDynamicObject()->setProperty(p.name, merge(a[p.name], p.value));
        else
            a.getDynamicObject()->setProperty(p.name, p.value);
    }
    return a;
}

/** Note on / off (and CC64 when asked) of every track, in ms from the file's start. */
auto readInput(const juce::File &file, bool pedal, double cutMs) -> std::vector<InputEvent> {
    juce::FileInputStream in(file);
    juce::MidiFile midi;
    if (! in.openedOk() || ! midi.readFrom(in))
        fail("cannot read " + file.getFullPathName());
    midi.convertTimestampTicksToSeconds();
    std::vector<InputEvent> out;
    for (int t = 0; t < midi.getNumTracks(); ++t) {
        const auto *track = midi.getTrack(t);
        for (int i = 0; i < track->getNumEvents(); ++i) {
            auto m = track->getEventPointer(i)->message;
            const bool note = m.isNoteOnOrOff();
            const bool cc = pedal && m.isController() && m.getControllerNumber() == 64;
            if (! note && ! cc)
                continue;
            m.setChannel(1);
            out.push_back({m.getTimeStamp() * 1000.0, m});
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const InputEvent &a, const InputEvent &b) {
        if (a.ms != b.ms)
            return a.ms < b.ms;
        return a.message.isNoteOff() && ! b.message.isNoteOff(); // offs first at one time
    });
    if (cutMs < 0)
        return out;
    // continuation: keep the notes that start before the cut; release every key (and the pedal) at the cut
    std::vector<InputEvent> kept;
    std::set<int> down;
    for (const auto &e: out) {
        if (e.ms >= cutMs)
            break;
        if (e.message.isNoteOnOrOff()) {
            if (e.message.isNoteOn())
                down.insert(e.message.getNoteNumber());
            else
                down.erase(e.message.getNoteNumber());
        }
        kept.push_back(e);
    }
    for (const int p: down)
        kept.push_back({cutMs, juce::MidiMessage::noteOff(1, p)});
    if (pedal)
        kept.push_back({cutMs, juce::MidiMessage::controllerEvent(1, 64, 0)});
    return kept;
}

auto silentFileOf(const juce::var &config, const juce::File &models) -> juce::File {
    auto stem = config.getProperty("silentOnnx", {}).toString().trim();
    if (stem.endsWithIgnoreCase(".onnx"))
        stem = stem.dropLastCharacters(5);
    return models.getChildFile(stem + ".onnx");
}

auto bankFileOf(const juce::var &config, const juce::File &models, const juce::File &configFile) -> juce::File {
    const auto path = config.getProperty("voicingBank", {}).toString().trim();
    if (path.isEmpty())
        return {};
    juce::File f = juce::File::isAbsolutePath(path) ? juce::File(path) : models.getChildFile(path);
    if (! f.existsAsFile())
        f = models.getChildFile(juce::File(path).getFileName());
    if (! f.existsAsFile())
        f = configFile.getSiblingFile(juce::File(path).getFileName());
    return f;
}

} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    juce::ScopedJuceInitialiser_GUI juce;
    juce::File appDir, input, oplog, settingsFile;
    juce::File models = juce::File::getSpecialLocation(juce::File::userDocumentsDirectory).getChildFile("virtual_orch_models");
    juce::String system = "v1.2", mode = "simultaneous";
    double promptS = 5.0, seconds = 15.0, tailS = 3.0;
    for (int i = 1; i < argc; ++i) {
        const juce::String a(argv[i]);
        const auto next = [&]() -> juce::String { return i + 1 < argc ? juce::String(argv[++i]) : juce::String(); };
        if (a == "--app") appDir = juce::File(next());
        else if (a == "--models") models = juce::File(next());
        else if (a == "--system") system = next();
        else if (a == "--mode") mode = next();
        else if (a == "--input") input = juce::File(next());
        else if (a == "--oplog") oplog = juce::File(next());
        else if (a == "--settings") settingsFile = juce::File(next());
        else if (a == "--prompt-s") promptS = next().getDoubleValue();
        else if (a == "--seconds") seconds = next().getDoubleValue();
        else if (a == "--tail-s") tailS = next().getDoubleValue();
        else fail("unknown argument " + a);
    }
    if (appDir == juce::File() || input == juce::File() || oplog == juce::File())
        fail("usage: sample_render --app APP_DIR --system v1.2 --input piano.mid --oplog out.jsonl.gz [...]");
    const bool continuation = mode == "continuation";
    const auto settings = settingsFile == juce::File() ? juce::var(new juce::DynamicObject()) : parseFile(settingsFile);

    // ---- the version's preset and model config (as MainComponent::updateModel / applyPreset)
    auto preset = parseFile(appDir.getChildFile("presets/version" + system.trimCharactersAtStart("v") + ".json"));
    const auto configFile = appDir.getChildFile(preset["model"].toString() + ".json");
    const auto config = parseFile(configFile);
    const int type = static_cast<int>(config.getProperty("reductionType", 0));
    if (settings.hasProperty("logitAdjustments"))
        preset.getDynamicObject()->setProperty("logitAdjustments", merge(preset["logitAdjustments"], settings["logitAdjustments"]));
    if (settings.hasProperty("outputTemperatures"))
        preset.getDynamicObject()->setProperty("outputTemperatures", settings["outputTemperatures"]);
    if (settings.hasProperty("orchestrationMode"))
        preset.getDynamicObject()->setProperty("orchestrationMode", settings["orchestrationMode"]);

    auto session = std::make_unique<AppSession>();
    AppSession &s = *session;
    // No message loop here: what the session posts to the message thread runs in the main loop below.
    std::mutex postedLock;
    std::deque<std::function<void()>> posted;
    s.postToMessageThread = [&](std::function<void()> f) {
        const std::lock_guard<std::mutex> g(postedLock);
        posted.push_back(std::move(f));
    };
    const auto pump = [&] {
        for (;;) {
            std::function<void()> f;
            {
                const std::lock_guard<std::mutex> g(postedLock);
                if (posted.empty())
                    return;
                f = std::move(posted.front());
                posted.pop_front();
            }
            f();
        }
    };

    s.modelConfig.outputInstruments.clear();
    if (auto *ins = config.getProperty("outputInstruments", juce::var()).getArray())
        for (int32_t id: *ins)
            s.modelConfig.outputInstruments.emplace(id, OutputInstrumentConfig{false, false, 36, 120});
    s.modelConfig.reductionContextNotes = juce::jmax(1, static_cast<int32_t>(config.getProperty("contextNotes", 160)));
    const auto modelFile = models.getChildFile(config["onnx"].toString() + ".onnx");
    const auto silentFile = silentFileOf(config, models);
    const auto bank = bankFileOf(config, models, configFile);
    // continuation: model 2 never starts within the run
    const int32_t runMs = static_cast<int32_t>((continuation ? promptS + seconds : 0.0) * 1000.0);
    // simultaneous: the first --prompt-s are the piano's alone (both models listen), Nov 29 2026; model 2's own start
    // delay ("startDelayMs") counts from the run's start and only matters when longer
    const int32_t leadInMs = static_cast<int32_t>(promptS * 1000.0);
    const int32_t startDelay = continuation ? runMs + 60000
                                            : std::max(leadInMs, static_cast<int32_t>(settings.getProperty("startDelayMs", config.getProperty("startDelayMs", 3000))));
    // continuation: model 1 listens to the prompt and plays from the cut; simultaneous: it listens through the lead-in
    const int32_t silentDelay = leadInMs;
    std::printf("system %s (type %d): %s + %s\n", system.toRawUTF8(), type, silentFile.getFileName().toRawUTF8(),
                modelFile.getFileName().toRawUTF8());
    if (! modelFile.existsAsFile() || ! silentFile.existsAsFile())
        fail("model files missing in " + models.getFullPathName());
    if (type == 13 || type == 15) { // v1.4, and v1.6 (the same tokens; v1.6's sampling is fixed in code)
        s.setMusicModelArch(type == 15 ? MusicModelArch::DenseHybridV16 : MusicModelArch::DenseHybridGroup);
        auto &hy = type == 15 ? s.reductionTransformerHybridV16 : s.reductionTransformerHybridGroup;
        if (type == 15)
            hy.setModel1Tokens(static_cast<bool>(config.getProperty("model1Melody", false)),
                               static_cast<bool>(config.getProperty("model1Top", false)));
        hy.setWaitMode(static_cast<GroupTokenEngine::Mode>(
            InformativeWaitReductionTransformer::modeFromName(config.getProperty("iwMode", "unconstrained").toString())));
        hy.setPrecompute(static_cast<bool>(config.getProperty("precompute", true)));
        hy.setMinWaitCs(static_cast<int32_t>(config.getProperty("minWaitCs", 0)));
        hy.setShortWaitRedraw(static_cast<bool>(config.getProperty("shortWaitRedraw", false)));
        hy.setStartDelayMs(startDelay);
        hy.setSilentStartDelayMs(silentDelay);
        // model 2's longest WAIT ("model2MaxWaitMs"; 0 = the vocabulary's 3 s), Nov 29 2026. Here and below: the viewer's
        // settings, else the model JSON's (hybrid_v14*.json, as the app reads them), else the built-in default
        hy.setMaxWaitCs(static_cast<int32_t>(settings.getProperty("model2MaxWaitMs", config.getProperty("model2MaxWaitMs", 0))) / 10);
        std::printf("v1.4 model 2 longest WAIT: %d ms\n", static_cast<int>(settings.getProperty("model2MaxWaitMs", config.getProperty("model2MaxWaitMs", 0))));
        // how long model 2 keeps a piano group open ("pianoGroupCloseMs", default 50 = the training merge), Nov 30 2026
        hy.setPianoGroupCloseCs(static_cast<int32_t>(settings.getProperty("pianoGroupCloseMs", config.getProperty("pianoGroupCloseMs", 50))) / 10);
        std::printf("v1.4 model 2 piano group close: %d ms\n", static_cast<int>(settings.getProperty("pianoGroupCloseMs", config.getProperty("pianoGroupCloseMs", 50))));
        hy.setPianoLateMerge(static_cast<bool>(settings.getProperty("pianoLateMerge", config.getProperty("pianoLateMerge", false))));
        {
            const int firedMs = static_cast<int>(settings.getProperty("firedGroupCloseMs", config.getProperty("firedGroupCloseMs", -1)));
            hy.setFiredGroupCloseCs(firedMs < 0 ? -1 : firedMs / 10);
            const int baseMs = static_cast<int>(settings.getProperty("waitMinBaseMs", config.getProperty("waitMinBaseMs", 40)));
            const int perNoteMs = static_cast<int>(settings.getProperty("waitMinPerNoteMs", config.getProperty("waitMinPerNoteMs", 40)));
            hy.setWaitMinimum(baseMs / 10, perNoteMs / 10);
            const int dropOnsets = static_cast<int>(settings.getProperty("model2DropWaitOnsets", config.getProperty("model2DropWaitOnsets", 0)));
            const int dropMs = static_cast<int>(settings.getProperty("model2DropWaitMs", config.getProperty("model2DropWaitMs", 500)));
            hy.setDropWait(dropOnsets, dropMs / 10);
            std::printf("v1.4 model 2 drops a WAIT after %d onsets and %d ms (0 onsets = off)\n", dropOnsets, dropMs);
            std::printf("v1.4 model 2 fired group close: %d ms; WAIT minimum %d + %d ms x notes\n", firedMs, baseMs, perNoteMs);
        }
        std::printf("v1.4 model 2 late notes merged into the closed group: %s\n",
                    static_cast<bool>(settings.getProperty("pianoLateMerge", config.getProperty("pianoLateMerge", false))) ? "yes" : "no");
        hy.setDecodeGroupsAtRt(true); // for now: groups decoded at the RT, the OT gets their notes
        hy.setVoicingBank(nullptr);
        if (bank != juce::File())
            hy.loadVoicingBank(bank.getFullPathName().toStdString());
        if (! hy.init(silentFile.getFullPathName().toRawUTF8(), modelFile.getFullPathName().toRawUTF8()))
            fail(juce::String(hy.label()) + " init: " + juce::String(hy.lastInitError));
    } else if (type == 12) {
        s.setMusicModelArch(MusicModelArch::DenseHybridChordToken);
        auto &hy = s.reductionTransformerHybridChord;
        hy.setWaitMode(static_cast<ChordTokenEngine::Mode>(
            InformativeWaitReductionTransformer::modeFromName(config.getProperty("iwMode", "unconstrained").toString())));
        hy.setPrecompute(static_cast<bool>(config.getProperty("precompute", true)));
        hy.setMinWaitCs(static_cast<int32_t>(config.getProperty("minWaitCs", 0)));
        hy.setShortWaitRedraw(static_cast<bool>(config.getProperty("shortWaitRedraw", false)));
        hy.setStartDelayMs(startDelay);
        hy.setSilentStartDelayMs(silentDelay);
        hy.setVoicingBank(nullptr);
        if (bank != juce::File())
            hy.loadVoicingBank(bank.getFullPathName().toStdString());
        if (! hy.init(silentFile.getFullPathName().toRawUTF8(), modelFile.getFullPathName().toRawUTF8()))
            fail("v1.2 init: " + juce::String(hy.lastInitError));
    } else if (type == 11) {
        s.setMusicModelArch(MusicModelArch::DenseHybridEvent);
        auto &hy = s.reductionTransformerHybridEvent;
        hy.setStartDelayMs(startDelay);
        hy.setSilentStartDelayMs(silentDelay);
        hy.setForceAfterMs(static_cast<int32_t>(config.getProperty("forceAfterMs", 2000)));
        hy.setVoicingBank(nullptr);
        if (bank != juce::File())
            hy.loadVoicingBank(bank.getFullPathName().toStdString());
        if (! hy.init(silentFile.getFullPathName().toRawUTF8(), modelFile.getFullPathName().toRawUTF8()))
            fail("v1.3 init: " + juce::String(hy.lastInitError));
    } else if (type == 10) {
        s.setMusicModelArch(MusicModelArch::DenseHybridInformativeWait);
        auto &hy = s.reductionTransformerHybridIW;
        hy.setWaitMode(InformativeWaitReductionTransformer::modeFromName(config.getProperty("iwMode", "unconstrained").toString()));
        hy.setPrecompute(static_cast<bool>(config.getProperty("precompute", true)));
        hy.setMinWaitCs(static_cast<int32_t>(config.getProperty("minWaitCs", 0)));
        hy.setShortWaitRedraw(static_cast<bool>(config.getProperty("shortWaitRedraw", false)));
        hy.setSilentStartDelayMs(silentDelay);
        if (continuation)
            std::printf("note: v1.1 has no start delay; in continuation mode model 2 may play during the prompt\n");
        if (! hy.init(silentFile.getFullPathName().toRawUTF8(), modelFile.getFullPathName().toRawUTF8()))
            fail("v1.1 init: " + juce::String(hy.lastInitError));
    } else {
        fail("reduction type " + juce::String(type) + " is not supported (v1.1 = 10, v1.2 = 12, v1.3 = 11, v1.4 = 13)");
    }
    s.applyLogitAdjustments(preset.getProperty("logitAdjustments", {}));
    if (! s.setOrchestrationModel(preset.getProperty("orchestrationModel", "IodPretrained").toString()))
        fail("cannot load the orchestration model");
    // the OT's vocsep ensemble (Nov 29 2026): the app reads it from settings.xml (on there, add 0.67 / remove 0.3), which
    // sample_render never loads, so it was off in every render. "vocsepEnsemble" (default true, as the app),
    // "vocsepEnsembleAddP", "vocsepEnsembleRemoveP"
    if (s.orchestrationModel != nullptr) {
        s.orchestrationModel->setVocsepEnsembleEnabled(static_cast<bool>(settings.getProperty("vocsepEnsemble", true)));
        s.orchestrationModel->setVocsepEnsembleAddP(static_cast<float>(static_cast<double>(
            settings.getProperty("vocsepEnsembleAddP", static_cast<double>(OrchestrationModel::kEnsembleAddPDefault)))));
        s.orchestrationModel->setVocsepEnsembleRemoveP(static_cast<float>(static_cast<double>(
            settings.getProperty("vocsepEnsembleRemoveP", static_cast<double>(OrchestrationModel::kEnsembleRemovePDefault)))));
        std::printf("vocsep ensemble: %s\n", s.orchestrationModel->getVocsepEnsembleEnabled() ? "on" : "off");
    }
    // chord templates (Nov 30 2026, docs/CHORD_TEMPLATES.md): the OT groups the notes it pulls by onset and duration
    // and orchestrates groups of 3+ from the mined bank, not the model. "chordTemplates" (default true),
    // "chordTemplatesPath" (else the model JSON's "chordTemplates", else tools/chord_templates/chord_templates_v1.json.gz
    // in the repo), "chordTemplateParams" (the reference's names), "chordTemplateGrouping" {onsetCs, durationCs,
    // durationRatio, minNotes}
    {
        OrchestrationTransformer::TemplateGrouping g;
        if (const auto &gv = settings["chordTemplateGrouping"]; gv.isObject()) {
            g.onsetCs = static_cast<int32_t>(gv.getProperty("onsetCs", g.onsetCs));
            g.durationCs = static_cast<int32_t>(gv.getProperty("durationCs", g.durationCs));
            g.durationRatio = static_cast<double>(gv.getProperty("durationRatio", g.durationRatio));
            g.minNotes = static_cast<int32_t>(gv.getProperty("minNotes", g.minNotes));
        }
        s.orchestrationTransformer.setTemplateGrouping(g);
        std::printf("chord template grouping: onsets within %d cs, durations within max(%d cs, %.0f%%), %d+ notes\n",
                    g.onsetCs, g.durationCs, g.durationRatio * 100, g.minNotes);
        const bool on = static_cast<bool>(settings.getProperty("chordTemplates", true));
        juce::String path = settings.getProperty("chordTemplatesPath", config.getProperty("chordTemplates", {})).toString().trim();
        juce::File f = path.isEmpty() ? appDir.getParentDirectory().getChildFile("tools/chord_templates/chord_templates_v1.json.gz")
                       : juce::File::isAbsolutePath(path) ? juce::File(path) : models.getChildFile(path);
        if (path.isNotEmpty() && ! f.existsAsFile())
            f = configFile.getSiblingFile(juce::File(path).getFileName());
        s.orchestrationTransformer.chordTemplatesEnabled.store(on);
        if (on) {
            auto bank = std::make_shared<ChordTemplates>();
            std::string err;
            if (! bank->loadFile(f.getFullPathName().toStdString(), err))
                fail("chord templates: " + juce::String(err));
            if (settings.hasProperty("chordTemplateParams")
                && ! bank->setParamsFromJson(juce::JSON::toString(settings["chordTemplateParams"]).toStdString(), err))
                fail("chord template params: " + juce::String(err));
            std::printf("chord templates: on (%zu chords, %s)\n", bank->size(), f.getFileName().toRawUTF8());
            s.orchestrationTransformer.setChordTemplates(std::move(bank));
        } else {
            std::printf("chord templates: off\n");
        }
    }
    const auto orchMode = preset.getProperty("orchestrationMode", "jam").toString();
    s.setOrchestrationMode(orchMode.equalsIgnoreCase("accompaniment") ? OrchestrationMode::Accompaniment
                           : orchMode.equalsIgnoreCase("edit")        ? OrchestrationMode::Edit
                                                                      : OrchestrationMode::Jam);
    s.presetStore.applyPreset(preset);
    s.rebuildInputFilter();
    if (settings.hasProperty("outerVoicesOutward"))
        UserSettings::setOuterVoicesOutward(static_cast<bool>(settings["outerVoicesOutward"]));
    if (settings.hasProperty("oneInstrumentPerOctave"))
        UserSettings::setOneInstrumentPerOctave(static_cast<bool>(settings["oneInstrumentPerOctave"]));
    // v1.4 simultaneous "hybrid" (fork 2's trial setting; "simultaneousMode": "hybrid" below sets it too)
    UserSettings::setSimultaneousHybrid(static_cast<bool>(settings.getProperty("simultaneousHybrid", false)));
    // v1.4 model 2 (Nov 29 2026, default on): after a LATE, the next piano onset fires the chord, whatever the LATE's d
    UserSettings::setLateAnyOnset(static_cast<bool>(settings.getProperty("lateAnyOnset", true)));
    // v1.4: each model's pitch / velocity / SHAPE temperature ("model1Temperature" / "model2Temperature"; default 0.5 each)
    // the viewer's settings, else the model JSON's (v1.4 presets: 0.5 / 1.0, as the app reads them), else 0.5
    HybridGroupReductionTransformer::silentOtherTemperature.store(
        static_cast<float>(static_cast<double>(settings.getProperty("model1Temperature", config.getProperty("model1Temperature", 0.5)))));
    HybridGroupReductionTransformer::waitOtherTemperature.store(
        static_cast<float>(static_cast<double>(settings.getProperty("model2Temperature", config.getProperty("model2Temperature", 0.5)))));
    std::printf("v1.4 pitch temperatures: model 1 %.2f, model 2 %.2f\n", HybridGroupReductionTransformer::silentOtherTemperature.load(),
                HybridGroupReductionTransformer::waitOtherTemperature.load());
    // model 1 (piano-silent) only in the piano's silences (Joel, Nov 29 2026; the app's default too); "silentModelOnlyInSilence"
    // overrides
    UserSettings::setSilentModelOnlyInSilence(static_cast<bool>(settings.getProperty("silentModelOnlyInSilence", true)));
    std::printf("model 1 only in piano silences: %s\n", UserSettings::silentModelOnlyInSilence() ? "on" : "off");
    // the timpani only on the root / dominant of the RT's estimated key (Nov 29 2026); "timpaniRootDominant"
    CurrentKey::timpaniRootDominant.store(static_cast<bool>(settings.getProperty("timpaniRootDominant", true)));
    std::printf("timpani only on the key's root / dominant: %s\n", CurrentKey::timpaniRootDominant.load() ? "on" : "off");
    s.outputProcessor = std::make_unique<NullOutput>();

    // TD: the Launchpad's TD row (cols 0..6 = 1, 2, 4, ..., 64; the side button = AUTO), callbacks on as live
    {
        auto &g = s.midiInputProcess.getLaunchpadGrid();
        const auto td = settings.getProperty("td", 4);
        if (td.toString().equalsIgnoreCase("auto")) {
            if (TemporalDensity::get() != TemporalDensity::kAuto)
                g.handleInput(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol, true, 1u);
        } else {
            int col = 0; // the kLevels index of the requested TD (2..128)
            for (int v = static_cast<int>(td); v > TemporalDensity::kLevels[0] && col < static_cast<int>(TemporalDensity::kLevels.size()) - 1; v /= 2)
                ++col;
            g.handleInput(LaunchpadGrid::kTdRow, col, true, 1u);
        }
    }

    // The OT's instruments: live, the Launchpad's model-side pads; here the settings' "instruments" (instrument
    // ids), by default the Grand preset's (every orchestra family). Without any the OT plays nothing.
    {
        std::set<int32_t> wanted;
        if (auto *ins = settings.getProperty("instruments", juce::var()).getArray())
            for (const auto &v: *ins)
                wanted.insert(static_cast<int32_t>(v));
        else
            for (const auto &p: MoodPresets::all())
                if (juce::String(p.name) == "Grand")
                    wanted.insert(p.instruments.begin(), p.instruments.end());
        auto &g = s.midiInputProcess.getLaunchpadGrid();
        juce::String on;
        for (int row = 0; row < LaunchpadGrid::kRows; ++row)
            for (int col = 0; col < LaunchpadGrid::kCols; ++col) {
                const auto &id = g.padInstruments[static_cast<size_t>(row)][static_cast<size_t>(col)];
                const auto side = LaunchpadGrid::targetForPad(row, col);
                if (id.has_value() && side == InstrumentUpdateTarget::Model)
                    g.setPadOn(row, col, wanted.count(*id) > 0);
            }
        for (const auto id: wanted)
            on << id << " ";
        std::printf("OT instruments: %s\n", on.toRawUTF8());
    }

    // A mood preset (the Launchpad's bottom row): sets the model side's instruments, TD and register (or, with
    // "presetRegisterMix", AUTO and its register mix), over the "td" and "instruments" above.
    if (const auto name = settings.getProperty("moodPreset", "").toString(); name.isNotEmpty()) {
        RegisterMix::Target::setPresetsUseMix(static_cast<bool>(settings.getProperty("presetRegisterMix", false)));
        int index = -1;
        for (int i = 0; i < MoodPresets::kCount; ++i)
            if (name == MoodPresets::all()[static_cast<size_t>(i)].name)
                index = i;
        if (index < 0)
            fail("no mood preset " + name);
        s.midiInputProcess.getLaunchpadGrid().handleInput(LaunchpadGrid::kPresetRow, index, true, 1u);
        const auto mix = RegisterMix::Target::get();
        std::printf("mood preset %s: TD %d, register %d, pitches %d..%d, register mix %s\n", name.toRawUTF8(),
                    TemporalDensity::get(), RegisterRange::get(), RegisterRange::lowPitch(), RegisterRange::highPitch(),
                    mix ? juce::String::formatted("%.2f / %.2f / %.2f", (*mix)[0], (*mix)[1], (*mix)[2]).toRawUTF8() : "off");
    }

    // "forceTd": the preset keeps its instruments / register / mix but the TD is "td" (the TD sweeps)
    if (static_cast<bool>(settings.getProperty("forceTd", false)) && settings.getProperty("moodPreset", "").toString().isNotEmpty()) {
        const auto td = settings.getProperty("td", 4);
        auto &g = s.midiInputProcess.getLaunchpadGrid();
        if (td.toString().equalsIgnoreCase("auto")) {
            if (TemporalDensity::get() != TemporalDensity::kAuto)
                g.handleInput(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol, true, 10000u);
        } else {
            int col = 0;
            for (int v = static_cast<int>(td); v > TemporalDensity::kLevels[0] && col < static_cast<int>(TemporalDensity::kLevels.size()) - 1; v /= 2)
                ++col;
            g.handleInput(LaunchpadGrid::kTdRow, col, true, 10000u); // later than the preset press: not a double-press
        }
        std::printf("TD forced to %d\n", TemporalDensity::get());
    }
    // the TD controller's update: "estimated" (option B, the default here) or "legacy" (the gain rules)
    TdController::estimatedSlope.store(! settings.getProperty("tdSlope", "estimated").toString().equalsIgnoreCase("legacy"));
    std::printf("TD slope: %s\n", TdController::estimatedSlope.load() ? "estimated (option B)" : "legacy");
    // v1.4: TD split into OD (gamma) and CD (alpha: size + tremolo, beta) (DensitySplit, default on); false = Nov 26's
    DensitySplit::enabled.store(static_cast<bool>(settings.getProperty("tdSplit", true)));
    {
        // "kernel" (default, Nov 27 2026): the iteration-3 kernel controller in OD v2's frame (per second, guard, CD
        // every 5 onsets); "v2": OD v2's gamma (the kernel on the real gap, bracketing) on the old measurement and 2 s
        // cadence; "v2fresh": with OD v2's own measurement (onsets since gamma changed, every 5 onsets); "legacy": the
        // kernel controller without the frame (per 2 s, no guard); "curve": the log-gap tilt (iterations 6-8)
        const auto odc = settings.getProperty("odController", "kernel").toString();
        DensitySplit::odV2.store(odc.equalsIgnoreCase("kernel") || odc.equalsIgnoreCase("v2") || odc.equalsIgnoreCase("v2fresh"));
        DensitySplit::odKernelGamma.store(odc.equalsIgnoreCase("kernel"));
        DensitySplit::odOldMeasure.store(! odc.equalsIgnoreCase("v2fresh"));
        DensitySplit::odCurve.store(odc.equalsIgnoreCase("curve"));
    }
    DensitySplit::cdPoolUpdates.store(static_cast<int>(settings.getProperty("cdPool", 3)));
    DensitySplit::tremoloMeterModel.store(! settings.getProperty("cdTremoloModel", "meter").toString().equalsIgnoreCase("note"));
    // CD v2's lever weights W (theta, alpha, beta, delta): how much each lever should be used; default 1 each
    if (const auto *w = settings.getProperty("cdWeights", juce::var()).getArray(); w != nullptr && w->size() == 4)
        for (int k = 0; k < 4; ++k)
            DensitySplit::CdController::weight[static_cast<size_t>(k)].store(static_cast<double>((*w)[k]));
    std::printf("CD weights (theta, alpha, beta, delta): %.2f %.2f %.2f %.2f\n", DensitySplit::CdController::weight[0].load(),
                DensitySplit::CdController::weight[1].load(), DensitySplit::CdController::weight[2].load(),
                DensitySplit::CdController::weight[3].load());
    // the tremolo boost's cap and overshoot cut: "v2" (default: cap 8, cut after 2 updates or at once above 2x) or "v1"
    // (cap 10, cut after 3 updates)
    {
        using CC = DensitySplit::CdController;
        const auto boostVersion = settings.getProperty("cdBoost", "v4").toString();
        const bool v1 = boostVersion.equalsIgnoreCase("v1");
        // "v4" (default): the slow ramp; "v3": the sized jump; "v2": the first jump to a 30% tremolo share, +2 after
        CC::boostRamp.store(boostVersion.equalsIgnoreCase("v4"));
        CC::boostSized.store(boostVersion.equalsIgnoreCase("v3"));
        CC::boostMaxTheta.store(v1 ? 10.0 : CC::kBoostMaxTheta);
        CC::cutAfterUpdates.store(v1 ? 3 : CC::kCutAfterUpdates);
        CC::cutNowRatio.store(v1 ? 1e9 : CC::kCutNowRatio);
        CC::cutOnPredicted.store(! v1 && static_cast<bool>(settings.getProperty("cdCutOnPredicted", true)));
        OrchestrationTransformer::releaseOnClash.store(static_cast<bool>(settings.getProperty("releaseOnClash", true)));
        std::printf("release on clash: %s\n", OrchestrationTransformer::releaseOnClash.load() ? "on" : "off");
        // the settle time after a boost / cut (cs of music; 0 = none, v1 has none): "cdSettleCs"
        CC::settleCs.store(static_cast<int32_t>(settings.getProperty("cdSettleCs", v1 ? 0 : CC::kSettleCs)));
        std::printf("CD boost: %s\n", v1 ? "v1 (cap 10, cut after 3)" : CC::boostRamp.load() ? "v4 (slow ramp, cap 8)" : CC::boostSized.load() ? "v3 (sized jump, cap 8)" : "v2 (cap 8, cut after 2 or above 2x)");
        std::printf("CD settle time: %d cs\n", static_cast<int>(CC::settleCs.load()));
    }
    // OD and CD set directly (the viewer's OD / CD fields): over the TD and the preset's OD
    DensitySplit::odOverride.store(static_cast<int32_t>(settings.getProperty("odTarget", 0)));
    DensitySplit::cdOverride.store(static_cast<double>(settings.getProperty("cdTarget", 0.0)));
    // "simultaneousMode" (simultaneous runs only; continuation ignores it), all with no density target (TD AUTO, no
    // OD / CD, over the TD and the preset's TD): "auto" = no polyphony cap; "hybrid" = model 2's free notes one mono
    // line (C#4 and up, no overlap), its WAIT-fired notes anything (UserSettings::simultaneousHybrid);
    // "monophonic" = the Mono cap (1)
    if (const auto sm = settings.getProperty("simultaneousMode", "").toString(); ! continuation && sm.isNotEmpty()) {
        const bool mono = sm.equalsIgnoreCase("monophonic");
        const bool hybrid = sm.equalsIgnoreCase("hybrid");
        if (! mono && ! hybrid && ! sm.equalsIgnoreCase("auto"))
            fail("simultaneousMode must be auto, hybrid or monophonic, not " + sm);
        UserSettings::setSimultaneousHybrid(hybrid);
        auto &g = s.midiInputProcess.getLaunchpadGrid();
        if (TemporalDensity::get() != TemporalDensity::kAuto)
            g.handleInput(LaunchpadGrid::kTdRow, LaunchpadGrid::kSideCol, true, 20000u); // after any preset press
        DensitySplit::odOverride.store(0);
        DensitySplit::cdOverride.store(0.0);
        g.setMaxPolyphony(mono ? 1 : 0);
        s.applyAccompanimentCap();
        std::printf("simultaneous mode: %s (TD %s, polyphony cap %d)\n", mono ? "monophonic" : hybrid ? "hybrid" : "auto",
                    TemporalDensity::get() == TemporalDensity::kAuto ? "AUTO" : "not AUTO", g.effectivePolyphonyCap());
    }
    std::printf("OD controller: %s\n", DensitySplit::odV2.load()     ? (DensitySplit::odKernelGamma.load() ? "kernel (per second, guard)" : DensitySplit::odOldMeasure.load() ? "v2 on the 3 s window, every 2 s" : "v2 fresh onsets, every 5 onsets")
                                        : DensitySplit::odCurve.load() ? "curve (log-gap tilt)"
                                                                       : "kernel + option B (per 2 s)");
    {
        const int32_t td = DensitySplit::effectiveTd(TemporalDensity::get());
        const int32_t od = DensitySplit::odFor(td, DensitySplit::presetOd.load());
        std::printf("TD split: %s (TD %d, OD target %d, CD target %.2f%s)\n", DensitySplit::enabled.load() ? "on" : "off",
                    td, od, DensitySplit::cdFor(td, od),
                    DensitySplit::odOverride.load() > 0 || DensitySplit::cdOverride.load() > 0.0 ? ", set directly" : "");
    }

    const bool pedal = static_cast<bool>(settings.getProperty("sustainPedal", false));
    const auto events = readInput(input, pedal, continuation ? promptS * 1000.0 : -1.0);
    const double lastMs = events.empty() ? 0.0 : events.back().ms;
    const double endMs = continuation ? (promptS + seconds) * 1000.0 : lastMs + tailS * 1000.0;
    const juce::String device = "sample_render";
    s.selectedMidiInputIdentifier = device;

    oplog.getParentDirectory().createDirectory();
    oplog.deleteFile();
    OpLog::start(oplog);
    s.logSessionStart("sample_render");
    OpLog::emit(OpLog::Src::Ui, "SAMPLE_RENDER",
                {{"system", system.toStdString()}, {"mode", mode.toStdString()}, {"input", input.getFullPathName().toStdString()},
                 {"prompt_s", promptS}, {"seconds", seconds}, {"settings", OpLog::Raw{juce::JSON::toString(settings, true).toStdString()}},
                 {"start_delay_ms", startDelay}, {"model1_start_delay_ms", silentDelay}});
    std::printf("input: %zu events, %.1f s; running %.1f s ...\n", events.size(), lastMs / 1000.0, endMs / 1000.0);

    s.startGeneration();
    pump();
    const auto t0 = std::chrono::steady_clock::now();
    const auto elapsedMs = [&] {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    OpLog::emit(OpLog::Src::Ui, "SAMPLE_T0", {{"note", "the input file's time 0"}});
    size_t ei = 0;
    double nextTimer = 0.0, nextReport = 1000.0;
    while (elapsedMs() < endMs) {
        const double now = elapsedMs();
        while (ei < events.size() && events[ei].ms <= now) {
            s.midiInputProcess.handleMidiFrom(device, device, events[ei].message);
            ++ei;
        }
        if (now >= nextTimer) {
            if (s.midiInputProcess.isTimerRunning())
                s.midiInputProcess.timerCallback(); // the input window (a juce::Timer: no message loop here)
            nextTimer = now + 10.0;
        }
        pump();
        if (now >= nextReport) {
            std::printf("  %.0f / %.0f s\n", now / 1000.0, endMs / 1000.0);
            nextReport += 1000.0;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    s.stopGeneration();
    pump();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    pump();
    OpLog::stop();
    std::printf("done: %s\n", oplog.getFullPathName().toRawUTF8());
    std::fflush(stdout);
    // As oplog_replay: skip static destruction (ORT's CUDA provider teardown at exit)
    std::_Exit(0);
}
