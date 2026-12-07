#include "VirtualOrch/RegisterMix.h"
#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/UserSettings.h"
#include "VirtualOrch/OpLog.h"
#include "VirtualOrch/AppTime.h"
#include "VirtualOrch/widgets/ActiveInstrumentsView.h"

#include "VirtualOrch/orchestration-models/IodPretrained.h"
#include "VirtualOrch/orchestration-models/OrchestrationModels.h"
#include "VirtualOrch/ProjectPaths.h"
#include "VirtualOrch/ReductionInputGate.h"
#include "VirtualOrch/BiasSettings.h"
#include "VirtualOrch/reduction/TdOnsetBias.h"
#include "VirtualOrch/SessionLog.h"
#include "VirtualOrch/MoodPresets.h"
#include "VirtualOrch/ui/UiConstants.h"
#include "onnxruntime_cxx_api.h"

#include <array>
#include <atomic>
#include <iostream>
#include <thread>

namespace {

/**
 * Joins happen off the message thread when stopping from the UI, so a stuck worker
 * cannot freeze Stop. Destructor still joins with this timeout.
 */
constexpr int threadStopTimeoutMs = 5000;

std::atomic<bool> stopJoinInFlight{false};

auto reportThreadProblem(ModelSamplingAlert &alert, const juce::String &detail) -> void {
    alert.report("Threads", detail);
    // Also to the console: the alert line is easy to miss and gets overwritten.
    std::cerr << "[threads] " << detail << std::endl;
}

auto stopThreadOrReport(juce::Thread &thread, ModelSamplingAlert &alert) -> void {
    if (thread.stopThread(threadStopTimeoutMs))
        return;
    reportThreadProblem(alert,
                        thread.getThreadName() + " did not exit within "
                            + juce::String(threadStopTimeoutMs) + " ms");
}

/** startThread() is a no-op on a running thread, which silently yields a dead session. */
auto startThreadOrReport(juce::Thread &thread, ModelSamplingAlert &alert) -> void {
    if (thread.isThreadRunning()) {
        reportThreadProblem(alert,
                            thread.getThreadName()
                                + " was still running at start; generation will not restart");
        return;
    }
    thread.startThread();
}

} // namespace

AppSession::AppSession()
    : presetStore(modelConfig),
      clock(metrics),
      musicTransformer(modelConfig),
      reductionTransformerV1(modelConfig),
      reductionTransformerV2(modelConfig),
      reductionTransformerPianoReduction(modelConfig),
      reductionTransformerAnticipated(modelConfig),
      reductionTransformerWait(modelConfig, TwoInstrumentAnticipatedReductionTransformer::Variant::Wait),
      reductionTransformerHybrid(modelConfig, TwoInstrumentAnticipatedReductionTransformer::Variant::Hybrid),
      reductionTransformerInformativeWait(modelConfig),
      reductionTransformerHybridIW(modelConfig),
      reductionTransformerHybridEvent(modelConfig),
      reductionTransformerHybridChord(modelConfig),
      reductionTransformerHybridGroup(modelConfig),
      reductionTransformerHybridV15(modelConfig),
      reductionTransformerHybridV16(modelConfig, HybridGroupReductionTransformer::Variant::V16),
      reductionTransformerMelodyFirst(modelConfig),
      orchestrationModel(createOrchestrationModel("IodPretrained")),
      inputFilter(createInputFilter(modelConfig.inputFilterType,
                                    modelConfig,
                                    musicTransformer.inputTokenQueue,
                                    musicTransformer.inputConditioningQueue,
                                    musicTransformer.updatesFromFilter)),
      outputPlayback(clock, orchestrationTransformer, outputProcessor, bufferOutputProcessor,
                     visualizationBufferSize, playbackSource),
      midiInputProcess(clock,
                       [this]() -> ReductionTransformer & { return activeReduction(); },
                       modelConfig,
                       outputProcessor,
                       inputFilter,
                       selectedMidiInputIdentifier,
                       selectedPedalMidiInputIdentifier,
                       selectedAdditionalMidiInputIdentifier,
                       selectedLaunchpadMidiIdentifier,
                       selectedMtcClockIdentifier,
                       mtcClockActive) {
    if (const auto vocsep = findModelCheckpoint("vocsep_reduction_best")) {
        try {
            voiceSeparation.init(vocsep->onnxFile.getFullPathName().toRawUTF8());
            inputVoiceSeparation.init(vocsep->onnxFile.getFullPathName().toRawUTF8());
            std::cerr << "[vocsep] loaded " << vocsep->onnxFile.getFullPathName() << std::endl;
        } catch (const Ort::Exception &e) {
            std::cerr << "[vocsep] failed to load: " << e.what() << std::endl;
        } catch (const std::exception &e) {
            std::cerr << "[vocsep] failed to load: " << e.what() << std::endl;
        }
    } else {
        std::cerr << "[vocsep] checkpoint not found (need app/vocsep_reduction_best.json + "
                     "Documents/virtual_orch_models/vocsep.onnx)"
                  << std::endl;
    }

    bindActiveMusicBackend();
    outputPlayback.activityLog = &activityLog;
    const auto pianoSilent = [this] {
        return activityLog.pianoSilentForMs(AppTime::nowMs());
    };
    musicTransformer.pianoSilentForMs = pianoSilent;
    reductionTransformerV1.pianoSilentForMs = pianoSilent;
    reductionTransformerV2.pianoSilentForMs = pianoSilent;
    reductionTransformerPianoReduction.pianoSilentForMs = pianoSilent;
    reductionTransformerAnticipated.pianoSilentForMs = pianoSilent;
    reductionTransformerWait.pianoSilentForMs = pianoSilent;
    reductionTransformerHybrid.pianoSilentForMs = pianoSilent;
    reductionTransformerInformativeWait.pianoSilentForMs = pianoSilent;
    reductionTransformerHybridIW.pianoSilentForMs = pianoSilent;
    reductionTransformerHybridEvent.pianoSilentForMs = pianoSilent;
    reductionTransformerHybridChord.pianoSilentForMs = pianoSilent;
    reductionTransformerHybridGroup.pianoSilentForMs = pianoSilent;
    reductionTransformerHybridV15.pianoSilentForMs = pianoSilent;
    reductionTransformerHybridV16.pianoSilentForMs = pianoSilent;
    // Hybrid v1.1's TD controller steers on the orchestra as it will sound (after the OT, tremolo 8 a second)
    reductionTransformerHybridIW.measuredTdProvider = [this]() -> std::optional<double> {
        if (const auto r = orchestrationTransformer.orchestraTd())
            return r->td;
        return std::nullopt;
    };
    reductionTransformerHybridChord.measuredTdProvider = [this]() -> std::optional<double> {
        if (const auto r = orchestrationTransformer.orchestraTd())
            return r->td;
        return std::nullopt;
    };
    reductionTransformerHybridGroup.measuredTdProvider = [this]() -> std::optional<double> {
        if (const auto r = orchestrationTransformer.orchestraTd())
            return r->td;
        return std::nullopt;
    };
    reductionTransformerHybridGroup.orchestraReadingProvider = [this] { return orchestrationTransformer.orchestraTd(); };
    reductionTransformerHybridV15.measuredTdProvider = [this]() -> std::optional<double> { // as v1.1's
        if (const auto r = orchestrationTransformer.orchestraTd())
            return r->td;
        return std::nullopt;
    };
    reductionTransformerHybridV16.measuredTdProvider = [this]() -> std::optional<double> { // as v1.4's
        if (const auto r = orchestrationTransformer.orchestraTd())
            return r->td;
        return std::nullopt;
    };
    reductionTransformerHybridV16.orchestraReadingProvider = [this] { return orchestrationTransformer.orchestraTd(); };
    reductionTransformerMelodyFirst.pianoSilentForMs = pianoSilent;
    midiInputProcess.activityLog = &activityLog;
    SessionLog::setClock(&clock);
    OpLog::setClock([this] { return clock.isRunning() ? static_cast<int32_t>(clock.getTime()) : -1; });
    midiInputProcess.getLaunchpadGrid().action_callback =
        [this](const PerformanceActivity::LaunchpadAction &action) {
            const auto text = PerformanceActivity::describe(action, [](int32_t local) {
                return ActiveInstrumentsView::shortNameForLocal(local);
            });
            SessionLog::add("LAUNCHPAD", text);
            consoleLog.add(text);
            if (OpLog::on())
                OpLog::emit(OpLog::Src::Ui, "PAD_ACTION", {{"p", OpLog::id('p', OpLog::currentPad)}, {"action", text}});
        };
    keyboardLaunchpad.isEnabled = [this] { return keyboardLaunchpadEnabled.load(); };
    keyboardLaunchpad.onPress = [this](const KeyboardLaunchpad::Target &target, const juce::String &label) {
        // Logged like a raw Launchpad press (MIDI_IN), so a session log shows which key was used.
        const auto pressed = KeyboardLaunchpad::resolve(midiInputProcess.getLaunchpadGrid(), target);
        SessionLog::add("KEYBOARD_LAUNCHPAD",
                        "key " + label + " | "
                            + (pressed.isScene() ? "top " + juce::String(pressed.scene)
                                                 : "pad " + juce::String(pressed.row) + " " + juce::String(pressed.col)));
        // PAD_PRESS (oplog) records the key; press() resolves the side, so it logs the resolved pad.
        const auto key = label.toStdString();
        OpLog::padKey = key.c_str();
        KeyboardLaunchpad::press(midiInputProcess.getLaunchpadGrid(), target);
        OpLog::padKey = nullptr;
    };
    midiInputProcess.onPedalSilence = [this](int32_t pedalTimeCs) {
        outputPlayback.pedalClearRequests.push(pedalTimeCs);
    };
    midiInputProcess.allowInputThru = [this] {
        return isJamLike(orchestrationTransformer.getMode());
    };
    midiInputProcess.getLaunchpadGrid().instrumentUpdates =
        &orchestrationTransformer.instrumentUpdates;
    midiInputProcess.getLaunchpadGrid().onInstrumentUpdate =
        [this](const InstrumentUpdate &update) {
            orchestrationTransformer.applyOneInstrumentUpdate(update);
        };
    orchestrationTransformer.rebuildInstrumentsFromPads = [this] {
        std::set<int32_t> user;
        std::set<int32_t> model;
        auto &grid = midiInputProcess.getLaunchpadGrid();
        for (int row = 0; row < LaunchpadGrid::kRows; ++row) {
            for (int col = 0; col < LaunchpadGrid::kCols; ++col) {
                if (grid.getEffectiveState(row, col) == 0)
                    continue;
                const auto &mapped =
                    grid.padInstruments[static_cast<size_t>(row)][static_cast<size_t>(col)];
                const auto target = LaunchpadGrid::targetForPad(row, col);
                if (! mapped.has_value() || ! target.has_value())
                    continue;
                if (*target == InstrumentUpdateTarget::User)
                    user.insert(*mapped);
                else
                    model.insert(*mapped);
            }
        }
        orchestrationTransformer.replaceInstrumentSets(std::move(user), std::move(model));
    };
    // A TD press keeps the next second and regenerates the rest at the new TD: the reduction
    // drops its notes from now + 1 s, and its cut marker (a ClearQueue at that time) makes
    // playback drop the queued notes from then on. The next second plays on: no gap.
    midiInputProcess.getLaunchpadGrid().td_callback = [this] {
        const auto cut = static_cast<int32_t>(clock.getTime()) + kTdCutAheadCs;
        SessionLog::add("CUT", "TD press: notes from " + juce::String(cut) + " (now + 1 s) removed");
        activeReduction().requestModeCut(cut, "TD press " + OpLog::id('p', OpLog::currentPad) + ": next 1 s kept");
    };
    // A register change works the same way: the next second plays on, the rest is regenerated
    // in the new register.
    midiInputProcess.getLaunchpadGrid().register_callback = [this] {
        const auto cut = static_cast<int32_t>(clock.getTime()) + kTdCutAheadCs;
        SessionLog::add("CUT", "register change: notes from " + juce::String(cut) + " (now + 1 s) removed");
        activeReduction().requestModeCut(cut, "register change " + OpLog::id('p', OpLog::currentPad) + ": next 1 s kept");
    };
    // A mood preset may change TD and register at once: one cut, as for a TD press.
    // presetIndex -1 = NO PRESET (the side button of the preset row)
    midiInputProcess.getLaunchpadGrid().preset_callback = [this](int presetIndex) {
        const auto cut = static_cast<int32_t>(clock.getTime()) + kTdCutAheadCs;
        const char *name = presetIndex >= 0 && presetIndex < MoodPresets::kCount
                               ? MoodPresets::all()[static_cast<size_t>(presetIndex)].name
                               : "none";
        SessionLog::add("CUT", juce::String("preset ") + name + ": notes from " + juce::String(cut) + " (now + 1 s) removed");
        activeReduction().requestModeCut(cut, std::string("preset ") + name + " " + OpLog::id('p', OpLog::currentPad)
                                                  + ": next 1 s kept");
    };
    midiInputProcess.getLaunchpadGrid().mode_callback = [this](OrchestrationMode mode) {
        setOrchestrationMode(mode);
        consoleLog.add(PerformanceActivity::describe(
            {PerformanceActivity::LaunchpadAction::Kind::Mode, 0, static_cast<int32_t>(mode),
             false, false},
            [](int32_t) { return juce::String(); }));
    };
    midiInputProcess.getLaunchpadGrid().setSelectedMode(orchestrationTransformer.getMode());
    midiInputProcess.getLaunchpadGrid().accompaniment_callback = [this] {
        applyAccompanimentCap();
    };
    midiInputProcess.getLaunchpadGrid().scene_callback = [this](int idx) {
        const auto logAction = [this](const PerformanceActivity::LaunchpadAction &action) {
            const auto text =
                PerformanceActivity::describe(action, [](int32_t) { return juce::String(); });
            SessionLog::add("LAUNCHPAD", text);
            consoleLog.add(text);
            if (OpLog::on())
                OpLog::emit(OpLog::Src::Ui, "PAD_ACTION", {{"p", OpLog::id('p', OpLog::currentPad)}, {"action", text}});
        };
        const auto logPause = [&](int32_t which, bool paused) {
            logAction({PerformanceActivity::LaunchpadAction::Kind::Pause, 0, which, paused, false});
        };
        if (idx == 0) {
            logAction({PerformanceActivity::LaunchpadAction::Kind::ForceRestart, 0, 0, false, false});
            forceRestart();
            return;
        }
        if (idx == 3) {
            ReductionInputGate::setBlocked(! ReductionInputGate::isBlocked());
            logAction({PerformanceActivity::LaunchpadAction::Kind::InputBlock, 0, 0,
                       ReductionInputGate::isBlocked(), false});
        } else if (idx == 1) {
            auto &reduction = activeReduction();
            reduction.setGenerationPause(! reduction.generationPause.get(), "RT pause button");
            logPause(1, reduction.generationPause.get());
        } else if (idx == 2) {
            orchestrationTransformer.paused.set(! orchestrationTransformer.paused.get());
            logPause(2, orchestrationTransformer.paused.get());
        }

        syncPauseTopLeds();
    };
    // Layout 6 (Dec 5 2026): the middle two rows of each side (the same on your side, cols 0-3, and the model's, 4-7):
    // row 3 String Ensemble, Pizzicato, Tremolo; row 4 Woodwinds, Brass (with the horn), Timpani, then ALL. A group pad
    // controls all its instruments (LaunchpadGrid::padMembers); its first member gives its colour.
    struct PadMapping {
        int rowOffset; // from LaunchpadGrid::kInstrumentRowFirst
        int col;       // within the side, 0-3
        std::vector<int32_t> localIds;
    };
    static const std::array<PadMapping, 6> kInstrumentPads{{
        {1, 0, {6}},              // string ensemble
        {1, 1, {5}},              // pizzicato
        {1, 2, {4}},              // tremolo
        {2, 0, {7, 8, 9, 10}},    // woodwinds: flute, oboe, clarinet, bassoon
        {2, 1, {12, 11, 13, 14}}, // brass: horn, trumpet, trombone, tuba
        {2, 2, {16}},             // timpani (snare dropped: its channel 15 is the contrabass now)
    }};

    // All instrument pads start off (User + Model).
    orchestrationTransformer.userInstruments.clear();
    orchestrationTransformer.modelInstruments.clear();
    {
        auto &grid = midiInputProcess.getLaunchpadGrid();
        for (const int colBase: {LaunchpadGrid::kUserColFirst, LaunchpadGrid::kModelColFirst})
            for (const auto &pad: kInstrumentPads) {
                const auto row = static_cast<size_t>(LaunchpadGrid::kInstrumentRowFirst + pad.rowOffset);
                const auto col = static_cast<size_t>(colBase + pad.col);
                grid.padInstruments[row][col] = pad.localIds.front();
                grid.padMembers[row][col] = pad.localIds;
            }
    }

    orchestrationTransformer.orchestrationModel = orchestrationModel.get();
    orchestrationTransformer.clock = &clock;
    orchestrationTransformer.inputVoiceSeparation = inputVoiceSeparation.isLoaded() ? &inputVoiceSeparation : nullptr;
    outputPlayback.isReductionPaused = [this] {
        return activeReduction().isGenerationStopped();
    };
    outputPlayback.getReductionOutputHistory = [this] {
        return activeReduction().getOutputHistory();
    };

    musicTransformer.clock = &clock;
    reductionTransformerV1.clock = &clock;
    reductionTransformerV2.clock = &clock;
    reductionTransformerPianoReduction.clock = &clock;
    reductionTransformerAnticipated.clock = &clock;
    reductionTransformerWait.clock = &clock;
    reductionTransformerHybrid.clock = &clock;
    reductionTransformerInformativeWait.clock = &clock;
    reductionTransformerHybridIW.clock = &clock;
    reductionTransformerHybridEvent.clock = &clock;
    reductionTransformerHybridChord.clock = &clock;
    reductionTransformerHybridGroup.clock = &clock;
    reductionTransformerHybridV15.clock = &clock;
    reductionTransformerHybridV16.clock = &clock;
    reductionTransformerMelodyFirst.clock = &clock;
    musicTransformer.samplingAlert = &modelSamplingAlert;
    reductionTransformerV1.samplingAlert = &modelSamplingAlert;
    reductionTransformerV2.samplingAlert = &modelSamplingAlert;
    reductionTransformerPianoReduction.samplingAlert = &modelSamplingAlert;
    reductionTransformerAnticipated.samplingAlert = &modelSamplingAlert;
    reductionTransformerWait.samplingAlert = &modelSamplingAlert;
    reductionTransformerHybrid.samplingAlert = &modelSamplingAlert;
    reductionTransformerInformativeWait.samplingAlert = &modelSamplingAlert;
    reductionTransformerHybridIW.samplingAlert = &modelSamplingAlert;
    reductionTransformerHybridEvent.samplingAlert = &modelSamplingAlert;
    reductionTransformerHybridChord.samplingAlert = &modelSamplingAlert;
    reductionTransformerHybridGroup.samplingAlert = &modelSamplingAlert;
    reductionTransformerHybridV15.samplingAlert = &modelSamplingAlert;
    reductionTransformerHybridV16.samplingAlert = &modelSamplingAlert;
    reductionTransformerMelodyFirst.samplingAlert = &modelSamplingAlert;
    if (orchestrationModel != nullptr) {
        orchestrationModel->samplingAlert = &modelSamplingAlert;
        orchestrationModel->getOutputTimings = &orchestrationTransformer.getOutputAccum;
        applyVocsepEnsembleSettings();
    }

    const auto syncLeds = [this] { syncPauseTopLeds(); };
    musicTransformer.onPausedChanged = syncLeds;
    reductionTransformerV1.onPausedChanged = syncLeds;
    reductionTransformerV2.onPausedChanged = syncLeds;
    reductionTransformerPianoReduction.onPausedChanged = syncLeds;
    reductionTransformerAnticipated.onPausedChanged = syncLeds;
    reductionTransformerWait.onPausedChanged = syncLeds;
    reductionTransformerHybrid.onPausedChanged = syncLeds;
    reductionTransformerInformativeWait.onPausedChanged = syncLeds;
    reductionTransformerHybridIW.onPausedChanged = syncLeds;
    reductionTransformerHybridEvent.onPausedChanged = syncLeds;
    reductionTransformerHybridChord.onPausedChanged = syncLeds;
    reductionTransformerHybridGroup.onPausedChanged = syncLeds;
    reductionTransformerHybridV15.onPausedChanged = syncLeds;
    reductionTransformerHybridV16.onPausedChanged = syncLeds;
    reductionTransformerMelodyFirst.onPausedChanged = syncLeds;
}

AppSession::~AppSession() {
    scriptedInput.stop();
    if (SessionLog::clock() == &clock) {
        SessionLog::setClock(nullptr);
        OpLog::setClock(nullptr);
    }
    alive->store(false);
    testOrchestrationTransformerThread.stop();
    // Ensure any detached stop join finished before members are destroyed.
    while (stopJoinInFlight.load(std::memory_order_acquire))
        juce::Thread::sleep(10);
    musicTransformer.stopThread(threadStopTimeoutMs);
    reductionTransformerV1.stopThread(threadStopTimeoutMs);
    reductionTransformerV2.stopThread(threadStopTimeoutMs);
    reductionTransformerPianoReduction.stopThread(threadStopTimeoutMs);
    reductionTransformerAnticipated.stopThread(threadStopTimeoutMs);
    reductionTransformerWait.stopThread(threadStopTimeoutMs);
    reductionTransformerHybrid.stopThread(threadStopTimeoutMs);
    reductionTransformerInformativeWait.stopThread(threadStopTimeoutMs);
    reductionTransformerHybridIW.stopThread(threadStopTimeoutMs);
    reductionTransformerHybridEvent.stopThread(threadStopTimeoutMs);
    reductionTransformerHybridChord.stopThread(threadStopTimeoutMs);
    reductionTransformerHybridGroup.stopThread(threadStopTimeoutMs);
    reductionTransformerHybridV15.stopThread(threadStopTimeoutMs);
    reductionTransformerHybridV16.stopThread(threadStopTimeoutMs);
    reductionTransformerMelodyFirst.stopThread(threadStopTimeoutMs);
    orchestrationTransformer.stopThread(threadStopTimeoutMs);
    outputPlayback.stopThread(threadStopTimeoutMs);
    if (outputProcessor != nullptr) {
        outputProcessor->clear();
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Play, "MIDI_OUT", {{"kind", "clear"}});
    }
}

auto AppSession::activeReduction() -> ReductionTransformer & {
    switch (musicModelArch) {
        case MusicModelArch::DenseV1:
            return reductionTransformerV1;
        case MusicModelArch::DenseV2:
            return reductionTransformerV2;
        case MusicModelArch::DensePianoReduction:
            return reductionTransformerPianoReduction;
        case MusicModelArch::DenseAnticipatedPiano:
            return reductionTransformerAnticipated;
        case MusicModelArch::DenseAnticipatedWait:
            return reductionTransformerWait;
        case MusicModelArch::DenseHybrid:
            return reductionTransformerHybrid;
        case MusicModelArch::DenseInformativeWait:
            return reductionTransformerInformativeWait;
        case MusicModelArch::DenseHybridInformativeWait:
            return reductionTransformerHybridIW;
        case MusicModelArch::DenseHybridEvent:
            return reductionTransformerHybridEvent;
        case MusicModelArch::DenseHybridChordToken:
            return reductionTransformerHybridChord;
        case MusicModelArch::DenseHybridGroup:
            return reductionTransformerHybridGroup;
        case MusicModelArch::DenseHybridV15:
            return reductionTransformerHybridV15;
        case MusicModelArch::DenseHybridV16:
            return reductionTransformerHybridV16;
        case MusicModelArch::DenseMelodyFirst:
            return reductionTransformerMelodyFirst;
        case MusicModelArch::Amt:
            return musicTransformer;
    }
    return musicTransformer;
}

auto AppSession::activeReduction() const -> const ReductionTransformer & {
    switch (musicModelArch) {
        case MusicModelArch::DenseV1:
            return reductionTransformerV1;
        case MusicModelArch::DenseV2:
            return reductionTransformerV2;
        case MusicModelArch::DensePianoReduction:
            return reductionTransformerPianoReduction;
        case MusicModelArch::DenseAnticipatedPiano:
            return reductionTransformerAnticipated;
        case MusicModelArch::DenseAnticipatedWait:
            return reductionTransformerWait;
        case MusicModelArch::DenseHybrid:
            return reductionTransformerHybrid;
        case MusicModelArch::DenseInformativeWait:
            return reductionTransformerInformativeWait;
        case MusicModelArch::DenseHybridInformativeWait:
            return reductionTransformerHybridIW;
        case MusicModelArch::DenseHybridEvent:
            return reductionTransformerHybridEvent;
        case MusicModelArch::DenseHybridChordToken:
            return reductionTransformerHybridChord;
        case MusicModelArch::DenseHybridGroup:
            return reductionTransformerHybridGroup;
        case MusicModelArch::DenseHybridV15:
            return reductionTransformerHybridV15;
        case MusicModelArch::DenseHybridV16:
            return reductionTransformerHybridV16;
        case MusicModelArch::DenseMelodyFirst:
            return reductionTransformerMelodyFirst;
        case MusicModelArch::Amt:
            return musicTransformer;
    }
    return musicTransformer;
}

auto AppSession::rebuildInputFilter() -> void {
    auto &reduction = activeReduction();
    inputFilter = createInputFilter(modelConfig.inputFilterType,
                                    modelConfig,
                                    reduction.inputTokenQueue,
                                    reduction.inputConditioningQueue,
                                    reduction.updatesFromFilter);
    inputFilter->orchestrationMidiOutgoing = &orchestrationTransformer.midiInputIncoming;
    inputFilter->orchestrationConditioningOutgoing =
        &orchestrationTransformer.conditioningIncoming;
    inputFilter->onReductionInput = [&reduction] { reduction.notify(); }; // a key wakes the RT at once
}

auto AppSession::bindActiveMusicBackend() -> void {
    musicTransformer.orchestrationReductionIncoming = nullptr;
    musicTransformer.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerV1.orchestrationReductionIncoming = nullptr;
    reductionTransformerV1.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerV2.orchestrationReductionIncoming = nullptr;
    reductionTransformerV2.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerPianoReduction.orchestrationReductionIncoming = nullptr;
    reductionTransformerAnticipated.orchestrationReductionIncoming = nullptr;
    reductionTransformerWait.orchestrationReductionIncoming = nullptr;
    reductionTransformerHybrid.orchestrationReductionIncoming = nullptr;
    reductionTransformerInformativeWait.orchestrationReductionIncoming = nullptr;
    reductionTransformerHybridIW.orchestrationReductionIncoming = nullptr;
    reductionTransformerHybridEvent.orchestrationReductionIncoming = nullptr;
    reductionTransformerHybridChord.orchestrationReductionIncoming = nullptr;
    reductionTransformerHybridGroup.orchestrationReductionIncoming = nullptr;
    reductionTransformerHybridV15.orchestrationReductionIncoming = nullptr;
    reductionTransformerHybridV16.orchestrationReductionIncoming = nullptr;
    reductionTransformerMelodyFirst.orchestrationReductionIncoming = nullptr;
    reductionTransformerPianoReduction.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerAnticipated.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerWait.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerHybrid.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerInformativeWait.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerHybridIW.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerHybridEvent.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerHybridChord.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerHybridGroup.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerHybridV15.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerHybridV16.orchestrationUpdatesIncoming = nullptr;
    reductionTransformerMelodyFirst.orchestrationUpdatesIncoming = nullptr;
    musicTransformer.orchestrationRestampsIncoming = nullptr;
    reductionTransformerV1.orchestrationRestampsIncoming = nullptr;
    reductionTransformerV2.orchestrationRestampsIncoming = nullptr;
    reductionTransformerPianoReduction.orchestrationRestampsIncoming = nullptr;
    reductionTransformerAnticipated.orchestrationRestampsIncoming = nullptr;
    reductionTransformerWait.orchestrationRestampsIncoming = nullptr;
    reductionTransformerHybrid.orchestrationRestampsIncoming = nullptr;
    reductionTransformerInformativeWait.orchestrationRestampsIncoming = nullptr;
    reductionTransformerHybridIW.orchestrationRestampsIncoming = nullptr;
    reductionTransformerHybridEvent.orchestrationRestampsIncoming = nullptr;
    reductionTransformerHybridChord.orchestrationRestampsIncoming = nullptr;
    reductionTransformerHybridGroup.orchestrationRestampsIncoming = nullptr;
    reductionTransformerHybridV15.orchestrationRestampsIncoming = nullptr;
    reductionTransformerHybridV16.orchestrationRestampsIncoming = nullptr;
    reductionTransformerMelodyFirst.orchestrationRestampsIncoming = nullptr;

    auto &reduction = activeReduction();
    reduction.orchestrationReductionIncoming = &orchestrationTransformer.reductionIncoming;
    reduction.orchestrationUpdatesIncoming = &orchestrationTransformer.updatesIncoming;
    reduction.orchestrationRestampsIncoming = &orchestrationTransformer.restampsIncoming;

    musicTransformer.voiceSeparation = nullptr;
    reductionTransformerV1.voiceSeparation = nullptr;
    reductionTransformerV2.voiceSeparation = nullptr;
    reductionTransformerPianoReduction.voiceSeparation = nullptr;
    reductionTransformerAnticipated.voiceSeparation = nullptr;
    reductionTransformerWait.voiceSeparation = nullptr;
    reductionTransformerHybrid.voiceSeparation = nullptr;
    reductionTransformerInformativeWait.voiceSeparation = nullptr;
    reductionTransformerHybridIW.voiceSeparation = nullptr;
    reductionTransformerHybridEvent.voiceSeparation = nullptr;
    reductionTransformerHybridChord.voiceSeparation = nullptr;
    reductionTransformerHybridGroup.voiceSeparation = nullptr;
    reductionTransformerHybridV15.voiceSeparation = nullptr;
    reductionTransformerHybridV16.voiceSeparation = nullptr;
    reductionTransformerMelodyFirst.voiceSeparation = nullptr;
    reduction.voiceSeparation = voiceSeparation.isLoaded() ? &voiceSeparation : nullptr;

    outputPlayback.reductionOutputQueue = &reduction.outputTokenQueue;
    // CC17 on every model switch of a hybrid (OutputPlayback::kModelSwitchCc)
    if (&reduction == &reductionTransformerHybridGroup)
        outputPlayback.setSimultaneousModelActive([this] { return ! reductionTransformerHybridGroup.usesSilentModel(); });
    else if (&reduction == &reductionTransformerHybridV15)
        outputPlayback.setSimultaneousModelActive([this] { return ! reductionTransformerHybridV15.usesSilentModel(); });
    else if (&reduction == &reductionTransformerHybridV16)
        outputPlayback.setSimultaneousModelActive([this] { return ! reductionTransformerHybridV16.usesSilentModel(); });
    else if (&reduction == &reductionTransformerHybridChord)
        outputPlayback.setSimultaneousModelActive([this] { return ! reductionTransformerHybridChord.usesSilentModel(); });
    else if (&reduction == &reductionTransformerHybridEvent)
        outputPlayback.setSimultaneousModelActive([this] { return ! reductionTransformerHybridEvent.usesSilentModel(); });
    else if (&reduction == &reductionTransformerHybridIW)
        outputPlayback.setSimultaneousModelActive([this] { return ! reductionTransformerHybridIW.usesSilentModel(); });
    else
        outputPlayback.setSimultaneousModelActive(nullptr);
    // Hybrid v1.6: model 2 cuts its own clashes (R66 CUT_CLASH), so the OT's release on clash is off while it draws;
    // model 1 cuts none, so the release applies while it does
    if (&reduction == &reductionTransformerHybridV16)
        orchestrationTransformer.setRtCutsClashes([this] { return ! reductionTransformerHybridV16.usesSilentModel(); });
    else
        orchestrationTransformer.setRtCutsClashes(nullptr);

    rebuildInputFilter();
}

auto AppSession::setMusicModelArch(MusicModelArch arch) -> void {
    auto callback = activeReduction().onInputDataChanged;

    musicModelArch = arch;
    bindActiveMusicBackend();
    setOnInputDataChanged(std::move(callback));
    // the pedal's silence holds across a switch of model (the pause is the active reduction's own flag)
    if (midiInputProcess.isPedalSilenced())
        activeReduction().setGenerationPause(true, "pedal");
}

auto AppSession::isMusicModelLoaded() const -> bool {
    return activeReduction().isModelLoaded();
}

auto AppSession::isMusicThreadRunning() const -> bool {
    return activeReduction().isRunningOrSimulated();
}

auto AppSession::getMusicDirectInputBlock() -> juce::Atomic<bool> & {
    return activeReduction().directInputBlock;
}

auto AppSession::getActiveInputData() const -> std::vector<int32_t> {
    return activeReduction().getInputData();
}

auto AppSession::setOnInputDataChanged(std::function<void(std::vector<int32_t>)> callback) -> void {
    musicTransformer.onInputDataChanged = nullptr;
    reductionTransformerV1.onInputDataChanged = nullptr;
    reductionTransformerV2.onInputDataChanged = nullptr;
    reductionTransformerPianoReduction.onInputDataChanged = nullptr;
    reductionTransformerAnticipated.onInputDataChanged = nullptr;
    reductionTransformerWait.onInputDataChanged = nullptr;
    reductionTransformerHybrid.onInputDataChanged = nullptr;
    reductionTransformerInformativeWait.onInputDataChanged = nullptr;
    reductionTransformerHybridIW.onInputDataChanged = nullptr;
    reductionTransformerHybridEvent.onInputDataChanged = nullptr;
    reductionTransformerHybridChord.onInputDataChanged = nullptr;
    reductionTransformerHybridGroup.onInputDataChanged = nullptr;
    reductionTransformerHybridV15.onInputDataChanged = nullptr;
    reductionTransformerHybridV16.onInputDataChanged = nullptr;
    reductionTransformerMelodyFirst.onInputDataChanged = nullptr;
    activeReduction().onInputDataChanged = std::move(callback);
}

auto AppSession::setOrchestrationModel(const juce::String &name) -> bool {
    auto model = createOrchestrationModel(name.toStdString());
    if (model == nullptr)
        return false;

    testOrchestrationTransformerThread.stop();
    orchestrationModel = std::move(model);
    orchestrationModel->samplingAlert = &modelSamplingAlert;
    orchestrationModel->getOutputTimings = &orchestrationTransformer.getOutputAccum;
    orchestrationTransformer.orchestrationModel = orchestrationModel.get();

    applyVocsepEnsembleSettings();
    return true;
}

auto AppSession::loadUserSettings() -> void {
    const auto u = presetStore.settings.getChildWithName("userSettings");
    const auto flag = [&](const char *key, bool fallback) {
        return u.isValid() && u.hasProperty(key) ? static_cast<bool>(u.getProperty(key)) : fallback;
    };
    UserSettings::setOuterVoicesOutward(flag("outerVoicesOutward", UserSettings::kOuterVoicesOutwardDefault));
    UserSettings::setOneInstrumentPerOctave(flag("oneInstrumentPerOctave", UserSettings::kOneInstrumentPerOctaveDefault));
    UserSettings::setShowKeySignature(flag("showKeySignature", UserSettings::kShowKeySignatureDefault));
    UserSettings::setMelodyPitchBias(flag("melodyPitchBias", UserSettings::kMelodyPitchBiasDefault));
    UserSettings::setMelodyContinuation(flag("melodyContinuation", UserSettings::kMelodyContinuationDefault));
    UserSettings::setScoreViewerModes(u.isValid() && u.hasProperty("scoreViewerModes")
                                          ? static_cast<int>(u.getProperty("scoreViewerModes"))
                                          : UserSettings::kScoreViewerModesDefault);
}

auto AppSession::saveUserSettings() -> void {
    auto u = presetStore.settings.getOrCreateChildWithName("userSettings", nullptr);
    u.setProperty("outerVoicesOutward", UserSettings::outerVoicesOutward(), nullptr);
    u.setProperty("oneInstrumentPerOctave", UserSettings::oneInstrumentPerOctave(), nullptr);
    u.setProperty("showKeySignature", UserSettings::showKeySignature(), nullptr);
    u.setProperty("scoreViewerModes", UserSettings::scoreViewerModes(), nullptr);
    u.setProperty("melodyPitchBias", UserSettings::melodyPitchBias(), nullptr);
    u.setProperty("melodyContinuation", UserSettings::melodyContinuation(), nullptr);
    presetStore.saveSettings();
}

auto AppSession::getVocsepEnsembleSettings() -> VocsepEnsembleSettings {
    auto orch = presetStore.settings.getOrCreateChildWithName("orchestration", nullptr);
    VocsepEnsembleSettings out;
    if (orch.hasProperty("vocsepEnsemble"))
        out.enabled = static_cast<bool>(orch.getProperty("vocsepEnsemble"));
    if (orch.hasProperty("vocsepEnsembleAddP"))
        out.addP = static_cast<float>(static_cast<double>(orch.getProperty("vocsepEnsembleAddP")));
    if (orch.hasProperty("vocsepEnsembleRemoveP"))
        out.removeP =
            static_cast<float>(static_cast<double>(orch.getProperty("vocsepEnsembleRemoveP")));
    return out;
}

auto AppSession::applyVocsepEnsembleSettings() -> void {
    if (orchestrationModel == nullptr)
        return;
    const auto settings = getVocsepEnsembleSettings();
    orchestrationModel->setVocsepEnsembleEnabled(settings.enabled);
    orchestrationModel->setVocsepEnsembleAddP(settings.addP);
    orchestrationModel->setVocsepEnsembleRemoveP(settings.removeP);
}

auto AppSession::setVocsepEnsembleSettings(const VocsepEnsembleSettings &settings) -> void {
    auto orch = presetStore.settings.getOrCreateChildWithName("orchestration", nullptr);
    orch.setProperty("vocsepEnsemble", settings.enabled, nullptr);
    orch.setProperty("vocsepEnsembleAddP", static_cast<double>(settings.addP), nullptr);
    orch.setProperty("vocsepEnsembleRemoveP", static_cast<double>(settings.removeP), nullptr);
    presetStore.saveSettings();
    applyVocsepEnsembleSettings();
}

auto AppSession::vocsepEnsembleAvailable() const -> bool {
    return orchestrationModel != nullptr && orchestrationModel->supportsVocsepEnsemble()
           && voiceSeparation.isLoaded();
}

auto AppSession::isGenerationStopping() const -> bool {
    return stopJoinInFlight.load(std::memory_order_acquire);
}

auto AppSession::startGeneration() -> void {
    if (replayActive.load()) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::InfoIcon, "Replay loaded",
                                               "Close the replay on the Replay page to play live.");
        return;
    }
    if (! isMusicModelLoaded()) {
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon,
            UiConstants::workspaceGenerationNoModelTitle,
            UiConstants::workspaceGenerationNoModelMessage);
        return;
    }

    if (isGenerationStopping()) {
        reportThreadProblem(modelSamplingAlert,
                            "Previous stop is still joining workers; wait a moment and Start again");
        return;
    }

    if (modelConfig.inputMode == InputMode::Direct && modelConfig.directInputStartOnInput)
        getMusicDirectInputBlock() = true;
    else
        getMusicDirectInputBlock() = false;

    midiInputProcess.resetForStart();
    if (inputFilter != nullptr)
        inputFilter->reset();

    // The clock goes back to 0 BEFORE the workers start: a reduction stream starts at the clock
    // it reads first (a Force restart used to start it at the stopped clock's old time).
    if (! mtcClockActive) {
        clock.startAtTime(0);
    } else {
        clock.setMtcTime(0);
    }
    logRunStart();
    // The settings this run starts with, for replaying the session log (LogReplay::presetOf).
    SessionLog::add("UI", "Preset applied: " + juce::JSON::toString(presetStore.currentPresetJson(), true));
    startThreadOrReport(activeReduction(), modelSamplingAlert);
    startThreadOrReport(orchestrationTransformer, modelSamplingAlert);
    startThreadOrReport(outputPlayback, modelSamplingAlert);
    if (orchestrationModel != nullptr && orchestrationModel->getName() == "TestModel")
        testOrchestrationTransformerThread.start(clock, orchestrationTransformer);
}

auto AppSession::startGenerationForReplay(uint32_t clockCs) -> void {
    // startGeneration without the worker threads (the offline simulator steps them itself).
    if (modelConfig.inputMode == InputMode::Direct && modelConfig.directInputStartOnInput)
        getMusicDirectInputBlock() = true;
    else
        getMusicDirectInputBlock() = false;
    midiInputProcess.resetForStart();
    if (inputFilter != nullptr)
        inputFilter->reset();
    clock.startAtTime(clockCs);
    logRunStart();
}

auto AppSession::stopGenerationForReplay() -> void {
    // stopGeneration without the worker threads.
    logRunStop();
    for (ReductionTransformer *reduction:
         {static_cast<ReductionTransformer *>(&musicTransformer),
          static_cast<ReductionTransformer *>(&reductionTransformerV1),
          static_cast<ReductionTransformer *>(&reductionTransformerV2),
          static_cast<ReductionTransformer *>(&reductionTransformerPianoReduction),
          static_cast<ReductionTransformer *>(&reductionTransformerAnticipated),
          static_cast<ReductionTransformer *>(&reductionTransformerWait),
          static_cast<ReductionTransformer *>(&reductionTransformerHybrid),
          static_cast<ReductionTransformer *>(&reductionTransformerInformativeWait),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridIW),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridEvent),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridChord),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridGroup),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridV15),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridV16),
          static_cast<ReductionTransformer *>(&reductionTransformerMelodyFirst)})
        reduction->resetAheadThrottle();
    clock.stop();
    outputPlayback.resetProgress();
    outputPlayback.clearNoteOnHistory();
    for (ReductionTransformer *reduction:
         {static_cast<ReductionTransformer *>(&musicTransformer),
          static_cast<ReductionTransformer *>(&reductionTransformerV1),
          static_cast<ReductionTransformer *>(&reductionTransformerV2),
          static_cast<ReductionTransformer *>(&reductionTransformerPianoReduction),
          static_cast<ReductionTransformer *>(&reductionTransformerAnticipated),
          static_cast<ReductionTransformer *>(&reductionTransformerWait),
          static_cast<ReductionTransformer *>(&reductionTransformerHybrid),
          static_cast<ReductionTransformer *>(&reductionTransformerInformativeWait),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridIW),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridEvent),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridChord),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridGroup),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridV15),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridV16),
          static_cast<ReductionTransformer *>(&reductionTransformerMelodyFirst)})
        reduction->clearOutputHistory();
    if (outputProcessor != nullptr) {
        outputProcessor->clear();
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Play, "MIDI_OUT", {{"kind", "clear"}});
    }
}

auto AppSession::stopGeneration() -> void {
    logRunStop();
    testOrchestrationTransformerThread.stop();
    musicTransformer.signalThreadShouldExit();
    reductionTransformerV1.signalThreadShouldExit();
    reductionTransformerV2.signalThreadShouldExit();
    reductionTransformerPianoReduction.signalThreadShouldExit();
    reductionTransformerAnticipated.signalThreadShouldExit();
    reductionTransformerWait.signalThreadShouldExit();
    reductionTransformerHybrid.signalThreadShouldExit();
    reductionTransformerInformativeWait.signalThreadShouldExit();
    reductionTransformerHybridIW.signalThreadShouldExit();
    reductionTransformerHybridEvent.signalThreadShouldExit();
    reductionTransformerHybridChord.signalThreadShouldExit();
    reductionTransformerHybridGroup.signalThreadShouldExit();
    reductionTransformerHybridV15.signalThreadShouldExit();
    reductionTransformerHybridV16.signalThreadShouldExit();
    reductionTransformerMelodyFirst.signalThreadShouldExit();
    orchestrationTransformer.signalThreadShouldExit();
    outputPlayback.signalThreadShouldExit();

    // Unblock the UI immediately: clock/audio clear must not wait on ORT joins.
    musicTransformer.resetAheadThrottle();
    reductionTransformerV1.resetAheadThrottle();
    reductionTransformerV2.resetAheadThrottle();
    reductionTransformerPianoReduction.resetAheadThrottle();
    reductionTransformerAnticipated.resetAheadThrottle();
    reductionTransformerWait.resetAheadThrottle();
    reductionTransformerHybrid.resetAheadThrottle();
    reductionTransformerInformativeWait.resetAheadThrottle();
    reductionTransformerHybridIW.resetAheadThrottle();
    reductionTransformerHybridEvent.resetAheadThrottle();
    reductionTransformerHybridChord.resetAheadThrottle();
    reductionTransformerHybridGroup.resetAheadThrottle();
    reductionTransformerHybridV15.resetAheadThrottle();
    reductionTransformerHybridV16.resetAheadThrottle();
    reductionTransformerMelodyFirst.resetAheadThrottle();
    clock.stop();
    outputPlayback.resetProgress();
    outputPlayback.clearNoteOnHistory();
    musicTransformer.clearOutputHistory();
    reductionTransformerV1.clearOutputHistory();
    reductionTransformerV2.clearOutputHistory();
    reductionTransformerPianoReduction.clearOutputHistory();
    reductionTransformerAnticipated.clearOutputHistory();
    reductionTransformerWait.clearOutputHistory();
    reductionTransformerHybrid.clearOutputHistory();
    reductionTransformerInformativeWait.clearOutputHistory();
    reductionTransformerHybridIW.clearOutputHistory();
    reductionTransformerHybridEvent.clearOutputHistory();
    reductionTransformerHybridChord.clearOutputHistory();
    reductionTransformerHybridGroup.clearOutputHistory();
    reductionTransformerHybridV15.clearOutputHistory();
    reductionTransformerHybridV16.clearOutputHistory();
    reductionTransformerMelodyFirst.clearOutputHistory();
    if (outputProcessor != nullptr) {
        outputProcessor->clear();
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Play, "MIDI_OUT", {{"kind", "clear"}});
    }

    if (stopJoinInFlight.exchange(true, std::memory_order_acq_rel))
        return;

    // Join workers off the message thread so Stop stays responsive while Dense/IC finish ORT.
    std::thread([this] {
        stopThreadOrReport(musicTransformer, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerV1, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerV2, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerPianoReduction, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerAnticipated, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerWait, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerHybrid, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerInformativeWait, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerHybridIW, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerHybridEvent, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerHybridChord, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerHybridGroup, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerHybridV15, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerHybridV16, modelSamplingAlert);
        stopThreadOrReport(reductionTransformerMelodyFirst, modelSamplingAlert);
        stopThreadOrReport(orchestrationTransformer, modelSamplingAlert);
        stopThreadOrReport(outputPlayback, modelSamplingAlert);
        // Again now that every worker has exited: a reduction that was mid-draw when Stop
        // cleared its history above added that last note afterwards (a Force restart then
        // showed one note of the old run in the new one).
        for (ReductionTransformer *reduction:
             {static_cast<ReductionTransformer *>(&musicTransformer), static_cast<ReductionTransformer *>(&reductionTransformerV1),
              static_cast<ReductionTransformer *>(&reductionTransformerV2),
              static_cast<ReductionTransformer *>(&reductionTransformerPianoReduction),
              static_cast<ReductionTransformer *>(&reductionTransformerAnticipated),
              static_cast<ReductionTransformer *>(&reductionTransformerWait),
              static_cast<ReductionTransformer *>(&reductionTransformerHybrid),
              static_cast<ReductionTransformer *>(&reductionTransformerInformativeWait),
              static_cast<ReductionTransformer *>(&reductionTransformerHybridIW),
              static_cast<ReductionTransformer *>(&reductionTransformerHybridEvent),
              static_cast<ReductionTransformer *>(&reductionTransformerHybridChord),
              static_cast<ReductionTransformer *>(&reductionTransformerHybridGroup),
              static_cast<ReductionTransformer *>(&reductionTransformerHybridV15),
              static_cast<ReductionTransformer *>(&reductionTransformerHybridV16),
              static_cast<ReductionTransformer *>(&reductionTransformerMelodyFirst)})
            reduction->clearOutputHistory();
        stopJoinInFlight.store(false, std::memory_order_release);
    }).detach();
}

auto AppSession::activeAnticipated() -> RtLogitAdjustments * {
    switch (musicModelArch) {
        case MusicModelArch::DenseAnticipatedPiano: return &reductionTransformerAnticipated;
        case MusicModelArch::DenseAnticipatedWait: return &reductionTransformerWait;
        case MusicModelArch::DenseHybrid: return &reductionTransformerHybrid;
        case MusicModelArch::DenseHybridInformativeWait: return &reductionTransformerHybridIW;
        case MusicModelArch::DenseHybridEvent: return &reductionTransformerHybridEvent;
        case MusicModelArch::DenseHybridChordToken: return &reductionTransformerHybridChord;
        case MusicModelArch::DenseHybridGroup: return &reductionTransformerHybridGroup;
        default: return nullptr; // Hybrid v1.5 / v1.6 have no logit adjustments
    }
}

auto AppSession::logitAdjustmentsToVar() -> juce::var {
    auto *root = new juce::DynamicObject();
    root->setProperty("biasesOn", BiasSettings::enabled());
    root->setProperty("biasesOnlyWhenPianoSilent", BiasSettings::onlyWhenPianoSilent());
    root->setProperty("presetRegisterMix", RegisterMix::Target::presetsUseMix());
    root->setProperty("logitTdStrength", TdOnsetBias::strength());
    if (auto *m = activeAnticipated()) {
        auto *model = new juce::DynamicObject();
        model->setProperty("pitchBias", m->isPitchBiasEnabled());
        model->setProperty("durationBias", m->isDurationBiasEnabled());
        model->setProperty("onsetGapBias", m->isOnsetGapBiasEnabled());
        model->setProperty("shortGapPenalty", m->isShortGapPenaltyEnabled());
        model->setProperty("logitTd", m->isLogitTdEnabled());
        model->setProperty("pitchTau", m->getPitchTauBase());
        model->setProperty("pitchTauPrime", m->getPitchTauPrimeBase());
        model->setProperty("durationTau", m->getDurationTauBase());
        model->setProperty("durationTauPrime", m->getDurationTauPrimeBase());
        model->setProperty("onsetGapTau", m->getOnsetGapTauBase());
        model->setProperty("waitMinPlay", m->getWaitMinPlay());
        root->setProperty("model", juce::var(model));
        if (m->hasSilentSide()) {
            auto *v1 = new juce::DynamicObject();
            v1->setProperty("pitchBias", m->hybridV1PitchBias.load());
            v1->setProperty("durationBias", m->hybridV1DurationBias.load());
            v1->setProperty("onsetGapBias", m->hybridV1OnsetGapBias.load());
            v1->setProperty("shortGapPenalty", m->hybridV1ShortGapPenalty.load());
            v1->setProperty("logitTd", m->hybridV1LogitTd.load());
            v1->setProperty("pitchTau", m->hybridV1PitchTau.load());
            v1->setProperty("pitchTauPrime", m->hybridV1PitchTauPrime.load());
            v1->setProperty("durationTau", m->hybridV1DurationTau.load());
            v1->setProperty("durationTauPrime", m->hybridV1DurationTauPrime.load());
            v1->setProperty("onsetGapTau", m->hybridV1OnsetGapTau.load());
            root->setProperty("hybridV1", juce::var(v1));
        }
    }
    return juce::var(root);
}

auto AppSession::applyLogitAdjustments(const juce::var &a) -> void {
    if (! a.isObject())
        return;
    if (a.hasProperty("biasesOn"))
        BiasSettings::setEnabled(static_cast<bool>(a["biasesOn"]));
    if (a.hasProperty("biasesOnlyWhenPianoSilent"))
        BiasSettings::setOnlyWhenPianoSilent(static_cast<bool>(a["biasesOnlyWhenPianoSilent"]));
    if (a.hasProperty("presetRegisterMix"))
        RegisterMix::Target::setPresetsUseMix(static_cast<bool>(a["presetRegisterMix"]));
    if (a.hasProperty("logitTdStrength"))
        TdOnsetBias::setStrength(static_cast<float>(a["logitTdStrength"]));
    auto *m = activeAnticipated();
    if (m == nullptr)
        return;
    const auto flag = [](const juce::var &o, const char *key, auto setter) {
        if (o.hasProperty(key))
            setter(static_cast<bool>(o[key]));
    };
    const auto value = [](const juce::var &o, const char *key, auto setter) {
        if (o.hasProperty(key))
            setter(static_cast<float>(o[key]));
    };
    if (const auto &model = a["model"]; model.isObject()) {
        flag(model, "pitchBias", [m](bool on) { m->setPitchBiasEnabled(on); });
        flag(model, "durationBias", [m](bool on) { m->setDurationBiasEnabled(on); });
        flag(model, "onsetGapBias", [m](bool on) { m->setOnsetGapBiasEnabled(on); });
        flag(model, "shortGapPenalty", [m](bool on) { m->setShortGapPenaltyEnabled(on); });
        flag(model, "logitTd", [m](bool on) { m->setLogitTdEnabled(on); });
        value(model, "pitchTau", [m](float t) { m->setPitchTauBase(t); });
        value(model, "pitchTauPrime", [m](float t) { m->setPitchTauPrimeBase(t); });
        value(model, "durationTau", [m](float t) { m->setDurationTauBase(t); });
        value(model, "durationTauPrime", [m](float t) { m->setDurationTauPrimeBase(t); });
        value(model, "onsetGapTau", [m](float t) { m->setOnsetGapTauBase(t); });
        value(model, "waitMinPlay", [m](float p) { m->setWaitMinPlay(p); });
    }
    if (const auto &v1 = a["hybridV1"]; v1.isObject() && m->hasSilentSide()) {
        flag(v1, "pitchBias", [m](bool on) { m->hybridV1PitchBias.store(on); });
        flag(v1, "durationBias", [m](bool on) { m->hybridV1DurationBias.store(on); });
        flag(v1, "onsetGapBias", [m](bool on) { m->hybridV1OnsetGapBias.store(on); });
        flag(v1, "shortGapPenalty", [m](bool on) { m->hybridV1ShortGapPenalty.store(on); });
        flag(v1, "logitTd", [m](bool on) { m->hybridV1LogitTd.store(on); });
        // its taus: a preset without them gets the base values (as before they existed)
        m->hybridV1PitchTau.store(DensePitchBias::TauBase);
        m->hybridV1PitchTauPrime.store(DensePitchBias::TauBase);
        m->hybridV1DurationTau.store(DenseDurationBias::TauBase);
        m->hybridV1DurationTauPrime.store(DenseDurationBias::TauPrimeBase);
        m->hybridV1OnsetGapTau.store(DenseOnsetGapBias::TauBase);
        value(v1, "pitchTau", [m](float t) { m->hybridV1PitchTau.store(t); });
        value(v1, "pitchTauPrime", [m](float t) { m->hybridV1PitchTauPrime.store(t); });
        value(v1, "durationTau", [m](float t) { m->hybridV1DurationTau.store(t); });
        value(v1, "durationTauPrime", [m](float t) { m->hybridV1DurationTauPrime.store(t); });
        value(v1, "onsetGapTau", [m](float t) { m->hybridV1OnsetGapTau.store(t); });
    }
}

auto AppSession::setOrchestrationMode(OrchestrationMode mode) -> void {
    const auto previous = orchestrationTransformer.getMode();
    if (OpLog::on()) {
        const auto name = [](OrchestrationMode m) {
            // "Step-in" is the user-facing name of OrchestrationMode::Edit (docs/OPLOGS.txt).
            return m == OrchestrationMode::Edit ? "Step-in" : m == OrchestrationMode::Jam ? "Jam" : "Accompaniment";
        };
        OpLog::emit(OpLog::Src::Ui, "MODE", {{"from", name(previous)}, {"to", name(mode)},
                                             {"by", OpLog::currentPad >= 0 ? OpLog::id('p', OpLog::currentPad) : std::string("ui")}});
    }
    SessionLog::add("MODE", juce::String(mode == OrchestrationMode::Edit  ? "Step-in"
                                         : mode == OrchestrationMode::Jam ? "Jam"
                                                                          : "Accompaniment"));
    orchestrationTransformer.setMode(mode);
    midiInputProcess.getLaunchpadGrid().setSelectedMode(mode);

    // Accompaniment: input never rewinds the model or clears the queue. Entering it keeps
    // every note already generated; leaving it for Edit / Jam drops every note that has not
    // started (sounding notes finish) and rewinds the model to now.
    const bool accompaniment = mode == OrchestrationMode::Accompaniment;
    for (ReductionTransformer *reduction:
         {static_cast<ReductionTransformer *>(&musicTransformer),
          static_cast<ReductionTransformer *>(&reductionTransformerV1),
          static_cast<ReductionTransformer *>(&reductionTransformerV2),
          static_cast<ReductionTransformer *>(&reductionTransformerPianoReduction),
          static_cast<ReductionTransformer *>(&reductionTransformerAnticipated),
          static_cast<ReductionTransformer *>(&reductionTransformerWait),
          static_cast<ReductionTransformer *>(&reductionTransformerHybrid),
          static_cast<ReductionTransformer *>(&reductionTransformerInformativeWait),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridIW),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridEvent),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridChord),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridGroup),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridV15),
          static_cast<ReductionTransformer *>(&reductionTransformerHybridV16),
          static_cast<ReductionTransformer *>(&reductionTransformerMelodyFirst)})
    {
        reduction->setKeepQueueOnInput(accompaniment);
        reduction->setEditMode(mode == OrchestrationMode::Edit);
    }
    applyAccompanimentCap();

    if (previous == OrchestrationMode::Accompaniment && ! accompaniment) {
        const auto now = static_cast<int32_t>(clock.getTime());
        SessionLog::add("CUT", "left Accompaniment: future removed from " + juce::String(now));
        outputPlayback.modeCutRequests.push(now);
        activeReduction().requestModeCut(now, "left Accompaniment");
    }
}

auto AppSession::applyAccompanimentCap() -> void {
    const int cap = midiInputProcess.getLaunchpadGrid().effectivePolyphonyCap();
    musicTransformer.setMaxPolyphony(cap);
    reductionTransformerV1.setMaxPolyphony(cap);
    reductionTransformerV2.setMaxPolyphony(cap);
    reductionTransformerPianoReduction.setMaxPolyphony(cap);
    reductionTransformerAnticipated.setMaxPolyphony(cap);
    reductionTransformerWait.setMaxPolyphony(cap);
    reductionTransformerHybrid.setMaxPolyphony(cap);
    reductionTransformerInformativeWait.setMaxPolyphony(cap);
    reductionTransformerHybridIW.setMaxPolyphony(cap);
    reductionTransformerHybridEvent.setMaxPolyphony(cap);
    reductionTransformerHybridChord.setMaxPolyphony(cap);
    reductionTransformerHybridGroup.setMaxPolyphony(cap);
    reductionTransformerHybridV15.setMaxPolyphony(cap);
    reductionTransformerHybridV16.setMaxPolyphony(cap);
    reductionTransformerMelodyFirst.setMaxPolyphony(cap);
}

auto AppSession::tick() -> void {
    auto &grid = midiInputProcess.getLaunchpadGrid();
    if (grid.tickPresetExpiry(AppTime::counterMs())) {
        SessionLog::add("LAUNCHPAD", "preset expired after 20 s: back to no preset (every instrument, TD / register AUTO)");
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Ui, "PRESET_EXPIRED", {});
    }
    const int64_t now = AppTime::nowMs();
    if (silenceRestart.tick(activityLog.pianoSilentForMs(now), activityLog.orchestraSilentForMs(now), clock.isRunning())) {
        SessionLog::add("RESTART", "10 s with nothing sounding: force restart");
        if (OpLog::on())
            OpLog::emit(OpLog::Src::Ui, "SILENCE_RESTART", {});
        forceRestart();
    }
}

auto AppSession::forceRestart() -> void {
    if (restartInFlight.exchange(true, std::memory_order_acq_rel))
        return;

    auto aliveFlag = alive;
    postToMessageThread([this, aliveFlag] {
        if (! aliveFlag->load())
            return;
        stopGeneration();

        // stopGeneration joins the workers off the message thread: wait for that, then start.
        std::thread([this, aliveFlag] {
            for (int waitedMs = 0;
                 aliveFlag->load() && stopJoinInFlight.load(std::memory_order_acquire)
                 && waitedMs < 20000;
                 waitedMs += 10)
                juce::Thread::sleep(10);
            postToMessageThread([this, aliveFlag] {
                if (! aliveFlag->load())
                    return;
                startGeneration();
                syncPauseTopLeds();
                restartsCompleted.fetch_add(1, std::memory_order_acq_rel);
                restartInFlight.store(false, std::memory_order_release);
            });
        }).detach();
    });
}

auto AppSession::syncPauseTopLeds() -> void {
    auto &grid = midiInputProcess.getLaunchpadGrid();
    grid.setTopLed(0, LaunchpadLighting::kOrange); // force restart
    grid.setTopLed(1, activeReduction().generationPause.get() ? LaunchpadLighting::kRed
                                                              : LaunchpadLighting::kOff);
    grid.setTopLed(2, orchestrationTransformer.paused.get() ? LaunchpadLighting::kRed
                                                            : LaunchpadLighting::kOff);
    grid.setTopLed(3, ReductionInputGate::isBlocked() ? LaunchpadLighting::kRed
                                                      : LaunchpadLighting::kOff);
}


// ---- operation log

auto AppSession::logSessionStart(const juce::String &origin) -> void {
    if (! OpLog::on())
        return;
    OpLog::Obj models;
    if (auto *m = orchestrationModel.get())
        models.add("ot", m->getName());
    OpLog::emit(OpLog::Src::Ui, "SESSION_START",
                {{"origin", origin}, {"app", ProjectInfo::versionString},
                 {"settings", presetStore.settings.toXmlString(juce::XmlElement::TextFormat().singleLine())},
                 {"rt", activeReduction().getThreadName()}, {"models", models.raw()},
                 {"checkpoint_every_ms", OpLog::kCheckpointEveryMs},
                 {"launchpad_layout", midiInputProcess.getLaunchpadGrid().layout1.load() ? 1 : LaunchpadGrid::kLayoutVersion}});
}

auto AppSession::logRunStart() -> void {
    if (! OpLog::on())
        return;
    currentRun = OpLog::nextRunId();
    OpLog::requestCheckpoints();
    OpLog::emit(OpLog::Src::Ui, "RUN_START",
                {{"run", OpLog::runId(currentRun)}, {"rt", activeReduction().getThreadName()},
                 {"settings", presetStore.settings.toXmlString(juce::XmlElement::TextFormat().singleLine())}});
}

auto AppSession::logRunStop() -> void {
    if (! OpLog::on() || currentRun < 0)
        return;
    OpLog::emit(OpLog::Src::Ui, "RUN_STOP",
                {{"run", OpLog::runId(currentRun)}, {"reason", restartInFlight.load() ? "restart" : "stop"}});
    currentRun = -1;
}
