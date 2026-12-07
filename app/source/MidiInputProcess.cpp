#include "VirtualOrch/AccompanimentMix.h"
#include "VirtualOrch/MidiInputProcess.h"
#include "VirtualOrch/KeyLanding.h"
#include "VirtualOrch/OpLog.h"
#include "VirtualOrch/AppTime.h"
#include "VirtualOrch/PerformanceActivity.h"
#include "VirtualOrch/SessionLog.h"

#include "VirtualOrch/LaunchpadProgrammerMap.h"

#include <algorithm>
#include <iostream>

namespace {

enum class LaunchpadFamily : int { Unknown = 0, Mk2 = 1, MiniMk3OrX = 2 };

auto detectLaunchpadFamily(const juce::String &name) -> LaunchpadFamily {
    if (name.containsIgnoreCase("MK2"))
        return LaunchpadFamily::Mk2;
    if (name.containsIgnoreCase("Mini") || name.containsIgnoreCase("Launchpad X")
        || name.containsIgnoreCase("LPX") || name.containsIgnoreCase("LPMini"))
        return LaunchpadFamily::MiniMk3OrX;
    return LaunchpadFamily::Unknown;
}

auto tryOpenOutput(const juce::String &identifier) -> std::unique_ptr<juce::MidiOutput> {
    if (identifier.isEmpty())
        return nullptr;
    return juce::MidiOutput::openDevice(identifier);
}

auto openLaunchpadMidiOutputForInput(const juce::MidiDeviceInfo &inputInfo)
    -> std::unique_ptr<juce::MidiOutput> {
    // Prefer matching by name / Launchpad MIDI port. Opening with the *input* id first is
    // unreliable on Linux (can return a non-null handle that does not drive LEDs).
    const auto outputs = juce::MidiOutput::getAvailableDevices();
    for (const auto &info : outputs)
        juce::Logger::writeToLog("[launchpad] available MIDI out: \"" + info.name
                                 + "\" id=" + info.identifier);

    for (const auto &info : outputs) {
        if (info.name == inputInfo.name)
            if (auto out = tryOpenOutput(info.identifier))
                return out;
    }

    juce::String midiPortId;
    juce::String dawPortId;
    juce::String anyLaunchpadId;
    for (const auto &info : outputs) {
        if (! info.name.containsIgnoreCase("Launchpad"))
            continue;
        if (anyLaunchpadId.isEmpty())
            anyLaunchpadId = info.identifier;
        const bool isDaw = info.name.containsIgnoreCase("DAW");
        if (isDaw) {
            if (dawPortId.isEmpty())
                dawPortId = info.identifier;
        } else if (midiPortId.isEmpty()) {
            midiPortId = info.identifier;
        }
    }

    if (auto out = tryOpenOutput(midiPortId))
        return out;
    if (auto out = tryOpenOutput(anyLaunchpadId))
        return out;
    if (auto out = tryOpenOutput(dawPortId))
        return out;
    if (auto out = tryOpenOutput(inputInfo.identifier))
        return out;
    return nullptr;
}

auto sendLaunchpadLed(juce::MidiOutput &output, LaunchpadFamily family, int midiNote,
                      uint8_t paletteColour) -> void {
    // Top-row scene buttons are addressed as CCs 104-111 (MK2); Mini Mk3 / X use 91-98.
    const bool topRow = midiNote >= LaunchpadGrid::kTopCcBase
                        && midiNote < LaunchpadGrid::kTopCcBase + LaunchpadGrid::kTopCcCount;
    if (topRow && family == LaunchpadFamily::MiniMk3OrX)
        midiNote = LaunchpadProgrammerMap::kMiniTopCcBase + (midiNote - LaunchpadGrid::kTopCcBase);

    // Note-on ch1 / velocity=palette works on MK2 and Mini Mk3 Programmer mode.
    output.sendMessageNow(
        juce::MidiMessage::noteOn(1, midiNote, static_cast<juce::uint8>(paletteColour)));

    // CC lighting for the top row matches Programmer docs.
    if (topRow) {
        output.sendMessageNow(juce::MidiMessage::controllerEvent(
            1, midiNote, static_cast<juce::uint8>(paletteColour)));
    }

    const auto note7 = static_cast<uint8_t>(midiNote & 0x7f);

    // SysEx lighting is more reliable across layouts (MK2 Session indices = note numbers).
    if (family == LaunchpadFamily::Mk2 || family == LaunchpadFamily::Unknown) {
        const uint8_t mk2[] = {0x00, 0x20, 0x29, 0x02, 0x18, 0x0A, note7, paletteColour};
        output.sendMessageNow(juce::MidiMessage::createSysExMessage(mk2, (int) sizeof(mk2)));
        if (family == LaunchpadFamily::Mk2)
            return;
    }

    // Mini Mk3 / X: lighting type 0 (static palette), LED index, colour.
    const uint8_t miniMk3[] = {0x00, 0x20, 0x29, 0x02, 0x0D, 0x03, 0x00, note7, paletteColour};
    const uint8_t launchpadX[] = {0x00, 0x20, 0x29, 0x02, 0x0C, 0x03, 0x00, note7, paletteColour};
    output.sendMessageNow(juce::MidiMessage::createSysExMessage(miniMk3, (int) sizeof(miniMk3)));
    output.sendMessageNow(juce::MidiMessage::createSysExMessage(launchpadX, (int) sizeof(launchpadX)));
}

auto prepareLaunchpadForLeds(juce::MidiOutput &output, LaunchpadFamily family) -> void {
    if (family == LaunchpadFamily::Mk2 || family == LaunchpadFamily::Unknown) {
        // Brief all-pad flash so a bad out port is obvious immediately.
        const uint8_t allOn[] = {0x00, 0x20, 0x29, 0x02, 0x18, 0x0E, 0x05};
        const uint8_t allOff[] = {0x00, 0x20, 0x29, 0x02, 0x18, 0x0E, 0x00};
        output.sendMessageNow(juce::MidiMessage::createSysExMessage(allOn, (int) sizeof(allOn)));
        juce::Thread::sleep(120);
        output.sendMessageNow(juce::MidiMessage::createSysExMessage(allOff, (int) sizeof(allOff)));
        if (family == LaunchpadFamily::Mk2)
            return;
    }

    // Mini Mk3 / X: enter Programmer layout (0x7F). Product bytes: Mini=0x0D, X=0x0C.
    const uint8_t miniMk3[] = {0x00, 0x20, 0x29, 0x02, 0x0D, 0x00, 0x7F};
    const uint8_t launchpadX[] = {0x00, 0x20, 0x29, 0x02, 0x0C, 0x00, 0x7F};
    output.sendMessageNow(juce::MidiMessage::createSysExMessage(miniMk3, (int) sizeof(miniMk3)));
    output.sendMessageNow(juce::MidiMessage::createSysExMessage(launchpadX, (int) sizeof(launchpadX)));
}

} // namespace

MidiInputProcess::MidiInputProcess(Clock &clock,
                                   std::function<ReductionTransformer &()> activeReductionIn,
                                   ModelConfig &modelConfig,
                                   std::unique_ptr<OutputProcessor> &outputProcessor,
                                   std::unique_ptr<InputFilter> &inputFilter,
                                   juce::String &selectedMidiInputIdentifier,
                                   juce::String &selectedPedalMidiInputIdentifier,
                                   juce::String &selectedAdditionalMidiInputIdentifier,
                                   juce::String &selectedLaunchpadMidiIdentifier,
                                   juce::String &selectedMtcClockIdentifier,
                                   bool &mtcClockActive)
    : clock(clock),
      activeReduction(std::move(activeReductionIn)),
      modelConfig(modelConfig),
      outputProcessor(outputProcessor),
      inputFilter(inputFilter),
      selectedMidiInputIdentifier(selectedMidiInputIdentifier),
      selectedPedalMidiInputIdentifier(selectedPedalMidiInputIdentifier),
      selectedAdditionalMidiInputIdentifier(selectedAdditionalMidiInputIdentifier),
      selectedLaunchpadMidiIdentifier(selectedLaunchpadMidiIdentifier),
      selectedMtcClockIdentifier(selectedMtcClockIdentifier),
      mtcClockActive(mtcClockActive) {
    launchpadGrid.set_led = [this](int midiNote, uint8_t paletteColour) {
        const juce::ScopedLock lock(launchpadMidiOutputLock);
        if (launchpadMidiOutput == nullptr)
            return;
        sendLaunchpadLed(*launchpadMidiOutput,
                         static_cast<LaunchpadFamily>(launchpadFamily),
                         midiNote,
                         paletteColour);
    };
}

auto MidiInputProcess::isMusicThreadRunning() const -> bool {
    return activeReduction().isRunningOrSimulated();
}

auto MidiInputProcess::musicDirectInputBlock() -> juce::Atomic<bool> & {
    return activeReduction().directInputBlock;
}

MidiInputProcess::~MidiInputProcess() {
    const juce::ScopedLock lock(launchpadMidiOutputLock);
    launchpadMidiOutput.reset();
}

auto MidiInputProcess::setLaunchpadMidiOutput(std::unique_ptr<juce::MidiOutput> output) -> void {
    {
        const juce::ScopedLock lock(launchpadMidiOutputLock);
        launchpadMidiOutput = std::move(output);
        if (launchpadMidiOutput != nullptr) {
            const auto family = detectLaunchpadFamily(launchpadMidiOutput->getName());
            launchpadFamily = static_cast<int>(family);
            juce::Logger::writeToLog(
                "[launchpad] family="
                + juce::String(family == LaunchpadFamily::Mk2             ? "MK2"
                               : family == LaunchpadFamily::MiniMk3OrX ? "MiniMk3/X"
                                                                        : "unknown"));
            prepareLaunchpadForLeds(*launchpadMidiOutput, family);
        } else {
            launchpadFamily = static_cast<int>(LaunchpadFamily::Unknown);
        }
    }
    launchpadGrid.refreshAllLeds();
}

auto MidiInputProcess::setLaunchpadMidiOutputForInputDevice(const juce::MidiDeviceInfo &inputInfo) -> void {
    auto output = openLaunchpadMidiOutputForInput(inputInfo);
    if (output == nullptr) {
        juce::Logger::writeToLog(
            "[launchpad] failed to open MIDI output for LEDs (input name=\"" + inputInfo.name
            + "\" id=" + inputInfo.identifier + ")");
    } else {
        juce::Logger::writeToLog("[launchpad] MIDI output opened for LEDs: " + output->getName());
    }
    setLaunchpadMidiOutput(std::move(output));
}

void MidiInputProcess::resetForStart() {
    tokensToSend.clear();
    notesOnToSend.clear();
    if (modelConfig.inputMode == InputMode::Direct && modelConfig.directInputHoldBass
        && modelConfig.directInputInitialBass != -1) {
        bassHeld = modelConfig.directInputInitialBass;
    } else {
        bassHeld = std::nullopt;
    }
}

auto MidiInputProcess::hasUnflushedDirectNotes() const -> bool {
    for (const auto &[pitch, note]: notesOnToSend) {
        juce::ignoreUnused(pitch);
        if (! note.flushedTime.has_value())
            return true;
    }
    return false;
}

void MidiInputProcess::sendTokensToMusicTransformer(const std::optional<int32_t> atTime) {
    for (auto &token: tokensToSend) {
        if (atTime.has_value()) {
            token.time = atTime.value();
        }
        if (inputFilter != nullptr)
            inputFilter->filter(token);
    }
    tokensToSend.clear();
}

void MidiInputProcess::timerCallback() {
    if (modelConfig.inputMode != InputMode::Direct) {
        throw std::runtime_error("Timer should not be running in non-direct input mode.");
    }

    uint32_t time = clock.getTime();
    if ((! hasUnflushedDirectNotes() && ! (modelConfig.directInputSendNoteOffs && ! tokensToSend.empty()))
        || time - lastTokenAddedTime <= modelConfig.directInputWindowLength) {
        return;
    }
    flushDirectNotes();
    stopTimer();
}

void MidiInputProcess::flushDirectNotes() {
    std::optional<int32_t> atTime;
    if (modelConfig.directInputStartOnInput && musicDirectInputBlock().get()) {
        atTime = static_cast<int32_t>(lastTokenAddedTime + modelConfig.directInputStartDelay);
        musicDirectInputBlock() = false;
    }
    const int32_t defaultDur = static_cast<int32_t>(Vocab::DurOffset + modelConfig.inputDuration);
    // Batch start-on-input still shares one delayed onset; otherwise each note keeps
    // its real note-on time (offline MIDI). Using lastTokenAddedTime for every note
    // in the flush window collapsed phrases into one simultaneous chord.
    const int32_t batchStamp = atTime.value_or(static_cast<int32_t>(lastTokenAddedTime));

    if (modelConfig.directInputHoldBass && bassHeld.has_value()) {
        DBG("Holding bass " + std::to_string(bassHeld.value()));
        tokensToSend.push_back({
            .time = batchStamp,
            .duration = defaultDur,
            .note = bassHeld.value()
        });
    }

    std::string flushed = "[";
    for (auto &[key, note]: notesOnToSend) {
        if (note.flushedTime.has_value())
            continue;
        const int32_t pitch = pitchOfHeldKey(key);
        const int32_t noteOnset = atTime.value_or(static_cast<int32_t>(note.onset));
        if (OpLog::on()) {
            OpLog::Obj o;
            o.add("k", OpLog::id('k', note.keyId)).add("pitch", static_cast<int64_t>(pitch))
                .add("onset", static_cast<int64_t>(noteOnset)).add("dur", static_cast<int64_t>(modelConfig.inputDuration))
                .add("held", true);
            flushed += (flushed.size() > 1 ? "," : "") + o.str();
        }
        tokensToSend.push_back({
            .time = noteOnset,
            .duration = defaultDur,
            .note = static_cast<int32_t>(Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId
                                         + pitch),
            .velocity = note.velocity,
            .keyId = note.keyId
        });
        note.flushedTime = noteOnset;
    }

    if (OpLog::on())
        OpLog::emit(OpLog::Src::Input, "INPUT_FLUSH",
                    {{"keys", OpLog::Raw{flushed + "]"}}, {"window_cs", static_cast<int64_t>(modelConfig.directInputWindowLength)},
                     {"start_on_input", atTime.has_value() ? OpLog::Value(static_cast<int64_t>(*atTime)) : OpLog::Value()}});
    sendTokensToMusicTransformer(std::nullopt);
}

void MidiInputProcess::logIncomingMidiMessage(const juce::String &sourceId, const juce::String &sourceName,
                                              const juce::MidiMessage &message) {
    const bool fromLaunchpad = sourceId.isNotEmpty()
                               && selectedLaunchpadMidiIdentifier.isNotEmpty()
                               && sourceId == selectedLaunchpadMidiIdentifier;
    const auto description = [&]() -> juce::String {
        if (message.isNoteOn(true)) {
            const auto vel = message.getVelocity();
            if (vel <= 0)
                return "note off (vel 0) note=" + juce::String(message.getNoteNumber())
                       + " ch=" + juce::String(message.getChannel());
            return "note on note=" + juce::String(message.getNoteNumber())
                   + " vel=" + juce::String(vel) + " ch=" + juce::String(message.getChannel());
        }
        if (message.isNoteOff())
            return "note off note=" + juce::String(message.getNoteNumber())
                   + " ch=" + juce::String(message.getChannel());
        if (message.isController())
            return "cc num=" + juce::String(message.getControllerNumber())
                   + " value=" + juce::String(message.getControllerValue())
                   + " ch=" + juce::String(message.getChannel());
        if (message.isProgramChange())
            return "program change=" + juce::String(message.getProgramChangeNumber())
                   + " ch=" + juce::String(message.getChannel());
        if (message.isPitchWheel())
            return "pitch wheel=" + juce::String(message.getPitchWheelValue())
                   + " ch=" + juce::String(message.getChannel());
        if (message.isAftertouch())
            return "aftertouch note=" + juce::String(message.getNoteNumber())
                   + " value=" + juce::String(message.getAfterTouchValue())
                   + " ch=" + juce::String(message.getChannel());
        if (message.isChannelPressure())
            return "channel pressure=" + juce::String(message.getChannelPressureValue())
                   + " ch=" + juce::String(message.getChannel());
        if (message.isSysEx())
            return "sysex size=" + juce::String(message.getSysExDataSize());
        if (message.isQuarterFrame())
            return "mtc quarter frame seq=" + juce::String(message.getQuarterFrameSequenceNumber())
                   + " value=" + juce::String(message.getQuarterFrameValue());
        return "other raw=" + message.getDescription();
    }();

    const juce::String line = juce::String(fromLaunchpad ? "[launchpad] " : "[midi] ") + description;
    juce::Logger::writeToLog(line);

    if (OpLog::on() && ! message.isQuarterFrame() && ! message.isMidiClock() && ! message.isActiveSense()) {
        OpLog::Strings roles;
        if (sourceId.isNotEmpty()) {
            if (sourceId == selectedMidiInputIdentifier)
                roles.emplace_back("piano");
            if (selectedAdditionalMidiInputIdentifier.isNotEmpty() && sourceId == selectedAdditionalMidiInputIdentifier)
                roles.emplace_back("piano2");
            if (selectedPedalMidiInputIdentifier.isNotEmpty() && sourceId == selectedPedalMidiInputIdentifier)
                roles.emplace_back("pedal");
            if (fromLaunchpad)
                roles.emplace_back("launchpad");
        }
        std::string bytes;
        const auto *raw = message.getRawData();
        for (int i = 0; i < std::min(message.getRawDataSize(), 16); ++i) {
            char b[4];
            std::snprintf(b, sizeof(b), "%s%02X", i ? " " : "", raw[i]);
            bytes += b;
        }
        OpLog::emit(OpLog::Src::Midi, "MIDI_IN", {{"device", sourceName}, {"roles", std::move(roles)},
                                                  {"bytes", bytes}, {"desc", description}});
    }

    if (SessionLog::isRunning() && ! SessionLog::isSkippedMidi(message)) {
        juce::StringArray roles;
        if (sourceId.isNotEmpty()) {
            const auto &id = sourceId;
            if (id == selectedMidiInputIdentifier)
                roles.add("piano");
            if (selectedAdditionalMidiInputIdentifier.isNotEmpty() && id == selectedAdditionalMidiInputIdentifier)
                roles.add("piano2");
            if (selectedPedalMidiInputIdentifier.isNotEmpty() && id == selectedPedalMidiInputIdentifier)
                roles.add("pedal");
            if (fromLaunchpad)
                roles.add("launchpad");
        }
        SessionLog::add("MIDI_IN", (sourceName.isNotEmpty() ? sourceName : juce::String("?")) + " ["
                                       + roles.joinIntoString(",") + "] | "
                                       + SessionLog::describeMidi(message));
    }
}

void MidiInputProcess::handleLaunchpadMessage(const juce::MidiMessage &message) {

    // Handle on the MIDI callback thread (no callAsync).
    if (message.isNoteOn(true) || message.isNoteOff()) {
        const int note = message.getNoteNumber();
        const bool pressed = message.isNoteOn(true) && message.getVelocity() > 0;

        if (const auto pad = LaunchpadProgrammerMap::padFromNote(note)) {
            launchpadGrid.handleInput(pad->row, pad->col, pressed);
            return;
        }
        return;
    }

    if (message.isController()) {
        const int cc = message.getControllerNumber();
        const bool pressed = message.getControllerValue() > 0;
        // Mini Mk3 / X send the side column as CCs; MK2 sends it as notes (handled above).
        if (const auto row = LaunchpadProgrammerMap::sideRowFromCc(cc)) {
            launchpadGrid.handleInput(*row, LaunchpadGrid::kSideCol, pressed);
            return;
        }
        if (const auto idx = LaunchpadProgrammerMap::sceneIndexFromTopCc(cc); idx && pressed)
            launchpadGrid.handleSceneInput(*idx);
    }
}

void MidiInputProcess::handleOrchestraPedal(const juce::MidiMessage &message) {
    const int cc = orchestraPedalCc.load(std::memory_order_relaxed);
    if (! message.isController() || message.getControllerNumber() != cc)
        return;

    // Pedal down = the orchestra sounds; pedal up = it stops (pause + clear). With no pedal
    // device, nothing is paused until the first pedal message, so the orchestra plays without a pedal;
    // selecting a pedal device starts paused (pedalDeviceSelected). A continuous pedal (not CC64) switches with
    // hysteresis (unchanged between 56 and 72); the expression pedal is reversed (127 at rest, 0 pressed):
    // pressed <= 56 plays, released >= 72 stops.
    const int value = message.getControllerValue();
    bool pause = false;
    if (layout1PedalPolarity.load(std::memory_order_relaxed))
        pause = value >= 64;
    else if (cc == 64)
        pause = value < 64;
    else {
        const bool reversed = orchestraPedalReversed.load(std::memory_order_relaxed);
        const bool pressed = reversed ? value <= 56 : value >= 72;
        const bool released = reversed ? value >= 72 : value <= 56;
        pause = released ? true : pressed ? false : pedalSilenced.load();
    }
    if (OpLog::on()) {
        // state is the raw pedal position; effect is what it did, since "down" stopped the
        // orchestra in layout-1 sessions and plays it now (both only when it changes).
        const bool changed = pause != pedalSilenced.load();
        OpLog::emit(OpLog::Src::Midi, "PEDAL",
                    {{"cc", cc}, {"value", value},
                     {"state", changed ? OpLog::Value(std::string(pause ? "up" : "down")) : OpLog::Value()},
                     {"effect", changed ? OpLog::Value(std::string(pause ? "stop" : "play")) : OpLog::Value()},
                     {"app_pedal", true}});
    }
    setPedal(pause, "CC" + juce::String(cc) + " value=" + juce::String(value));
}

auto MidiInputProcess::setPedal(bool pause, const juce::String &source) -> void {
    const bool wasSilenced = pedalSilenced.exchange(pause);
    const bool stopped = pause && ! wasSilenced;
    notePedalState(pause, AppTime::nowMs());
    juce::Logger::writeToLog(
        "[pedal] " + source
        + (pause ? "→pause" : "→resume")
        + " clockCs=" + juce::String(static_cast<int32_t>(clock.getTime()))
        + " wasPaused="
        + juce::String(activeReduction().generationPause.get() ? "true" : "false")
        + " wasOverflow="
        + juce::String(activeReduction().overflowPause.get() ? "true" : "false"));
    if (stopped) {
        // Stamp the stop with the clock now and clear the playback queue right away; the
        // upstream clear token carries the same time. Request before pausing so the reduction
        // thread sees it on the not-paused -> paused edge.
        const auto pedalTime = static_cast<int32_t>(clock.getTime());
        if (onPedalSilence)
            onPedalSilence(pedalTime);
        activeReduction().requestPedalClear(pedalTime);
        // Playback drops every note from the stop on, so the model forgets them too (the
        // same cut as a TD press): when the orchestra plays again it continues from then.
        activeReduction().requestModeCut(pedalTime, "pedal stop");
        SessionLog::add("CUT", source + ": future removed from " + juce::String(pedalTime));
    }
    activeReduction().setGenerationPause(pause, "pedal");
}

void MidiInputProcess::pedalDeviceSelected() {
    pedalSilenced = true;
    notePedalState(true, AppTime::nowMs());
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Midi, "PEDAL_DEVICE", {{"selected", true}, {"effect", "stop"}});
    activeReduction().setGenerationPause(true, "pedal device selected");
    SessionLog::add("PEDAL", "pedal device selected: orchestra silent until pedal down");
}

void MidiInputProcess::startSilentUntilPedal() {
    pedalSilenced = true;
    notePedalState(true, AppTime::nowMs());
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Midi, "PEDAL_START", {{"effect", "stop"}});
    activeReduction().setGenerationPause(true, "pedal not pressed yet");
    SessionLog::add("PEDAL", "start: orchestra silent until the pedal is pressed");
}

void MidiInputProcess::pedalDeviceCleared() {
    pedalSilenced = false;
    notePedalState(false, AppTime::nowMs());
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Midi, "PEDAL_DEVICE", {{"selected", false}, {"effect", "play"}});
    activeReduction().setGenerationPause(false, "pedal device cleared");
    SessionLog::add("PEDAL", "pedal device cleared: orchestra sounds");
}

void MidiInputProcess::handleIncomingMidiMessage(juce::MidiInput *source, const juce::MidiMessage &message) {
    if (source == nullptr)
        return;
    handleMidiFrom(source->getIdentifier(), source->getName(), message);
}

void MidiInputProcess::handleMidiFrom(const juce::String &sourceId, const juce::String &sourceName,
                                      const juce::MidiMessage &message) {
    const bool fromLaunchpad = sourceId.isNotEmpty()
                               && selectedLaunchpadMidiIdentifier.isNotEmpty()
                               && sourceId == selectedLaunchpadMidiIdentifier;

    logIncomingMidiMessage(sourceId, sourceName, message);

    if (fromLaunchpad) {
        handleLaunchpadMessage(message);
        return;
    }

    const bool fromPlayKeyboard = sourceId.isNotEmpty() && sourceId == selectedMidiInputIdentifier;
    // The second piano (Additional MIDI) is played exactly like the MIDI Input.
    const bool fromAdditionalKeyboard = sourceId.isNotEmpty() && ! fromPlayKeyboard
                                        && selectedAdditionalMidiInputIdentifier.isNotEmpty()
                                        && sourceId == selectedAdditionalMidiInputIdentifier;
    const bool fromPiano = fromPlayKeyboard || fromAdditionalKeyboard;

    // Pedal keyboard: the orchestra pedal → generationPause, the sustain pedal (CC64) → passed through to the piano
    // channel (it only sustains the piano's sound); nothing else (no notes / other CCs).
    // If it is the same device as the play keyboard, fall through so notes still play.
    const bool fromPedalKeyboard = sourceId.isNotEmpty()
                                   && selectedPedalMidiInputIdentifier.isNotEmpty()
                                   && sourceId == selectedPedalMidiInputIdentifier;
    const bool isOrchestraPedal = message.isController()
                                  && message.getControllerNumber() == orchestraPedalCc.load(std::memory_order_relaxed);
    const bool isSustain = message.isController() && message.getControllerNumber() == 64 && ! isOrchestraPedal;
    const auto relay = [&] {
        if (! inputThruEnabled || outputProcessor == nullptr || (allowInputThru && ! allowInputThru()))
            return;
        if (message.isNoteOn() && AccompanimentMix::active.load(std::memory_order_relaxed)) {
            // Accompaniment mode: the piano louder (AccompanimentMix), as passed through only
            auto louder = message;
            louder.setVelocity(static_cast<float>(AccompanimentMix::piano(message.getVelocity())) / 127.0f);
            outputProcessor->relayMidi(louder);
        } else {
            outputProcessor->relayMidi(message);
        }
        if (OpLog::on() && (message.isNoteOnOrOff() || message.isController()))
            OpLog::emit(OpLog::Src::Play, "MIDI_OUT",
                        {{"kind", "thru"}, {"pitch", message.isNoteOnOrOff() ? OpLog::Value(static_cast<int64_t>(message.getNoteNumber())) : OpLog::Value()},
                         {"vel", message.isNoteOn() ? OpLog::Value(static_cast<int64_t>(AccompanimentMix::piano(message.getVelocity()))) : OpLog::Value()},
                         {"cc", message.isController() ? OpLog::Value(static_cast<int64_t>(message.getControllerNumber())) : OpLog::Value()},
                         {"value", message.isController() ? OpLog::Value(static_cast<int64_t>(message.getControllerValue())) : OpLog::Value()},
                         {"on", message.isNoteOn()}});
    };
    if (fromPedalKeyboard && ! fromPiano) {
        handleOrchestraPedal(message);
        if (isSustain)
            relay(); // the sustain pedal sustains the piano's sound (the DAW), nothing else
        return;
    }

    // No pedal keyboard selected (or it is one of the pianos): take the orchestra pedal from the pianos.
    if (fromPiano && (selectedPedalMidiInputIdentifier.isEmpty() || fromPedalKeyboard))
        handleOrchestraPedal(message);

    // Thru: the pianos' notes and controllers (the sustain pedal included) to the piano channel, but not the
    // orchestra pedal (an expression CC there would change the piano's volume in the DAW)
    if (fromPiano && ! isOrchestraPedal)
        relay();

    if (mtcClockActive && sourceId == selectedMtcClockIdentifier && message.isQuarterFrame()) {
        const int value = message.getQuarterFrameValue();
        switch (message.getQuarterFrameSequenceNumber()) {
            case 0: frames = (frames & 0xf0) | value;
                break;
            case 1: frames = (frames & 0x0f) | (value << 4);
                break;
            case 2: seconds = (seconds & 0xf0) | value;
                break;
            case 3: seconds = (seconds & 0x0f) | (value << 4);
                break;
            case 4: minutes = (minutes & 0xf0) | value;
                break;
            case 5: minutes = (minutes & 0x0f) | (value << 4);
                break;
            case 6: hours = (hours & 0xf0) | value;
                break;
            case 7: hours = (hours & 0x0f) | ((value << 4) & 0x10);
                const uint32_t time = (seconds + (frames / 30.0)) * 100 + minutes * 6000;
                clock.setMtcTime(time);
                break;
        }
        return;
    }

    // Notes only from the pianos (MIDI Input, Additional MIDI): not the pedal board / other devices.
    if (! fromPiano)
        return;
    const int piano = fromPlayKeyboard ? 0 : 1;

    if (activityLog != nullptr) {
        if (message.isNoteOn())
            activityLog->keyboardNoteOn(AppTime::nowMs(), message.getNoteNumber(), message.getVelocity());
        else if (message.isNoteOff())
            activityLog->keyboardNoteOff(AppTime::nowMs(), message.getNoteNumber());
    }

    if (message.isNoteOn()) {
        DBG("Note On: " + std::to_string(message.getNoteNumber()) + " - Vel: " +
            std::to_string(message.getVelocity()));
        handleNoteOn(message.getNoteNumber(), message.getVelocity(), piano);
    } else if (message.isNoteOff()) {
        handleNoteOff(message.getNoteNumber(), piano);
    }
}

void MidiInputProcess::handleNoteOn(int midiNoteNumber, float velocity, int piano) {
    if (! isMusicThreadRunning()) {
        std::cout << "input token dropped: thread not running (note on)" << std::endl;
        return;
    }

    if (midiNoteNumber < modelConfig.inputLow || midiNoteNumber > modelConfig.inputHigh) {
        std::cout << "input token dropped: note out of input range " << midiNoteNumber << std::endl;
        return;
    }

    const int32_t midiVelocity =
        juce::jlimit(0, 127, juce::roundToInt(velocity));

    uint32_t time = clock.getTime();
    Token inputToken = {
        static_cast<int32_t>(time), static_cast<int32_t>(Vocab::DurOffset + modelConfig.inputDuration),
        static_cast<int32_t>(Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId + midiNoteNumber),
        midiVelocity > 0 ? midiVelocity : 100
    };

    if (modelConfig.inputMode == InputMode::Direct) {
        if (modelConfig.directInputHoldBass &&
            (inputToken.note >= Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId +
             modelConfig.directInputBassLow
             && inputToken.note < Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId +
             modelConfig.directInputBassHigh)) {
            bassHeld = inputToken.note;
            DBG("Setting bass to " + std::to_string(bassHeld.value()));
        } else {
            const int32_t keyId = nextKeyId++;
            KeyLanding::record(keyId); // the WAIT Visualizer times a fire from here
            notesOnToSend[heldKeyOf(piano, midiNoteNumber)] = HeldDirectNote{.onset = time,
                                                           .flushedTime = std::nullopt,
                                                           .velocity = inputToken.velocity,
                                                           .keyId = keyId};
            if (OpLog::on())
                OpLog::emit(OpLog::Src::Midi, "KEY_DOWN", {{"k", OpLog::id('k', keyId)}, {"pitch", midiNoteNumber},
                                                           {"vel", inputToken.velocity}, {"piano", piano}});
        }
        lastTokenAddedTime = time;
        // A window of 0 cs: each key goes to the reduction now, on this (MIDI) thread. Through the 10 ms
        // message-thread timer and the "more than the window since the last key" test on the cs clock,
        // a key reached the model ~20 ms late even with a 1 cs window (Nov 24 2026). A chord's keys are
        // grouped by the reduction itself (InformativeWaitEngine::kMergeCs).
        if (modelConfig.directInputWindowLength <= 0 && ! modelConfig.directInputStartOnInput
            && ! modelConfig.directInputHoldBass) {
            flushDirectNotes();
            return;
        }
        if (!isTimerRunning()) {
            std::cout << "starting timer: 10ms" << std::endl;
            startTimer(10);
        } else {
            std::cout << "timer not started" << std::endl;
        }
    } else if (modelConfig.inputMode == InputMode::Buffer) {
        if (inputToken.note >= Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId +
            modelConfig.bufferInputBassLow
            && inputToken.note < Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId +
            modelConfig.bufferInputBassHigh) {
            tokensToSend.push_front(inputToken);
            sendTokensToMusicTransformer(std::nullopt);
        } else if (inputToken.note >= Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId +
                   modelConfig.bufferInputLow
                   && inputToken.note < Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId +
                   modelConfig.bufferInputHigh) {
            tokensToSend.push_back(inputToken);
        }

        if (tokensToSend.size() > static_cast<size_t>(modelConfig.bufferInputSize)) {
            tokensToSend.pop_front();
        }
    }
}

void MidiInputProcess::handleNoteOff(int midiNoteNumber, int piano) {
    if (! isMusicThreadRunning()) {
        std::cout << "input token dropped: thread not running (note off)" << std::endl;
        return;
    }

    if (midiNoteNumber < modelConfig.inputLow || midiNoteNumber > modelConfig.inputHigh) {
        std::cout << "input token dropped: note off out of input range " << midiNoteNumber << std::endl;
        return;
    }

    uint32_t time = clock.getTime();

    if (modelConfig.inputMode != InputMode::Direct)
        return;

    const auto it = notesOnToSend.find(heldKeyOf(piano, midiNoteNumber));
    if (it == notesOnToSend.end())
        return;
    if (OpLog::on())
        OpLog::emit(OpLog::Src::Midi, "KEY_UP", {{"k", OpLog::id('k', it->second.keyId)}, {"pitch", midiNoteNumber},
                                               {"held_cs", static_cast<int64_t>(time) - static_cast<int64_t>(it->second.onset)}});

    if (modelConfig.directInputSendNoteOffs && inputFilter != nullptr) {
        const auto onset = it->second.onset;
        const int32_t noteId = static_cast<int32_t>(
            Vocab::NoteOffset + Config::MaxPitch * InstrumentConstants::kReductionInputLocalInstrumentId + midiNoteNumber);
        const int32_t heldDur = std::max<int32_t>(1, static_cast<int32_t>(time - onset));
        const int32_t defaultDur = static_cast<int32_t>(Vocab::DurOffset + modelConfig.inputDuration);
        const int32_t correctDur = static_cast<int32_t>(Vocab::DurOffset + heldDur);

        if (OpLog::on())
            OpLog::emit(OpLog::Src::Input, "INPUT_RELEASE",
                        {{"k", OpLog::id('k', it->second.keyId)},
                         {"onset", static_cast<int64_t>(it->second.flushedTime.value_or(static_cast<int32_t>(onset)))},
                         {"dur", heldDur}, {"flushed", it->second.flushedTime.has_value()}});
        if (it->second.flushedTime.has_value()) {
            const int32_t stamp = *it->second.flushedTime;
            const int32_t vel = it->second.velocity;
            const int32_t keyId = it->second.keyId;
            inputFilter->updatesFromMain.push({
                .oldNote = Token{.time = stamp, .duration = defaultDur, .note = noteId,
                                 .velocity = vel, .keyId = keyId},
                .newNote = Token{.time = stamp, .duration = correctDur, .note = noteId,
                                 .velocity = vel, .keyId = keyId}
            });
            inputFilter->processUpdates();
        } else {
            inputFilter->filter(Token{.time = static_cast<int32_t>(onset), .duration = correctDur,
                                      .note = noteId, .velocity = it->second.velocity,
                                      .keyId = it->second.keyId});
        }
    }

    notesOnToSend.erase(it);

    if (! hasUnflushedDirectNotes() && tokensToSend.empty())
        stopTimer();
}
