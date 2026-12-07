#include "VirtualOrch/AccompanimentMix.h"
#include "VirtualOrch/reduction/ChordTemplates.h"
#include "VirtualOrch/ui/MainComponent.h"
#include "VirtualOrch/ui/UiConstants.h"


#include "VirtualOrch/ScriptedInputPlayer.h"

#include <iostream>

#include "VirtualOrch/MidiOutputProcessor.h"
#include "VirtualOrch/MidiReconnect.h"
#include "VirtualOrch/SessionLog.h"
#include "VirtualOrch/reduction/TdOnsetBias.h"
#include "VirtualOrch/OSCOutputProcessor.h"
#include "VirtualOrch/OSCController.h"
#include "VirtualOrch/ProjectPaths.h"
#include "VirtualOrch/SessionLog.h"
#include "VirtualOrch/orchestration-models/OrchestrationModels.h"

//==============================================================================
MainComponent::MainComponent(AppSession &sessionIn) : session(sessionIn) {
    setOpaque(true);

    setWantsKeyboardFocus(true);

    session.presetStore.setModelNameProvider([this] { return selectedCheckpointName(); });
    session.presetStore.setOrchestrationModelNameProvider([this] {
        return orchestrationModelList.getText();
    });
    session.presetStore.setOrchestrationModeProvider([this]() -> juce::String {
        switch (session.orchestrationTransformer.getMode()) {
            case OrchestrationMode::Jam:
                return "jam";
            case OrchestrationMode::Accompaniment:
                return "accompaniment";
            case OrchestrationMode::Edit:
            default:
                return "edit";
        }
    });
    session.presetStore.setLogitAdjustmentsProvider([this] { return session.logitAdjustmentsToVar(); });
    session.presetStore.setReductionTypeProvider([this]() -> juce::String {
        switch (reductionTypeList.getSelectedId()) {
            case 15:
                return "hybridV16";
            case 14:
                return "hybridV15";
            case 13:
                return "hybridGroup";
            case 12:
                return "hybridChordToken";
            case 11:
                return "hybridEvent";
            case 10:
                return "hybridInformativeWait";
            case 9:
                return "informativeWait";
            case 8:
                return "hybrid";
            case 7:
                return "wait";
            case 6:
                return "melodyFirst";
            case 5:
                return "anticipated";
            case 4:
                return "pianoReduction";
            case 3:
                return "v2";
            case 2:
                return "v1";
            default:
                return "amt";
        }
    });
    session.presetStore.setOnPresetSaved([this](const juce::String &presetName) {
        presetList.addItem(presetName, presetList.getNumItems() + 1);
        presetList.setSelectedId(presetList.getNumItems(), juce::dontSendNotification);
        savePresetButton.setEnabled(false);
    });
    session.presetStore.loadSettings();
    session.loadUserSettings(); // the Settings widget's switches (OT rules, key signature)

    // Get displays (used to place Transport on an external display when available)
    auto const &displays = Desktop::getInstance().getDisplays().displays;

    midiInputs = juce::MidiInput::getAvailableDevices();
    hardwareMidiOutputs = juce::MidiOutput::getAvailableDevices();

    presentMidiInputIds = MidiReconnect::identifiers(midiInputs);
    midiDeviceListConnection = juce::MidiDeviceListConnection::make([this] { handleMidiDeviceListChange(); });

    // FOR DEBUG ONLY
    virtualMidiInput = juce::MidiInput::createNewDevice("virtual-orch Virtual MIDI Input", &session.midiInputProcess);
    virtualMidiInput->start();

    /* PRESET LIST */
    addAndMakeVisible(presetListLabel);
    presetListLabel.setText("Preset: ", juce::dontSendNotification);
    presetList.setTitle(presetListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(presetList);
    presetList.addItem("Empty", 1);
    {
        const auto presetNames = session.presetStore.listPresetNames();
        for (int i = 0; i < presetNames.size(); ++i) {
            presetList.addItem(presetNames[i], i + 2);
        }
    }
    presetList.onChange = [this] {
        // Id 0 means custom/invalid text (e.g. after appending '*'); ignore.
        if (presetList.getSelectedId() <= 0)
            return;
        if (presetList.getSelectedId() == 1) {
            clearModel();
        } else {
            juce::String presetName = presetList.getItemText(presetList.getSelectedItemIndex());
            if (presetName.isEmpty() || presetName.endsWithChar('*'))
                presetName = presetName.upToLastOccurrenceOf("*", false, false);
            if (presetName.isEmpty())
                return;
            loadPresetFromName(presetName);
        }
        savePresetButton.setEnabled(false);
    };
    presetList.setSelectedId(1, juce::dontSendNotification);
    /* PRESET BUTTONS */
    addAndMakeVisible(leftPresetButton);
    leftPresetButton.onClick = [this] { moveToLeftPreset(); };

    addAndMakeVisible(rightPresetButton);
    rightPresetButton.onClick = [this] { moveToRightPreset(); };

    addAndMakeVisible(savePresetButton);
    savePresetButton.onClick = [this] {
        if (presetSaveDialog) {
            presetSaveDialog->toFront(true);
        } else {
            presetSaveDialog = new PresetSaveDialog(&session.presetStore);
            presetSaveDialog->addToDesktop(juce::ComponentPeer::windowIsTemporary);
            presetSaveDialog->centreWithSize(400, 150);
            presetSaveDialog->setVisible(true);
            presetSaveDialog->toFront(true);
        }
    };

    /**********/
    /* CONFIG */
    /**********/

    const auto addSectionHeading = [this](juce::Label &label, const char *title) {
        label.setText(title, juce::dontSendNotification);
        label.setFont(juce::Font(UiConstants::chromeTitleFontSize, juce::Font::bold));
        addAndMakeVisible(label);
    };
    addSectionHeading(presetSection, "Preset");
    addSectionHeading(configLabel, "Controller & Clock");
    addSectionHeading(midiSection, "MIDI Input");
    addSectionHeading(modelSection, "Models");
    addSectionHeading(outputSection, "Output");

    /* PRESET CONTROLLER */
    addAndMakeVisible(controllerLabel);
    controllerLabel.setText("Controller: ", juce::dontSendNotification);
    controllerOscPort.setTitle(controllerLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(controllerOscPort);
    juce::String savedControllerOscPort = session.presetStore.settings.getOrCreateChildWithName("controller", nullptr).
            getProperty("oscPort", "9001");
    controllerOscPort.setText(savedControllerOscPort);
    controllerOscPort.setInputRestrictions(6, "0123456789");
    controllerOscPort.onTextChange = [this] {
        controllerConnectButton.setEnabled(true);
        DBG("Saving Preset Controller OSC Port: " + controllerOscPort.getText());
        session.presetStore.settings.getChildWithName("controller").
                setProperty("oscPort", controllerOscPort.getText(), nullptr);
    };

    addAndMakeVisible(controllerConnectButton);
    controllerConnectButton.onClick = [this] {
        /* Set controller */
        controller = std::make_unique<OSCController>(controllerOscPort.getText().getIntValue());
        controller->onPresetChanged = [this](const juce::String &presetName) {
            loadPresetFromName(presetName);
        };
        controller->onStart = [this] {
            start();
        };
        controller->onStop = [this] {
            stop();
        };
        controller->onOpenTransport = [this] {
            openTransport.triggerClick();
        };
        controller->onSetOutputRange = [this](const juce::int32 &id, const juce::int32 &low, const juce::int32 &high) {
            session.modelConfig.outputInstruments[id].low = low;
            session.modelConfig.outputInstruments[id].high = high;
        };
        controller->onSetModelConfig = [this](const juce::OSCMessage &message) {
            if (message.size() == 2) {
                if (message[1].getType() == juce::OSCTypes::string) {
                    session.modelConfig.updateParameter(message[0].getString(), message[1].getString());
                } else if (message[1].getType() == juce::OSCTypes::int32) {
                    session.modelConfig.updateParameter(message[0].getString(), message[1].getInt32());
                } else {
                    throw std::runtime_error("Invalid OSC type " +
                                             std::to_string(message[1].getType()) +
                                             " for setting model parameter " +
                                             message[0].getString().toStdString());
                }
            } else if (message.size() == 3) {
                if (message[1].getType() != juce::OSCTypes::int32 || message[2].getType() != juce::OSCTypes::int32) {
                    throw std::runtime_error("Invalid OSC types " +
                                             std::to_string(message[1].getType()) + ", " +
                                             std::to_string(message[2].getType()) +
                                             " for setting model parameter " +
                                             message[0].getString().toStdString() +
                                             " with instrument id");
                }
                session.modelConfig.updateParameter(message[0].getString(), message[1].getInt32(),
                                            message[2].getInt32());
            }
            session.rebuildInputFilter();
        };

        controllerConnectButton.setEnabled(false);
    };

    /* MTC CLOCK */
    addAndMakeVisible(mtcClockLabel);
    mtcClockLabel.setText("MTC Clock: ", juce::dontSendNotification);
    mtcClock.setTitle(mtcClockLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(mtcClock);
    mtcClock.onClick = [this] {
        updateMtcClock();
        // Switching to the internal clock must take effect now: MTC leaves the clock
        // parked at its last quarter frame, and nothing else would restart it.
        if (! mtcClock.getToggleState())
            session.clock.startFreeRunning();
        DBG("MTC Clock Status (session only): " + std::to_string(mtcClock.getToggleState()));
        // Do not persist "active": MTC is opt-in per session so a saved on-flag
        // cannot leave the transport parked waiting on a silent DAW after restart.
    };
    auto mtcClockSettings =
        session.presetStore.settings.getOrCreateChildWithName("mtcClock", nullptr);
    mtcClockSettings.setProperty("active", false, nullptr);
    mtcClock.setToggleState(false, juce::dontSendNotification);
    session.mtcClockActive = false;
    session.presetStore.saveSettings();

    juce::StringArray midiInputNames;

    for (auto input: midiInputs)
        midiInputNames.add(input.name);

    addAndMakeVisible(mtcClockList);
    mtcClockList.setTextWhenNoChoicesAvailable("No MTC Clocks Enabled");
    mtcClockList.addItemList(midiInputNames, 1);
    mtcClockList.onChange = [this] {
        updateMtcClock();
        DBG("Saving MTC Clock: " + midiInputs[mtcClockList.getSelectedItemIndex()].identifier);
        session.presetStore.settings.getChildWithName("mtcClock").setProperty(
            "identifier", midiInputs[mtcClockList.getSelectedItemIndex()].identifier, nullptr);
    };
    juce::String savedMtcClock = session.presetStore.settings.getOrCreateChildWithName("mtcClock", nullptr).getProperty("identifier", "");
    if (savedMtcClock.isNotEmpty()) {
        DBG("Saved MTC Clock: " + savedMtcClock);
        // Find the index of the saved input
        int index = -1;
        for (int i = 0; i < midiInputs.size(); i++) {
            if (midiInputs[i].identifier == savedMtcClock) {
                index = i;
                break;
            }
        }
        // If the saved input is found, set it
        if (index != -1) {
            DBG("Set to saved MTC Clock.");
            mtcClockList.setSelectedItemIndex(index);
        } else {
            DBG("Saved MTC Clock not found, setting to first input.");
            mtcClockList.setSelectedItemIndex(0);
        }
    } else {
        DBG("No saved MTC Clock, setting to first input.");
        mtcClockList.setSelectedItemIndex(0);
    }
    // Apply MTC routing after the device list is filled (toggle restore uses dontSendNotification).
    updateMtcClock();

    addAndMakeVisible(mtcClockOffsetLabel);
    mtcClockOffsetLabel.setText("Offset: ", juce::dontSendNotification);
    mtcClockOffset.setTitle(mtcClockOffsetLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(mtcClockOffset);
    juce::String savedMtcClockOffset = session.presetStore.settings.getOrCreateChildWithName("mtcClock", nullptr).
            getProperty("offset", "0");
    mtcClockOffset.setInputRestrictions(6, "0123456789");
    mtcClockOffset.onTextChange = [this] {
        updateMtcClock();
        DBG("Saving MTC Clock Offset: " + mtcClockOffset.getText());
        session.presetStore.settings.getChildWithName("mtcClock").setProperty(
            "offset", mtcClockOffset.getText(), nullptr);
    };
    mtcClockOffset.setText(savedMtcClockOffset);

    /* MIDI INPUT LIST (play keyboard) */

    addAndMakeVisible(midiInputListLabel);
    midiInputListLabel.setText("MIDI Input: ", juce::dontSendNotification);
    midiInputList.setTitle(midiInputListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(midiInputList);
    midiInputList.setTextWhenNothingSelected("Select MIDI Input");

    midiInputList.onChange = [this] {
        const int index = midiInputList.getSelectedItemIndex();
        if (index < 0)
            return;
        const int scriptedIndex = primaryMidiInputs.size();
        if (index == scriptedIndex + 1) {
            primaryMidiInputs = juce::MidiInput::getAvailableDevices();
            const int selection = populatePrimaryMidiInputs(session.selectedMidiInputIdentifier);
            midiInputList.setSelectedId(selection, juce::dontSendNotification);
            return;
        }

        auto inputSettings = session.presetStore.settings.getOrCreateChildWithName("input", nullptr);
        if (index == scriptedIndex) {
            selectScriptedInput();
            inputSettings.setProperty("identifier", ScriptedInputPlayer::kScriptedInputIdentifier, nullptr);
        } else if (juce::isPositiveAndBelow(index, primaryMidiInputs.size())) {
            if (session.isScriptedInputSelected()) {
                session.scriptedInput.stop();
                session.selectedMidiInputIdentifier = {};
            }
            const auto &input = primaryMidiInputs.getReference(index);
            setMidiInput(input, 0);
            DBG("Saving input: " + input.identifier);
            inputSettings.setProperty("identifier", input.identifier, nullptr);
        }
        refreshScriptedInputControls();
        resized();
    };

    primaryMidiInputs = midiInputs;
    const auto savedInput = session.presetStore.settings.getOrCreateChildWithName("input", nullptr)
                                .getProperty("identifier", "").toString();
    const int initialInputId = juce::jmax(1, populatePrimaryMidiInputs(savedInput));
    midiInputList.setSelectedId(initialInputId, savedInput == ScriptedInputPlayer::kScriptedInputIdentifier
                                                   ? juce::sendNotificationSync : juce::sendNotificationAsync);

    setUpScriptedInputControls();

    /* ADDITIONAL MIDI LIST (a second piano, played like the MIDI Input) */

    addAndMakeVisible(additionalMidiListLabel);
    additionalMidiListLabel.setText("Additional MIDI: ", juce::dontSendNotification);
    additionalMidiList.setTitle(additionalMidiListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(additionalMidiList);
    additionalMidiList.setTextWhenNoChoicesAvailable("No MIDI Inputs Enabled");
    // Id 1 = none (do not claim a device). Device items use ids 2..n+1.
    additionalMidiList.addItem("(none)", 1);
    for (int i = 0; i < midiInputNames.size(); ++i)
        additionalMidiList.addItem(midiInputNames[i], i + 2);
    additionalMidiList.onChange = [this] {
        const int id = additionalMidiList.getSelectedId();
        auto additionalSettings =
            session.presetStore.settings.getOrCreateChildWithName("additionalInput", nullptr);
        if (id <= 1) {
            clearAdditionalMidiInput();
            additionalSettings.setProperty("identifier", "", nullptr);
            return;
        }
        const int deviceIndex = id - 2;
        if (! juce::isPositiveAndBelow(deviceIndex, midiInputs.size()))
            return;
        setMidiInput(midiInputs.getReference(deviceIndex), 3);
        additionalSettings.setProperty("identifier", midiInputs[deviceIndex].identifier, nullptr);
    };
    {
        const juce::String savedAdditional =
            session.presetStore.settings.getOrCreateChildWithName("additionalInput", nullptr)
                .getProperty("identifier", "");
        int additionalIndex = -1;
        for (int i = 0; savedAdditional.isNotEmpty() && i < midiInputs.size(); i++)
            if (midiInputs[i].identifier == savedAdditional) {
                additionalIndex = i;
                break;
            }
        additionalMidiList.setSelectedId(additionalIndex != -1 ? additionalIndex + 2 : 1);
    }

    /* PEDAL MIDI LIST (the orchestra pedal, CC11 expression → generationPause; CC64 sustain → passed through) */

    addAndMakeVisible(pedalMidiListLabel);
    pedalMidiListLabel.setText("Pedal MIDI: ", juce::dontSendNotification);
    pedalMidiList.setTitle(pedalMidiListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(pedalMidiList);
    pedalMidiList.setTextWhenNoChoicesAvailable("No MIDI Inputs Enabled");
    // Id 1 = none (do not claim a device). Device items use ids 2..n+1.
    pedalMidiList.addItem("(none: use the pianos)", 1);
    for (int i = 0; i < midiInputNames.size(); ++i)
        pedalMidiList.addItem(midiInputNames[i], i + 2);
    pedalMidiList.onChange = [this] {
        const int id = pedalMidiList.getSelectedId();
        auto pedalSettings =
            session.presetStore.settings.getOrCreateChildWithName("pedalInput", nullptr);
        if (id <= 1) {
            clearPedalMidiInput();
            pedalSettings.setProperty("identifier", "", nullptr);
            return;
        }
        const int deviceIndex = id - 2;
        if (! juce::isPositiveAndBelow(deviceIndex, midiInputs.size()))
            return;
        setMidiInput(midiInputs.getReference(deviceIndex), 2);
        DBG("Saving pedal input: " + midiInputs[deviceIndex].identifier);
        pedalSettings.setProperty("identifier", midiInputs[deviceIndex].identifier, nullptr);
    };
    juce::String savedPedalInput =
        session.presetStore.settings.getOrCreateChildWithName("pedalInput", nullptr)
            .getProperty("identifier", "");
    if (savedPedalInput.isNotEmpty()) {
        int pedalIndex = -1;
        for (int i = 0; i < midiInputs.size(); i++) {
            if (midiInputs[i].identifier == savedPedalInput) {
                pedalIndex = i;
                break;
            }
        }
        pedalMidiList.setSelectedId(pedalIndex != -1 ? pedalIndex + 2 : 1);
    } else {
        pedalMidiList.setSelectedId(1); // (none: use the pianos)
    }

    /* LAUNCHPAD MIDI LIST */

    addAndMakeVisible(launchpadMidiListLabel);
    launchpadMidiListLabel.setText("Launchpad MIDI: ", juce::dontSendNotification);
    launchpadMidiList.setTitle(launchpadMidiListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(launchpadMidiList);
    launchpadMidiList.setTextWhenNoChoicesAvailable("No MIDI Inputs Enabled");

    // Id 1 = no Launchpad; device i = id i + 2 (as the pedal list).
    launchpadMidiList.addItem("(none)", 1);
    for (int i = 0; i < midiInputNames.size(); ++i)
        launchpadMidiList.addItem(midiInputNames[i], i + 2);
    launchpadMidiList.onChange = [this] {
        const int id = launchpadMidiList.getSelectedId();
        auto launchpadSettings =
            session.presetStore.settings.getOrCreateChildWithName("launchpadInput", nullptr);
        if (id <= 1) {
            clearLaunchpadMidiInput();
            launchpadSettings.setProperty("identifier", "", nullptr);
            return;
        }
        const int deviceIndex = id - 2;
        if (! juce::isPositiveAndBelow(deviceIndex, midiInputs.size()))
            return;
        setMidiInput(midiInputs.getReference(deviceIndex), 1);
        DBG("Saving launchpad input: " + midiInputs[deviceIndex].identifier);
        launchpadSettings.setProperty("identifier", midiInputs[deviceIndex].identifier, nullptr);
    };
    {
        // Never fall back to another input: the LED output of a loopback port such as ALSA's
        // "Midi Through" comes straight back as pad presses (top LED 0 = Force restart, so the
        // app restarted itself in a loop). A saved loopback port is not restored either.
        const juce::String savedLaunchpadInput =
            session.presetStore.settings.getOrCreateChildWithName("launchpadInput", nullptr)
                .getProperty("identifier", "");
        int launchpadId = 1;
        for (int i = 0; savedLaunchpadInput.isNotEmpty() && i < midiInputs.size(); ++i) {
            if (midiInputs[i].identifier != savedLaunchpadInput)
                continue;
            if (midiInputs[i].name.startsWithIgnoreCase("Midi Through"))
                DBG("Saved launchpad input is a loopback port; not restoring it.");
            else
                launchpadId = i + 2;
            break;
        }
        // "(none)" without notifying: a Launchpad that is only unplugged keeps its saved setting.
        launchpadMidiList.setSelectedId(launchpadId, launchpadId == 1 ? juce::dontSendNotification
                                                                      : juce::sendNotificationAsync);
    }

    /* KEYBOARD AS LAUNCHPAD */
    addAndMakeVisible(keyboardLaunchpadToggle);
    keyboardLaunchpadToggle.setButtonText("Keyboard as Launchpad");
    keyboardLaunchpadHint.setText("(keys are shown on the Active Instruments widget)",
                                  juce::dontSendNotification);
    keyboardLaunchpadHint.setFont(juce::Font(13.0f));
    keyboardLaunchpadHint.setColour(juce::Label::textColourId,
                                    UiConstants::workspaceWidgetTitleTextColour.withMultipliedAlpha(0.72f));
    keyboardLaunchpadHint.setMinimumHorizontalScale(1.0f);
    keyboardLaunchpadHint.setJustificationType(juce::Justification::topLeft);
    addAndMakeVisible(keyboardLaunchpadHint);
    {
        auto kbSettings = session.presetStore.settings.getOrCreateChildWithName("keyboardLaunchpad", nullptr);
        const bool on = static_cast<bool>(kbSettings.getProperty("enabled", false));
        keyboardLaunchpadToggle.setToggleState(on, juce::dontSendNotification);
        session.keyboardLaunchpadEnabled.store(on);
    }
    keyboardLaunchpadToggle.onClick = [this] {
        const bool on = keyboardLaunchpadToggle.getToggleState();
        session.keyboardLaunchpadEnabled.store(on);
        session.presetStore.settings.getOrCreateChildWithName("keyboardLaunchpad", nullptr)
            .setProperty("enabled", on, nullptr);
        if (on)
            getTopLevelComponent()->grabKeyboardFocus(); // so keys arrive without clicking first
    };

    /* REDUCTION TYPE + CHECKPOINT */

    addAndMakeVisible(reductionTypeListLabel);
    reductionTypeListLabel.setText("Reduction: ", juce::dontSendNotification);
    reductionTypeList.setTitle(reductionTypeListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(reductionTypeList);
    reductionTypeList.addItem("MusicTransformer", 1);
    reductionTypeList.addItem("V1 (initial version)", 2);
    reductionTypeList.addItem("V2 (smart sampling)", 3);
    reductionTypeList.addItem("Piano Reduction (2-instrument)", 4);
    // Types 5 (T3'') and 7 (W2/W3) are retired (2026-11-23; their models are kept as rt_*_legacy for log replay).
    reductionTypeList.addItem("Melody First (T8'' + T7'')", 6);
    reductionTypeList.addItem("HybridTransformer (legacy: v1 silent / W3 playing)", 8);
    reductionTypeList.addItem("Informative WAIT (model 2: unconstrained / line A / line B)", 9);
    reductionTypeList.addItem("Hybrid v1.1 (model 1 silent / informative WAIT playing)", 10);
    reductionTypeList.addItem("Hybrid v1.2 (model 1 silent / chord-token model 2 playing)", 12);
    reductionTypeList.addItem("Hybrid v1.4 (group tokens: m1_v4 silent / m2_v4 playing)", 13);
    reductionTypeList.addItem("Hybrid v1.5 (cont_r3 silent / R66 simultaneous playing)", 14);
    reductionTypeList.addItem("Hybrid v1.6 (v1.4 tokens, v1.5 sampling + R66 rules, OD/CD)", 15);
    reductionTypeList.addItem("Hybrid v1.3 (event models: m1e silent / m2e playing)", 11);
    reductionTypeList.setSelectedId(10, juce::dontSendNotification); // Hybrid v1.1
    reductionTypeList.onChange = [this] {
        stop();
        refreshCheckpointList();
        if (selectPreferredCheckpointForCurrentReduction())
            updateModel(true);
        else
            clearModel();
    };

    addAndMakeVisible(checkpointListLabel);
    checkpointListLabel.setText("Checkpoint: ", juce::dontSendNotification);
    checkpointList.setTitle(checkpointListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(checkpointList);
    checkpointList.setTextWhenNoChoicesAvailable("No Checkpoints Available");
    refreshCheckpointList();
    checkpointList.onChange = [this] {
        if (checkpointList.getSelectedId() == 0)
            return;
        stop();
        updateModel(true);
    };

    addAndMakeVisible(sweepButton);
    sweepButton.setTooltip("Plays every output channel, its lowest to highest allowed pitch, to check each one sounds");
    sweepButton.onClick = [this] {
        if (sweep != nullptr)
            stopSweep();
        else
            startSweep();
    };
    sweepTimer.fn = [this] { sweepStep(); };

    addAndMakeVisible(modelConfigurationButton);
    modelConfigurationButton.onClick = [this] {
        if (modelConfigurationWindow) {
            modelConfigurationWindow->toFront(true);
        } else {
            modelConfigurationWindow = new ScrollableWindow(new ModelConfigurationComponent(session.modelConfig), this, 700,
                                                            700);
            modelConfigurationWindow->toFront(true);
            modelConfigurationWindow->addChangeListener(this);
        }
    };

    /* ORCHESTRATION MODEL LIST */

    addAndMakeVisible(orchestrationModelListLabel);
    orchestrationModelListLabel.setText("Orchestration Model: ", juce::dontSendNotification);
    orchestrationModelList.setTitle(orchestrationModelListLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(orchestrationModelList);
    orchestrationModelList.setTextWhenNoChoicesAvailable("No Orchestration Models Available");
    {
        const auto names = orchestrationModelNames();
        const juce::String selectedName = session.orchestrationModel != nullptr
                                              ? juce::String(session.orchestrationModel->getName())
                                              : juce::String();
        int selectedId = 0;
        for (int i = 0; i < static_cast<int>(names.size()); ++i) {
            const auto &name = names[static_cast<size_t>(i)];
            orchestrationModelList.addItem(name, i + 1);
            if (name == selectedName.toStdString())
                selectedId = i + 1;
        }
        if (selectedId > 0)
            orchestrationModelList.setSelectedId(selectedId, juce::dontSendNotification);
        else if (orchestrationModelList.getNumItems() > 0)
            orchestrationModelList.setSelectedItemIndex(0, juce::dontSendNotification);
    }

    orchestrationModelList.onChange = [this] {
        stop();
        const auto name = orchestrationModelList.getText();
        if (! session.setOrchestrationModel(name)) {
            juce::AlertWindow::showMessageBoxAsync(
                juce::AlertWindow::WarningIcon,
                "Error",
                "Failed to load orchestration model '" + name + "'.");
        }
        refreshVocsepEnsembleToggle();
    };

    /* ORCHESTRATION PROPORTION BIAS */
    addAndMakeVisible(proportionBiasLabel);
    proportionBiasLabel.setText("Proportion Bias:", juce::dontSendNotification);
    proportionBias.setTitle(proportionBiasLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(proportionBias);
    auto orchestrationSettings =
        session.presetStore.settings.getOrCreateChildWithName("orchestration", nullptr);
    const bool savedProportionBias = orchestrationSettings.hasProperty("proportionBias")
                                         ? static_cast<bool>(
                                               orchestrationSettings.getProperty("proportionBias"))
                                         : true;
    if (! orchestrationSettings.hasProperty("proportionBias"))
        orchestrationSettings.setProperty("proportionBias", true, nullptr);
    proportionBias.setToggleState(savedProportionBias, juce::dontSendNotification);
    session.orchestrationTransformer.proportionBiasEnabled.set(savedProportionBias);
    proportionBias.onClick = [this] {
        const bool enabled = proportionBias.getToggleState();
        DBG("Saving proportion bias: " + std::to_string(enabled));
        session.presetStore.settings.getOrCreateChildWithName("orchestration", nullptr)
            .setProperty("proportionBias", enabled, nullptr);
        session.orchestrationTransformer.proportionBiasEnabled.set(enabled);
    };

    /* GLOBAL VOCSEP ENSEMBLE SWITCH (any orchestration model that supports it) */
    addAndMakeVisible(vocsepEnsembleLabel);
    vocsepEnsembleLabel.setText("Voice Ensemble:", juce::dontSendNotification);
    vocsepEnsemble.setTitle(vocsepEnsembleLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(vocsepEnsemble);
    vocsepEnsemble.setToggleState(session.getVocsepEnsembleSettings().enabled,
                                  juce::dontSendNotification);
    vocsepEnsemble.onClick = [this] {
        auto settings = session.getVocsepEnsembleSettings();
        settings.enabled = vocsepEnsemble.getToggleState();
        session.setVocsepEnsembleSettings(settings);
    };
    refreshVocsepEnsembleToggle();

    /* PIANO REDUCTION ANTI-REPETITION BIAS */
    addAndMakeVisible(pianoReductionBiasLabel);
    pianoReductionBiasLabel.setText("Reduction Bias:", juce::dontSendNotification);
    pianoReductionBias.setTitle(pianoReductionBiasLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(pianoReductionBias);
    auto pianoReductionSettings =
        session.presetStore.settings.getOrCreateChildWithName("pianoReduction", nullptr);
    const bool savedPianoReductionBias = pianoReductionSettings.hasProperty("biasEnabled")
                                             ? static_cast<bool>(
                                                   pianoReductionSettings.getProperty("biasEnabled"))
                                             : true;
    if (! pianoReductionSettings.hasProperty("biasEnabled"))
        pianoReductionSettings.setProperty("biasEnabled", true, nullptr);
    pianoReductionBias.setToggleState(savedPianoReductionBias, juce::dontSendNotification);
    session.reductionTransformerPianoReduction.setBiasEnabled(savedPianoReductionBias);
    pianoReductionBias.onClick = [this] {
        const bool enabled = pianoReductionBias.getToggleState();
        DBG("Saving piano reduction bias: " + std::to_string(enabled));
        session.presetStore.settings.getOrCreateChildWithName("pianoReduction", nullptr)
            .setProperty("biasEnabled", enabled, nullptr);
        session.reductionTransformerPianoReduction.setBiasEnabled(enabled);
    };

    /* LOGIT TD (TdOnsetBias: shorter onset gaps for higher Launchpad TD) */
    addAndMakeVisible(logitTdLabel);
    logitTdLabel.setText("LogitTD:", juce::dontSendNotification);
    logitTd.setTitle(logitTdLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(logitTd);
    auto logitTdSettings =
        session.presetStore.settings.getOrCreateChildWithName("logitTd", nullptr);
    const bool savedLogitTd = logitTdSettings.hasProperty("enabled")
                                  ? static_cast<bool>(logitTdSettings.getProperty("enabled"))
                                  : true;
    logitTd.setToggleState(savedLogitTd, juce::dontSendNotification);
    TdOnsetBias::setEnabled(savedLogitTd);
    TdOnsetBias::setStrength(static_cast<float>(
        logitTdSettings.getProperty("strength", TdOnsetBias::kDefaultStrength)));
    logitTd.onClick = [this] {
        const bool enabled = logitTd.getToggleState();
        session.presetStore.settings.getOrCreateChildWithName("logitTd", nullptr)
            .setProperty("enabled", enabled, nullptr);
        TdOnsetBias::setEnabled(enabled);
    };

    /* MIDI THROUGH */
    addAndMakeVisible(inputThruLabel);
    inputThruLabel.setText("Input Thru:", juce::dontSendNotification);
    inputThru.setTitle(inputThruLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(inputThru);
    auto inputSettings =
        session.presetStore.settings.getOrCreateChildWithName("input", nullptr);
    const bool savedInputThru = inputSettings.hasProperty("thru")
                                    ? static_cast<bool>(inputSettings.getProperty("thru"))
                                    : true;
    if (! inputSettings.hasProperty("thru"))
        inputSettings.setProperty("thru", true, nullptr);
    inputThru.setToggleState(savedInputThru, juce::dontSendNotification);
    session.midiInputProcess.setInputThru(savedInputThru);
    inputThru.onClick = [this] {
        DBG("Saving input thru: " + std::to_string(inputThru.getToggleState()));
        session.presetStore.settings.getChildWithName("input").setProperty("thru", inputThru.getToggleState(), nullptr);
        session.midiInputProcess.setInputThru(inputThru.getToggleState());
    };


    /* OUTPUT LIST */

    addAndMakeVisible(outputListLabel);
    outputListLabel.setText("Output: ", juce::dontSendNotification);
    outputList.setTitle(outputListLabel.getText().trim().trimCharactersAtEnd(":"));

    std::vector<juce::String> outputIdentifiers;

    addAndMakeVisible(outputList);
    outputList.addItem("OSC", 1);
    outputIdentifiers.push_back("OSC");
    outputList.addItem("Virtual MIDI", 2);
    outputIdentifiers.push_back("Virtual MIDI");

    juce::StringArray midiOutputNames;
    for (const auto &output: hardwareMidiOutputs) {
        midiOutputNames.add(output.name);
        outputIdentifiers.push_back(output.identifier);
    }
    outputList.addItemList(midiOutputNames, 3);

    outputList.onChange = [this, outputIdentifiers] {
        updateOutputProcessor();
        DBG("Saving output: " + outputIdentifiers.at(outputList.getSelectedItemIndex()));
        session.presetStore.settings.getChildWithName("output").setProperty(
            "identifier", outputIdentifiers.at(outputList.getSelectedItemIndex()), nullptr);
    };
    juce::String savedOutput = session.presetStore.settings.getOrCreateChildWithName("output", nullptr).getProperty("identifier", "");
    if (savedOutput.isNotEmpty()) {
        DBG("Saved Output: " + savedOutput);
        // Find the index of the saved input
        int index = -1;
        for (int i = 0; i < outputList.getNumItems(); i++) {
            if (outputIdentifiers.at(i) == savedOutput) {
                index = i;
                break;
            }
        }
        // If the saved input is found, set it
        if (index != -1) {
            DBG("Set to saved output.");
            outputList.setSelectedItemIndex(index);
        } else {
            DBG("Saved output not found, setting to first output.");
            outputList.setSelectedItemIndex(0);
        }
    } else {
        DBG("No saved output, setting to first output.");
        outputList.setSelectedItemIndex(0);
    }

    /* OSC IP */

    addAndMakeVisible(oscIpLabel);
    oscIpLabel.setText("OSC IP: ", juce::dontSendNotification);
    oscIp.setTitle(oscIpLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(oscIp);
    juce::String savedOscIp = session.presetStore.settings.getOrCreateChildWithName("output", nullptr).getProperty("oscIp", "127.0.0.1");
    oscIp.setText(savedOscIp);
    oscIp.setInputRestrictions(15, "0123456789.");

    oscIp.onTextChange = [this] {
        connectButton.setEnabled(true);
        DBG("Saving OSC IP: " + oscIp.getText());
        session.presetStore.settings.getChildWithName("output").setProperty("oscIp", oscIp.getText(), nullptr);
    };

    addAndMakeVisible(oscPortLabel);
    oscPortLabel.setText(":", juce::dontSendNotification);
    oscPort.setTitle("OSC Port");

    addAndMakeVisible(oscPort);
    juce::String savedOscPort = session.presetStore.settings.getOrCreateChildWithName("output", nullptr).getProperty("oscPort", "9001");
    oscPort.setText(savedOscPort);
    oscPort.setInputRestrictions(6, "0123456789");

    oscPort.onTextChange = [this] {
        connectButton.setEnabled(true);
        DBG("Saving OSC Port: " + oscPort.getText());
        session.presetStore.settings.getChildWithName("output").setProperty("oscPort", oscPort.getText(), nullptr);
    };




    addAndMakeVisible(connectButton);
    connectButton.onClick = [this] {
        session.outputProcessor = std::make_unique<OSCOutputProcessor>(oscIp.getText().toStdString(),
                                                               oscPort.getText().getIntValue());
        connectButton.setEnabled(false);
    };

    /* BUFFER OUTPUT OSC IP */

    addAndMakeVisible(bufferOutputOscIpLabel);
    bufferOutputOscIpLabel.setText("Buffer Output OSC IP: ", juce::dontSendNotification);
    bufferOutputOscIp.setTitle(bufferOutputOscIpLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(bufferOutputOscIp);
    juce::String savedBufferOutputOscIp = session.presetStore.settings.getOrCreateChildWithName("bufferOutput", nullptr)
            .getProperty("oscIp", "127.0.0.1");
    bufferOutputOscIp.setText(savedBufferOutputOscIp);
    bufferOutputOscIp.setInputRestrictions(15, "0123456789.");

    bufferOutputOscIp.onTextChange = [this] {
        bufferOutputConnectButton.setEnabled(true);
        DBG("Saving Buffer Output OSC IP: " + bufferOutputOscIp.getText());
        session.presetStore.settings.getChildWithName("bufferOutput").setProperty("oscIp", bufferOutputOscIp.getText(), nullptr);
    };

    addAndMakeVisible(bufferOutputOscPortLabel);
    bufferOutputOscPortLabel.setText(":", juce::dontSendNotification);
    bufferOutputOscPort.setTitle("Buffer Output OSC Port");

    addAndMakeVisible(bufferOutputOscPort);
    juce::String savedBufferOutputOscPort = session.presetStore.settings.getOrCreateChildWithName("bufferOutput", nullptr).getProperty(
        "oscPort", "9001");
    bufferOutputOscPort.setText(savedBufferOutputOscPort);
    bufferOutputOscPort.setInputRestrictions(6, "0123456789");

    bufferOutputOscPort.onTextChange = [this] {
        bufferOutputConnectButton.setEnabled(true);
        DBG("Saving Buffer Output OSC Port: " + bufferOutputOscPort.getText());
        session.presetStore.settings.getChildWithName("bufferOutput").setProperty("oscPort", bufferOutputOscPort.getText(), nullptr);
    };

    addAndMakeVisible(bufferOutputConnectButton);
    bufferOutputConnectButton.onClick = [this] {
        session.bufferOutputProcessor = std::make_unique<OSCBufferOutputProcessor>(bufferOutputOscIp.getText().toStdString(),
                                                                           bufferOutputOscPort.getText().getIntValue());
        bufferOutputConnectButton.setEnabled(false);
    };

    /* STATUS OUTPUT OSC IP */

    addAndMakeVisible(statusOutputOscIpLabel);
    statusOutputOscIpLabel.setText("Status Output OSC IP: ", juce::dontSendNotification);
    statusOutputOscIp.setTitle(statusOutputOscIpLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(statusOutputOscIp);
    juce::String savedStatusOutputOscIp = session.presetStore.settings.getOrCreateChildWithName("statusOutput", nullptr)
            .getProperty("oscIp", "127.0.0.1");
    statusOutputOscIp.setText(savedStatusOutputOscIp);
    statusOutputOscIp.setInputRestrictions(15, "0123456789.");

    statusOutputOscIp.onTextChange = [this] {
        statusOutputConnectButton.setEnabled(true);
        DBG("Saving Status Output OSC IP: " + statusOutputOscIp.getText());
        session.presetStore.settings.getChildWithName("statusOutput").setProperty("oscIp", statusOutputOscIp.getText(), nullptr);
    };

    addAndMakeVisible(statusOutputOscPortLabel);
    statusOutputOscPortLabel.setText(":", juce::dontSendNotification);
    statusOutputOscPort.setTitle("Status Output OSC Port");

    addAndMakeVisible(statusOutputOscPort);
    juce::String savedStatusOutputOscPort = session.presetStore.settings.getOrCreateChildWithName("statusOutput", nullptr).getProperty(
        "oscPort", "9001");
    statusOutputOscPort.setText(savedStatusOutputOscPort);
    statusOutputOscPort.setInputRestrictions(6, "0123456789");

    statusOutputOscPort.onTextChange = [this] {
        statusOutputConnectButton.setEnabled(true);
        DBG("Saving Status Output OSC Port: " + statusOutputOscPort.getText());
        session.presetStore.settings.getChildWithName("statusOutput").setProperty("oscPort", statusOutputOscPort.getText(), nullptr);
    };

    addAndMakeVisible(statusOutputConnectButton);
    statusOutputConnectButton.onClick = [this] {
        statusOutputProcessor = std::make_unique<OSCStatusOutputProcessor>(statusOutputOscIp.getText().toStdString(),
                                                                           statusOutputOscPort.getText().getIntValue());
        statusOutputConnectButton.setEnabled(false);
    };

    /**************/
    /* GENERATION */
    /**************/

    addSectionHeading(generationLabel, "Generation");
    startButton.setColour(juce::TextButton::buttonColourId,
                          UiConstants::controlBackground.interpolatedWith(UiConstants::controlAccent, 0.25f));

    /* GENERATION STATUS PROGRESS BAR */
    generationStatusProgressBar = std::make_unique<juce::ProgressBar>(session.outputPlayback.progress);
    generationStatusProgressBar->setLookAndFeel(&progressBarLookAndFeel);
    addAndMakeVisible(generationStatusProgressBar.get());
    addAndMakeVisible(generationStatusProgressBarLabel);
    generationStatusProgressBarLabel.setText("Generation Status:", juce::dontSendNotification);
    generationStatusProgressBar->setTitle("Generation Status");

    /* START BUTTON */
    addAndMakeVisible(startButton);
    startButton.onClick = [this] {
        start();
    };

    /* STOP BUTTON */
    addAndMakeVisible(stopButton);
    stopButton.onClick = [this] {
        stop();
    };

    /* SAVE LAST GEN BUTTON */
    addAndMakeVisible(saveLastGenButton);
    saveLastGenButton.onClick = [this] {
        juce::File lastGenFile = juce::File::getSpecialLocation(
                    juce::File::SpecialLocationType::userDocumentsDirectory)
                .getChildFile("virtual-orch")
                .getChildFile("last_gen.txt");

        // write session.musicTransformer's inputData into file
        auto outputStream = lastGenFile.createOutputStream();
        if (outputStream->openedOk()) {
            outputStream->setPosition(0);
            outputStream->truncate();
            for (const auto &token: session.getActiveInputData()) {
                outputStream->writeText(std::to_string(token) + " ", false, false, "\n");
            }
        }
    };

    /* OPEN TRANSPORT BUTTON */
    addAndMakeVisible(openTransport);
    openTransport.onClick = [this, displays] {
        if (transportWindow) {
            transportWindow->toFront(true);
        } else {
            transportWindow = new TransportComponent(displays.size() >= 2, session.clock);
            transportWindow->addToDesktop(juce::ComponentPeer::windowHasCloseButton |
                                          juce::ComponentPeer::windowHasTitleBar);
            if (displays.size() >= 2) {
                transportWindow->setSize(displays[1].userArea.getWidth(), displays[1].userArea.getHeight());
                transportWindow->setTopLeftPosition(
                    displays[1].userArea.getPosition() + transportWindow->getPosition());
            } else {
                transportWindow->setSize(300, 150);
                transportWindow->setTopRightPosition(
                    juce::Desktop::getInstance().getDisplays().getPrimaryDisplay()->userArea.getWidth() / 2 + 150, 0);
            }
            transportWindow->setVisible(true);
            transportWindow->toFront(true);
        }
    };

    /* OPEN METRICS BUTTON */
    addAndMakeVisible(openMetrics);
    openMetrics.onClick = [this] {
        if (metricsWindow) {
            metricsWindow->toFront(true);
        } else {
            metricsWindow = new MetricsComponent(session.metrics);
            metricsWindow->addToDesktop(juce::ComponentPeer::windowHasCloseButton |
                                        juce::ComponentPeer::windowHasTitleBar);
            metricsWindow->setSize(1000, 1000);
            metricsWindow->setTopRightPosition(
                juce::Desktop::getInstance().getDisplays().getPrimaryDisplay()->userArea.getWidth() / 2 + 150, 0);
            metricsWindow->setVisible(true);
            metricsWindow->toFront(true);
        }
    };

    /* AUTO CONNECT BUTTON */
    addAndMakeVisible(autoConnect);
    autoConnect.setButtonText("Auto Connect");
    bool savedAutoConnect = session.presetStore.settings.getOrCreateChildWithName("general", nullptr).getProperty("autoConnect", false);
    autoConnect.setToggleState(savedAutoConnect, juce::dontSendNotification);
    autoConnect.onClick = [this] {
        DBG("Saving Auto Connect: " + std::to_string(autoConnect.getToggleState()));
        session.presetStore.settings.getChildWithName("general").setProperty("autoConnect", autoConnect.getToggleState(), nullptr);
    };
    if (autoConnect.getToggleState()) {
        connectButton.triggerClick();
        controllerConnectButton.triggerClick();
        bufferOutputConnectButton.triggerClick();
        statusOutputConnectButton.triggerClick();
    }

    // Visualization buffer size for SAM Hackathon
    addAndMakeVisible(visualizationBufferSizeLabel);
    visualizationBufferSizeLabel.setText("Visualization Buffer Size: ", juce::dontSendNotification);
    visualizationBufferSizeEditor.setTitle(visualizationBufferSizeLabel.getText().trim().trimCharactersAtEnd(":"));

    addAndMakeVisible(visualizationBufferSizeEditor);
    juce::String savedBufferSize = session.presetStore.settings.getOrCreateChildWithName("output", nullptr)
                                       .getProperty("visualizationBufferSize", "512");
    visualizationBufferSizeEditor.setText(savedBufferSize);
    visualizationBufferSizeEditor.setInputRestrictions(6, "0123456789");

    visualizationBufferSizeEditor.onTextChange = [this] {

        juce::String text = visualizationBufferSizeEditor.getText();
        int newSize = text.getIntValue();  // safely parse to int
        session.visualizationBufferSize = newSize; // <-- keep your variable updated

        DBG("Saving Visualization Buffer Size: " + text);
        session.presetStore.settings.getChildWithName("output")
                .setProperty("visualizationBufferSize", text, nullptr);
    };

    // Load the startup preset after the controls exist. Its checkpoint is the first model needed.
    // Default preset: version1.6 (Hybrid v1.6: cont_r5 model 1, samplingV2 R66 model 2, Dec 6 2026; before:
    // version1.4_small).
    juce::MessageManager::callAsync([safe = juce::Component::SafePointer<MainComponent>(this)] {
        if (safe == nullptr)
            return;
        for (int i = 0; i < safe->presetList.getNumItems(); ++i) {
            if (safe->presetList.getItemText(i) == "version1.6") {
                safe->presetList.setSelectedId(safe->presetList.getItemId(i), juce::sendNotificationSync);
                break;
            }
        }
        if (safe->selectedCheckpointName().isEmpty() && safe->selectPreferredCheckpointForCurrentReduction())
            safe->updateModel(true);
    });

    setSize(600, UiConstants::appRootSettingsContentHeight);

}

MainComponent::~MainComponent() {
    scriptStatusTimer.stopTimer();
    session.scriptedInput.onFinished = nullptr;
    session.scriptedInput.stop();
    session.presetStore.saveSettings();
    if (session.selectedMidiInputIdentifier.isNotEmpty() && ! session.isScriptedInputSelected())
        deviceManager.removeMidiInputDeviceCallback(session.selectedMidiInputIdentifier, &session.midiInputProcess);
    generationStatusProgressBar->setLookAndFeel(nullptr);
    delete presetSaveDialog;
    delete modelConfigurationWindow;
    delete transportWindow;
    delete metricsWindow;
}



/**
 * Loads both the model and the preset from a given name (if it exists)
 * @param presetName The name of the preset to load
 */
void MainComponent::loadPresetFromName(const juce::String &presetName) {
    const juce::var preset = session.presetStore.readPreset(presetName);
    if (preset.isVoid()) {
        return;
    }

    int index = -1;
    for (int i = 0; i < presetList.getNumItems(); i++) {
        if (presetList.getItemText(i) == presetName) {
            index = i;
            break;
        }
    }
    if (index == -1) {
        DBG("WARNING: Preset " + presetName + " not found in the preset list.");
    } else {
        presetList.setSelectedItemIndex(index, juce::dontSendNotification);
    }

    const juce::String modelName = preset.getProperty("model", "");
    if (modelName.isEmpty()) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Error",
                                               "Preset is invalid (model not given).");
        presetList.setSelectedId(1, juce::dontSendNotification);
        return;
    }

    const auto checkpoint = findModelCheckpoint(modelName);
    if (! checkpoint.has_value()) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Error",
                                               "Model " + modelName + " not found.");
        presetList.setSelectedId(1, juce::dontSendNotification);
        return;
    }

    const juce::String reductionKey =
        preset.getProperty("reduction", checkpoint->isDense ? "v1" : "amt").toString().toLowerCase();
    int desiredReductionId = 1;
    if (reductionKey == "hybridv16")
        desiredReductionId = 15;
    else if (reductionKey == "hybridv15")
        desiredReductionId = 14;
    else if (reductionKey == "hybridgroup")
        desiredReductionId = 13;
    else if (reductionKey == "hybridchordtoken")
        desiredReductionId = 12;
    else if (reductionKey == "hybridevent")
        desiredReductionId = 11;
    else if (reductionKey == "hybridinformativewait")
        desiredReductionId = 10;
    else if (reductionKey == "informativewait")
        desiredReductionId = 9;
    else if (reductionKey == "hybrid")
        desiredReductionId = 8;
    else if (reductionKey == "wait")
        desiredReductionId = 7;
    else if (reductionKey == "melodyfirst")
        desiredReductionId = 6;
    else if (reductionKey == "anticipated")
        desiredReductionId = 5;
    else if (reductionKey == "pianoreduction")
        desiredReductionId = 4;
    else if (reductionKey == "v2")
        desiredReductionId = 3;
    else if (reductionKey == "v1")
        desiredReductionId = 2;
    else
        desiredReductionId = checkpoint->isDense ? 2 : 1;

    if (modelName != selectedCheckpointName()
        || reductionTypeList.getSelectedId() != desiredReductionId) {
        stop();
        reductionTypeList.setSelectedId(desiredReductionId, juce::dontSendNotification);
        refreshCheckpointList();
        int checkpointId = 0;
        for (int i = 0; i < checkpointList.getNumItems(); ++i) {
            if (checkpointList.getItemText(i) == modelName) {
                checkpointId = checkpointList.getItemId(i);
                break;
            }
        }
        if (checkpointId == 0) {
            juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Error",
                                                   "Model " + modelName + " not found for selected type.");
            presetList.setSelectedId(1, juce::dontSendNotification);
            return;
        }
        checkpointList.setSelectedId(checkpointId, juce::dontSendNotification);
        updateModel(false);
    }

    // After the model is loaded: its logit adjustments (and the global ones) from the preset.
    session.applyLogitAdjustments(preset.getProperty("logitAdjustments", {}));

    const juce::String orchName = preset.getProperty("orchestrationModel", "").toString();
    if (orchName.isNotEmpty()) {
        bool found = false;
        for (int i = 0; i < orchestrationModelList.getNumItems(); ++i) {
            if (orchestrationModelList.getItemText(i) == orchName) {
                orchestrationModelList.setSelectedItemIndex(i, juce::dontSendNotification);
                found = true;
                break;
            }
        }
        if (found) {
            if (! session.setOrchestrationModel(orchName)) {
                juce::AlertWindow::showMessageBoxAsync(
                    juce::AlertWindow::WarningIcon,
                    "Error",
                    "Failed to load orchestration model '" + orchName + "'.");
            }
            refreshVocsepEnsembleToggle();
        } else {
            juce::AlertWindow::showMessageBoxAsync(
                juce::AlertWindow::WarningIcon,
                "Error",
                "Orchestration model '" + orchName + "' not found.");
        }
    }

    const juce::String orchMode = preset.getProperty("orchestrationMode", "").toString();
    if (orchMode.equalsIgnoreCase("jam"))
        session.setOrchestrationMode(OrchestrationMode::Jam);
    else if (orchMode.equalsIgnoreCase("edit"))
        session.setOrchestrationMode(OrchestrationMode::Edit);
    else if (orchMode.equalsIgnoreCase("accompaniment"))
        session.setOrchestrationMode(OrchestrationMode::Accompaniment);

    session.presetStore.applyPreset(preset);
    session.rebuildInputFilter();
    resized();
}

void MainComponent::refreshVocsepEnsembleToggle() {
    const bool modelOk = session.orchestrationModel != nullptr
                         && session.orchestrationModel->supportsVocsepEnsemble();
    const bool vocsepOk = session.voiceSeparation.isLoaded();
    vocsepEnsemble.setEnabled(modelOk && vocsepOk);
    if (! modelOk)
        vocsepEnsemble.setTooltip("The selected orchestration model does not support the voice ensemble.");
    else if (! vocsepOk)
        vocsepEnsemble.setTooltip("Needs vocsep.onnx loaded: it stamps the voice ids the ensemble uses.");
    else
        vocsepEnsemble.setTooltip("Smooth each note's choice over notes of the same voice "
                                  "(applies to the current orchestration model).");
    vocsepEnsemble.setToggleState(session.getVocsepEnsembleSettings().enabled,
                                  juce::dontSendNotification);
}

void MainComponent::moveToLeftPreset() {
    int index = presetList.getSelectedItemIndex();
    if (index == 0) {
        index = presetList.getNumItems() - 1;
    } else {
        index--;
    }
    presetList.setSelectedId(index + 1, juce::sendNotification);
}

void MainComponent::moveToRightPreset() {
    int index = presetList.getSelectedItemIndex();
    if (index == presetList.getNumItems() - 1) {
        index = 0;
    } else {
        index++;
    }
    presetList.setSelectedId(index + 1, juce::sendNotification);
}


void MainComponent::clearModel() {
    checkpointList.setSelectedId(0, juce::dontSendNotification);
    stop();
    modelConfigurationButton.setEnabled(false);
    resized();
}

auto MainComponent::selectedReductionIsDense() const -> bool {
    const auto id = reductionTypeList.getSelectedId();
    return id >= 2 && id <= 15; // 13 = Hybrid v1.4 (it was left out: its presets were "not found for selected type"), 14 = v1.5, 15 = v1.6
}

auto MainComponent::selectedCheckpointName() const -> juce::String {
    if (checkpointList.getSelectedId() == 0)
        return {};
    return checkpointList.getItemText(checkpointList.getSelectedItemIndex());
}

auto MainComponent::refreshCheckpointList() -> void {
    const bool wantDense = selectedReductionIsDense();
    checkpointList.clear(juce::dontSendNotification);
    int nextId = 1;
    const int typeId = reductionTypeList.getSelectedId();
    for (const auto &cp: listModelCheckpoints()) {
        if (cp.isDense != wantDense)
            continue;
        // A checkpoint made for one reduction type ("reductionType" in its JSON) is listed only
        // there; types 7 and 8 list nothing else.
        if (cp.reductionType != 0 ? cp.reductionType != typeId : typeId >= 7)
            continue;
        checkpointList.addItem(cp.name, nextId++);
    }
}

auto MainComponent::selectPreferredCheckpointForCurrentReduction() -> bool {
    juce::String preferred;
    switch (reductionTypeList.getSelectedId()) {
        case 2: // V1 (initial version)
            preferred = "amt_dense_checkpoint-36500";
            break;
        case 3: // V2 (smart sampling)
            preferred = "amt_causal";
            break;
        case 4: // Piano Reduction (2-instrument)
            preferred = "piano_reduction_checkpoint-4000";
            break;
        case 5: // Anticipated Piano Reduction (T3)
            preferred = "t3_anticipated_reduction";
            break;
        case 6: // Melody First
            preferred = "melody_first_reduction";
            break;
        case 7: // W2/W3
            preferred = "w2_wait_reduction";
            break;
        case 8: // HybridTransformer
            preferred = "hybrid_v1_w3";
            break;
        case 9: // Informative WAIT
            preferred = "w4_informative_wait";
            break;
        case 10: // Hybrid v1.1
            preferred = "hybrid_v11";
            break;
        case 12: // Hybrid v1.2
            preferred = "hybrid_v12";
            break;
        case 13: // Hybrid v1.4
            preferred = "hybrid_v14";
            break;
        case 14: // Hybrid v1.5
            preferred = "hybrid_v15";
            break;
        case 15: // Hybrid v1.6
            preferred = "hybrid_v16";
            break;
        case 11: // Hybrid v1.3
            preferred = "hybrid_v13";
            break;
        default:
            // AMT: leave first listed checkpoint if any.
            if (checkpointList.getNumItems() > 0) {
                checkpointList.setSelectedItemIndex(0, juce::dontSendNotification);
                return true;
            }
            return false;
    }

    for (int i = 0; i < checkpointList.getNumItems(); ++i) {
        if (checkpointList.getItemText(i) == preferred) {
            checkpointList.setSelectedId(checkpointList.getItemId(i), juce::dontSendNotification);
            return true;
        }
    }
    return false;
}

void MainComponent::updateModel(const bool loadDefaultPreset) {
    // Ensure generation threads are joined before replacing the ORT session.
    stop();

    // Send modelLoading status to statusOutputProcessor
    if (statusOutputProcessor != nullptr) {
        statusOutputProcessor->modelLoading();
    }

    const auto modelName = selectedCheckpointName();
    if (modelName.isEmpty()) {
        modelConfigurationButton.setEnabled(false);
        return;
    }

    const auto checkpoint = findModelCheckpoint(modelName);
    if (! checkpoint.has_value()) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Error",
                                               "Model " + modelName + " not found.");
        checkpointList.setSelectedId(0, juce::dontSendNotification);
        return;
    }

    if (checkpoint->isDense != selectedReductionIsDense()) {
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon,
            "Error",
            "Checkpoint '" + modelName + "' does not match the selected reduction type.");
        checkpointList.setSelectedId(0, juce::dontSendNotification);
        return;
    }

    juce::var parsedJson = juce::JSON::parse(checkpoint->jsonFile.loadFileAsString());
    const bool isDense = checkpoint->isDense;

    // MODEL CONFIG: Set Model Size (AMT only)
    ModelType modelType = ModelType::Small;
    if (! isDense) {
        juce::String modelSize = parsedJson.getProperty("size", "").toString();
        if (modelSize == "small") {
            modelType = ModelType::Small;
        } else if (modelSize == "medium") {
            modelType = ModelType::Medium;
        } else if (modelSize == "") {
            juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Error",
                                                   "Model Config is invalid (size not given).");
            checkpointList.setSelectedId(0, juce::dontSendNotification);
            return;
        } else {
            juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Error",
                                                   "Model Config is invalid (size '" + modelSize +
                                                   "' is not valid).");
            checkpointList.setSelectedId(0, juce::dontSendNotification);
            return;
        }
    }

    // MODEL CONFIG: Set Output Instruments
    session.modelConfig.outputInstruments.clear();
    auto *jsonOutputInstruments = parsedJson.getProperty("outputInstruments", var()).getArray();
    if (jsonOutputInstruments && !jsonOutputInstruments->isEmpty()) {
        for (int32_t instrumentId: *jsonOutputInstruments) {
            // Add default instrument config
            OutputInstrumentConfig outputInstrumentConfig{false, false, 36, 120};
            session.modelConfig.outputInstruments.emplace(instrumentId, outputInstrumentConfig);
        }
    } else {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Error",
                                               "Model Config is invalid (no output instrument).");
        checkpointList.setSelectedId(0, juce::dontSendNotification);
        return;
    }

    // Load preset
    if (loadDefaultPreset) {
        DBG("Loading default preset");
        session.presetStore.applyPreset(parsedJson.getProperty("defaultPreset", var()));
        session.rebuildInputFilter();
        resized();
        // We are changing the model, so mark preset as modified
        markPresetAsEdited();
    }

    session.modelConfig.reductionContextNotes = juce::jmax(
        1, static_cast<int32_t>(parsedJson.getProperty("contextNotes", 160)));

    const juce::String modelPathStr = checkpoint->onnxFile.getFullPathName();
    try {
        if (isDense) {
            const auto reductionId = reductionTypeList.getSelectedId();
            if (reductionId == 6) {
                session.setMusicModelArch(MusicModelArch::DenseMelodyFirst);
                juce::String melodyStem =
                    parsedJson.getProperty("melodyOnnx", {}).toString().trim();
                if (melodyStem.endsWithIgnoreCase(".onnx"))
                    melodyStem = melodyStem.dropLastCharacters(5);
                juce::File melodyFile;
                if (melodyStem.isNotEmpty())
                    melodyFile = modelsDir().getChildFile(melodyStem + ".onnx");
                if (! melodyFile.existsAsFile()
                    || ! session.reductionTransformerMelodyFirst.init(
                        modelPathStr.toRawUTF8(), melodyFile.getFullPathName().toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load '" + modelName + "': it needs the T7'' KV export (AMT vocab "
                        "55293) and the T8'' KV export ('" + melodyStem + "', dense vocab 11776) in an "
                        "virtual_orch_models folder.");
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
            } else if (reductionId == 7) {
                session.setMusicModelArch(MusicModelArch::DenseAnticipatedWait);
                if (! session.reductionTransformerWait.init(modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load model '" + modelName + "' for Anticipated Reduction + WAIT: "
                            + juce::String(session.reductionTransformerWait.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
            } else if (reductionId == 11) {
                session.setMusicModelArch(MusicModelArch::DenseHybridEvent);
                // "onnx" = model 2 event (piano playing), "silentOnnx" = model 1 event (piano silent)
                juce::String silentStem = parsedJson.getProperty("silentOnnx", {}).toString().trim();
                if (silentStem.endsWithIgnoreCase(".onnx"))
                    silentStem = silentStem.dropLastCharacters(5);
                const auto silentFile = silentStem.isNotEmpty() ? modelsDir().getChildFile(silentStem + ".onnx") : juce::File();
                auto &hy = session.reductionTransformerHybridEvent;
                hy.setStartDelayMs(static_cast<int32_t>(parsedJson.getProperty("startDelayMs", 3000)));
                hy.setForceAfterMs(static_cast<int32_t>(parsedJson.getProperty("forceAfterMs", 2000)));
                hy.setVoicingBank(nullptr);
                if (const juce::String bankPath = parsedJson.getProperty("voicingBank", {}).toString().trim(); bankPath.isNotEmpty()) {
                    juce::File bank = juce::File::isAbsolutePath(bankPath) ? juce::File(bankPath) : modelsDir().getChildFile(bankPath);
                    if (! bank.existsAsFile())
                        bank = checkpoint->jsonFile.getSiblingFile(juce::File(bankPath).getFileName());
                    hy.loadVoicingBank(bank.getFullPathName().toStdString());
                }
                if (! silentFile.existsAsFile()
                    || ! hy.init(silentFile.getFullPathName().toRawUTF8(), modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load '" + modelName + "' for Hybrid v1.3: it needs model 1 event's export ('" + silentStem
                            + "', vocab 12024) and model 2 event's export (vocab 14328) in virtual_orch_models. "
                            + juce::String(hy.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
                SessionLog::add("HYBRID13", "loaded " + modelName);
            } else if (reductionId == 12) {
                session.setMusicModelArch(MusicModelArch::DenseHybridChordToken);
                // "onnx" = model 2 (piano playing), "silentOnnx" = model 1 (piano silent)
                juce::String silentStem = parsedJson.getProperty("silentOnnx", {}).toString().trim();
                if (silentStem.endsWithIgnoreCase(".onnx"))
                    silentStem = silentStem.dropLastCharacters(5);
                const auto silentFile = silentStem.isNotEmpty() ? modelsDir().getChildFile(silentStem + ".onnx") : juce::File();
                auto &hy = session.reductionTransformerHybridChord;
                hy.setWaitMode(static_cast<ChordTokenEngine::Mode>(InformativeWaitReductionTransformer::modeFromName(
                    parsedJson.getProperty("iwMode", "unconstrained").toString())));
                hy.setPrecompute(static_cast<bool>(parsedJson.getProperty("precompute", true)));
                hy.setMinWaitCs(static_cast<int32_t>(parsedJson.getProperty("minWaitCs", 0)));
                hy.setShortWaitRedraw(static_cast<bool>(parsedJson.getProperty("shortWaitRedraw", false)));
                // model 2's start delay (default 3000 ms)
                hy.setStartDelayMs(static_cast<int32_t>(parsedJson.getProperty("startDelayMs", 3000)));
                // v1.2 (chord-token model 2): the voicing bank that decodes CHORD blocks for the OT. An absolute
                // path, or a file name looked up next to the ONNX exports, then next to the JSON.
                hy.setVoicingBank(nullptr);
                const juce::String bankPath = parsedJson.getProperty("voicingBank", {}).toString().trim();
                if (bankPath.isNotEmpty()) {
                    juce::File bank = juce::File::isAbsolutePath(bankPath) ? juce::File(bankPath) : modelsDir().getChildFile(bankPath);
                    if (! bank.existsAsFile() && ! juce::File::isAbsolutePath(bankPath))
                        bank = checkpoint->jsonFile.getSiblingFile(bankPath);
                    if (! bank.existsAsFile() && juce::File::isAbsolutePath(bankPath))
                        bank = modelsDir().getChildFile(juce::File(bankPath).getFileName()); // another machine's path
                    hy.loadVoicingBank(bank.getFullPathName().toStdString());
                }
                if (! silentFile.existsAsFile()
                    || ! hy.init(silentFile.getFullPathName().toRawUTF8(), modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load '" + modelName + "' for Hybrid v1.2: it needs model 1's export ('" + silentStem
                            + "', vocab 11768) and the chord-token model 2's export (vocab 14071) in virtual_orch_models. "
                            + juce::String(hy.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
                SessionLog::add("HYBRID12", "loaded " + modelName);
            } else if (reductionId == 13 || reductionId == 15) {
                // Hybrid v1.4, and v1.6 (the same token syntax; v1.6 fixes its sampling in code, so its JSON's sampling
                // keys are read but not used: HybridGroupReductionTransformer::applyV16)
                session.setMusicModelArch(reductionId == 15 ? MusicModelArch::DenseHybridV16 : MusicModelArch::DenseHybridGroup);
                // "onnx" = model 2 (piano playing), "silentOnnx" = model 1 (piano silent)
                juce::String silentStem = parsedJson.getProperty("silentOnnx", {}).toString().trim();
                if (silentStem.endsWithIgnoreCase(".onnx"))
                    silentStem = silentStem.dropLastCharacters(5);
                const auto silentFile = silentStem.isNotEmpty() ? modelsDir().getChildFile(silentStem + ".onnx") : juce::File();
                auto &hy = reductionId == 15 ? session.reductionTransformerHybridV16 : session.reductionTransformerHybridGroup;
                if (reductionId == 15) { // v1.6: which continuation model (cont_r4: melody; cont_r5: melody + TOP)
                    hy.setModel1Tokens(static_cast<bool>(parsedJson.getProperty("model1Melody", false)),
                                       static_cast<bool>(parsedJson.getProperty("model1Top", false)));
                    // model 2's pedal notes: off by default (melody and chords only, Dec 6 2026)
                    hy.setModel2Pedal(static_cast<bool>(parsedJson.getProperty("model2Pedal", false)));
                    // R105's new-phrase and R106's continuation thresholds (samplingV2 0.5; 0.3 since Dec 6 2026); live:
                    // the Reduction Temperature widget's "New phrase"
                    hy.setModel2MelPhrase(static_cast<float>(static_cast<double>(parsedJson.getProperty("model2MelPhrase", 0.3))));
                    // Accompaniment mode's balance at the outputs (Dec 7 2026): the orchestra quieter, the piano louder
                    AccompanimentMix::orchestraGain.store(static_cast<float>(static_cast<double>(parsedJson.getProperty("accompanimentOrchestraGain", 0.7))));
                    AccompanimentMix::pianoGain.store(static_cast<float>(static_cast<double>(parsedJson.getProperty("accompanimentPianoGain", 1.25))));
                    // the first melody after each switch into simultaneous mode: a lower threshold (Dec 7 2026)
                    hy.setModel2FirstMelPhrase(static_cast<float>(static_cast<double>(parsedJson.getProperty("model2FirstMelPhrase", 0.1))));
                    hy.setMelodyPitchTau(static_cast<float>(static_cast<double>(parsedJson.getProperty("melodyPitchTau", 0.05))));
                    hy.setModel2MelCont(static_cast<float>(static_cast<double>(parsedJson.getProperty("model2MelCont", 0.5))));
                    // model 2's mix relative to the piano's median velocity p: p + (v - p) x k (live: the Reduction
                    // Temperature widget)
                    hy.setModel2ChordRel(static_cast<float>(static_cast<double>(parsedJson.getProperty("model2ChordRel", 1.5))));
                    hy.setModel2MelodyRel(static_cast<float>(static_cast<double>(parsedJson.getProperty("model2MelodyRel", 1.5))));
                    hy.setModel2MelodyCap(static_cast<int>(parsedJson.getProperty("model2MelodyCap", 120)));
                }
                hy.setWaitMode(static_cast<GroupTokenEngine::Mode>(InformativeWaitReductionTransformer::modeFromName(
                    parsedJson.getProperty("iwMode", "unconstrained").toString())));
                hy.setPrecompute(static_cast<bool>(parsedJson.getProperty("precompute", true)));
                hy.setMinWaitCs(static_cast<int32_t>(parsedJson.getProperty("minWaitCs", 0)));
                hy.setShortWaitRedraw(static_cast<bool>(parsedJson.getProperty("shortWaitRedraw", false)));
                // how long model 2 keeps a piano group open (default 50 ms = the training merge), Nov 30 2026
                // model 2's longest WAIT (0 = the vocabulary's 3 s; v1.4 presets: 1000 ms), Nov 30 2026
                hy.setMaxWaitCs(static_cast<int32_t>(parsedJson.getProperty("model2MaxWaitMs", 0)) / 10);
                hy.setPianoGroupCloseCs(static_cast<int32_t>(parsedJson.getProperty("pianoGroupCloseMs", 50)) / 10);
                hy.setPianoLateMerge(static_cast<bool>(parsedJson.getProperty("pianoLateMerge", false)));
                {
                    const int firedMs = static_cast<int>(parsedJson.getProperty("firedGroupCloseMs", -1));
                    hy.setFiredGroupCloseCs(firedMs < 0 ? -1 : firedMs / 10);
                    hy.setDropWait(static_cast<int>(parsedJson.getProperty("model2DropWaitOnsets", 0)),
                                   static_cast<int>(parsedJson.getProperty("model2DropWaitMs", 500)) / 10);
                    hy.setWaitMinimum(static_cast<int>(parsedJson.getProperty("waitMinBaseMs", 40)) / 10,
                                      static_cast<int>(parsedJson.getProperty("waitMinPerNoteMs", 40)) / 10);
                }
                // model 2's start delay (default 3000 ms)
                hy.setStartDelayMs(static_cast<int32_t>(parsedJson.getProperty("startDelayMs", 3000)));
                // duration sampling of both models (-1 = the engine's otherTemperature / minP) and model 2's WAIT cap
                hy.setDurationSampling(static_cast<float>(static_cast<double>(parsedJson.getProperty("durationTemperature", -1.0))),
                                       static_cast<float>(static_cast<double>(parsedJson.getProperty("durationMinP", -1.0))));
                hy.setWaitCeiling(static_cast<float>(static_cast<double>(parsedJson.getProperty("waitCeiling", 0.0))));
                // the models' pitch / velocity / shape temperature (the viewer's "v1.4 model 1 / 2 temperature"; v1.4
                // presets: 0.5 / 1.0, as the renders), Nov 30 2026
                HybridGroupReductionTransformer::silentOtherTemperature.store(
                    static_cast<float>(static_cast<double>(parsedJson.getProperty("model1Temperature", 0.5))));
                HybridGroupReductionTransformer::waitOtherTemperature.store(
                    static_cast<float>(static_cast<double>(parsedJson.getProperty("model2Temperature", 0.5))));
                // v1.4: the voicing bank v4 the OT / playback decode groups with (voicing_bank_v4.json). An absolute
                // path, or a file name looked up next to the ONNX exports, then next to the JSON.
                hy.setVoicingBank(nullptr);
                const juce::String bankPath = parsedJson.getProperty("voicingBank", {}).toString().trim();
                if (bankPath.isNotEmpty()) {
                    juce::File bank = juce::File::isAbsolutePath(bankPath) ? juce::File(bankPath) : modelsDir().getChildFile(bankPath);
                    if (! bank.existsAsFile() && ! juce::File::isAbsolutePath(bankPath))
                        bank = checkpoint->jsonFile.getSiblingFile(bankPath);
                    if (! bank.existsAsFile() && juce::File::isAbsolutePath(bankPath))
                        bank = modelsDir().getChildFile(juce::File(bankPath).getFileName()); // another machine's path
                    hy.loadVoicingBank(bank.getFullPathName().toStdString());
                }
                // chord templates (Nov 30 2026, docs/CHORD_TEMPLATES.md): fired WAIT blocks orchestrated from the mined
                // bank instead of the OT. JSON "chordTemplates": a path (as voicingBank), else chord_templates_v1.json.gz
                // in virtual_orch_models, else the repo's tools/chord_templates; "chordTemplateParams" tunes it.
                {
                    // a templated chord note that continues a vocsep voice plays the voice's instruments (Dec 6 2026)
                    session.orchestrationTransformer.templateVoices.store(static_cast<bool>(parsedJson.getProperty("templateVoices", true)));
                    const juce::String ctPath = parsedJson.getProperty("chordTemplates", "chord_templates_v1.json.gz").toString().trim();
                    juce::File ct = juce::File::isAbsolutePath(ctPath) ? juce::File(ctPath) : modelsDir().getChildFile(ctPath);
                    if (! ct.existsAsFile())
                        ct = checkpoint->jsonFile.getSiblingFile(juce::File(ctPath).getFileName());
                    if (! ct.existsAsFile())
                        ct = projectModelsDir().getParentDirectory().getChildFile("tools/chord_templates").getChildFile(juce::File(ctPath).getFileName());
                    auto bank = std::make_shared<ChordTemplates>();
                    std::string err;
                    if (ct.existsAsFile() && bank->loadFile(ct.getFullPathName().toStdString(), err)) {
                        if (parsedJson.hasProperty("chordTemplateParams"))
                            bank->setParamsFromJson(juce::JSON::toString(parsedJson["chordTemplateParams"]).toStdString(), err);
                        SessionLog::add("HYBRID14", "chord templates: " + juce::String(static_cast<int>(bank->size())) + " chords from "
                                                        + ct.getFullPathName());
                        session.orchestrationTransformer.setChordTemplates(std::move(bank));
                    } else {
                        SessionLog::add("HYBRID14", "chord templates: not loaded (" + ct.getFullPathName() + ") " + juce::String(err));
                        session.orchestrationTransformer.setChordTemplates(nullptr);
                    }
                }
                if (! silentFile.existsAsFile()
                    || ! hy.init(silentFile.getFullPathName().toRawUTF8(), modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load '" + modelName + "' for " + juce::String(hy.label()) + ": it needs m1_v4's export ('" + silentStem
                            + "', vocab 12096) and m2_v4's export (vocab 12239) in virtual_orch_models. "
                            + juce::String(hy.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
                SessionLog::add(reductionId == 15 ? "HYBRID16" : "HYBRID14", "loaded " + modelName);
            } else if (reductionId == 14) {
                // Hybrid v1.5: "onnx" = model 2 (R66, piano playing), "silentOnnx" = model 1 (cont_r3, piano silent).
                // No sampling settings: both models' rules are fixed in code (HYBRID_V15.md).
                session.setMusicModelArch(MusicModelArch::DenseHybridV15);
                juce::String silentStem = parsedJson.getProperty("silentOnnx", {}).toString().trim();
                if (silentStem.endsWithIgnoreCase(".onnx"))
                    silentStem = silentStem.dropLastCharacters(5);
                const auto silentFile = silentStem.isNotEmpty() ? modelsDir().getChildFile(silentStem + ".onnx") : juce::File();
                auto &hy = session.reductionTransformerHybridV15;
                if (! silentFile.existsAsFile()
                    || ! hy.init(silentFile.getFullPathName().toRawUTF8(), modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load '" + modelName + "' for Hybrid v1.5: it needs model 1's export ('" + silentStem
                            + "', cont_r3, vocab 11768) and model 2's export (R66, vocab 55793) in virtual_orch_models. "
                            + juce::String(hy.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
                SessionLog::add("HYBRID15", "loaded " + modelName);
            } else if (reductionId == 10) {
                session.setMusicModelArch(MusicModelArch::DenseHybridInformativeWait);
                // "onnx" = model 2 (piano playing), "silentOnnx" = model 1 (piano silent)
                juce::String silentStem = parsedJson.getProperty("silentOnnx", {}).toString().trim();
                if (silentStem.endsWithIgnoreCase(".onnx"))
                    silentStem = silentStem.dropLastCharacters(5);
                const auto silentFile = silentStem.isNotEmpty() ? modelsDir().getChildFile(silentStem + ".onnx") : juce::File();
                auto &hy = session.reductionTransformerHybridIW;
                hy.setWaitMode(InformativeWaitReductionTransformer::modeFromName(
                    parsedJson.getProperty("iwMode", "unconstrained").toString()));
                hy.setPrecompute(static_cast<bool>(parsedJson.getProperty("precompute", true)));
                hy.setMinWaitCs(static_cast<int32_t>(parsedJson.getProperty("minWaitCs", 0)));
                hy.setShortWaitRedraw(static_cast<bool>(parsedJson.getProperty("shortWaitRedraw", false)));
                if (! silentFile.existsAsFile()
                    || ! hy.init(silentFile.getFullPathName().toRawUTF8(), modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load '" + modelName + "' for Hybrid v1.1: it needs model 1's export ('" + silentStem
                            + "', vocab 11768) and the informative-WAIT export (vocab 11879) in virtual_orch_models. "
                            + juce::String(hy.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
                SessionLog::add("HYBRID", "loaded " + modelName);
            } else if (reductionId == 9) {
                session.setMusicModelArch(MusicModelArch::DenseInformativeWait);
                auto &iw = session.reductionTransformerInformativeWait;
                // mode / band / precompute from the checkpoint JSON (one JSON per mode)
                iw.setMode(InformativeWaitReductionTransformer::modeFromName(
                    parsedJson.getProperty("iwMode", "unconstrained").toString()));
                iw.setBand(static_cast<int32_t>(parsedJson.getProperty("bandLow", 55)),
                           static_cast<int32_t>(parsedJson.getProperty("bandHigh", 84)));
                iw.setPrecompute(static_cast<bool>(parsedJson.getProperty("precompute", true)));
                if (! iw.init(modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load model '" + modelName + "' for Informative WAIT: "
                            + juce::String(iw.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
                SessionLog::add("IWAIT", "loaded " + modelName + ", mode "
                                             + InformativeWaitReductionTransformer::modeName(iw.getMode()));
            } else if (reductionId == 8) {
                session.setMusicModelArch(MusicModelArch::DenseHybrid);
                // "onnx" = the W2/W3 model (piano playing), "silentOnnx" = v1 (piano silent).
                juce::String silentStem = parsedJson.getProperty("silentOnnx", {}).toString().trim();
                if (silentStem.endsWithIgnoreCase(".onnx"))
                    silentStem = silentStem.dropLastCharacters(5);
                juce::File silentFile;
                if (silentStem.isNotEmpty())
                    silentFile = modelsDir().getChildFile(silentStem + ".onnx");
                if (! silentFile.existsAsFile()
                    || ! session.reductionTransformerHybrid.initHybrid(
                        silentFile.getFullPathName().toRawUTF8(), modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load '" + modelName + "' for HybridTransformer: "
                            + (silentFile.existsAsFile()
                                   ? juce::String(session.reductionTransformerHybrid.lastInitError)
                                   : "the v1 model '" + silentStem + ".onnx' is not in Documents/virtual_orch_models."));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
            } else if (reductionId == 5) {
                session.setMusicModelArch(MusicModelArch::DenseAnticipatedPiano);
                if (! session.reductionTransformerAnticipated.init(modelPathStr.toRawUTF8())) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load model '" + modelName + "' for Anticipated Piano Reduction "
                        "(T3''): " + juce::String(session.reductionTransformerAnticipated.lastInitError));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
            } else {
                // Full-sequence reductions refuse a KV export (it would fail on every draw).
                bool loaded = false;
                std::string why;
                juce::String typeName;
                if (reductionId == 4) {
                    session.setMusicModelArch(MusicModelArch::DensePianoReduction);
                    loaded = session.reductionTransformerPianoReduction.init(modelPathStr.toRawUTF8());
                    why = session.reductionTransformerPianoReduction.lastInitError;
                    typeName = "Piano Reduction";
                } else if (reductionId == 3) {
                    session.setMusicModelArch(MusicModelArch::DenseV2);
                    loaded = session.reductionTransformerV2.init(modelPathStr.toRawUTF8());
                    why = session.reductionTransformerV2.lastInitError;
                    typeName = "V2";
                } else {
                    session.setMusicModelArch(MusicModelArch::DenseV1);
                    loaded = session.reductionTransformerV1.init(modelPathStr.toRawUTF8());
                    why = session.reductionTransformerV1.lastInitError;
                    typeName = "V1";
                }
                if (! loaded) {
                    juce::AlertWindow::showMessageBoxAsync(
                        juce::AlertWindow::WarningIcon, "Error",
                        "Failed to load model '" + modelName + "' for " + typeName + ": "
                            + juce::String(why));
                    checkpointList.setSelectedId(0, juce::dontSendNotification);
                    return;
                }
            }
        } else {
            session.setMusicModelArch(MusicModelArch::Amt);
            session.musicTransformer.init(modelPathStr.toRawUTF8(), modelType);
        }
    } catch (const Ort::Exception &exception) {
        DBG("Music model CUDA/ORT init failed: " + juce::String(exception.what()));
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon,
            "Error",
            "Failed to load model '" + modelName + "' on GPU.\n"
            "Check that the NVIDIA driver is loaded (/dev/nvidia* present, nvidia-smi works).\n\n"
            + juce::String(exception.what()));
        checkpointList.setSelectedId(0, juce::dontSendNotification);
        return;
    }

    // Send modelLoaded status to statusOutputProcessor
    if (statusOutputProcessor != nullptr) {
        statusOutputProcessor->modelLoaded();
    }

    modelConfigurationButton.setEnabled(true);

    // Update the OuputProcessor with the new instruments
    updateOutputProcessor();
}

void MainComponent::start() {
    session.startGeneration();
    if (session.isScriptedInputSelected() && session.scriptedInput.startOnGeneration.load()
        && session.scriptedInput.isLoaded())
        session.scriptedInput.play();
}

void MainComponent::stop() {
    if (session.isScriptedInputSelected() && session.scriptedInput.startOnGeneration.load())
        session.scriptedInput.stop();
    session.stopGeneration();
}

void MainComponent::selectScriptedInput() {
    const juce::String previous = session.selectedMidiInputIdentifier;
    if (previous == ScriptedInputPlayer::kScriptedInputIdentifier)
        return;
    session.selectedMidiInputIdentifier = ScriptedInputPlayer::kScriptedInputIdentifier;
    if (previous.isNotEmpty() && ! isMidiInputUsedByOtherRole(previous, 0))
        deviceManager.removeMidiInputDeviceCallback(previous, &session.midiInputProcess);
}

void MainComponent::setUpScriptedInputControls() {
    auto settings = session.presetStore.settings.getOrCreateChildWithName("scriptedInput", nullptr);
    auto &player = session.scriptedInput;
    player.loop.store(static_cast<bool>(settings.getProperty("loop", false)));
    player.startOnGeneration.store(static_cast<bool>(settings.getProperty("startOnGeneration", true)));

    for (auto *c: std::initializer_list<juce::Component *>{&scriptLoadButton, &scriptFileLabel, &scriptTrackList,
                                                           &scriptPlayButton, &scriptLoop, &scriptAutoStart,
                                                           &scriptStatusLabel})
        addChildComponent(c);
    scriptFileLabel.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
    scriptStatusLabel.setColour(juce::Label::textColourId, juce::Colours::lightgrey);
    scriptStatusLabel.setJustificationType(juce::Justification::centredRight);
    scriptLoop.setButtonText("Loop");
    scriptAutoStart.setButtonText("Play on Start");
    scriptAutoStart.setTooltip("Start the file from the top on Start Generation and stop it on Stop");
    scriptLoop.setToggleState(player.loop.load(), juce::dontSendNotification);
    scriptAutoStart.setToggleState(player.startOnGeneration.load(), juce::dontSendNotification);
    scriptLoop.onClick = [this] {
        session.scriptedInput.loop.store(scriptLoop.getToggleState());
        session.presetStore.settings.getOrCreateChildWithName("scriptedInput", nullptr)
            .setProperty("loop", scriptLoop.getToggleState(), nullptr);
    };
    scriptAutoStart.onClick = [this] {
        session.scriptedInput.startOnGeneration.store(scriptAutoStart.getToggleState());
        session.presetStore.settings.getOrCreateChildWithName("scriptedInput", nullptr)
            .setProperty("startOnGeneration", scriptAutoStart.getToggleState(), nullptr);
    };
    scriptLoadButton.onClick = [this] {
        scriptChooser = std::make_unique<juce::FileChooser>(
            "Choose a MIDI file to play as the piano input",
            session.scriptedInput.getFile().existsAsFile() ? session.scriptedInput.getFile()
                                                            : juce::File::getSpecialLocation(juce::File::userHomeDirectory),
            "*.mid;*.midi");
        scriptChooser->launchAsync(juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                                   [this](const juce::FileChooser &chooser) {
                                       const auto file = chooser.getResult();
                                       if (file.existsAsFile())
                                           loadScriptedFile(file, -1);
                                   });
    };
    scriptTrackList.onChange = [this] {
        const int id = scriptTrackList.getSelectedId();
        if (id <= 0)
            return;
        const int track = id == 1 ? -1 : id - 2;
        if (track != session.scriptedInput.getTrack()) {
            session.scriptedInput.setTrack(track);
            session.presetStore.settings.getOrCreateChildWithName("scriptedInput", nullptr)
                .setProperty("track", track, nullptr);
        }
        refreshScriptedInputControls();
    };
    scriptPlayButton.onClick = [this] {
        if (session.scriptedInput.isPlaying())
            session.scriptedInput.stop();
        else
            session.scriptedInput.play();
        refreshScriptedInputControls();
    };
    session.scriptedInput.onFinished = [this] { refreshScriptedInputControls(); };

    const juce::File saved(settings.getProperty("file", "").toString());
    if (saved.existsAsFile())
        loadScriptedFile(saved, static_cast<int>(settings.getProperty("track", -1)));

    scriptStatusTimer.fn = [this] {
        if (session.isScriptedInputSelected())
            refreshScriptedInputStatus();
        session.tick(); // preset expiry (20 s) and the silence restart (10 s), Dec 5 2026
    };
    scriptStatusTimer.startTimerHz(10);
    refreshScriptedInputControls();
}

void MainComponent::loadScriptedFile(const juce::File &file, int track) {
    const auto error = session.scriptedInput.load(file);
    if (error.isNotEmpty()) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Scripted input", error);
        refreshScriptedInputControls();
        return;
    }
    if (track >= 0)
        session.scriptedInput.setTrack(track);
    auto settings = session.presetStore.settings.getOrCreateChildWithName("scriptedInput", nullptr);
    settings.setProperty("file", file.getFullPathName(), nullptr);
    settings.setProperty("track", session.scriptedInput.getTrack(), nullptr);
    scriptTrackList.clear(juce::dontSendNotification);
    scriptTrackList.addItem("All tracks", 1);
    for (const auto &t: session.scriptedInput.getTracks())
        scriptTrackList.addItem("Track " + juce::String(t.index) + (t.name.isNotEmpty() ? ": " + t.name : juce::String())
                                    + " (" + juce::String(t.noteCount) + " notes)",
                                t.index + 2);
    scriptTrackList.setSelectedId(session.scriptedInput.getTrack() < 0 ? 1 : session.scriptedInput.getTrack() + 2,
                                  juce::dontSendNotification);
    refreshScriptedInputControls();
}

void MainComponent::refreshScriptedInputControls() {
    const bool selected = session.isScriptedInputSelected();
    for (auto *c: std::initializer_list<juce::Component *>{&scriptLoadButton, &scriptFileLabel, &scriptTrackList,
                                                           &scriptPlayButton, &scriptLoop, &scriptAutoStart,
                                                           &scriptStatusLabel})
        c->setVisible(selected);
    const bool loaded = session.scriptedInput.isLoaded();
    scriptLoadButton.setButtonText(loaded ? "Change MIDI file..." : "Load MIDI file...");
    scriptFileLabel.setText(loaded ? session.scriptedInput.getFile().getFileName() : "(no file)",
                            juce::dontSendNotification);
    scriptTrackList.setEnabled(loaded);
    scriptPlayButton.setEnabled(loaded);
    scriptPlayButton.setButtonText(session.scriptedInput.isPlaying() ? "Stop file" : "Play file");
    refreshScriptedInputStatus();
}

void MainComponent::refreshScriptedInputStatus() {
    auto &player = session.scriptedInput;
    const auto fmt = [](double s) {
        const int total = static_cast<int>(s);
        return juce::String(total / 60) + ":" + juce::String(total % 60).paddedLeft('0', 2);
    };
    const bool playing = player.isPlaying();
    scriptStatusLabel.setText(player.isLoaded() ? (playing ? fmt(player.getPositionSeconds()) : juce::String("0:00")) + " / "
                                                      + fmt(player.getLengthSeconds())
                                                : juce::String(),
                              juce::dontSendNotification);
    const auto text = playing ? "Stop file" : "Play file";
    if (scriptPlayButton.getButtonText() != text)
        scriptPlayButton.setButtonText(text);
}

void MainComponent::markPresetAsEdited() {
    savePresetButton.setEnabled(true);

    // Prefer changeItemText over setText: setText("…*") is not a list item, clears the
    // selection (id 0), and a pending ComboBox onChange can then call loadPresetFromName("").
    const int id = presetList.getSelectedId();
    if (id <= 1)
        return;

    const int index = presetList.getSelectedItemIndex();
    if (index < 0)
        return;

    auto text = presetList.getItemText(index);
    if (text.getLastCharacter() == '*')
        return;
    presetList.changeItemText(id, text + "*");
}


//==============================================================================
void MainComponent::paint(juce::Graphics &g) {
    // (Our component is opaque, so we must completely fill the background with a solid colour)
    g.fillAll(getLookAndFeel().findColour(juce::ResizableWindow::backgroundColourId));
}

void MainComponent::resized() {
    oscIpLabel.setVisible(enableOscConfig);
    oscIp.setVisible(enableOscConfig);
    oscPortLabel.setVisible(enableOscConfig);
    oscPort.setVisible(enableOscConfig);
    connectButton.setVisible(enableOscConfig);

    constexpr int gap = 8;
    constexpr int labelWidth = 180;
    auto area = getLocalBounds().withSizeKeepingCentre(juce::jmin(getWidth(), 600), getHeight())
                    .reduced(12, 8);
    const auto row = [&area] {
        return area.removeFromTop(28).reduced(0, 3);
    };
    const auto placeFieldLabel = [](juce::Label &label, juce::Rectangle<int> bounds) {
        label.setJustificationType(juce::Justification::centredRight);
        label.setBounds(bounds);
    };
    const auto field = [&row, &placeFieldLabel, labelWidth](juce::Label *label = nullptr) {
        auto line = row();
        const auto labelBounds = line.removeFromLeft(labelWidth);
        if (label != nullptr)
            placeFieldLabel(*label, labelBounds);
        return line;
    };
    const auto section = [&area](juce::Label &heading) {
        area.removeFromTop(18);
        heading.setBounds(area.removeFromTop(20));
    };

    presetSection.setBounds(area.removeFromTop(20));
    auto presetArea = field(&presetListLabel);
    savePresetButton.setBounds(presetArea.removeFromRight(68));
    presetArea.removeFromRight(12);
    rightPresetButton.setBounds(presetArea.removeFromRight(30));
    presetArea.removeFromRight(4);
    leftPresetButton.setBounds(presetArea.removeFromRight(30));
    presetList.setBounds(presetArea.withTrimmedRight(gap));

    section(configLabel);
    auto controller = field(&controllerLabel);
    controllerOscPort.setBounds(controller.removeFromLeft(60));
    controller.removeFromLeft(gap);
    controllerConnectButton.setBounds(controller.removeFromLeft(90));
    controller.removeFromLeft(12);
    autoConnect.setBounds(controller);

    auto mtc = field(&mtcClockLabel);
    mtcClock.setBounds(mtc.removeFromLeft(22));
    mtc.removeFromLeft(gap);
    mtcClockOffset.setBounds(mtc.removeFromRight(58));
    mtc.removeFromRight(4);
    placeFieldLabel(mtcClockOffsetLabel, mtc.removeFromRight(48));
    mtcClockList.setBounds(mtc.withTrimmedRight(gap));

    section(midiSection);
    auto midi = field(&midiInputListLabel);
    inputThru.setBounds(midi.removeFromRight(22));
    midi.removeFromRight(4);
    placeFieldLabel(inputThruLabel, midi.removeFromRight(70));
    midiInputList.setBounds(midi.withTrimmedRight(gap));

    if (session.isScriptedInputSelected()) {
        auto script = field();
        scriptLoadButton.setBounds(script.removeFromLeft(140));
        scriptPlayButton.setBounds(script.removeFromRight(82));
        scriptFileLabel.setBounds(script.reduced(6, 0));

        script = field();
        scriptLoop.setBounds(script.removeFromLeft(58));
        scriptAutoStart.setBounds(script.removeFromLeft(108));
        scriptStatusLabel.setBounds(script.removeFromRight(70));
        scriptTrackList.setBounds(script);
    }

    additionalMidiList.setBounds(field(&additionalMidiListLabel));
    pedalMidiList.setBounds(field(&pedalMidiListLabel));
    launchpadMidiList.setBounds(field(&launchpadMidiListLabel));
    keyboardLaunchpadToggle.setBounds(field());
    const int hintIndent = labelWidth + 22;
    const int hintWidth = area.getWidth() - hintIndent
                          - keyboardLaunchpadHint.getBorderSize().getLeftAndRight();
    const auto hintTextWidth = UiConstants::measureTextWidth(
        keyboardLaunchpadHint.getFont(), keyboardLaunchpadHint.getText());
    keyboardLaunchpadHint.setBounds(area.removeFromTop(hintTextWidth > hintWidth ? 28 : 18)
                                        .withTrimmedLeft(hintIndent));

    section(modelSection);
    reductionTypeList.setBounds(field(&reductionTypeListLabel));

    auto model = field(&checkpointListLabel);
    modelConfigurationButton.setBounds(model.removeFromRight(152));
    checkpointList.setBounds(model.withTrimmedRight(gap));
    orchestrationModelList.setBounds(field(&orchestrationModelListLabel));

    proportionBias.setBounds(field(&proportionBiasLabel).removeFromLeft(22));
    vocsepEnsemble.setBounds(field(&vocsepEnsembleLabel).removeFromLeft(22));
    pianoReductionBias.setBounds(field(&pianoReductionBiasLabel).removeFromLeft(22));
    logitTd.setBounds(field(&logitTdLabel).removeFromLeft(22));

    section(outputSection);
    auto outputRow = field(&outputListLabel);
    sweepButton.setBounds(outputRow.removeFromRight(juce::jmin(240, outputRow.getWidth() / 2)));
    outputRow.removeFromRight(gap);
    outputList.setBounds(outputRow);

    const auto oscRow = [&field, gap](juce::Label &label, auto &ip, juce::Label &separator,
                                     auto &port, auto &button) {
        auto bounds = field(&label);
        button.setBounds(bounds.removeFromRight(90));
        bounds.removeFromRight(gap);
        port.setBounds(bounds.removeFromRight(60));
        separator.setBounds(bounds.removeFromRight(18));
        ip.setBounds(bounds);
    };
    if (enableOscConfig)
        oscRow(oscIpLabel, oscIp, oscPortLabel, oscPort, connectButton);
    oscRow(bufferOutputOscIpLabel, bufferOutputOscIp, bufferOutputOscPortLabel,
           bufferOutputOscPort, bufferOutputConnectButton);
    oscRow(statusOutputOscIpLabel, statusOutputOscIp, statusOutputOscPortLabel,
           statusOutputOscPort, statusOutputConnectButton);
    visualizationBufferSizeEditor.setBounds(field(&visualizationBufferSizeLabel).removeFromLeft(70));

    section(generationLabel);
    generationStatusProgressBarLabel.setBounds(area.removeFromTop(20));
    if (generationStatusProgressBar != nullptr)
        generationStatusProgressBar->setBounds(area.removeFromTop(26).reduced(0, 3));

    auto transport = area.removeFromTop(32).reduced(0, 3);
    startButton.setBounds(transport.removeFromLeft(transport.getWidth() / 2).withTrimmedRight(gap / 2));
    stopButton.setBounds(transport.withTrimmedLeft(gap / 2));

    auto tools = row();
    openTransport.setBounds(tools.removeFromLeft(tools.getWidth() / 3).withTrimmedRight(gap / 2));
    openMetrics.setBounds(tools.removeFromLeft(tools.getWidth() / 2).reduced(gap / 2, 0));
    saveLastGenButton.setBounds(tools.withTrimmedLeft(gap / 2));
}

// The sound check: one note per tick, each channel from its lowest to its highest allowed pitch, a rest between
// channels. It plays through whatever output is selected (also while a run plays; its notes then mix in).
void MainComponent::startSweep() {
    if (session.outputProcessor == nullptr) {
        sweepButton.setButtonText("No output selected");
        return;
    }
    sweep = std::make_unique<ChannelSweep::Runner>();
    SessionLog::add("SWEEP", "channel sweep started");
    sweepTimer.startTimer(70); // ~55 s for all 16 channels
    sweepStep();
}

void MainComponent::stopSweep() {
    sweepTimer.stopTimer();
    if (sweep != nullptr && session.outputProcessor != nullptr) {
        const auto s = sweep->release();
        if (s.off)
            session.outputProcessor->send(NoteOffEvent{.instrument = s.offLocalId, .note = s.offPitch});
    }
    sweep.reset();
    sweepButton.setButtonText("Sweep channels");
}

void MainComponent::sweepStep() {
    if (sweep == nullptr)
        return;
    auto *out = session.outputProcessor.get();
    if (out == nullptr) { // the output was changed: its notes were cleared with it
        sweep.reset();
        sweepTimer.stopTimer();
        sweepButton.setButtonText("Sweep channels");
        return;
    }
    const auto s = sweep->next();
    if (s.off)
        out->send(NoteOffEvent{.instrument = s.offLocalId, .note = s.offPitch});
    if (s.on) {
        out->send(NoteOnEvent{.instrument = s.channel.localId, .note = s.pitch, .velocity = 90.0f / 127.0f});
        sweepButton.setButtonText("Stop sweep (ch " + juce::String(s.channel.channel) + " " + s.channel.name + " "
                                  + juce::MidiMessage::getMidiNoteName(s.pitch, true, true, 4) + ")");
    }
    if (sweep->done() && ! s.on) {
        SessionLog::add("SWEEP", "channel sweep finished");
        stopSweep();
    }
}

void MainComponent::updateOutputProcessor() {
    session.outputProcessor = nullptr;
    switch (outputList.getSelectedItemIndex()) {
        case 0: // OSC
            connectButton.setEnabled(true);
            enableOscConfig = true;
            break;
        case 1: // Virtual MIDI
            session.outputProcessor = std::make_unique<
                MidiOutputProcessor>(MidiOutputType::VIRTUAL, "virtual-orch Virtual MIDI Output");

            enableOscConfig = false;
            break;
        default: // Hardware MIDI
            session.outputProcessor = std::make_unique<MidiOutputProcessor>(
                MidiOutputType::HARDWARE,
                hardwareMidiOutputs[outputList.getSelectedItemIndex() - 2].identifier);

            enableOscConfig = false;
            break;
    }
    resized();
};

auto MainComponent::isMidiInputUsedByOtherRole(const juce::String &identifier, int exceptRole) const
    -> bool {
    const juce::String *roles[] = {&session.selectedMidiInputIdentifier,
                                   &session.selectedLaunchpadMidiIdentifier,
                                   &session.selectedPedalMidiInputIdentifier,
                                   &session.selectedAdditionalMidiInputIdentifier};
    for (int role = 0; role < 4; ++role)
        if (role != exceptRole && *roles[role] == identifier)
            return true;
    return false;
}

void MainComponent::clearPedalMidiInput() {
    const juce::String previous = session.selectedPedalMidiInputIdentifier;
    session.selectedPedalMidiInputIdentifier = {};
    if (previous.isNotEmpty() && ! isMidiInputUsedByOtherRole(previous, 2))
        deviceManager.removeMidiInputDeviceCallback(previous, &session.midiInputProcess);
    if (previous.isNotEmpty())
        session.midiInputProcess.pedalDeviceCleared();
}

void MainComponent::clearLaunchpadMidiInput() {
    const juce::String previous = session.selectedLaunchpadMidiIdentifier;
    session.selectedLaunchpadMidiIdentifier = {};
    if (previous.isNotEmpty() && ! isMidiInputUsedByOtherRole(previous, 1))
        deviceManager.removeMidiInputDeviceCallback(previous, &session.midiInputProcess);
    session.midiInputProcess.setLaunchpadMidiOutput(nullptr);
}

void MainComponent::clearAdditionalMidiInput() {
    const juce::String previous = session.selectedAdditionalMidiInputIdentifier;
    session.selectedAdditionalMidiInputIdentifier = {};
    if (previous.isNotEmpty() && ! isMidiInputUsedByOtherRole(previous, 3))
        deviceManager.removeMidiInputDeviceCallback(previous, &session.midiInputProcess);
}

void MainComponent::handleMidiDeviceListChange() {
    const auto devices = juce::MidiInput::getAvailableDevices();
    const auto now = MidiReconnect::identifiers(devices);

    juce::StringArray inUse{session.selectedMidiInputIdentifier, session.selectedLaunchpadMidiIdentifier,
                            session.selectedPedalMidiInputIdentifier,
                            session.selectedAdditionalMidiInputIdentifier};
    if (session.mtcClockActive)
        inUse.add(session.selectedMtcClockIdentifier);

    for (const auto &id: MidiReconnect::disappeared(presentMidiInputIds, now, inUse)) {
        const auto text = "input " + id + " disconnected; it is reopened when it comes back";
        SessionLog::add("MIDI_DEVICE", text);
        std::cerr << "[midi] " << text << std::endl;
    }

    for (const auto &id: MidiReconnect::reappeared(presentMidiInputIds, now, inUse)) {
        // The MidiInput opened before the drop is dead: close it and open the device again. The
        // callbacks are registered per identifier in deviceManager, so they stay attached.
        deviceManager.setMidiInputDeviceEnabled(id, false);
        deviceManager.setMidiInputDeviceEnabled(id, true);
        const bool reopened = deviceManager.isMidiInputDeviceEnabled(id);

        if (id == session.selectedLaunchpadMidiIdentifier)
            for (const auto &device: devices)
                if (device.identifier == id)
                    session.midiInputProcess.setLaunchpadMidiOutputForInputDevice(device);

        const auto text = "input " + id + (reopened ? " reconnected: reopened" : " reconnected but failed to reopen");
        SessionLog::add("MIDI_DEVICE", text);
        std::cerr << "[midi] " << text << std::endl;
    }

    presentMidiInputIds = now;
}

int MainComponent::populatePrimaryMidiInputs(const juce::String &selectedIdentifier) {
    midiInputList.clear(juce::dontSendNotification);
    int selection = 0;
    for (int i = 0; i < primaryMidiInputs.size(); ++i) {
        const auto &input = primaryMidiInputs.getReference(i);
        midiInputList.addItem(input.name, i + 1);
        if (input.identifier == selectedIdentifier)
            selection = i + 1;
    }
    const int scriptedId = primaryMidiInputs.size() + 1;
    midiInputList.addItem(ScriptedInputPlayer::kScriptedInputName, scriptedId);
    midiInputList.addSeparator();
    midiInputList.addItem("Refresh MIDI Inputs", scriptedId + 1);
    return selectedIdentifier == ScriptedInputPlayer::kScriptedInputIdentifier ? scriptedId : selection;
}

void MainComponent::setMidiInput(const juce::MidiDeviceInfo &newInput, int idx) {
    juce::String *selectedForRole = nullptr;
    if (idx == 0)
        selectedForRole = &session.selectedMidiInputIdentifier;
    else if (idx == 1)
        selectedForRole = &session.selectedLaunchpadMidiIdentifier;
    else if (idx == 2)
        selectedForRole = &session.selectedPedalMidiInputIdentifier;
    else if (idx == 3)
        selectedForRole = &session.selectedAdditionalMidiInputIdentifier;
    else
        return;

    const juce::String previous = *selectedForRole;
    if (previous == newInput.identifier)
        return;

    if (! deviceManager.isMidiInputDeviceEnabled(newInput.identifier))
        deviceManager.setMidiInputDeviceEnabled(newInput.identifier, true);

    // One callback per device, however many roles use it (two would deliver every message twice).
    if (! isMidiInputUsedByOtherRole(newInput.identifier, idx))
        deviceManager.addMidiInputDeviceCallback(newInput.identifier, &session.midiInputProcess);
    *selectedForRole = newInput.identifier;

    // Drop the previous device for this role unless another role still needs it.
    if (previous.isNotEmpty() && ! isMidiInputUsedByOtherRole(previous, idx))
        deviceManager.removeMidiInputDeviceCallback(previous, &session.midiInputProcess);

    if (idx == 1)
        session.midiInputProcess.setLaunchpadMidiOutputForInputDevice(newInput);
    else if (idx == 2)
        session.midiInputProcess.pedalDeviceSelected();
}

void MainComponent::updateMtcClock() {
    session.mtcClockActive = mtcClock.getToggleState();

    auto list = juce::MidiInput::getAvailableDevices();
    auto index = mtcClockList.getSelectedItemIndex();

    deviceManager.removeMidiInputDeviceCallback(list[lastMtcClockIndex].identifier, &session.midiInputProcess);

    lastMtcClockIndex = index;

    if (session.mtcClockActive) {
        auto newMtcClock = list[index];

        if (!deviceManager.isMidiInputDeviceEnabled(newMtcClock.identifier))
            deviceManager.setMidiInputDeviceEnabled(newMtcClock.identifier, true);

        deviceManager.addMidiInputDeviceCallback(newMtcClock.identifier, &session.midiInputProcess);

        session.selectedMtcClockIdentifier = newMtcClock.identifier;
        session.clock.setMtcOffset(mtcClockOffset.getText().getIntValue());
    }
}

void MainComponent::changeListenerCallback(ChangeBroadcaster *source) {
    juce::ignoreUnused(source);
    session.rebuildInputFilter();
    resized();
    markPresetAsEdited();
}

bool MainComponent::keyPressed(const KeyPress &key) {
    if (key.getKeyCode() == juce::KeyPress::leftKey) {
        moveToLeftPreset();
    } else if (key.getKeyCode() == juce::KeyPress::rightKey) {
        moveToRightPreset();
    }
}

