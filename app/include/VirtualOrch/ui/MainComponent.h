#pragma once

#include "VirtualOrch/ChannelSweep.h"
#include <JuceHeader.h>

#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/ui/ScrollableWindow.h"
#include "VirtualOrch/ui/PresetSaveDialog.h"
#include "VirtualOrch/ui/ModelConfigurationComponent.h"
#include "VirtualOrch/ui/TransportComponent.h"
#include "VirtualOrch/ui/MetricsComponent.h"
#include "VirtualOrch/OSCStatusOutputProcessor.h"
#include "VirtualOrch/OSCController.h"
#include "VirtualOrch/ui/CustomProgressBarLookAndFeel.h"

//==============================================================================
/*
    Settings page UI. Engines live in AppSession (owned by AppRootComponent).
*/
class MainComponent : public ParentComponent {
public:
    //==============================================================================
    explicit MainComponent(AppSession &session);

    ~MainComponent() override;

    //==============================================================================
    void paint(juce::Graphics &) override;

    void resized() override;

    void markPresetAsEdited();

    void changeListenerCallback(ChangeBroadcaster *source) override;

private:
    AppSession &session;

    void loadPresetFromName(const juce::String &presetName);

    void moveToLeftPreset();

    void moveToRightPreset();

    void clearModel();

    void updateModel(bool loadDefaultPreset);

    auto refreshCheckpointList() -> void;

    /** Select V1→36500 / V2→amt_causal / AMT first item when present. Returns true if selected. */
    [[nodiscard]] auto selectPreferredCheckpointForCurrentReduction() -> bool;

    [[nodiscard]] auto selectedReductionIsDense() const -> bool;

    [[nodiscard]] auto selectedCheckpointName() const -> juce::String;

    void start();

    void stop();

    juce::Array<juce::MidiDeviceInfo> midiInputs, primaryMidiInputs, hardwareMidiOutputs;

    void updateOutputProcessor();

    /** Enable/disable the global vocsep-ensemble switch for the current model + vocsep state. */
    void refreshVocsepEnsembleToggle();

    /**
     * Starts listening to a MIDI input device, enabling it if necessary.
     * idx: 0 = play keyboard, 1 = Launchpad, 2 = pedal keyboard (CC64 pause),
     * 3 = additional piano (played like the play keyboard).
     */
    void setMidiInput(const juce::MidiDeviceInfo &input, int idx);
    int populatePrimaryMidiInputs(const juce::String &selectedIdentifier);

    /** Clear Pedal MIDI device; CC64 pause then comes from the pianos. */
    void clearPedalMidiInput();

    /** Clear the Additional MIDI piano. */
    void clearAdditionalMidiInput();

    /** Clear the Launchpad device and close its LED output. */
    void clearLaunchpadMidiInput();

    /** True when a device role other than `exceptRole` (setMidiInput idx) uses `identifier`. */
    [[nodiscard]] auto isMidiInputUsedByOtherRole(const juce::String &identifier, int exceptRole) const
        -> bool;

    juce::AudioDeviceManager deviceManager;

    /**
     * Device-list change (message thread): reopen every input the app uses that came back after
     * dropping off USB (MidiReconnect), and log drops and returns to the session log.
     */
    void handleMidiDeviceListChange();
    /** Input identifiers present at the last device-list check. */
    juce::StringArray presentMidiInputIds;
    /** Declared after deviceManager so it is destroyed (and stops calling back) first. */
    juce::MidiDeviceListConnection midiDeviceListConnection;
    juce::ComboBox presetList, mtcClockList, midiInputList, additionalMidiList, pedalMidiList,
            launchpadMidiList,
            reductionTypeList, checkpointList, orchestrationModelList, outputList;
    juce::TextButton leftPresetButton{"<"}, rightPresetButton{">"}, savePresetButton{"SAVE"};
    juce::ToggleButton autoConnect, mtcClock, inputThru, proportionBias, pianoReductionBias,
            vocsepEnsemble, logitTd;
    juce::Label presetSection, midiSection, modelSection, outputSection;
    juce::Label presetListLabel, configLabel, mtcClockLabel, mtcClockOffsetLabel, controllerLabel,
            midiInputListLabel, additionalMidiListLabel, pedalMidiListLabel, launchpadMidiListLabel,
            reductionTypeListLabel,
            checkpointListLabel, orchestrationModelListLabel, inputThruLabel, proportionBiasLabel, vocsepEnsembleLabel,
            pianoReductionBiasLabel, logitTdLabel, outputListLabel, oscIpLabel, oscPortLabel,
            bufferOutputOscIpLabel, bufferOutputOscPortLabel, statusOutputOscIpLabel,
            statusOutputOscPortLabel, generationLabel, visualizationBufferSizeLabel;

    juce::TextEditor controllerOscPort, mtcClockOffset, visualizationBufferSizeEditor;
    juce::TextButton controllerConnectButton{"Connect"};

    juce::Component::SafePointer<PresetSaveDialog> presetSaveDialog;

    juce::TextButton modelConfigurationButton{"Model Configuration"};

    /* Sound check: every output channel, lowest to highest allowed pitch (ChannelSweep). */
    juce::TextButton sweepButton{"Sweep channels"};
    std::unique_ptr<ChannelSweep::Runner> sweep;
    void startSweep();
    void stopSweep();
    void sweepStep();

    bool enableOscConfig = false;
    juce::TextEditor oscIp, oscPort;
    juce::TextButton connectButton{"Connect"};

    juce::TextEditor bufferOutputOscIp, bufferOutputOscPort;
    juce::TextButton bufferOutputConnectButton{"Connect"};

    juce::TextEditor statusOutputOscIp, statusOutputOscPort;
    juce::TextButton statusOutputConnectButton{"Connect"};

    std::unique_ptr<OSCStatusOutputProcessor> statusOutputProcessor;

    int lastInputIndex = 0;
    bool isAddingFromMidiInput = false;

    std::unique_ptr<OSCController> controller;

    // FOR DEBUG ONLY
    std::unique_ptr<juce::MidiInput> virtualMidiInput;

    double finalTime = 10000; // 100 seconds // TODO Set this from somewhere else.

    int lastMtcClockIndex = 0;

    juce::TextButton startButton{"Start Generation"}, stopButton{"Stop"}, saveLastGenButton{"Save Last Generation"};

    std::unique_ptr<juce::ProgressBar> generationStatusProgressBar;
    CustomProgressBarLookAndFeel progressBarLookAndFeel;

    juce::Label generationStatusProgressBarLabel;

    juce::TextButton openTransport{"Open Transport"},
            openMetrics{"Open Metrics"};

    juce::Component::SafePointer<ScrollableWindow> modelConfigurationWindow;
    juce::Component::SafePointer<TransportComponent> transportWindow;
    juce::Component::SafePointer<MetricsComponent> metricsWindow;

    void updateMtcClock();

    /* Scripted input (MIDI file as the play keyboard) and keyboard-as-Launchpad controls. */
    void selectScriptedInput();
    void setUpScriptedInputControls();
    void loadScriptedFile(const juce::File &file, int track);
    void refreshScriptedInputControls();
    void refreshScriptedInputStatus();

    juce::TextButton scriptLoadButton{"Load MIDI file..."}, scriptPlayButton{"Play file"};
    juce::Label scriptFileLabel, scriptStatusLabel, keyboardLaunchpadHint;
    juce::ComboBox scriptTrackList;
    juce::ToggleButton scriptLoop, scriptAutoStart, keyboardLaunchpadToggle;
    std::unique_ptr<juce::FileChooser> scriptChooser;
    struct LambdaTimer : juce::Timer {
        std::function<void()> fn;
        void timerCallback() override {
            if (fn)
                fn();
        }
    } scriptStatusTimer;
    LambdaTimer sweepTimer;

    bool keyPressed(const KeyPress &key) override;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MainComponent)
};
