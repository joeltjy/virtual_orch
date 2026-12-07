#include "VirtualOrch/widgets/ReductionTemperatureWidget.h"

#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/orchestration-models/IodPretrained.h"
#include "VirtualOrch/ui/UiConstants.h"

namespace {

constexpr double kTempMin = 0.05;
constexpr double kTempMax = 2.0;
constexpr double kTempStep = 0.05;

constexpr double kPropMin = 0.0;
constexpr double kPropMax = 1.0;
constexpr double kPropStep = 0.05;

auto configureTempSlider(juce::Slider &slider, juce::Label &label, const juce::String &name)
    -> void {
    label.setText(name, juce::dontSendNotification);
    label.setJustificationType(juce::Justification::centredLeft);
    label.setColour(juce::Label::textColourId, UiConstants::workspaceWidgetTitleTextColour);

    slider.setSliderStyle(juce::Slider::LinearHorizontal);
    slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 48, 20);
    slider.setRange(kTempMin, kTempMax, kTempStep);
    slider.setNumDecimalPlacesToDisplay(2);
}

auto configurePropSlider(juce::Slider &slider, juce::Label &label, const juce::String &name)
    -> void {
    label.setText(name, juce::dontSendNotification);
    label.setJustificationType(juce::Justification::centredLeft);
    label.setColour(juce::Label::textColourId, UiConstants::workspaceWidgetTitleTextColour);

    slider.setSliderStyle(juce::Slider::LinearHorizontal);
    slider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 48, 20);
    slider.setRange(kPropMin, kPropMax, kPropStep);
    slider.setNumDecimalPlacesToDisplay(2);
}

template <typename Dense>
auto applyTemps(Dense &dense, float onset, float duration, float note, float velocity) -> void {
    dense.setOnsetTemperature(onset);
    dense.setDurationTemperature(duration);
    dense.setNoteTemperature(note);
    dense.setVelocityTemperature(velocity);
}

} // namespace

ReductionTemperatureWidget::ReductionTemperatureWidget(AppSession &sessionIn)
    : WorkspaceWidget(UiConstants::workspaceReductionTemperatureTitle,
                      UiConstants::workspaceWidgetTypeReductionTemperature),
      session(sessionIn) {
    configureTempSlider(onsetSlider, onsetLabel, "Onset");
    configureTempSlider(durationSlider, durationLabel, "Duration");
    configureTempSlider(noteSlider, noteLabel, "Note");
    configureTempSlider(velocitySlider, velocityLabel, "Velocity");
    configurePropSlider(addPSlider, addPLabel, "Add P");
    configurePropSlider(removePSlider, removePLabel, "Remove P");
    configurePropSlider(melPhraseSlider, melPhraseLabel, "New phrase");
    melPhraseSlider.setTooltip("Hybrid v1.6, model 2: the model's p(melody) a melody note needs to start a new phrase "
                               "(no melody in the last 30 cs). 0 = off; 1 = almost never.");
    configurePropSlider(chordGainSlider, chordGainLabel, "Chord x");
    chordGainSlider.setRange(0.0, 2.0, 0.05);
    chordGainSlider.setTooltip("Hybrid v1.6, both models: a chord / accompaniment note plays at p + (v - p) x this, never above p (p the piano's "
                               "median velocity, v the model's). Above 1: softer chords go further down (default 1.5). "
                               "Only what is played.");
    configurePropSlider(melBoostSlider, melBoostLabel, "Melody x");
    melBoostSlider.setRange(0.0, 3.0, 0.05);
    melBoostSlider.setTooltip("Hybrid v1.6, both models: a melody note plays at p + (v - p) x this, never below p, at most 120 (default 1.5). "
                              "Only what is played.");

    auto &host = getContentComponent();
    for (juce::Component *c: {static_cast<juce::Component *>(&onsetLabel),
                              static_cast<juce::Component *>(&durationLabel),
                              static_cast<juce::Component *>(&noteLabel),
                              static_cast<juce::Component *>(&velocityLabel),
                              static_cast<juce::Component *>(&onsetSlider),
                              static_cast<juce::Component *>(&durationSlider),
                              static_cast<juce::Component *>(&noteSlider),
                              static_cast<juce::Component *>(&velocitySlider),
                              static_cast<juce::Component *>(&addPLabel),
                              static_cast<juce::Component *>(&removePLabel),
                              static_cast<juce::Component *>(&addPSlider),
                              static_cast<juce::Component *>(&removePSlider),
                              static_cast<juce::Component *>(&melPhraseLabel),
                              static_cast<juce::Component *>(&melPhraseSlider),
                              static_cast<juce::Component *>(&chordGainLabel),
                              static_cast<juce::Component *>(&chordGainSlider),
                              static_cast<juce::Component *>(&melBoostLabel),
                              static_cast<juce::Component *>(&melBoostSlider)}) {
        host.addAndMakeVisible(c);
    }

    syncSlidersFromSession();
    syncEnsembleFromSettings();

    auto pushTemps = [this] {
        const auto onset = static_cast<float>(onsetSlider.getValue());
        const auto duration = static_cast<float>(durationSlider.getValue());
        const auto note = static_cast<float>(noteSlider.getValue());
        const auto velocity = static_cast<float>(velocitySlider.getValue());
        // W2/W3 and the Hybrid keep their own temperatures (onset 1.0 by default): set only
        // while active, and the others are left alone then.
        if (session.musicModelArch == MusicModelArch::DenseAnticipatedWait) {
            applyTemps(session.reductionTransformerWait, onset, duration, note, velocity);
            return;
        }
        if (session.musicModelArch == MusicModelArch::DenseHybrid) {
            applyTemps(session.reductionTransformerHybrid, onset, duration, note, velocity);
            return;
        }
        applyTemps(session.reductionTransformerV1, onset, duration, note, velocity);
        applyTemps(session.reductionTransformerV2, onset, duration, note, velocity);
        applyTemps(session.reductionTransformerPianoReduction, onset, duration, note, velocity);
        applyTemps(session.reductionTransformerAnticipated, onset, duration, note, velocity);
        applyTemps(session.reductionTransformerMelodyFirst, onset, duration, note, velocity);
    };
    onsetSlider.onValueChange = pushTemps;
    durationSlider.onValueChange = pushTemps;
    noteSlider.onValueChange = pushTemps;
    velocitySlider.onValueChange = pushTemps;

    // The on/off switch is global (MainComponent, next to the orchestration model list); these
    // two proportions are shared by every orchestration model.
    auto persistAndPushEnsemble = [this] {
        auto settings = session.getVocsepEnsembleSettings();
        settings.addP = static_cast<float>(addPSlider.getValue());
        settings.removeP = static_cast<float>(removePSlider.getValue());
        session.setVocsepEnsembleSettings(settings);
    };
    addPSlider.onValueChange = persistAndPushEnsemble;
    removePSlider.onValueChange = persistAndPushEnsemble;

    melPhraseSlider.setValue(session.reductionTransformerHybridV16.getModel2MelPhrase(), juce::dontSendNotification);
    melPhraseSlider.onValueChange = [this] {
        session.reductionTransformerHybridV16.setModel2MelPhrase(static_cast<float>(melPhraseSlider.getValue()));
    };
    chordGainSlider.setValue(session.reductionTransformerHybridV16.getModel2ChordRel(), juce::dontSendNotification);
    chordGainSlider.onValueChange = [this] {
        session.reductionTransformerHybridV16.setModel2ChordRel(static_cast<float>(chordGainSlider.getValue()));
    };
    melBoostSlider.setValue(session.reductionTransformerHybridV16.getModel2MelodyRel(), juce::dontSendNotification);
    melBoostSlider.onValueChange = [this] {
        session.reductionTransformerHybridV16.setModel2MelodyRel(static_cast<float>(melBoostSlider.getValue()));
    };
}

auto ReductionTemperatureWidget::syncEnsembleFromSettings() -> void {
    const auto settings = session.getVocsepEnsembleSettings();
    addPSlider.setValue(static_cast<double>(settings.addP), juce::dontSendNotification);
    removePSlider.setValue(static_cast<double>(settings.removeP), juce::dontSendNotification);
}

auto ReductionTemperatureWidget::syncSlidersFromSession() -> void {
    // Prefer the active dense backend; fall back to V1 defaults.
    auto syncFrom = [this](auto &dense) {
        onsetSlider.setValue(dense.getOnsetTemperature(), juce::dontSendNotification);
        durationSlider.setValue(dense.getDurationTemperature(), juce::dontSendNotification);
        noteSlider.setValue(dense.getNoteTemperature(), juce::dontSendNotification);
        velocitySlider.setValue(dense.getVelocityTemperature(), juce::dontSendNotification);
    };
    if (session.musicModelArch == MusicModelArch::DenseMelodyFirst) {
        syncFrom(session.reductionTransformerMelodyFirst);
        return;
    }
    if (session.musicModelArch == MusicModelArch::DenseAnticipatedPiano) {
        syncFrom(session.reductionTransformerAnticipated);
        return;
    }
    if (session.musicModelArch == MusicModelArch::DenseAnticipatedWait) {
        syncFrom(session.reductionTransformerWait);
        return;
    }
    if (session.musicModelArch == MusicModelArch::DenseHybrid) {
        syncFrom(session.reductionTransformerHybrid);
        return;
    }
    if (session.musicModelArch == MusicModelArch::DensePianoReduction) {
        syncFrom(session.reductionTransformerPianoReduction);
        return;
    }
    if (session.musicModelArch == MusicModelArch::DenseV2) {
        syncFrom(session.reductionTransformerV2);
        return;
    }
    syncFrom(session.reductionTransformerV1);
}

auto ReductionTemperatureWidget::resized() -> void {
    WorkspaceWidget::resized();
    auto area = getContentComponent().getLocalBounds().reduced(
        UiConstants::workspaceModeContentPadding);

    constexpr int rowCount = 6;
    const int gap = UiConstants::workspaceModeRowGap;
    const int rowH = juce::jlimit(0, UiConstants::workspaceModeRowHeight,
                                 (area.getHeight() - gap * (rowCount - 1)) / rowCount);
    const int labelW = 72;

    auto placeRow = [&](juce::Label &label, juce::Slider &slider) {
        auto row = area.removeFromTop(rowH);
        label.setBounds(row.removeFromLeft(labelW));
        slider.setBounds(row);
        area.removeFromTop(gap);
    };

    placeRow(onsetLabel, onsetSlider);
    placeRow(durationLabel, durationSlider);
    placeRow(noteLabel, noteSlider);
    placeRow(velocityLabel, velocitySlider);

    placeRow(addPLabel, addPSlider);
    placeRow(removePLabel, removePSlider);
    placeRow(melPhraseLabel, melPhraseSlider);
    placeRow(chordGainLabel, chordGainSlider);
    placeRow(melBoostLabel, melBoostSlider);
}
