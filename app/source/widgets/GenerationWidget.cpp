#include "VirtualOrch/widgets/GenerationWidget.h"

#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/UserSettings.h"
#include "VirtualOrch/ui/UiConstants.h"

GenerationWidget::GenerationWidget(AppSession &sessionIn)
    : WorkspaceWidget(UiConstants::workspaceGenerationWidgetTitle,
                      UiConstants::workspaceWidgetTypeGeneration),
      session(sessionIn) {
    auto &body = getContentComponent();

    startButton.onClick = [this] { session.startGeneration(); };
    stopButton.onClick = [this] { session.stopGeneration(); };
    body.addAndMakeVisible(startButton);
    body.addAndMakeVisible(stopButton);

    progressBar = std::make_unique<juce::ProgressBar>(session.outputPlayback.progress);
    progressBar->setLookAndFeel(&progressBarLookAndFeel);
    progressBar->setPercentageDisplay(false);
    body.addAndMakeVisible(*progressBar);

    timeLabel.setJustificationType(juce::Justification::centredLeft);
    timeLabel.setColour(juce::Label::textColourId, UiConstants::workspaceTransportTimeColour);
    timeLabel.setFont(juce::Font(UiConstants::workspaceGenerationClockFontHeight));
    timeLabel.setMinimumHorizontalScale(0.65f);
    timeLabel.setInterceptsMouseClicks(false, false);
    body.addAndMakeVisible(timeLabel);

    playLateNotes.setTooltip("Play notes that arrive after their scheduled end for their original duration.");
    playLateNotes.setToggleState(session.outputPlayback.playLateNotes.load(), juce::dontSendNotification);
    playLateNotes.onClick = [this] {
        session.outputPlayback.playLateNotes.store(playLateNotes.getToggleState());
    };
    body.addAndMakeVisible(playLateNotes);

    // hybrid v1.6: the melody-only pitch bias (Joel, Dec 6 2026), a saved setting
    melodyBiasToggle.setTooltip("Hybrid v1.6, both models: a mild pitch / interval bias on the melody notes only, which "
                                "grows on long scales and arpeggios (base tau in the preset: melodyPitchTau)");
    melodyBiasToggle.setToggleState(UserSettings::melodyPitchBias(), juce::dontSendNotification);
    melodyBiasToggle.onClick = [this] {
        UserSettings::setMelodyPitchBias(melodyBiasToggle.getToggleState());
        session.saveUserSettings();
    };
    body.addAndMakeVisible(melodyBiasToggle);

    // hybrid v1.6 model 2: R106 phrase continuation (Joel, Dec 7 2026), a saved setting
    melodyContToggle.setTooltip("Hybrid v1.6, model 2: when a melody note ends, offer the next one right at its end, kept "
                                "if p(melody) >= the preset's model2MelCont (0.5)");
    melodyContToggle.setToggleState(UserSettings::melodyContinuation(), juce::dontSendNotification);
    melodyContToggle.onClick = [this] {
        UserSettings::setMelodyContinuation(melodyContToggle.getToggleState());
        session.saveUserSettings();
    };
    body.addAndMakeVisible(melodyContToggle);

    updateTimeDisplay();
    startTimer(UiConstants::workspaceGenerationClockTimerIntervalMs);
}

GenerationWidget::~GenerationWidget() {
    stopTimer();
    if (progressBar != nullptr)
        progressBar->setLookAndFeel(nullptr);
}

auto GenerationWidget::resized() -> void {
    WorkspaceWidget::resized();

    auto area = getContentComponent().getLocalBounds().reduced(
        UiConstants::workspaceGenerationContentPadding);

    constexpr int gap = UiConstants::workspaceGenerationControlGap;
    const int rowHeight = juce::jlimit(0, UiConstants::workspaceGenerationButtonHeight,
                                        (area.getHeight() - 2 * gap) / 3);
    auto top = area.removeFromTop(rowHeight);
    area.removeFromTop(gap);
    auto bottom = area.removeFromTop(rowHeight);
    area.removeFromTop(gap);
    auto melody = area.removeFromTop(rowHeight);

    const int buttonWidth = juce::jmin(72, juce::jmax(0, (top.getWidth() - 2 * gap) / 4));
    startButton.setBounds(top.removeFromLeft(buttonWidth));
    top.removeFromLeft(gap);
    stopButton.setBounds(top.removeFromLeft(buttonWidth));
    top.removeFromLeft(gap);
    timeLabel.setBounds(top);

    playLateNotes.setBounds(bottom.removeFromLeft(juce::jmin(104, bottom.getWidth() * 2 / 3)));
    bottom.removeFromLeft(gap);
    progressBar->setBounds(bottom.withSizeKeepingCentre(bottom.getWidth(), juce::jmin(12, rowHeight)));

    // hybrid v1.6's melody toggles, side by side in a third row
    melodyBiasToggle.setBounds(melody.removeFromLeft(melody.getWidth() / 2));
    melodyContToggle.setBounds(melody);
}

auto GenerationWidget::textScaleChanged() -> void {
    timeLabel.setFont(juce::Font(UiConstants::workspaceGenerationClockFontHeight * getTextScale(),
                                 getTextScale() > 1.0f ? juce::Font::bold : juce::Font::plain));
}

auto GenerationWidget::timerCallback() -> void {
    updateTimeDisplay();
    if (melodyBiasToggle.getToggleState() != UserSettings::melodyPitchBias())
        melodyBiasToggle.setToggleState(UserSettings::melodyPitchBias(), juce::dontSendNotification);
    if (melodyContToggle.getToggleState() != UserSettings::melodyContinuation())
        melodyContToggle.setToggleState(UserSettings::melodyContinuation(), juce::dontSendNotification);
}

auto GenerationWidget::updateTimeDisplay() -> void {
    auto time = static_cast<int>(session.clock.getTime());
    const auto hours = juce::String(time / (100 * 60 * 60)).paddedLeft('0', 2);
    time %= (100 * 60 * 60);
    const auto minutes = juce::String(time / (100 * 60)).paddedLeft('0', 2);
    time %= (100 * 60);
    const auto seconds = juce::String(time / 100).paddedLeft('0', 2);
    time %= 100;
    const juce::String timeStr =
        hours + ":" + minutes + ":" + seconds + "." + juce::String(time).paddedLeft('0', 2);
    timeLabel.setText(timeStr, juce::dontSendNotification);
    playLateNotes.setToggleState(session.outputPlayback.playLateNotes.load(), juce::dontSendNotification);
}
