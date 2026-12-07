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
    timeLabel.setInterceptsMouseClicks(false, false);
    body.addAndMakeVisible(timeLabel);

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

    auto buttons = area.removeFromTop(UiConstants::workspaceGenerationButtonHeight);
    startButton.setBounds(buttons.removeFromLeft(UiConstants::workspaceGenerationButtonWidth));
    buttons.removeFromLeft(UiConstants::workspaceGenerationControlGap);
    stopButton.setBounds(buttons.removeFromLeft(UiConstants::workspaceGenerationButtonWidth));

    area.removeFromTop(UiConstants::workspaceGenerationControlGap);
    if (progressBar != nullptr)
        progressBar->setBounds(area.removeFromTop(UiConstants::workspaceGenerationProgressHeight));

    area.removeFromTop(UiConstants::workspaceGenerationControlGap);
    timeLabel.setBounds(area.removeFromTop(
        juce::roundToInt(static_cast<float>(UiConstants::workspaceGenerationClockHeight) * getTextScale())));
    area.removeFromTop(UiConstants::workspaceGenerationControlGap);
    melodyBiasToggle.setBounds(area.removeFromTop(24));
    melodyContToggle.setBounds(area.removeFromTop(24));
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
}
