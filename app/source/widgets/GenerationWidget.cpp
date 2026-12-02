#include "VirtualOrch/widgets/GenerationWidget.h"

#include "VirtualOrch/AppSession.h"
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
                                        (area.getHeight() - gap) / 2);
    auto top = area.removeFromTop(rowHeight);
    area.removeFromTop(gap);
    auto bottom = area.removeFromTop(rowHeight);

    const int buttonWidth = juce::jmin(72, juce::jmax(0, (top.getWidth() - 2 * gap) / 4));
    startButton.setBounds(top.removeFromLeft(buttonWidth));
    top.removeFromLeft(gap);
    stopButton.setBounds(top.removeFromLeft(buttonWidth));
    top.removeFromLeft(gap);
    timeLabel.setBounds(top);

    playLateNotes.setBounds(bottom.removeFromLeft(juce::jmin(104, bottom.getWidth() * 2 / 3)));
    bottom.removeFromLeft(gap);
    progressBar->setBounds(bottom.withSizeKeepingCentre(bottom.getWidth(), juce::jmin(12, rowHeight)));
}

auto GenerationWidget::textScaleChanged() -> void {
    timeLabel.setFont(juce::Font(UiConstants::workspaceGenerationClockFontHeight * getTextScale(),
                                 getTextScale() > 1.0f ? juce::Font::bold : juce::Font::plain));
}

auto GenerationWidget::timerCallback() -> void {
    updateTimeDisplay();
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
