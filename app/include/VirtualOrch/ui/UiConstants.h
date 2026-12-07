#pragma once

#include <JuceHeader.h>

/**
 * Layout and color constants.
 */
namespace UiConstants {

// App root: tabs.
inline const juce::Colour appRootTabColour{juce::Colours::darkgrey};
inline constexpr int appRootSettingsContentWidth = 700;
inline constexpr int appRootSettingsContentHeight = 800;
inline constexpr const char *workspaceViewsComboPlaceholder = "Views";
inline constexpr const char *workspaceDefaultViewName = "Default";
inline constexpr const char *workspaceWidgetTypeStub = "stub";
inline constexpr const char *workspaceWidgetTypePrompt = "prompt";
inline constexpr const char *workspaceWidgetTypeGeneration = "generation";
inline constexpr const char *workspaceWidgetTypeTransport = "transport";
inline constexpr const char *workspaceWidgetTypeTokenPianoRoll = "tokenPianoRoll";
inline constexpr const char *workspaceWidgetTypeConditioningPianoRoll = "conditioningPianoRoll";
inline constexpr const char *workspaceWidgetTypeOrchestrationMidiPianoRoll = "orchestrationMidiPianoRoll";
inline constexpr const char *workspaceWidgetTypeOrchestrationConditioningPianoRoll =
    "orchestrationConditioningPianoRoll";
inline constexpr const char *workspaceWidgetTypeOrchestrationReductionPianoRoll =
    "orchestrationReductionPianoRoll";
inline constexpr const char *workspaceWidgetTypeActiveInstruments = "activeInstruments";
inline constexpr const char *workspaceWidgetTypeOrchestrationOutputVisualizer =
    "orchestrationOutputVisualizer";
inline constexpr const char *workspaceWidgetTypePlaybackOutput = "playbackOutput";
inline constexpr const char *workspaceWidgetTypeReductionTransformerOutput =
    "reductionTransformerOutput";
inline constexpr const char *workspaceWidgetTypeVocsepOutput = "vocsepOutput";
inline constexpr const char *workspaceWidgetTypeMode = "mode";
inline constexpr const char *workspaceWidgetTypeInstrumentLogits = "instrumentLogits";
inline constexpr const char *workspaceWidgetTypeDurationLogits = "durationLogits";
inline constexpr const char *workspaceWidgetTypeReductionTemperature = "reductionTemperature";
inline constexpr const char *workspaceWidgetTypeReductionTau = "reductionTau";
inline constexpr const char *workspaceWidgetTypeOctaveDelta = "octaveDelta";
inline constexpr const char *workspaceWidgetTypeReductionModelInput = "reductionModelInput";
inline constexpr const char *workspaceWidgetTypeInstrumentActiveLight = "instrumentActiveLight";
inline constexpr const char *workspaceWidgetTypeInstrumentGroupActivity = "instrumentGroupActivity";
inline constexpr const char *workspaceWidgetTypeTdViewer = "tdViewer";
inline constexpr const char *workspaceWidgetTypeOnsetGaps = "onsetGaps";
inline constexpr const char *workspaceWidgetTypeModelDelay = "modelDelay";
inline constexpr const char *workspaceWidgetTypeActiveModel = "activeModel";
inline constexpr const char *workspaceWidgetTypeScore = "score";
inline constexpr const char *workspaceWidgetTypeTdControl = "tdControl";
inline constexpr const char *workspaceWidgetTypeWaitVisualizer = "waitVisualizer";
inline constexpr const char *workspaceWidgetTypeUserSelection = "userSelection";
inline constexpr const char *workspaceInstrumentActiveLightTitle = "Orchestra";
inline constexpr const char *workspaceInstrumentGroupActivityTitle = "Section Activity";
inline constexpr const char *workspaceTdViewerTitle = "Temporal Density";
inline constexpr const char *workspaceOnsetGapsTitle = "Onset Gaps";
inline constexpr const char *workspaceModelDelayTitle = "Model Delay";
inline constexpr const char *workspaceActiveModelTitle = "Active Model";
inline constexpr const char *workspaceScoreTitle = "Score";
inline constexpr const char *workspaceTdControlTitle = "TD Control";
inline constexpr const char *workspaceWaitVisualizerTitle = "WAIT Visualizer";
inline constexpr const char *workspaceUserSelectionTitle = "Launchpad Actions";
inline constexpr const char *workspaceWidgetTypeLogitAdjustments = "logitAdjustments";
inline constexpr const char *workspaceWidgetTypeSettings = "settings";
inline constexpr const char *workspacePromptWidgetTitle = "Prompt";
inline constexpr const char *workspaceGenerationWidgetTitle = "Generation";
inline constexpr const char *workspaceTransportWidgetTitle = "Transport";
inline constexpr const char *workspaceModeWidgetTitle = "Mode";
inline constexpr const char *workspaceInstrumentLogitsTitle = "Instrument Logits";
inline constexpr const char *workspaceDurationLogitsTitle = "Duration Logits";
inline constexpr const char *workspaceReductionTemperatureTitle = "Reduction Temperature";
inline constexpr const char *workspaceReductionTauTitle = "Reduction Tau";
inline constexpr const char *workspaceOctaveDeltaTitle = "Octave Delta";
inline constexpr const char *workspaceLogitAdjustmentsTitle = "Logit Adjustments";
inline constexpr const char *workspaceSettingsTitle = "Settings";
inline constexpr const char *workspaceReductionModelInputTitle = "RT Model Input";
inline constexpr const char *workspaceModeEditButtonText = "Step-in";
inline constexpr const char *workspaceModeJamButtonText = "Jam";
inline constexpr const char *workspaceModeAccompanimentButtonText = "Accomp";
inline constexpr const char *workspaceModePlaybackOtButtonText = "Out: OT";
inline constexpr const char *workspaceModePlaybackRtButtonText = "Out: RT";
inline constexpr const char *workspaceModePlaybackRtTooltip =
    "Reduction monitor (ch 16). Keyboard thru is unchanged.";
inline constexpr const char *workspaceModeEditStatusText = "User input is orchestrated";
inline constexpr const char *workspaceModeJamStatusText = "Only model input is orchestrated";
inline constexpr const char *workspaceModeAccompanimentStatusText =
    "Jam with max polyphony; input keeps the queue";
inline constexpr int workspaceModePlaybackButtonWidth = 80;
inline constexpr const char *workspaceModeReductionLabel = "Reduction";
inline constexpr const char *workspaceModeOrchestrationLabel = "Orchestration";
inline constexpr const char *workspaceModeVocsepLabel = "Vocsep";
inline constexpr const char *workspaceModeRunningText = "Running";
inline constexpr const char *workspaceModePausedText = "Paused";
inline constexpr const char *workspaceModeLoopMsSuffix = " ms";
inline constexpr const char *workspaceModeMaxPrefix = "  max:";
inline constexpr const char *workspaceModeAlertTooltip = "Click to dismiss";
inline const juce::Colour workspaceModeAlertColour{0xffc0392b};
inline constexpr int workspaceModeContentPadding = 8;
inline constexpr int workspaceModeRowHeight = 32;
inline constexpr int workspaceModeRowGap = 8;
inline constexpr int workspaceModeAlertHeight = 44;
inline constexpr float workspaceModeUiFontHeight = 16.0f;
inline constexpr float workspaceModeProfileFontHeight = 15.0f;
inline constexpr int workspaceModeButtonWidth = 72;
inline constexpr int workspaceModeStatusButtonWidth = 90;
inline constexpr int workspaceModeLabelWidth = 110;
inline constexpr int workspaceModeTimerIntervalMs = 100;
inline constexpr const char *workspaceTokenPianoRollTitle = "Token Input";
inline constexpr const char *workspaceConditioningPianoRollTitle = "Conditioning Input";
inline constexpr const char *workspaceOrchestrationMidiPianoRollTitle = "OT Midi Input";
inline constexpr const char *workspaceOrchestrationConditioningPianoRollTitle = "OT Conditioning";
inline constexpr const char *workspaceOrchestrationReductionPianoRollTitle = "OT Reduction";
inline constexpr const char *workspaceActiveInstrumentsTitle = "Active Instruments";
inline constexpr const char *workspaceActiveInstrumentsRestartLabel = "Restart";
inline constexpr const char *workspaceActiveInstrumentsRegisterLowLabel = "Low";
inline constexpr const char *workspaceActiveInstrumentsRegisterMediumLabel = "Mid";
inline constexpr const char *workspaceActiveInstrumentsRegisterHighLabel = "High";
inline constexpr const char *workspaceActiveInstrumentsAutoRegisterLabel = "AUTO Reg";
inline constexpr const char *workspaceActiveInstrumentsRtPauseLabel = "RT Pause";
inline constexpr const char *workspaceActiveInstrumentsOtPauseLabel = "OT Pause";
inline constexpr const char *workspaceActiveInstrumentsInputBlockLabel = "Block In";
inline constexpr const char *workspaceActiveInstrumentsEditLabel = "Step-in";
inline constexpr const char *workspaceActiveInstrumentsJamLabel = "Jam";
inline constexpr const char *workspaceActiveInstrumentsTdPrefix = "TD ";
inline constexpr const char *workspaceActiveInstrumentsAutoTdLabel = "AUTO";
inline constexpr const char *workspaceActiveInstrumentsFlushLabel = "Flush";
inline constexpr const char *workspaceActiveInstrumentsResetLabel = "Reset";
inline constexpr const char *workspaceActiveInstrumentsPolyphonyPrefix = "Poly ";
inline constexpr const char *workspaceActiveInstrumentsAccompanimentLabel = "Accomp";
inline constexpr const char *workspaceActiveInstrumentsInputGroupLabel = "You";
inline constexpr const char *workspaceActiveInstrumentsModelGroupLabel = "Model";
inline constexpr const char *workspaceOrchestrationOutputVisualizerTitle = "OT Output";
inline constexpr const char *workspacePlaybackOutputTitle = "Playback Output";
inline constexpr const char *workspaceReductionTransformerOutputTitle = "Reduction Output";
inline constexpr const char *workspaceVocsepOutputTitle = "Vocsep Output";
inline constexpr const char *workspaceOrchestrationDebugUserColumn = "User";
inline constexpr const char *workspaceOrchestrationDebugModelColumn = "Model";
inline constexpr const char *workspaceOrchestrationOutputOnsetColumn = "onset(s)";
inline constexpr const char *workspaceOrchestrationOutputDurColumn = "dur(s)";
inline constexpr const char *workspaceOrchestrationOutputPitchColumn = "pitch";
inline constexpr const char *workspaceOrchestrationOutputVelocityColumn = "velocity";
inline constexpr const char *workspaceOrchestrationOutputProgramColumn = "program";
inline constexpr const char *workspacePlaybackOutputTimeColumn = "time(s)";
inline constexpr const char *workspacePlaybackOutputPitchColumn = "pitch";
inline constexpr const char *workspacePlaybackOutputVelocityColumn = "velocity";
inline constexpr const char *workspacePlaybackOutputProgramColumn = "program";
inline constexpr const char *workspacePlaybackOutputChannelColumn = "channel";
inline constexpr const char *workspaceNoteIoOnsetColumn = "onset(s)";
inline constexpr const char *workspaceNoteIoDurColumn = "dur(s)";
inline constexpr const char *workspaceNoteIoPitchColumn = "pitch";
inline constexpr const char *workspaceNoteIoVelocityColumn = "velocity";
inline constexpr const char *workspaceNoteIoProgramColumn = "program";
inline constexpr const char *workspaceNoteIoVoiceColumn = "voice";
inline constexpr const char *workspaceNoteIoChannelColumn = "channel";
inline constexpr const char *workspacePromptEmptyText = "(empty)";
inline constexpr const char *workspaceAddMenuPromptItem = "Prompt";
inline constexpr const char *workspaceAddMenuGenerationItem = "Generation";
inline constexpr const char *workspaceAddMenuTransportItem = "Transport";
inline constexpr const char *workspaceAddMenuTokenPianoRollItem = "Token Piano Roll";
inline constexpr const char *workspaceAddMenuConditioningPianoRollItem = "Conditioning Piano Roll";
inline constexpr const char *workspaceAddMenuOrchestrationMidiPianoRollItem = "OT Midi Piano Roll";
inline constexpr const char *workspaceAddMenuOrchestrationConditioningPianoRollItem =
    "OT Conditioning Piano Roll";
inline constexpr const char *workspaceAddMenuOrchestrationReductionPianoRollItem =
    "OT Reduction Piano Roll";
inline constexpr const char *workspaceAddMenuActiveInstrumentsItem = "Active Instruments";
inline constexpr const char *workspaceAddMenuOrchestrationOutputVisualizerItem = "OT Output Visualizer";
inline constexpr const char *workspaceAddMenuPlaybackOutputItem = "Playback Output";
inline constexpr const char *workspaceAddMenuReductionTransformerOutputItem = "Reduction Output";
inline constexpr const char *workspaceAddMenuReductionModelInputItem = "RT Model Input";
inline constexpr const char *workspaceAddMenuModeItem = "Mode";
inline constexpr const char *workspaceAddMenuVocsepOutputItem = "Vocsep Output";
inline constexpr const char *workspaceAddMenuInstrumentLogitsItem = "Instrument Logits";
inline constexpr const char *workspaceAddMenuDurationLogitsItem = "Duration Logits";
inline constexpr const char *workspaceAddMenuReductionTemperatureItem = "Reduction Temperature";
inline constexpr const char *workspaceAddMenuReductionTauItem = "Reduction Tau";
inline constexpr const char *workspaceAddMenuOctaveDeltaItem = "Octave Delta";
inline constexpr const char *workspaceAddMenuLogitAdjustmentsItem = "Logit Adjustments";
inline constexpr const char *workspaceAddMenuSettingsItem = "Settings";
inline constexpr int workspaceAddMenuPromptItemId = 1;
inline constexpr int workspaceAddMenuGenerationItemId = 2;
inline constexpr int workspaceAddMenuTransportItemId = 3;
inline constexpr int workspaceAddMenuTokenPianoRollItemId = 4;
inline constexpr int workspaceAddMenuConditioningPianoRollItemId = 5;
inline constexpr int workspaceAddMenuOrchestrationMidiPianoRollItemId = 6;
inline constexpr int workspaceAddMenuOrchestrationConditioningPianoRollItemId = 7;
inline constexpr int workspaceAddMenuOrchestrationReductionPianoRollItemId = 8;
inline constexpr int workspaceAddMenuActiveInstrumentsItemId = 9;
inline constexpr int workspaceAddMenuOrchestrationOutputVisualizerItemId = 10;
inline constexpr int workspaceAddMenuPlaybackOutputItemId = 11;
inline constexpr int workspaceAddMenuReductionTransformerOutputItemId = 12;
inline constexpr int workspaceAddMenuModeItemId = 13;
inline constexpr int workspaceAddMenuReductionModelInputItemId = 14;
inline constexpr int workspaceAddMenuVocsepOutputItemId = 15;
inline constexpr int workspaceAddMenuInstrumentLogitsItemId = 16;
inline constexpr int workspaceAddMenuDurationLogitsItemId = 17;
inline constexpr int workspaceAddMenuReductionTemperatureItemId = 18;
inline constexpr int workspaceAddMenuReductionTauItemId = 19;
inline constexpr int workspaceAddMenuOctaveDeltaItemId = 20;
inline constexpr int workspaceAddMenuLogitAdjustmentsItemId = 21;
inline constexpr int workspaceAddMenuInstrumentActiveLightItemId = 22;
inline constexpr int workspaceAddMenuInstrumentGroupActivityItemId = 23;
inline constexpr int workspaceAddMenuTdViewerItemId = 24;
inline constexpr int workspaceAddMenuUserSelectionItemId = 25;
inline constexpr int workspaceAddMenuScoreItemId = 26;
inline constexpr int workspaceAddMenuOnsetGapsItemId = 27;
inline constexpr int workspaceAddMenuActiveModelItemId = 28;
inline constexpr int workspaceAddMenuTdControlItemId = 29;
inline constexpr int workspaceAddMenuWaitVisualizerItemId = 30;
inline constexpr int workspaceAddMenuSettingsItemId = 31;
inline constexpr int workspaceAddMenuModelDelayItemId = 32;
inline constexpr const char *workspaceAddMenuInstrumentActiveLightItem = "Orchestra Seating Plan";
inline constexpr const char *workspaceAddMenuInstrumentGroupActivityItem = "Section Activity";
inline constexpr const char *workspaceAddMenuTdViewerItem = "TD Viewer";
inline constexpr const char *workspaceAddMenuOnsetGapsItem = "Onset Gaps (LogitTD)";
inline constexpr const char *workspaceAddMenuModelDelayItem = "Model Delay";
inline constexpr const char *workspaceAddMenuActiveModelItem = "Active Model (Hybrid)";
inline constexpr const char *workspaceAddMenuUserSelectionItem = "Launchpad Actions";
inline constexpr const char *workspaceAddMenuScoreItem = "Score (reduction skyline + chords)";
inline constexpr const char *workspaceAddMenuTdControlItem = "TD Control (dynamic LogitTD)";
inline constexpr const char *workspaceAddMenuWaitVisualizerItem = "WAIT Visualizer (Informative WAIT)";
inline constexpr const char *workspaceInputViewName = "InputView";
inline constexpr const char *workspaceOrchestrationDebugViewName = "OrchestrationDebug";
inline constexpr const char *workspacePerformanceViewName = "PerformanceView";
/** The view the app opens with when none is set with Set Default (Joel, Dec 6 2026; was PerformanceView). */
inline constexpr const char *workspaceStudyViewName = "StudyView";
/** Text size of the PerformanceView's widgets (not the seating plan): read by an audience. */
inline constexpr float performanceTextScale = 2.2f;
inline constexpr int workspaceInputViewTokenRollX = 40;
inline constexpr int workspaceInputViewTokenRollY = 40;
inline constexpr int workspaceInputViewConditioningRollX = 40;
inline constexpr int workspaceInputViewConditioningRollY = 340;
inline constexpr int workspaceInputViewGenerationX = 700;
inline constexpr int workspaceInputViewGenerationY = 40;
inline constexpr int workspaceInputViewGenerationWidth = 280;
inline constexpr int workspaceInputViewGenerationHeight = 190;
inline constexpr int workspaceInputViewPianoRollWidth = 640;
inline constexpr int workspaceInputViewPianoRollHeight = 280;

/** PerformanceView: labelled Launchpad grid filling the top of the 1020 design canvas. */
inline constexpr int workspacePerformanceViewLaunchpadX = 20;
inline constexpr int workspacePerformanceViewLaunchpadY = 20;
inline constexpr int workspacePerformanceViewLaunchpadWidth = 980;
inline constexpr int workspacePerformanceViewLaunchpadHeight = 980;
/** Below the Launchpad: seating plan (image aspect 1832:859), then bars + TD, then the console. */
inline constexpr int workspacePerformanceViewScoreX = 20;
inline constexpr int workspacePerformanceViewScoreY = 1020;
inline constexpr int workspacePerformanceViewScoreWidth = 980;
inline constexpr int workspacePerformanceViewScoreHeight = 300;
inline constexpr int workspacePerformanceViewSeatingX = 20;
inline constexpr int workspacePerformanceViewSeatingY = 1340;
inline constexpr int workspacePerformanceViewSeatingWidth = 980;
inline constexpr int workspacePerformanceViewSeatingHeight = 460;
inline constexpr int workspacePerformanceViewGroupsX = 20;
inline constexpr int workspacePerformanceViewGroupsY = 1820;
inline constexpr int workspacePerformanceViewGroupsWidth = 480;
inline constexpr int workspacePerformanceViewGroupsHeight = 160;
inline constexpr int workspacePerformanceViewTdX = 520;
inline constexpr int workspacePerformanceViewTdY = 1820;
inline constexpr int workspacePerformanceViewTdWidth = 480;
inline constexpr int workspacePerformanceViewTdHeight = 160;
inline constexpr int workspacePerformanceViewConsoleX = 20;
inline constexpr int workspacePerformanceViewConsoleY = 2000;
inline constexpr int workspacePerformanceViewConsoleWidth = 980;
inline constexpr int workspacePerformanceViewConsoleHeight = 160;
inline constexpr int workspaceOrchestrationDebugMidiX = 20;
inline constexpr int workspaceOrchestrationDebugMidiY = 40;
inline constexpr int workspaceOrchestrationDebugReductionX = 20;
inline constexpr int workspaceOrchestrationDebugReductionY = 260;
/** Piano rolls stay in the left half of the 1020 design canvas. */
inline constexpr int workspaceOrchestrationDebugRollWidth = 480;
inline constexpr int workspaceOrchestrationDebugRollHeight = 200;
inline constexpr int workspaceOrchestrationDebugActiveInstrumentsX = 520;
inline constexpr int workspaceOrchestrationDebugActiveInstrumentsY = 930;
inline constexpr int workspaceOrchestrationDebugActiveInstrumentsWidth = 480;
inline constexpr int workspaceOrchestrationDebugActiveInstrumentsHeight = 490;
inline constexpr int workspaceOrchestrationDebugGenerationX = 520;
inline constexpr int workspaceOrchestrationDebugGenerationY = 40;
inline constexpr int workspaceOrchestrationDebugGenerationWidth = 230;
inline constexpr int workspaceOrchestrationDebugGenerationHeight = 180;
inline constexpr int workspaceOrchestrationDebugReductionTemperatureX = 760;
inline constexpr int workspaceOrchestrationDebugReductionTemperatureY = 40;
inline constexpr int workspaceOrchestrationDebugReductionTemperatureWidth = 240;
inline constexpr int workspaceOrchestrationDebugReductionTemperatureHeight = 280;
inline constexpr int workspaceOrchestrationDebugModeX = 520;
inline constexpr int workspaceOrchestrationDebugModeY = 220;
inline constexpr int workspaceOrchestrationDebugModeWidth = 480;
inline constexpr int workspaceOrchestrationDebugModeHeight = 490;
inline constexpr int workspaceOrchestrationDebugDurationLogitsX = 520;
inline constexpr int workspaceOrchestrationDebugDurationLogitsY = 720;
inline constexpr int workspaceOrchestrationDebugDurationLogitsWidth = 200;
inline constexpr int workspaceOrchestrationDebugDurationLogitsHeight = 200;
inline constexpr int workspaceOrchestrationDebugOctaveDeltaX = 730;
inline constexpr int workspaceOrchestrationDebugOctaveDeltaY = 720;
inline constexpr int workspaceOrchestrationDebugOctaveDeltaWidth = 160;
inline constexpr int workspaceOrchestrationDebugOctaveDeltaHeight = 200;
inline constexpr int workspaceOrchestrationDebugReductionTauX = 900;
inline constexpr int workspaceOrchestrationDebugReductionTauY = 720;
inline constexpr int workspaceOrchestrationDebugReductionTauWidth = 180;
inline constexpr int workspaceOrchestrationDebugReductionTauHeight = 200;
inline constexpr int workspaceOrchestrationDebugOutputVisualizerX = 20;
inline constexpr int workspaceOrchestrationDebugOutputVisualizerY = 510;
inline constexpr int workspaceOrchestrationDebugOutputVisualizerWidth = 480;
inline constexpr int workspaceOrchestrationDebugOutputVisualizerHeight = 240;
inline constexpr int workspaceOrchestrationDebugPlaybackOutputX = 20;
inline constexpr int workspaceOrchestrationDebugPlaybackOutputY = 770;
inline constexpr int workspaceOrchestrationDebugPlaybackOutputWidth = 480;
inline constexpr int workspaceOrchestrationDebugPlaybackOutputHeight = 240;
inline constexpr int workspaceOrchestrationDebugReductionTransformerOutputX = 20;
inline constexpr int workspaceOrchestrationDebugReductionTransformerOutputY = 1030;
inline constexpr int workspaceOrchestrationDebugReductionTransformerOutputWidth = 480;
inline constexpr int workspaceOrchestrationDebugReductionTransformerOutputHeight = 180;
inline constexpr int workspaceOrchestrationDebugVocsepOutputX = 20;
inline constexpr int workspaceOrchestrationDebugVocsepOutputY = 1230;
inline constexpr int workspaceOrchestrationDebugVocsepOutputWidth = 480;
inline constexpr int workspaceOrchestrationDebugVocsepOutputHeight = 180;
inline constexpr int workspaceOrchestrationDebugReductionModelInputX = 520;
inline constexpr int workspaceOrchestrationDebugReductionModelInputY = 1030;
inline constexpr int workspaceOrchestrationDebugReductionModelInputWidth = 480;
inline constexpr int workspaceOrchestrationDebugReductionModelInputHeight = 180;
inline constexpr int workspaceGenerationButtonWidth = 100;
inline constexpr int workspaceGenerationButtonHeight = 28;
inline constexpr int workspaceGenerationControlGap = 8;
inline constexpr int workspaceGenerationProgressHeight = 24;
inline constexpr int workspaceGenerationContentPadding = 8;
inline constexpr int workspaceGenerationClockHeight = 28;
inline constexpr int workspaceGenerationClockTimerIntervalMs = 100; // 0.1s
inline constexpr float workspaceGenerationClockFontHeight = 18.0f;
inline constexpr int workspaceTransportTimerIntervalMs = 10;
inline constexpr float workspaceTransportTimeFontHeight = 28.0f;
inline constexpr const char *workspaceSaveAsDialogTitle = "Save View As";
inline constexpr const char *workspaceSaveAsDialogMessage = "Enter a name for this view:";
inline constexpr const char *workspaceSaveAsNameFieldId = "name";
inline constexpr const char *workspaceSaveAsNameFieldLabel = "View name";
inline constexpr const char *workspaceSaveAsConfirmButton = "Save";
inline constexpr const char *workspaceSaveAsCancelButton = "Cancel";
inline constexpr int workspaceSaveAsConfirmResult = 1;
inline constexpr int workspaceSaveAsCancelResult = 0;
inline constexpr const char *workspaceNewViewDialogTitle = "New View";
inline constexpr const char *workspaceNewViewDialogMessage =
    "Enter a name for the new empty view:";
inline constexpr const char *workspaceNewViewConfirmButton = "Create";
inline constexpr const char *workspaceNewViewCancelButton = "Cancel";
inline constexpr int workspaceToolbarNewViewButtonWidth = 88;
inline constexpr const char *workspaceGenerationNoModelTitle = "Generation";
inline constexpr const char *workspaceGenerationNoModelMessage =
    "Load a model in Settings before starting generation.";
inline constexpr const char *workspaceDirtyTitleSuffix = " *";
inline constexpr const char *workspaceOverwriteSaveTitle = "Overwrite View";
inline constexpr const char *workspaceOverwriteSaveMessagePrefix = "Overwrite view \"";
inline constexpr const char *workspaceOverwriteSaveMessageSuffix = "\"?";
inline constexpr const char *workspaceOverwriteConfirmButton = "Overwrite";
inline constexpr const char *workspaceOverwriteCancelButton = "Cancel";
inline constexpr int workspaceOverwriteConfirmResult = 1;
inline constexpr int workspaceOverwriteCancelResult = 0;
inline constexpr const char *workspaceSetDefaultViewButton = "Set Default";
inline constexpr const char *workspaceSettingsWorkspaceChild = "workspace";
inline constexpr const char *workspaceSettingsDefaultViewProperty = "defaultView";
inline constexpr const char *workspaceSetDefaultViewTitle = "Default View";
inline constexpr const char *workspaceSetDefaultViewMessagePrefix = "Startup view set to \"";
inline constexpr const char *workspaceSetDefaultViewMessageSuffix = "\".";
inline constexpr const char *workspaceSetDefaultViewEmptyMessage =
    "Select or save a view before setting it as the default.";

// Workspace page: toolbar.
inline constexpr int workspaceToolbarHeight = 36;
inline constexpr int workspaceToolbarPaddingX = 8;
inline constexpr int workspaceToolbarPaddingY = 4;
inline constexpr int workspaceToolbarTitleWidth = 90;
inline constexpr int workspaceToolbarTitleTrailingGap = 8;
inline constexpr int workspaceToolbarControlGap = 6;
inline constexpr int workspaceToolbarButtonWidth = 72;
inline constexpr int workspaceToolbarSaveAsButtonWidth = 88; // slightly wider for "Save As"
inline constexpr int workspaceToolbarSetDefaultButtonWidth = 100;
inline constexpr int workspaceToolbarViewComboWidth = 140;
// Half-pixel nudge so the toolbar divider sits on a crisp line.
inline constexpr float workspaceToolbarDividerPixelCenterOffset = 0.5f;

// Workspace page: chrome colors.
inline const juce::Colour workspacePageBackground{juce::Colours::black};
inline const juce::Colour workspaceToolbarBackground{juce::Colours::darkgrey.darker(0.4f)};
inline const juce::Colour workspaceToolbarDivider{juce::Colours::grey.withAlpha(0.5f)};
inline constexpr float workspaceToolbarDividerThickness = 1.0f;
inline const juce::Colour workspaceCanvasBackground{juce::Colours::black.brighter(0.08f)};
inline const juce::Colour workspaceToolbarTitleColour{juce::Colours::lightgrey};

// Workspace widget chrome.
inline constexpr int workspaceWidgetTitleBarHeight = 28;
inline constexpr int workspaceWidgetBorderThickness = 1;
inline constexpr float workspaceWidgetCornerRadius = 10.0f;
inline constexpr int workspaceWidgetTitlePaddingX = 8;
inline constexpr int workspaceStubWidgetX = 40;
inline constexpr int workspaceStubWidgetY = 40;
inline constexpr int workspaceStubWidgetWidth = 320;
inline constexpr int workspaceStubWidgetHeight = 200;
inline constexpr int workspaceWidgetMinWidth = 150;
inline constexpr int workspaceWidgetMinHeight = 80;
inline constexpr int workspaceWidgetMaxWidth = 0x3fffffff;
inline constexpr int workspaceWidgetMaxHeight = 0x3fffffff;
inline constexpr int workspaceWidgetResizeHandleThickness = 6;
// Keep at least this much of the widget on the canvas when dragging/resizing.
inline constexpr int workspaceWidgetMinVisibleEdge = 40;
inline constexpr int workspaceWidgetCloseButtonWidth = 28;
inline constexpr int workspaceWidgetCascadeOffsetX = 28;
inline constexpr int workspaceWidgetCascadeOffsetY = 28;
/** Design-space size for built-in / saved views; scaled to the live canvas. */
inline constexpr int workspaceLayoutReferenceWidth = 1020;
inline constexpr int workspaceLayoutReferenceHeight = 1440;
inline constexpr const char *workspaceStubWidgetTitle = "Stub Widget";
inline constexpr const char *workspaceWidgetCloseButtonText = "X";

inline const juce::Colour workspaceWidgetBorderColour{juce::Colours::grey};
inline const juce::Colour workspaceWidgetTitleBarBackground{juce::Colours::darkgrey.darker(0.2f)};
inline const juce::Colour workspaceWidgetContentBackground{juce::Colours::black.brighter(0.12f)};
inline const juce::Colour workspaceWidgetTitleTextColour{juce::Colours::lightgrey};
inline const juce::Colour workspaceWidgetCloseButtonColour{juce::Colours::lightgrey};
inline const juce::Colour workspacePromptEditorBackground{juce::Colours::black.brighter(0.06f)};
inline const juce::Colour workspacePromptEditorTextColour{juce::Colours::lightgrey};
inline const juce::Colour workspacePromptEditorEmptyTextColour{juce::Colours::grey};
inline const juce::Colour workspaceTransportTimeColour{juce::Colours::lightgrey};

// Piano roll view.
inline constexpr int pianoRollTimerIntervalMs = 33;
/** NoteIoWidget snapshot / table refresh (OT debug, playback, etc.). */
inline constexpr int noteIoWidgetTimerIntervalMs = 10;
inline constexpr int32_t pianoRollPastWindow = 400;      // 4s before now (1/100s)
inline constexpr int32_t pianoRollLookaheadWindow = 100; // 1s after now
inline constexpr float pianoRollNowbarFraction = 0.75f;  // unused if windows define now X; kept for clarity
inline constexpr float pianoRollNoteCornerRadius = 2.0f;
/** When multiple instruments share a note cell, cycle colours along time every N centiseconds. */
inline constexpr int32_t pianoRollMultiColourStripeCs = 30; // 0.3s
inline const juce::Colour pianoRollBackground{juce::Colours::black.brighter(0.05f)};
inline const juce::Colour pianoRollGridColour{juce::Colours::grey.withAlpha(0.25f)};
inline const juce::Colour pianoRollNoteColour{juce::Colours::cornflowerblue.withAlpha(0.85f)};
inline const juce::Colour pianoRollHistoryNoteColour{juce::Colours::red.withAlpha(0.85f)};
/** Fill opacity of a provisional (still held) note; its outline stays solid. */
inline constexpr float pianoRollProvisionalFillOpacity = 0.3f;
inline const juce::Colour pianoRollPendingNoteColour{juce::Colours::grey.withAlpha(0.85f)};
inline const juce::Colour pianoRollNowbarColour{juce::Colours::orange};

} // namespace UiConstants
