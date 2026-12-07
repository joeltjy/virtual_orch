#include "VirtualOrch/ui/WorkspacePage.h"

#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/ui/UiConstants.h"

WorkspacePage::WorkspacePage(AppSession &sessionIn) : session(sessionIn) {
    setOpaque(true);

    canvas.setSession(&session);
    canvas.onLayoutChanged = [this] { markDirty(); };

    addAndMakeVisible(toolbar);

    toolbarLabel.setText("Workspace", juce::dontSendNotification);
    toolbarLabel.setJustificationType(juce::Justification::centredLeft);
    toolbarLabel.setColour(juce::Label::textColourId, UiConstants::workspaceToolbarTitleColour);
    toolbar.addAndMakeVisible(toolbarLabel);

    viewCombo.setTextWhenNothingSelected(UiConstants::workspaceViewsComboPlaceholder);
    viewCombo.setTextWhenNoChoicesAvailable(UiConstants::workspaceViewsComboPlaceholder);
    viewCombo.onChange = [this] {
        if (ignoreViewComboCallbacks)
            return;
        loadSelectedView();
    };

    addButton.onClick = [this] {
        juce::PopupMenu menu;
        menu.addItem(UiConstants::workspaceAddMenuPromptItemId, UiConstants::workspaceAddMenuPromptItem);
        menu.addItem(UiConstants::workspaceAddMenuGenerationItemId,
                     UiConstants::workspaceAddMenuGenerationItem);
        menu.addItem(UiConstants::workspaceAddMenuTransportItemId,
                     UiConstants::workspaceAddMenuTransportItem);
        menu.addItem(UiConstants::workspaceAddMenuTokenPianoRollItemId,
                     UiConstants::workspaceAddMenuTokenPianoRollItem);
        menu.addItem(UiConstants::workspaceAddMenuConditioningPianoRollItemId,
                     UiConstants::workspaceAddMenuConditioningPianoRollItem);
        menu.addItem(UiConstants::workspaceAddMenuOrchestrationMidiPianoRollItemId,
                     UiConstants::workspaceAddMenuOrchestrationMidiPianoRollItem);
        menu.addItem(UiConstants::workspaceAddMenuOrchestrationConditioningPianoRollItemId,
                     UiConstants::workspaceAddMenuOrchestrationConditioningPianoRollItem);
        menu.addItem(UiConstants::workspaceAddMenuOrchestrationReductionPianoRollItemId,
                     UiConstants::workspaceAddMenuOrchestrationReductionPianoRollItem);
        menu.addItem(UiConstants::workspaceAddMenuActiveInstrumentsItemId,
                     UiConstants::workspaceAddMenuActiveInstrumentsItem);
        menu.addItem(UiConstants::workspaceAddMenuOrchestrationOutputVisualizerItemId,
                     UiConstants::workspaceAddMenuOrchestrationOutputVisualizerItem);
        menu.addItem(UiConstants::workspaceAddMenuPlaybackOutputItemId,
                     UiConstants::workspaceAddMenuPlaybackOutputItem);
        menu.addItem(UiConstants::workspaceAddMenuReductionTransformerOutputItemId,
                     UiConstants::workspaceAddMenuReductionTransformerOutputItem);
        menu.addItem(UiConstants::workspaceAddMenuVocsepOutputItemId,
                     UiConstants::workspaceAddMenuVocsepOutputItem);
        menu.addItem(UiConstants::workspaceAddMenuReductionModelInputItemId,
                     UiConstants::workspaceAddMenuReductionModelInputItem);
        menu.addItem(UiConstants::workspaceAddMenuModeItemId, UiConstants::workspaceAddMenuModeItem);
        menu.addItem(UiConstants::workspaceAddMenuInstrumentLogitsItemId,
                     UiConstants::workspaceAddMenuInstrumentLogitsItem);
        menu.addItem(UiConstants::workspaceAddMenuDurationLogitsItemId,
                     UiConstants::workspaceAddMenuDurationLogitsItem);
        menu.addItem(UiConstants::workspaceAddMenuReductionTemperatureItemId,
                     UiConstants::workspaceAddMenuReductionTemperatureItem);
        menu.addItem(UiConstants::workspaceAddMenuReductionTauItemId,
                     UiConstants::workspaceAddMenuReductionTauItem);
        menu.addItem(UiConstants::workspaceAddMenuOctaveDeltaItemId,
                     UiConstants::workspaceAddMenuOctaveDeltaItem);
        menu.addItem(UiConstants::workspaceAddMenuSettingsItemId, UiConstants::workspaceAddMenuSettingsItem);
        menu.addItem(UiConstants::workspaceAddMenuLogitAdjustmentsItemId,
                     UiConstants::workspaceAddMenuLogitAdjustmentsItem);
        menu.addItem(UiConstants::workspaceAddMenuInstrumentActiveLightItemId,
                     UiConstants::workspaceAddMenuInstrumentActiveLightItem);
        menu.addItem(UiConstants::workspaceAddMenuInstrumentGroupActivityItemId,
                     UiConstants::workspaceAddMenuInstrumentGroupActivityItem);
        menu.addItem(UiConstants::workspaceAddMenuTdViewerItemId,
                     UiConstants::workspaceAddMenuTdViewerItem);
        menu.addItem(UiConstants::workspaceAddMenuOnsetGapsItemId,
                     UiConstants::workspaceAddMenuOnsetGapsItem);
        menu.addItem(UiConstants::workspaceAddMenuModelDelayItemId,
                     UiConstants::workspaceAddMenuModelDelayItem);
        menu.addItem(UiConstants::workspaceAddMenuActiveModelItemId,
                     UiConstants::workspaceAddMenuActiveModelItem);
        menu.addItem(UiConstants::workspaceAddMenuUserSelectionItemId,
                     UiConstants::workspaceAddMenuUserSelectionItem);
        menu.addItem(UiConstants::workspaceAddMenuScoreItemId,
                     UiConstants::workspaceAddMenuScoreItem);
        menu.addItem(UiConstants::workspaceAddMenuTdControlItemId,
                     UiConstants::workspaceAddMenuTdControlItem);
        menu.addItem(UiConstants::workspaceAddMenuWaitVisualizerItemId,
                     UiConstants::workspaceAddMenuWaitVisualizerItem);
        menu.showMenuAsync(juce::PopupMenu::Options().withTargetComponent(&addButton),
                           [this](int result) {
                               if (result == UiConstants::workspaceAddMenuPromptItemId)
                                   canvas.addPromptWidget();
                               else if (result == UiConstants::workspaceAddMenuGenerationItemId)
                                   canvas.addGenerationWidget();
                               else if (result == UiConstants::workspaceAddMenuTransportItemId)
                                   canvas.addTransportWidget();
                               else if (result == UiConstants::workspaceAddMenuTokenPianoRollItemId)
                                   canvas.addTokenPianoRollWidget();
                               else if (result == UiConstants::workspaceAddMenuConditioningPianoRollItemId)
                                   canvas.addConditioningPianoRollWidget();
                               else if (result
                                        == UiConstants::workspaceAddMenuOrchestrationMidiPianoRollItemId)
                                   canvas.addOrchestrationMidiPianoRollWidget();
                               else if (result
                                        == UiConstants::
                                            workspaceAddMenuOrchestrationConditioningPianoRollItemId)
                                   canvas.addOrchestrationConditioningPianoRollWidget();
                               else if (result
                                        == UiConstants::
                                            workspaceAddMenuOrchestrationReductionPianoRollItemId)
                                   canvas.addOrchestrationReductionPianoRollWidget();
                               else if (result == UiConstants::workspaceAddMenuActiveInstrumentsItemId)
                                   canvas.addActiveInstrumentsWidget();
                               else if (result
                                        == UiConstants::
                                            workspaceAddMenuOrchestrationOutputVisualizerItemId)
                                   canvas.addOrchestrationOutputVisualizerWidget();
                               else if (result == UiConstants::workspaceAddMenuPlaybackOutputItemId)
                                   canvas.addPlaybackOutputWidget();
                               else if (result
                                        == UiConstants::workspaceAddMenuReductionTransformerOutputItemId)
                                   canvas.addReductionTransformerOutputWidget();
                               else if (result == UiConstants::workspaceAddMenuVocsepOutputItemId)
                                   canvas.addVocsepOutputWidget();
                               else if (result
                                        == UiConstants::workspaceAddMenuReductionModelInputItemId)
                                   canvas.addReductionModelInputWidget();
                               else if (result == UiConstants::workspaceAddMenuModeItemId)
                                   canvas.addModeWidget();
                               else if (result == UiConstants::workspaceAddMenuInstrumentLogitsItemId)
                                   canvas.addInstrumentLogitsWidget();
                               else if (result == UiConstants::workspaceAddMenuDurationLogitsItemId)
                                   canvas.addDurationLogitsWidget();
                               else if (result
                                        == UiConstants::workspaceAddMenuReductionTemperatureItemId)
                                   canvas.addReductionTemperatureWidget();
                               else if (result == UiConstants::workspaceAddMenuReductionTauItemId)
                                   canvas.addReductionTauWidget();
                               else if (result == UiConstants::workspaceAddMenuOctaveDeltaItemId)
                                   canvas.addOctaveDeltaWidget();
                               else if (result == UiConstants::workspaceAddMenuLogitAdjustmentsItemId)
                                   canvas.addLogitAdjustmentsWidget();
                               else if (result
                                        == UiConstants::workspaceAddMenuInstrumentActiveLightItemId)
                                   canvas.addWidgetByType(
                                       UiConstants::workspaceWidgetTypeInstrumentActiveLight);
                               else if (result
                                        == UiConstants::workspaceAddMenuInstrumentGroupActivityItemId)
                                   canvas.addWidgetByType(
                                       UiConstants::workspaceWidgetTypeInstrumentGroupActivity);
                               else if (result == UiConstants::workspaceAddMenuTdViewerItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeTdViewer);
                               else if (result == UiConstants::workspaceAddMenuOnsetGapsItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeOnsetGaps);
                               else if (result == UiConstants::workspaceAddMenuModelDelayItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeModelDelay);
                               else if (result == UiConstants::workspaceAddMenuActiveModelItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeActiveModel);
                               else if (result == UiConstants::workspaceAddMenuUserSelectionItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeUserSelection);
                               else if (result == UiConstants::workspaceAddMenuScoreItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeScore);
                               else if (result == UiConstants::workspaceAddMenuTdControlItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeTdControl);
                               else if (result == UiConstants::workspaceAddMenuWaitVisualizerItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeWaitVisualizer);
                               else if (result == UiConstants::workspaceAddMenuSettingsItemId)
                                   canvas.addWidgetByType(UiConstants::workspaceWidgetTypeSettings);
                           });
    };
    newViewButton.onClick = [this] { promptNewView(); };
    saveButton.onClick = [this] { saveCurrentView(); };
    saveAsButton.onClick = [this] { promptSaveAs(); };
    setDefaultButton.onClick = [this] { setCurrentViewAsDefault(); };

    toolbar.addAndMakeVisible(addButton);
    toolbar.addAndMakeVisible(viewCombo);
    toolbar.addAndMakeVisible(newViewButton);
    toolbar.addAndMakeVisible(saveButton);
    toolbar.addAndMakeVisible(saveAsButton);
    toolbar.addAndMakeVisible(setDefaultButton);

    addAndMakeVisible(canvas);

    ensureBuiltinViews();

    auto names = viewStore.listViewNames();
    juce::String initialName = getStartupViewName();
    if (initialName.isEmpty() || ! names.contains(initialName)) {
        if (names.contains(UiConstants::workspaceStudyViewName))
            initialName = UiConstants::workspaceStudyViewName;
        else if (names.contains(UiConstants::workspacePerformanceViewName))
            initialName = UiConstants::workspacePerformanceViewName;
        else if (names.contains(UiConstants::workspaceDefaultViewName))
            initialName = UiConstants::workspaceDefaultViewName;
        else if (names.size() > 0)
            initialName = names[0];
        else
            initialName = {};
    }

    refreshViewCombo(initialName);

    if (initialName.isNotEmpty())
        loadSelectedView();
}

auto WorkspacePage::getStartupViewName() const -> juce::String {
    const auto workspace = session.presetStore.settings.getChildWithName(
        UiConstants::workspaceSettingsWorkspaceChild);
    // No view set with Set Default: the Study view (Joel, Dec 6 2026; was the Performance view, Nov 24 2026)
    if (! workspace.isValid())
        return UiConstants::workspaceStudyViewName;

    const auto name =
        workspace.getProperty(UiConstants::workspaceSettingsDefaultViewProperty, {}).toString().trim();
    return name.isNotEmpty() ? name : juce::String(UiConstants::workspaceStudyViewName);
}

auto WorkspacePage::setCurrentViewAsDefault() -> void {
    const auto name = currentViewName.isNotEmpty() ? currentViewName : getSelectedViewName();
    if (name.isEmpty()) {
        juce::AlertWindow::showMessageBoxAsync(
            juce::AlertWindow::WarningIcon,
            UiConstants::workspaceSetDefaultViewTitle,
            UiConstants::workspaceSetDefaultViewEmptyMessage);
        return;
    }

    auto workspace = session.presetStore.settings.getOrCreateChildWithName(
        UiConstants::workspaceSettingsWorkspaceChild, nullptr);
    workspace.setProperty(UiConstants::workspaceSettingsDefaultViewProperty, name, nullptr);
    session.presetStore.saveSettings();

    juce::AlertWindow::showMessageBoxAsync(
        juce::AlertWindow::InfoIcon,
        UiConstants::workspaceSetDefaultViewTitle,
        juce::String(UiConstants::workspaceSetDefaultViewMessagePrefix) + name
            + UiConstants::workspaceSetDefaultViewMessageSuffix);
}

auto WorkspacePage::ensureBuiltinViews() -> void {
    // Seed each built-in layout once. After that, Save owns the file — never re-seed.
    const auto seedIfMissing = [this](const juce::String &name, auto addWidgets) {
        if (viewStore.viewExists(name))
            return;

        const auto snapshot = canvas.toVar();
        const bool restore = canvas.getWidgetCount() > 0;

        addWidgets();
        viewStore.saveView(name, canvas.toVar());

        if (restore)
            canvas.fromVar(snapshot);
    };

    seedIfMissing(UiConstants::workspaceDefaultViewName,
                  [this] { canvas.addDefaultWidgets(); });
    seedIfMissing(UiConstants::workspaceInputViewName,
                  [this] { canvas.addInputViewWidgets(); });
    seedIfMissing(UiConstants::workspaceOrchestrationDebugViewName,
                  [this] { canvas.addOrchestrationDebugViewWidgets(); });
    seedIfMissing(UiConstants::workspacePerformanceViewName,
                  [this] { canvas.addPerformanceViewWidgets(); });
    clearDirty();
}

auto WorkspacePage::getSelectedViewName() const -> juce::String {
    if (viewCombo.getSelectedId() <= 0)
        return {};
    return viewCombo.getText().trimCharactersAtEnd("* ").trimEnd();
}

auto WorkspacePage::updateDirtyUi() -> void {
    juce::String label = "Workspace";
    if (isDirty)
        label += UiConstants::workspaceDirtyTitleSuffix;
    toolbarLabel.setText(label, juce::dontSendNotification);
}

auto WorkspacePage::markDirty() -> void {
    if (isDirty)
        return;
    isDirty = true;
    updateDirtyUi();
}

auto WorkspacePage::clearDirty() -> void {
    isDirty = false;
    updateDirtyUi();
}

auto WorkspacePage::refreshViewCombo(const juce::String &selectName) -> void {
    const auto names = viewStore.listViewNames();

    ignoreViewComboCallbacks = true;
    viewCombo.clear(juce::dontSendNotification);

    for (int i = 0; i < names.size(); ++i)
        viewCombo.addItem(names[i], i + 1);

    if (selectName.isNotEmpty()) {
        const int index = names.indexOf(selectName);
        if (index >= 0)
            viewCombo.setSelectedId(index + 1, juce::dontSendNotification);
    }

    currentViewName = getSelectedViewName();
    saveButton.setEnabled(currentViewName.isNotEmpty());
    ignoreViewComboCallbacks = false;
}

auto WorkspacePage::loadSelectedView() -> void {
    const auto name = getSelectedViewName();
    if (name.isEmpty())
        return;

    const auto loaded = viewStore.loadView(name);
    if (loaded.isVoid() || ! canvas.fromVar(loaded)) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Load View",
                                               "Could not load view \"" + name + "\".");
        return;
    }

    currentViewName = name;
    canvas.setTextScale(name == UiConstants::workspacePerformanceViewName ? UiConstants::performanceTextScale : 1.0f);
    saveButton.setEnabled(true);
    clearDirty();
}

auto WorkspacePage::performSave(const juce::String &viewName) -> void {
    if (! viewStore.saveView(viewName, canvas.toVar())) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Save View",
                                               "Could not save view \"" + viewName + "\".");
        return;
    }

    currentViewName = viewName;
    canvas.setTextScale(viewName == UiConstants::workspacePerformanceViewName ? UiConstants::performanceTextScale
                                                                              : 1.0f);
    refreshViewCombo(viewName);
    clearDirty();
}

auto WorkspacePage::confirmOverwriteThenSave(const juce::String &viewName) -> void {
    juce::Component::SafePointer<WorkspacePage> safeThis(this);
    juce::AlertWindow::showAsync(
        juce::MessageBoxOptions()
            .withIconType(juce::AlertWindow::QuestionIcon)
            .withTitle(UiConstants::workspaceOverwriteSaveTitle)
            .withMessage(juce::String(UiConstants::workspaceOverwriteSaveMessagePrefix) + viewName
                         + UiConstants::workspaceOverwriteSaveMessageSuffix)
            .withButton(UiConstants::workspaceOverwriteConfirmButton)
            .withButton(UiConstants::workspaceOverwriteCancelButton),
        [safeThis, viewName](int result) {
            if (safeThis == nullptr || result != UiConstants::workspaceOverwriteConfirmResult)
                return;
            safeThis->performSave(viewName);
        });
}

auto WorkspacePage::saveCurrentView() -> void {
    if (currentViewName.isEmpty()) {
        promptSaveAs();
        return;
    }

    if (viewStore.viewExists(currentViewName))
        confirmOverwriteThenSave(currentViewName);
    else
        performSave(currentViewName);
}

auto WorkspacePage::promptSaveAs() -> void {
    auto *dialog = new juce::AlertWindow(UiConstants::workspaceSaveAsDialogTitle,
                                         UiConstants::workspaceSaveAsDialogMessage,
                                         juce::AlertWindow::QuestionIcon);
    dialog->addTextEditor(UiConstants::workspaceSaveAsNameFieldId, currentViewName,
                          UiConstants::workspaceSaveAsNameFieldLabel);
    dialog->addButton(UiConstants::workspaceSaveAsConfirmButton,
                      UiConstants::workspaceSaveAsConfirmResult);
    dialog->addButton(UiConstants::workspaceSaveAsCancelButton,
                      UiConstants::workspaceSaveAsCancelResult);

    juce::Component::SafePointer<WorkspacePage> safeThis(this);
    dialog->enterModalState(
        true,
        juce::ModalCallbackFunction::create([safeThis, dialog](int result) {
            std::unique_ptr<juce::AlertWindow> cleanup(dialog);
            if (safeThis == nullptr || result != UiConstants::workspaceSaveAsConfirmResult)
                return;

            const auto rawName =
                dialog->getTextEditorContents(UiConstants::workspaceSaveAsNameFieldId);
            safeThis->applySaveAsName(rawName);
        }),
        true);
}

auto WorkspacePage::applySaveAsName(const juce::String &rawName) -> void {
    auto name = rawName.trim();
    name = name.replaceCharacter('/', '_').replaceCharacter('\\', '_');

    if (name.isEmpty()) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon, "Save View As",
                                               "View name cannot be empty.");
        return;
    }

    if (viewStore.viewExists(name))
        confirmOverwriteThenSave(name);
    else
        performSave(name);
}

auto WorkspacePage::promptNewView() -> void {
    auto *dialog = new juce::AlertWindow(UiConstants::workspaceNewViewDialogTitle,
                                         UiConstants::workspaceNewViewDialogMessage,
                                         juce::AlertWindow::QuestionIcon);
    dialog->addTextEditor(UiConstants::workspaceSaveAsNameFieldId, {},
                          UiConstants::workspaceSaveAsNameFieldLabel);
    dialog->addButton(UiConstants::workspaceNewViewConfirmButton,
                      UiConstants::workspaceSaveAsConfirmResult);
    dialog->addButton(UiConstants::workspaceNewViewCancelButton,
                      UiConstants::workspaceSaveAsCancelResult);

    juce::Component::SafePointer<WorkspacePage> safeThis(this);
    dialog->enterModalState(
        true,
        juce::ModalCallbackFunction::create([safeThis, dialog](int result) {
            std::unique_ptr<juce::AlertWindow> cleanup(dialog);
            if (safeThis == nullptr || result != UiConstants::workspaceSaveAsConfirmResult)
                return;

            const auto rawName =
                dialog->getTextEditorContents(UiConstants::workspaceSaveAsNameFieldId);
            safeThis->applyNewViewName(rawName);
        }),
        true);
}

auto WorkspacePage::applyNewViewName(const juce::String &rawName) -> void {
    auto name = rawName.trim();
    name = name.replaceCharacter('/', '_').replaceCharacter('\\', '_');

    if (name.isEmpty()) {
        juce::AlertWindow::showMessageBoxAsync(juce::AlertWindow::WarningIcon,
                                               UiConstants::workspaceNewViewDialogTitle,
                                               "View name cannot be empty.");
        return;
    }

    if (! viewStore.viewExists(name)) {
        canvas.beginViewLayout();
        canvas.endViewLayout();
        performSave(name);
        return;
    }

    juce::Component::SafePointer<WorkspacePage> safeThis(this);
    juce::AlertWindow::showAsync(
        juce::MessageBoxOptions()
            .withIconType(juce::AlertWindow::QuestionIcon)
            .withTitle(UiConstants::workspaceOverwriteSaveTitle)
            .withMessage(juce::String(UiConstants::workspaceOverwriteSaveMessagePrefix) + name
                         + UiConstants::workspaceOverwriteSaveMessageSuffix)
            .withButton(UiConstants::workspaceOverwriteConfirmButton)
            .withButton(UiConstants::workspaceOverwriteCancelButton),
        [safeThis, name](int result) {
            if (safeThis == nullptr || result != UiConstants::workspaceOverwriteConfirmResult)
                return;
            safeThis->canvas.beginViewLayout();
            safeThis->canvas.endViewLayout();
            safeThis->performSave(name);
        });
}

auto WorkspacePage::paint(juce::Graphics &g) -> void {
    g.fillAll(UiConstants::workspacePageBackground);

    const auto toolbarBounds = toolbar.getBounds();
    g.setColour(UiConstants::workspaceToolbarBackground);
    g.fillRect(toolbarBounds);
    g.setColour(UiConstants::workspaceToolbarDivider);
    g.drawLine(
        (float) toolbarBounds.getX(),
        (float) toolbarBounds.getBottom() - UiConstants::workspaceToolbarDividerPixelCenterOffset,
        (float) toolbarBounds.getRight(),
        (float) toolbarBounds.getBottom() - UiConstants::workspaceToolbarDividerPixelCenterOffset,
        UiConstants::workspaceToolbarDividerThickness);
}

auto WorkspacePage::resized() -> void {
    auto bounds = getLocalBounds();
    toolbar.setBounds(bounds.removeFromTop(UiConstants::workspaceToolbarHeight));
    canvas.setBounds(bounds);

    auto bar = toolbar.getLocalBounds().reduced(
        UiConstants::workspaceToolbarPaddingX,
        UiConstants::workspaceToolbarPaddingY);
    toolbarLabel.setBounds(bar.removeFromLeft(UiConstants::workspaceToolbarTitleWidth + 12));
    bar.removeFromLeft(UiConstants::workspaceToolbarTitleTrailingGap);

    addButton.setBounds(bar.removeFromLeft(UiConstants::workspaceToolbarButtonWidth));
    bar.removeFromLeft(UiConstants::workspaceToolbarControlGap);
    viewCombo.setBounds(bar.removeFromLeft(UiConstants::workspaceToolbarViewComboWidth));
    bar.removeFromLeft(UiConstants::workspaceToolbarControlGap);
    newViewButton.setBounds(bar.removeFromLeft(UiConstants::workspaceToolbarNewViewButtonWidth));
    bar.removeFromLeft(UiConstants::workspaceToolbarControlGap);
    saveButton.setBounds(bar.removeFromLeft(UiConstants::workspaceToolbarButtonWidth));
    bar.removeFromLeft(UiConstants::workspaceToolbarControlGap);
    saveAsButton.setBounds(bar.removeFromLeft(UiConstants::workspaceToolbarSaveAsButtonWidth));
    bar.removeFromLeft(UiConstants::workspaceToolbarControlGap);
    setDefaultButton.setBounds(bar.removeFromLeft(UiConstants::workspaceToolbarSetDefaultButtonWidth));
}
