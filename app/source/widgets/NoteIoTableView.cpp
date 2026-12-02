#include "VirtualOrch/widgets/NoteIoTableView.h"

#include "VirtualOrch/GeneralMidiInstruments.h"
#include "VirtualOrch/InstrumentConstants.h"
#include "VirtualOrch/InstrumentUiColours.h"
#include "VirtualOrch/ui/UiConstants.h"
#include "VirtualOrch/widgets/VoiceIdUiColours.h"

NoteIoTableView::NoteIoTableView(bool showChannelIn, bool fitColumnsIn)
    : showChannel(showChannelIn), fitColumns(fitColumnsIn) {
    table.setModel(this);
    table.setColour(juce::ListBox::backgroundColourId, UiConstants::pianoRollBackground);
    const auto addColumn = [this](const char *name, int id, int width, int minWidth, int maxWidth) {
        table.getHeader().addColumn(name, id, width, fitColumns ? 1 : minWidth,
                                    fitColumns ? -1 : maxWidth, juce::TableHeaderComponent::notSortable);
    };
    addColumn(UiConstants::workspaceNoteIoOnsetColumn, onsetColumn, 70, 40, 140);
    addColumn(UiConstants::workspaceNoteIoDurColumn, durColumn, 70, 40, 140);
    addColumn(UiConstants::workspaceNoteIoPitchColumn, pitchColumn, 60, 40, 100);
    addColumn(UiConstants::workspaceNoteIoVelocityColumn, velocityColumn, 60, 40, 100);
    addColumn(UiConstants::workspaceNoteIoProgramColumn, programColumn, 140, 80, 400);
    if (showChannel) {
        table.getHeader().addColumn(UiConstants::workspaceNoteIoChannelColumn,
                                    channelColumn,
                                    60,
                                    40,
                                    100,
                                    juce::TableHeaderComponent::notSortable);
    }
    if (fitColumns)
        table.getViewport()->setScrollBarsShown(true, false);
    table.setHeaderHeight(22);
    table.setRowHeight(20);
    addAndMakeVisible(table);
}

auto NoteIoTableView::setRows(std::vector<NoteIoRow> newRows) -> void {
    rows = std::move(newRows);
    table.updateContent();
    if (fitColumns)
        fitColumnsToViewport();
    table.repaint();
}

auto NoteIoTableView::setProgramColumnAsVoiceId(bool enabled) -> void {
    if (programColumnAsVoiceId == enabled)
        return;
    programColumnAsVoiceId = enabled;
    table.getHeader().setColumnName(
        programColumn,
        enabled ? UiConstants::workspaceNoteIoVoiceColumn
                : UiConstants::workspaceNoteIoProgramColumn);
    table.repaint();
}

auto NoteIoTableView::resized() -> void {
    table.setBounds(getLocalBounds());
    if (fitColumns)
        fitColumnsToViewport();
}

void NoteIoTableView::fitColumnsToViewport() {
    auto &header = table.getHeader();
    const int width = table.getVisibleContentWidth();
    if (width < 10 || header.getTotalWidth() == width)
        return;

    const bool compact = width < 230;
    header.setColumnName(onsetColumn, compact ? "onset" : UiConstants::workspaceNoteIoOnsetColumn);
    header.setColumnName(durColumn, compact ? "dur" : UiConstants::workspaceNoteIoDurColumn);
    header.setColumnName(velocityColumn, compact ? "vel" : UiConstants::workspaceNoteIoVelocityColumn);

    const int onset = width * 17 / 100;
    const int duration = width * 16 / 100;
    const int pitch = width * 14 / 100;
    const int velocity = width * 15 / 100;
    header.setColumnWidth(onsetColumn, onset);
    header.setColumnWidth(durColumn, duration);
    header.setColumnWidth(pitchColumn, pitch);
    header.setColumnWidth(velocityColumn, velocity);
    header.setColumnWidth(programColumn, width - onset - duration - pitch - velocity);
}

auto NoteIoTableView::getNumRows() -> int {
    return static_cast<int>(rows.size());
}

auto NoteIoTableView::paintRowBackground(juce::Graphics &g,
                                         int /*rowNumber*/,
                                         int width,
                                         int height,
                                         bool rowIsSelected) -> void {
    g.fillAll(rowIsSelected ? UiConstants::pianoRollBackground.brighter(0.08f)
                            : UiConstants::pianoRollBackground);
    juce::ignoreUnused(width, height);
}

auto NoteIoTableView::formatSeconds(int32_t centiseconds) -> juce::String {
    return juce::String(static_cast<double>(centiseconds) / 100.0, 2);
}

auto NoteIoTableView::programNameForLocalId(int32_t localInstrumentId) -> juce::String {
    if (localInstrumentId < 0)
        return "-";
    if (const auto gmId = InstrumentConstants::toGmInstrumentId(localInstrumentId))
        return GeneralMidiInstruments::nameForId(*gmId);
    return "Local " + juce::String(localInstrumentId);
}

auto NoteIoTableView::paintCell(juce::Graphics &g,
                                int rowNumber,
                                int columnId,
                                int width,
                                int height,
                                bool /*rowIsSelected*/) -> void {
    if (rowNumber < 0 || static_cast<size_t>(rowNumber) >= rows.size())
        return;

    const auto &row = rows[static_cast<size_t>(rowNumber)];
    juce::String text;
    switch (columnId) {
        case onsetColumn:
            text = formatSeconds(row.onset);
            break;
        case durColumn:
            text = row.durationCs < 0 ? juce::String("-") : formatSeconds(row.durationCs);
            break;
        case pitchColumn:
            text = juce::String(row.pitch);
            break;
        case velocityColumn:
            text = juce::String(row.velocity);
            break;
        case programColumn:
            if (programColumnAsVoiceId)
                text = row.localInstrumentId < 0 ? juce::String("-")
                                                : juce::String(row.localInstrumentId);
            else
                text = programNameForLocalId(row.localInstrumentId);
            break;
        case channelColumn:
            text = row.channel < 0 ? juce::String("-") : juce::String(row.channel);
            break;
        default:
            break;
    }

    if (columnId == programColumn) {
        g.setColour(programColumnAsVoiceId
                        ? VoiceIdUiColours::forVoiceId(row.localInstrumentId)
                        : InstrumentUiColours::forLocalInstrument(row.localInstrumentId));
    } else {
        g.setColour(UiConstants::workspaceWidgetTitleTextColour);
    }
    g.setFont(13.0f);
    if (fitColumns) {
        const auto bounds = juce::Rectangle<int>(0, 0, width, height).reduced(2, 0);
        g.drawFittedText(text, bounds, juce::Justification::centredLeft, 1, 0.65f);
    } else {
        g.drawText(text, 4, 0, width - 8, height, juce::Justification::centredLeft, true);
    }
}
