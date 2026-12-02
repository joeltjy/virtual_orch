#include "VirtualOrch/views/PerformanceView.h"

#include "VirtualOrch/ui/UiConstants.h"
#include "VirtualOrch/ui/WorkspaceCanvas.h"

#include <array>

namespace views {

namespace {

using namespace UiConstants;

struct Panel {
    const char *type;
    juce::Rectangle<int> bounds;
    int row, column, columns;
};

auto panels() -> std::array<Panel, 8> {
    constexpr int gap = workspacePerformanceViewGap;
    constexpr int left = workspacePerformanceViewScoreX;
    constexpr int width = workspacePerformanceViewScoreWidth;
    constexpr int bottomY = workspacePerformanceViewBottomY;
    constexpr int bottomHeight = workspacePerformanceViewBottomHeight;
    const auto bottomPanel = [](const char *type, int column) -> Panel {
        constexpr int columns = 5;
        constexpr int available = width - (columns - 1) * gap;
        const int start = column * available / columns;
        const int end = (column + 1) * available / columns;
        return {type, {left + start + column * gap, bottomY, end - start, bottomHeight}, 2, column, columns};
    };
    return {{
        {workspaceWidgetTypeActiveInstruments,
         {workspacePerformanceViewLaunchpadX, workspacePerformanceViewLaunchpadY,
          workspacePerformanceViewLaunchpadWidth, workspacePerformanceViewLaunchpadHeight}, 0, 1, 2},
        {workspaceWidgetTypeScore, {left, workspacePerformanceViewScoreY, width,
                                   workspacePerformanceViewScoreHeight}, 1, 0, 1},
        {workspaceWidgetTypeInstrumentActiveLight,
         {workspacePerformanceViewSeatingX, workspacePerformanceViewSeatingY,
          workspacePerformanceViewSeatingWidth, workspacePerformanceViewSeatingHeight}, 0, 0, 2},
        bottomPanel(workspaceWidgetTypeGeneration, 0),
        bottomPanel(workspaceWidgetTypeOrchestrationOutputVisualizer, 1),
        bottomPanel(workspaceWidgetTypeInstrumentGroupActivity, 2),
        bottomPanel(workspaceWidgetTypeTdViewer, 3),
        bottomPanel(workspaceWidgetTypeUserSelection, 4)
    }};
}

} // namespace

auto PerformanceView::applyTo(WorkspaceCanvas &canvas) -> void {
    canvas.beginViewLayout();
    for (const auto &panel : panels())
        canvas.placeWidgetOfType(panel.type, panel.bounds);
    canvas.endViewLayout();
}

auto PerformanceView::fitDefaultPanel(juce::Rectangle<int> design, int width, int height)
    -> std::optional<juce::Rectangle<int>> {
    static const auto defaults = panels();
    for (const auto &panel : defaults) {
        if (panel.bounds != design)
            continue;

        constexpr int gap = workspacePerformanceViewGap;
        const auto fit = [](int position, int length, int available, int reference, int index, int count) {
            const int reserved = (count + 1) * gap;
            const int leading = (index + 1) * gap;
            const float scale = static_cast<float>(available - reserved) / static_cast<float>(reference - reserved);
            const int start = juce::roundToInt((position - leading) * scale);
            const int end = juce::roundToInt((position - leading + length) * scale);
            return std::pair{start + leading, end - start};
        };
        if (width <= (panel.columns + 1) * gap || height <= 4 * gap)
            return std::nullopt;
        auto [x, w] = fit(design.getX(), design.getWidth(), width, workspaceLayoutReferenceWidth,
                          panel.column, panel.columns);
        if (panel.row == 2) {
            const int available = width - (panel.columns + 1) * gap;
            const int start = panel.column * available / panel.columns;
            const int end = (panel.column + 1) * available / panel.columns;
            x = start + (panel.column + 1) * gap;
            w = end - start;
        }
        const auto [y, h] = fit(design.getY(), design.getHeight(), height, workspaceLayoutReferenceHeight,
                                panel.row, 3);
        return juce::Rectangle<int>{x, y, w, h};
    }
    return std::nullopt;
}

} // namespace views
