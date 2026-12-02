#pragma once

#include <JuceHeader.h>

#include <optional>

class WorkspaceCanvas;

namespace views {

struct PerformanceView {
    static auto applyTo(WorkspaceCanvas &canvas) -> void;
    static auto fitDefaultPanel(juce::Rectangle<int> design, int width, int height)
        -> std::optional<juce::Rectangle<int>>;
};

} // namespace views
