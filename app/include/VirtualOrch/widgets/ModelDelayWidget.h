#pragma once

#include <JuceHeader.h>

#include <vector>

#include "VirtualOrch/reduction/HybridGroupReductionTransformer.h"
#include "VirtualOrch/widgets/WorkspaceWidget.h"

class AppSession;

/**
 * Model Delay (Dec 6 2026): how early or late Hybrid v1.6's notes go out, live.
 *   - top: every note of the last 30 s at the time it was sent, by its lead (onset - clock when sent; below the line
 *     = late), model 2 in colour (green early, red late), model 1 grey;
 *   - bottom: model 2's step times (one R66 step: a proposal, a decision, or a held chord's top-8 search);
 *   - header: model 2's median / worst lead over the last 10 s, its step times, and whether its KV cache is on the GPU.
 */
class ModelDelayView : public juce::Component {
public:
    auto setData(std::vector<HybridGroupReductionTransformer::DelaySample> notes,
                 std::vector<HybridGroupReductionTransformer::StepSample> steps, int64_t nowMs, bool active,
                 bool deviceKv, bool model2Now) -> void;
    auto paint(juce::Graphics &g) -> void override;

    static constexpr int64_t kWindowMs = 30000;
    static constexpr int kLeadMaxMs = 1000, kLeadMinMs = -2000, kStepMaxMs = 500;

private:
    std::vector<HybridGroupReductionTransformer::DelaySample> notes;
    std::vector<HybridGroupReductionTransformer::StepSample> steps;
    int64_t now = 0;
    bool v16 = false, gpuKv = false, onModel2 = false;
};

class ModelDelayWidget : public WorkspaceWidget, private juce::Timer {
public:
    explicit ModelDelayWidget(AppSession &session);
    ~ModelDelayWidget() override;

    auto resized() -> void override;

private:
    auto timerCallback() -> void override;

    AppSession &session;
    ModelDelayView view;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ModelDelayWidget)
};
