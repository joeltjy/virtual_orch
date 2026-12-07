#include "VirtualOrch/widgets/ModelDelayWidget.h"

#include <algorithm>

#include "VirtualOrch/AppSession.h"
#include "VirtualOrch/ui/UiConstants.h"

namespace {

const juce::Colour kEarly{0xff2ecc71}, kLate{0xffe74c3c}, kModel1{juce::Colours::grey}, kStep{0xff5dade2};

auto median(std::vector<float> v) -> float {
    if (v.empty())
        return 0.0f;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

} // namespace

auto ModelDelayView::setData(std::vector<HybridGroupReductionTransformer::DelaySample> n,
                             std::vector<HybridGroupReductionTransformer::StepSample> s, int64_t nowMs, bool active,
                             bool deviceKv, bool model2Now) -> void {
    notes = std::move(n);
    steps = std::move(s);
    now = nowMs;
    v16 = active;
    gpuKv = deviceKv;
    onModel2 = model2Now;
    repaint();
}

auto ModelDelayView::paint(juce::Graphics &g) -> void {
    auto area = getLocalBounds().toFloat().reduced(6.0f);
    g.setFont(juce::Font(12.0f, juce::Font::bold));
    g.setColour(UiConstants::workspaceWidgetTitleTextColour);
    if (! v16) {
        g.drawFittedText("Hybrid v1.6 is not the active reduction", area.toNearestInt(), juce::Justification::centred, 2);
        return;
    }
    // header: the last 10 s of model 2
    std::vector<float> leads, stepMs;
    for (const auto &d: notes)
        if (d.model2 && d.wallMs >= now - 10000)
            leads.push_back(static_cast<float>(d.leadCs) * 10.0f);
    for (const auto &st: steps)
        if (st.wallMs >= now - 10000)
            stepMs.push_back(st.ms);
    juce::String line1 = juce::String(onModel2 ? "model 2 playing" : "model 1 playing") + "   model 2 KV: "
                         + (gpuKv ? "GPU" : "host (slow)");
    juce::String line2 = "model 2, last 10 s: ";
    if (leads.empty()) {
        line2 += "no notes";
    } else {
        line2 += juce::String(static_cast<int>(leads.size())) + " notes, lead median "
                 + juce::String(juce::roundToInt(median(leads))) + " ms, worst "
                 + juce::String(juce::roundToInt(*std::min_element(leads.begin(), leads.end()))) + " ms";
    }
    if (! stepMs.empty())
        line2 += "   step median " + juce::String(median(stepMs), 1) + " ms, max "
                 + juce::String(*std::max_element(stepMs.begin(), stepMs.end()), 0) + " ms";
    g.drawFittedText(line1, area.removeFromTop(16.0f).toNearestInt(), juce::Justification::centredLeft, 1, 0.7f);
    g.setFont(juce::Font(11.0f));
    g.drawFittedText(line2, area.removeFromTop(16.0f).toNearestInt(), juce::Justification::centredLeft, 1, 0.7f);
    area.removeFromTop(4.0f);

    const auto xOf = [&](juce::Rectangle<float> r, int64_t w) {
        return r.getX() + r.getWidth() * static_cast<float>(w - (now - kWindowMs)) / static_cast<float>(kWindowMs);
    };
    // the leads
    auto leadPlot = area.removeFromTop(area.getHeight() * 0.65f).withTrimmedLeft(42.0f);
    const auto yOfLead = [&](float ms) {
        const float c = std::clamp(ms, static_cast<float>(kLeadMinMs), static_cast<float>(kLeadMaxMs));
        return leadPlot.getY() + leadPlot.getHeight() * (static_cast<float>(kLeadMaxMs) - c)
                                     / static_cast<float>(kLeadMaxMs - kLeadMinMs);
    };
    g.setColour(juce::Colours::white.withAlpha(0.05f));
    g.fillRect(leadPlot);
    g.setFont(juce::Font(10.0f));
    for (const int ms: {kLeadMaxMs, 500, 0, -500, -1000, kLeadMinMs}) {
        const float y = yOfLead(static_cast<float>(ms));
        g.setColour(ms == 0 ? juce::Colours::white.withAlpha(0.6f) : juce::Colours::grey.withAlpha(0.25f));
        g.drawHorizontalLine(juce::roundToInt(y), leadPlot.getX(), leadPlot.getRight());
        g.setColour(juce::Colours::grey);
        g.drawText(juce::String(ms) + " ms", juce::Rectangle<float>(leadPlot.getX() - 42.0f, y - 6.0f, 40.0f, 12.0f),
                   juce::Justification::centredRight);
    }
    for (const auto &d: notes) {
        if (d.wallMs < now - kWindowMs)
            continue;
        const float ms = static_cast<float>(d.leadCs) * 10.0f;
        g.setColour(! d.model2 ? kModel1.withAlpha(0.6f) : ms < 0 ? kLate : kEarly);
        const float r = d.model2 ? 2.5f : 1.5f;
        g.fillEllipse(xOf(leadPlot, d.wallMs) - r, yOfLead(ms) - r, 2 * r, 2 * r);
    }
    g.setColour(juce::Colours::grey);
    g.drawText("lead when sent (below 0 = late)", leadPlot.reduced(4.0f), juce::Justification::topLeft);

    // model 2's step times
    area.removeFromTop(6.0f);
    auto stepPlot = area.withTrimmedLeft(42.0f).withTrimmedBottom(2.0f);
    g.setColour(juce::Colours::white.withAlpha(0.05f));
    g.fillRect(stepPlot);
    const auto yOfStep = [&](float ms) {
        return stepPlot.getBottom() - stepPlot.getHeight() * std::min(ms, static_cast<float>(kStepMaxMs)) / static_cast<float>(kStepMaxMs);
    };
    for (const int ms: {0, 100, kStepMaxMs}) {
        g.setColour(juce::Colours::grey);
        g.drawText(juce::String(ms) + " ms", juce::Rectangle<float>(stepPlot.getX() - 42.0f, yOfStep(static_cast<float>(ms)) - 6.0f, 40.0f, 12.0f),
                   juce::Justification::centredRight);
    }
    g.setColour(kStep);
    for (const auto &st: steps) {
        if (st.wallMs < now - kWindowMs || st.ms < 1.0f)
            continue;
        const float x = xOf(stepPlot, st.wallMs);
        g.drawVerticalLine(juce::roundToInt(x), yOfStep(st.ms), stepPlot.getBottom());
    }
    g.setColour(juce::Colours::grey);
    g.drawText("model 2 step times", stepPlot.reduced(4.0f), juce::Justification::topLeft);
}

ModelDelayWidget::ModelDelayWidget(AppSession &sessionIn)
    : WorkspaceWidget(UiConstants::workspaceModelDelayTitle, UiConstants::workspaceWidgetTypeModelDelay),
      session(sessionIn) {
    getContentComponent().addAndMakeVisible(view);
    startTimerHz(15);
    timerCallback();
}

ModelDelayWidget::~ModelDelayWidget() {
    stopTimer();
}

auto ModelDelayWidget::resized() -> void {
    WorkspaceWidget::resized();
    view.setBounds(getContentComponent().getLocalBounds());
}

auto ModelDelayWidget::timerCallback() -> void {
    const bool active = session.musicModelArch == MusicModelArch::DenseHybridV16;
    auto &hy = session.reductionTransformerHybridV16;
    if (! active) {
        view.setData({}, {}, juce::Time::currentTimeMillis(), false, false, false);
        return;
    }
    view.setData(hy.delaySamples(), hy.model2Steps(), juce::Time::currentTimeMillis(), true, hy.model2DeviceKv(),
                 ! hy.usesSilentModel());
}
