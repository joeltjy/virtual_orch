#pragma once

#include <JuceHeader.h>

#include <cstdint>
#include <optional>
#include <utility>
#include <unordered_map>
#include <vector>

#include "VirtualOrch/leadsheet/LeadSheetEngraving.h"
#include "VirtualOrch/leadsheet/LeadSheetRunner.h"
#include "VirtualOrch/widgets/WorkspaceWidget.h"

class AppSession;
class ReductionTransformer;

/**
 * The lead-sheet score viewer: a C++ port of the browser prototype (orchestration/leadsheet/viewer). A
 * scrolling grand staff with the nowbar at 72 % of the width (6.4 staff spaces per beat, as the prototype's
 * 64 px at 10 px spaces): left of it what algorithm A has committed (the melody quantized, beamed and tied,
 * chord symbols in two rows), grey heads for notes heard but not yet placed; clefs, key signature and time
 * signature in a gutter at the left. Spacing is proportional to time (VexFlow's formatter is not ported);
 * a note's head reaches the nowbar at its own time.
 */
class LeadSheetView : public juce::Component {
public:
    LeadSheetView();

    /** The lead sheet to draw: none while fewer than two beats are committed. */
    auto setFrame(std::optional<leadsheet::ViewState> state, leadsheet::Engraving engraving) -> void;
    /**
     * The look-ahead readout (status line): how far past the clock the generation is tracked and how far the
     * committed lead sheet reaches (s; negative = behind the nowbar). None: nothing committed yet.
     */
    auto setLookAhead(std::optional<std::pair<double, double>> aheadAndCommitted) -> void { lookAhead = aheadAndCommitted; }
    /** Larger chord symbols for an audience. */
    auto setTextScale(float scale) -> void { textScale = scale; repaint(); }
    auto paint(juce::Graphics &g) -> void override;

private:
    auto drawAccidental(juce::Graphics &g, int accidental, float headLeftX, float cy, float s) -> void;
    static auto drawGlyph(juce::Graphics &g, const juce::Path &glyph, float height, float cx, float cy) -> void;

    juce::Font musicFont;
    juce::Path sharpSign, flatSign, naturalSign;
    juce::Path trebleClef, bassClef, brace;
    juce::Path blackHead, halfHead, wholeHead;
    juce::Path quarterRest, eighthRest, sixteenthRest, thirtySecondRest;
    float textScale = 1.0f;
    std::optional<std::pair<double, double>> lookAhead;
    std::optional<leadsheet::ViewState> state;
    leadsheet::Engraving engraving;
};

class ScoreWidget : public WorkspaceWidget, private juce::Timer {
public:
    explicit ScoreWidget(AppSession &session);
    ~ScoreWidget() override;

    auto resized() -> void override;

protected:
    auto textScaleChanged() -> void override { view.setTextScale(getTextScale()); }

private:
    auto timerCallback() -> void override;
    /** Start over from nothing: a clock jump back, another reduction. */
    auto resetRun() -> void;
    /** Notes already handed to the tracker were cut: drop them and replay the rest of the run. */
    auto replayWithout(const std::vector<int32_t> &cut) -> void;

    struct Fed {
        int32_t onsetCs = 0; // app clock
        int32_t durCs = 0;
        int pitch = 60;
        int velocity = 80;
        bool released = false;
    };

    AppSession &session;
    LeadSheetView view;
    juce::ToggleButton keySignatureToggle{"Key signature"};
    juce::TextButton modesButton{"Show in..."}; // the modes the viewer is shown in (UserSettings::scoreViewerModes)
    juce::Label offLabel;                       // shown instead of the score in the other modes
    /** The current mode's bit (UserSettings::ScoreViewerMode) and its name. */
    [[nodiscard]] auto currentViewerMode() const -> std::pair<int, juce::String>;
    leadsheet::LeadSheetRunner runner{leadsheet::liveTrackerParams()}; // steady model timing (Dec 5 2026)
    leadsheet::KeyTimeline keyTimeline;
    const ReductionTransformer *reduction = nullptr; // the reduction the run belongs to
    // every note handed to the tracker in this run, kept for a replay after a cut (the reduction's own
    // history holds only its last few hundred notes)
    std::unordered_map<int32_t, Fed> fed;
    std::vector<int32_t> fedOrder;                    // hand-over order (onset, pitch)
    std::vector<int32_t> open;                        // handed over, not yet released
    std::unordered_map<int32_t, size_t> rowIndex;     // noteId -> index in rows
    std::vector<leadsheet::NoteRow> rows;             // heard notes (onset <= now), cs relative to originCs
    std::optional<int32_t> originCs;
    // the chord key handed to the tracker, and every change of it in this run (replayed after a cut)
    std::optional<leadsheet::chords::KeyContext> sentKey;
    std::vector<std::pair<double, std::optional<leadsheet::chords::KeyContext>>> keyChanges;                  // the clock at tracker time 0 (1 s before the first note)
    int32_t lastNowCs = INT32_MIN;
    int32_t lastEndCs = 0;                            // latest note end heard (relative)
    std::vector<leadsheet::LeadSheetRunner::FutureNote> lastFuture; // the look-ahead last handed to the runner
    double lastFutureHorizon = -1.0;
    bool staleOk = false; // after a cut, the previous run stays up until the replay publishes (same origin)

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ScoreWidget)
};
