#pragma once

#include <atomic>

/**
 * App-wide switches that used to be fixed in the code and are now user settings (Nov 25 2026, Joel). Shown in the
 * Settings widget, saved in settings.xml ("userSettings") by AppSession::saveUserSettings, loaded at startup.
 * JUCE-free so the OT's combo rules (IodPretrainedTypes) can read them.
 *
 * The reduction models' logit adjustments (pitch / duration / onset gap, LogitTD) are not here: they are the active
 * transformer's own switches (RtLogitAdjustments), saved in presets; the Settings widget edits them in place.
 */
struct UserSettings {
    /** OT: an outer voice may only shift outward (lowest note down, highest up); inner notes keep their octave. */
    static constexpr bool kOuterVoicesOutwardDefault = true;
    /** OT: at most one instrument per octave shift (-1 / 0 / +1) for a note, across all families. */
    static constexpr bool kOneInstrumentPerOctaveDefault = true;
    /** Score viewer: draw the key signature (accidentals only where a note departs from it). */
    static constexpr bool kShowKeySignatureDefault = false;
    /** v1.4 simultaneous model "hybrid" (Nov 27 2026, viewer trial): its free notes one monophonic line (single notes,
     *  no overlap, C#4 and up), its WAIT-fired notes unrestricted. The default since Nov 30 2026 (Joel). */
    static constexpr bool kSimultaneousHybridDefault = false; // Dec 5 2026 (layout 6): one simultaneous mode, AUTO (no cap)
    /** Hybrid v1.4: model 1 (the piano-silent model) draws only while the piano is silent (Joel, Nov 29 2026): while the
     *  pianist plays it draws nothing, and its drawn-ahead notes are cut when the piano starts, so model 2 alone plays with
     *  the pianist. Model 1's groups, drawn seconds ahead without knowing the piano, clashed with it (a C major on the
     *  piano's F major) and with model 2's fires. The switching itself is v1.2's (HybridChordTokenReductionTransformer). */
    static constexpr bool kSilentModelOnlyInSilenceDefault = true;

    [[nodiscard]] static auto outerVoicesOutward() -> bool { return outerVoicesOutwardFlag.load(std::memory_order_relaxed); }
    static auto setOuterVoicesOutward(bool on) -> void { outerVoicesOutwardFlag.store(on, std::memory_order_relaxed); }

    [[nodiscard]] static auto oneInstrumentPerOctave() -> bool {
        return oneInstrumentPerOctaveFlag.load(std::memory_order_relaxed);
    }
    static auto setOneInstrumentPerOctave(bool on) -> void { oneInstrumentPerOctaveFlag.store(on, std::memory_order_relaxed); }

    [[nodiscard]] static auto simultaneousHybrid() -> bool { return simultaneousHybridFlag.load(std::memory_order_relaxed); }
    static auto setSimultaneousHybrid(bool on) -> void { simultaneousHybridFlag.store(on, std::memory_order_relaxed); }

    /** v1.4 model 2 (Nov 29 2026, default on): after a LATE, the next piano onset fires the chord, whatever the LATE's d
     *  (in 10 hybrid renders: fires that used a precomputed chord 30% -> 59%). */
    [[nodiscard]] static auto lateAnyOnset() -> bool { return lateAnyOnsetFlag.load(std::memory_order_relaxed); }
    static auto setLateAnyOnset(bool on) -> void { lateAnyOnsetFlag.store(on, std::memory_order_relaxed); }

    [[nodiscard]] static auto silentModelOnlyInSilence() -> bool {
        return silentModelOnlyInSilenceFlag.load(std::memory_order_relaxed);
    }
    static auto setSilentModelOnlyInSilence(bool on) -> void { silentModelOnlyInSilenceFlag.store(on, std::memory_order_relaxed); }

    [[nodiscard]] static auto showKeySignature() -> bool { return showKeySignatureFlag.load(std::memory_order_relaxed); }
    static auto setShowKeySignature(bool on) -> void { showKeySignatureFlag.store(on, std::memory_order_relaxed); }

    /** Back to the defaults above. */
    static auto resetToDefaults() -> void {
        setOuterVoicesOutward(kOuterVoicesOutwardDefault);
        setOneInstrumentPerOctave(kOneInstrumentPerOctaveDefault);
        setShowKeySignature(kShowKeySignatureDefault);
        setSimultaneousHybrid(kSimultaneousHybridDefault);
        setSilentModelOnlyInSilence(kSilentModelOnlyInSilenceDefault);
    }

private:
    static inline std::atomic<bool> outerVoicesOutwardFlag{kOuterVoicesOutwardDefault};
    static inline std::atomic<bool> oneInstrumentPerOctaveFlag{kOneInstrumentPerOctaveDefault};
    static inline std::atomic<bool> showKeySignatureFlag{kShowKeySignatureDefault};
    static inline std::atomic<bool> simultaneousHybridFlag{kSimultaneousHybridDefault};
    static inline std::atomic<bool> lateAnyOnsetFlag{true}; // default on (Joel, Nov 29 2026)
    static inline std::atomic<bool> silentModelOnlyInSilenceFlag{kSilentModelOnlyInSilenceDefault};
};
