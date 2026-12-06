#pragma once

#include <JuceHeader.h>
#include "VirtualOrch/AppTime.h"
#include "VirtualOrch/DensitySplit.h"
#include "VirtualOrch/OpLog.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "Fifo.h"
#include "VirtualOrch/LaunchpadLighting.h"
#include "VirtualOrch/LaunchpadProgrammerMap.h"
#include "VirtualOrch/MoodPresets.h"
#include "VirtualOrch/RegisterMix.h"
#include "VirtualOrch/OrchestrationTransformer.h"
#include "VirtualOrch/PerformanceActivity.h"
#include "VirtualOrch/PolyphonyCap.h"
#include "VirtualOrch/RegisterRange.h"
#include "VirtualOrch/TemporalDensity.h"
#include "VirtualOrch/UserSettings.h"

/** Launchpad pad state + instrument updates.
 *
 *  Grid rows (row 0 = top of the 8x8):
 *    kModeRow (0)        Jam (col 0) / Accompaniment (col 1) / Step-in = Edit (col 2); the selected
 *                        one is lit
 *    kTdRow (1)          TD levels 8..128 (cols 0..4; 5, 6 unused); side = AUTO_TD toggle (the app starts with it on,
 *                        Nov 30 2026; tests / replay start off, at TD 8).
 *                        AUTO on: side green, levels unlit. AUTO off: side red, the
 *                        selected level lit. A level press turns AUTO off and selects it.
 *                        Only this class writes TemporalDensity.
 *    kInstrumentRowFirst (2..5)  layout 6 (Dec 5 2026): only the middle two rows of each side are pads:
 *                        row 3 = String Ensemble, Pizzicato, Tremolo; row 4 = Woodwinds (flute, oboe, clarinet,
 *                        bassoon), Brass (horn, trumpet, trombone, tuba), Timpani, ALL. A pad may control several
 *                        instruments (padMembers): a press turns them all on, or all off when all are on; it is lit
 *                        while any is on. Presets still set single instruments.
 *                        YOUR instruments in cols 0..3, the MODEL's in cols 4..7 (same layout).
 *                        The pads control your side in Edit and the model's side in Jam /
 *                        Accompaniment; presses on the other side are ignored. Controlled
 *                        side: family colour. Other side: yours grey, the model's dim.
 *                        Side of row 2 = FLUSH (Edit only): your instruments are added to the
 *                        model's (yours stay on). Side of row 3 = RESET (Edit only): every
 *                        model instrument switches off.
 *                        Row 4, col 3 of each side = ALL (Dec 1 2026; row 4 since layout 6): that side's
 *                        instruments all on, or all off if they already are (white while all on).
 *    kRegisterRow (6)    register LOW / MEDIUM / HIGH (cols 0..2) + AUTO side pad; a register
 *                        other than AUTO switches TD to AUTO (TD 4 for the model).
 *                        Cols 4..7 are free: the simultaneous modes MONO / HYBRID / AUTO are gone (layout 6,
 *                        Dec 5 2026: simultaneous playing has one mode, no cap).
 *    kPresetRow (7)      mood presets (MoodPresets), cols 0..7: a press sets the controlled
 *                        side's instruments, TD and register. Active preset bright, changed
 *                        since dimmer, others dimmest; pressing it again re-applies it.
 *                        Side = NO PRESET: back to AUTO, no restrictions (Dec 5 2026): the controlled
 *                        side's instruments all on, TD and register AUTO, no preset bounds / OD; lit white
 *                        while no preset is active, grey otherwise. A preset expires the same way once it
 *                        has been set for kPresetExpiryMs with no other preset pressed (tickPresetExpiry).
 *  Instrument pads: On (1) / Off (0), toggled on press; unmapped pads ignore presses.
 *  Instrument pad press → one InstrumentUpdate for that pad.
 *  Presses within kBurstMs on the same pad are ignored.
 *  Top-row CCs use `scene_callback(idx)` with idx = cc - 104 (0..7).
 *  App wiring: 0 (CC104) force restart (stop + start), 1 (CC105) RT pause, 2 (CC106) OT pause,
 *  3 (CC107) block the user's input from the reduction (ReductionInputGate); 4..7 unused.
 *  Pause and input-block buttons light red via setTopLed while on.
 */
class LaunchpadGrid {
public:
    /**
     * Which pad layout this is, written to the operation log (SESSION_START launchpad_layout) so
     * PAD_PRESS row / col can be read without knowing the date. 1 = the layout before Nov 2026
     * (input / model instrument rows); 2 = two-sided (your instruments cols 0-3, the model's 4-7,
     * presets on row 7). See NEW_LAUNCHPAD_LAYOUT.txt.
     */
    static constexpr int kLayoutVersion = 6; // 3: mode pads Jam / Accompaniment / Step-in; 4: HYBRID / AUTO pads, NO PRESET (Nov 30 2026); 5: ALL pads (Dec 1 2026); 6: the middle 2x4 with group pads, no MONO / HYBRID / AUTO, presets expire (Dec 5 2026)
    static constexpr int kRows = 8;
    static constexpr int kCols = 8;
    /** Right-hand side column (MIDI notes 19,29,...,89). */
    static constexpr int kSideCol = 9;
    static constexpr int kTopCcBase = 104;
    static constexpr int kTopCcCount = 8;
    static constexpr uint32_t kBurstMs = 100;

    static constexpr int kModeRow = 0;
    static constexpr int kTdRow = 1;
    /** Instrument rows: strings, woodwinds, brass, percussion. */
    static constexpr int kInstrumentRowFirst = 2;
    static constexpr int kInstrumentRowCount = 4;
    /** Each side's columns: yours 0..3, the model's 4..7. */
    static constexpr int kColsPerSide = 4;
    static constexpr int kUserColFirst = 0;
    static constexpr int kModelColFirst = kColsPerSide;
    // Jam, Accompaniment, Step-in from the left (Joel, Nov 30 2026; was Step-in, Jam, Accompaniment)
    static constexpr int kJamCol = 0;
    static constexpr int kAccompanimentCol = 1;
    static constexpr int kEditCol = 2;
    static constexpr int kFlushRow = kInstrumentRowFirst;
    static constexpr int kResetRow = kInstrumentRowFirst + 1;
    static constexpr int kTdLevelCount = static_cast<int>(TemporalDensity::kLevels.size());
    /** Row 6: pads 0..2 = register LOW / MEDIUM / HIGH, the side pad = AUTO register. */
    static constexpr int kRegisterRow = 6;
    static constexpr int kRegisterPadCount = 3;
    /** Row 6, col 4: was monophonic (max polyphony 1); no pad since layout 6 (kPolyphonyPadCount 0). */
    static constexpr int kAccompRow = kRegisterRow;
    static constexpr int kPolyphonyColFirst = 4;
    static constexpr int kPolyphonyPadCount = 0;
    /** Row 6, cols 4..6: the simultaneous modes MONO (= the polyphony pad) / HYBRID / AUTO. */
    enum class SimultaneousMode { Mono = 0, Hybrid = 1, Auto = 2 };
    static constexpr int kMonoCol = kPolyphonyColFirst;
    static constexpr int kHybridCol = kPolyphonyColFirst + 1;
    static constexpr int kSimultaneousAutoCol = kPolyphonyColFirst + 2;
    /** The local id NO PRESET leaves on (String Ensemble, AppSession kInstrumentPads). */
    static constexpr int32_t kNoPresetInstrument = 6;
    /** ALL (Dec 1 2026): row 4, col 3 of each side (layout 6, after Timpani) turns that side's instruments all on, or
     *  all off when they already are. */
    static constexpr int kAllRow = kInstrumentRowFirst + 2;
    static constexpr int kAllColInSide = 3;
    /** A preset set this long with no other preset pressed expires: back to NO PRESET (Dec 5 2026). */
    static constexpr uint32_t kPresetExpiryMs = 20000;
    /** Local instrument ids are below this (per-instrument state). */
    static constexpr int32_t kMaxLocalIds = 32;
    /** Bottom row: the mood presets. */
    static constexpr int kPresetRow = 7;
    static constexpr int kPresetCount = MoodPresets::kCount;

    /** Max polyphony changed (the app applies the cap). */
    using AccompanimentCallback = std::function<void()>;
    using GridCallback = std::function<void(int rowIdx, int colIdx, bool on)>;
    using SceneCallback = std::function<void(int idx)>;
    using ModeCallback = std::function<void(OrchestrationMode mode)>;
    /** Programmer-mode static LED: Note On ch1, velocity = palette colour. */
    using LedCallback = std::function<void(int midiNote, uint8_t paletteColour)>;

    GridCallback grid_callback;
    AccompanimentCallback accompaniment_callback;
    /** Every accepted user action on the grid (the console widget); MIDI thread. */
    std::function<void(const PerformanceActivity::LaunchpadAction &)> action_callback;
    SceneCallback scene_callback;
    /** Mode pad pressed; the app applies the mode and calls setSelectedMode. */
    ModeCallback mode_callback;
    /** A TD level pad or AUTO_TD was pressed (after TemporalDensity changed); the app cuts the future. */
    std::function<void()> td_callback;
    /** A register pad or AUTO was pressed (after RegisterRange changed); the app cuts the future. */
    std::function<void()> register_callback;
    /**
     * A mood preset was applied (index into MoodPresets::all(), after instruments, TD and
     * register changed); the app cuts the future once, as for TD / register.
     */
    std::function<void(int presetIndex)> preset_callback;
    LedCallback set_led;

    /** (row, col) → local instrument id (a group pad: its first member, for the colour); leave empty slots unmapped. */
    std::array<std::array<std::optional<int32_t>, kCols>, kRows> padInstruments{};
    /** (row, col) → every instrument the pad controls (layout 6 group pads); empty = padInstruments alone. */
    std::array<std::array<std::vector<int32_t>, kCols>, kRows> padMembers{};

    /** The instruments a pad controls. */
    [[nodiscard]] auto membersOf(int rowIdx, int colIdx) const -> std::vector<int32_t> {
        if (! isGridPad(rowIdx, colIdx))
            return {};
        const auto &m = padMembers[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
        if (! m.empty())
            return m;
        const auto &one = padInstruments[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
        return one.has_value() ? std::vector<int32_t>{*one} : std::vector<int32_t>{};
    }
    /** One instrument of one side is on. */
    [[nodiscard]] auto isInstrumentOn(InstrumentUpdateTarget side, int32_t localId) const -> bool {
        return localId >= 0 && localId < kMaxLocalIds
               && instOn[side == InstrumentUpdateTarget::User ? 0 : 1][static_cast<size_t>(localId)];
    }
    /** Set one instrument of one side (not a toggle): emits its InstrumentUpdate and relights its pad. */
    auto setInstrumentOn(InstrumentUpdateTarget side, int32_t localId, bool on) -> void {
        if (localId < 0 || localId >= kMaxLocalIds)
            return;
        auto &state = instOn[side == InstrumentUpdateTarget::User ? 0 : 1][static_cast<size_t>(localId)];
        if (state == on)
            return;
        state = on;
        InstrumentUpdate update;
        update.localInstrumentId = localId;
        update.target = side;
        update.state = on ? 1 : 0;
        if (instrumentUpdates != nullptr)
            instrumentUpdates->push(update);
        if (onInstrumentUpdate)
            onInstrumentUpdate(update);
        if (const auto pad = findPadForInstrument(side, localId)) {
            refreshPadLed(pad->first, pad->second);
            if (grid_callback)
                grid_callback(pad->first, pad->second, getEffectiveState(pad->first, pad->second) != 0);
        }
    }
    /**
     * Call often (the app: 10 Hz): a preset set kPresetExpiryMs ago with no other preset pressed since expires, as a
     * NO PRESET press does (preset_callback(-1) follows, so the app cuts the future as for a press). True if it did.
     */
    auto tickPresetExpiry(uint32_t nowMs) -> bool {
        if (getActivePreset() < 0 || presetSetMs == 0 || nowMs - presetSetMs < kPresetExpiryMs)
            return false;
        applyNoPreset();
        emitAction({PerformanceActivity::LaunchpadAction::Kind::NoPreset, 0, -2, false,
                    controlledTarget() == InstrumentUpdateTarget::Model});
        if (preset_callback)
            preset_callback(-1);
        return true;
    }

    CircularFifo<InstrumentUpdate> *instrumentUpdates = nullptr;

    /**
     * Invoked synchronously from emitPadUpdate (MIDI thread) so OT allowed sets update
     * without waiting for the next orchestration loop / ONNX return.
     */
    std::function<void(const InstrumentUpdate &)> onInstrumentUpdate;

    [[nodiscard]] auto getGridState(int rowIdx, int colIdx) const -> bool {
        if (! isGridPad(rowIdx, colIdx))
            return false;
        if (isInstrumentPad(rowIdx, colIdx)) // per instrument since layout 6: lit while any of its instruments is on
            return getEffectiveState(rowIdx, colIdx) != 0;
        return gridState[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
    }

    [[nodiscard]] auto getEffectiveState(int rowIdx, int colIdx) const -> uint8_t {
        if (! isGridPad(rowIdx, colIdx))
            return 0;
        if (const auto side = targetForPad(rowIdx, colIdx); side.has_value() && isInstrumentPad(rowIdx, colIdx)) {
            for (const int32_t id: membersOf(rowIdx, colIdx)) // a pad is lit while any of its instruments is on
                if (isInstrumentOn(*side, id))
                    return 1;
            return 0;
        }
        return static_cast<uint8_t>(
            gridState[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)] ? 1 : 0);
    }

    [[nodiscard]] auto isInstrumentPad(int rowIdx, int colIdx) const -> bool {
        return isGridPad(rowIdx, colIdx)
               && padInstruments[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)]
                      .has_value();
    }

    [[nodiscard]] static auto isInstrumentRow(int rowIdx) -> bool {
        return rowIdx >= kInstrumentRowFirst && rowIdx < kInstrumentRowFirst + kInstrumentRowCount;
    }

    /** User for cols 0..3 of the instrument rows, Model for cols 4..7, nullopt otherwise. */
    [[nodiscard]] static auto targetForPad(int rowIdx, int colIdx) -> std::optional<InstrumentUpdateTarget> {
        if (! isInstrumentRow(rowIdx) || colIdx < 0 || colIdx >= kCols)
            return std::nullopt;
        return colIdx < kModelColFirst ? InstrumentUpdateTarget::User : InstrumentUpdateTarget::Model;
    }

    /** The side the instrument pads control: yours in Edit, the model's in Jam / Accompaniment. */
    [[nodiscard]] auto controlledTarget() const -> InstrumentUpdateTarget {
        return getSelectedMode() == OrchestrationMode::Edit ? InstrumentUpdateTarget::User
                                                            : InstrumentUpdateTarget::Model;
    }

    /**
     * Whether presses on this side's instrument pads do anything: both sides in Edit
     * (Step-in), only the model's in Jam / Accompaniment.
     */
    [[nodiscard]] auto isSidePressable(InstrumentUpdateTarget side) const -> bool {
        return layout1.load(std::memory_order_relaxed) || getSelectedMode() == OrchestrationMode::Edit
               || side == controlledTarget();
    }

    /**
     * Log replay of sessions recorded with layout 1 (kLayoutVersion): presses are read as layout-1
     * pads (layout1Pad) and behave as they did then: both sides respond in every mode, and FLUSH
     * works in every mode and switches your pads off afterwards. Never set in the live app.
     */
    std::atomic<bool> layout1{false};
    /**
     * Log replay of sessions recorded before layout 3 (Nov 30 2026): their mode pads were Step-in / Jam /
     * Accompaniment from the left. Never set in the live app.
     */
    std::atomic<bool> oldModePadOrder{false};
    /**
     * Log replay of sessions recorded before layout 6 (Dec 5 2026): rows 2-5 held one pad per instrument (row 2 Str
     * Ens / Pizz / Tremolo, row 3 the woodwinds, row 4 the brass, row 5 Timpani, then ALL at row 5 col 3 since layout
     * 5); a press there toggles that one instrument (legacyPadInstrument), as it did then. Never set in the live app.
     */
    std::atomic<bool> legacyInstrumentPads{false};

    /** The instrument (local id) of a layout 2-5 instrument pad, by its column within a side. */
    [[nodiscard]] static auto legacyPadInstrument(int rowIdx, int colInSide) -> std::optional<int32_t> {
        static constexpr int32_t kTable[4][4] = {{6, 5, 4, -1}, {7, 8, 9, 10}, {12, 11, 13, 14}, {16, -1, -1, -1}};
        if (rowIdx < 2 || rowIdx > 5 || colInSide < 0 || colInSide >= 4 || kTable[rowIdx - 2][colInSide] < 0)
            return std::nullopt;
        return kTable[rowIdx - 2][colInSide];
    }
    /** A mode pad's column in the current order (oldModePadOrder: the recorded column translated). */
    [[nodiscard]] auto modePadCol(int rowIdx, int colIdx) const -> int {
        if (rowIdx != kModeRow || ! oldModePadOrder.load(std::memory_order_relaxed) || colIdx < 0 || colIdx > 2)
            return colIdx;
        static constexpr int kFromOld[3] = {kEditCol, kJamCol, kAccompanimentCol};
        return kFromOld[colIdx];
    }

    /**
     * The layout-2 pad with the meaning a layout-1 pad had, or nullopt for a pad that did nothing
     * then. Layout 1: row 2 = your StrEns Pizz Tremolo - Flute Oboe Clarinet Bassoon, row 3 = your
     * Horn Trumpet Trombone Tuba Timpani, rows 4-5 = the same for the model, row 7 cols 0-3 = max
     * polyphony 1-4; modes, TD, register and the side buttons of rows 1, 2 and 6 are unchanged.
     */
    [[nodiscard]] static auto layout1Pad(int rowIdx, int colIdx) -> std::optional<std::pair<int, int>> {
        if (colIdx == kSideCol)
            return rowIdx == kTdRow || rowIdx == kFlushRow || rowIdx == kRegisterRow
                       ? std::optional<std::pair<int, int>>(std::pair{rowIdx, colIdx})
                       : std::nullopt;
        if (rowIdx >= 2 && rowIdx <= 5) {
            const int sideCol = rowIdx >= 4 ? kModelColFirst : kUserColFirst;
            const bool firstRow = rowIdx == 2 || rowIdx == 4;
            if (firstRow && colIdx >= 0 && colIdx <= 2)
                return std::pair{kInstrumentRowFirst, sideCol + colIdx};          // strings
            if (firstRow && colIdx >= 4 && colIdx <= 7)
                return std::pair{kInstrumentRowFirst + 1, sideCol + colIdx - 4};  // woodwinds
            if (! firstRow && colIdx >= 0 && colIdx <= 3)
                return std::pair{kInstrumentRowFirst + 2, sideCol + colIdx};      // brass
            if (! firstRow && colIdx == 4)
                return std::pair{kInstrumentRowFirst + 3, sideCol};               // timpani
            return std::nullopt;
        }
        if (rowIdx == 7)
            return colIdx >= 0 && colIdx < kPolyphonyPadCount
                       ? std::optional<std::pair<int, int>>(std::pair{kAccompRow, kPolyphonyColFirst + colIdx})
                       : std::nullopt;
        return std::pair{rowIdx, colIdx}; // modes, TD, register
    }

    /** LED colour of an instrument pad (also used by the on-screen view). */
    [[nodiscard]] auto instrumentPadColour(int rowIdx, int colIdx) const -> uint8_t {
        const auto target = targetForPad(rowIdx, colIdx);
        if (! isInstrumentPad(rowIdx, colIdx) || ! target.has_value())
            return LaunchpadLighting::kOff;
        return LaunchpadLighting::colourForSidedInstrumentPad(
            *padInstruments[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)],
            getEffectiveState(rowIdx, colIdx) != 0, *target == controlledTarget(),
            *target == InstrumentUpdateTarget::User);
    }

    /** Mood preset index of a bottom-row pad. */
    [[nodiscard]] static auto presetForPad(int rowIdx, int colIdx) -> std::optional<int> {
        if (rowIdx != kPresetRow || colIdx < 0 || colIdx >= kPresetCount)
            return std::nullopt;
        return colIdx;
    }

    /** The preset applied last (cleared by a mode change), or -1. */
    [[nodiscard]] auto getActivePreset() const -> int { return activePreset.load(std::memory_order_relaxed); }
    /** Something the preset sets changed by hand since it was applied. */
    [[nodiscard]] auto isActivePresetModified() const -> bool {
        return activePresetModified.load(std::memory_order_relaxed);
    }

    [[nodiscard]] auto presetPadColour(int presetIndex) const -> uint8_t {
        if (presetIndex < 0 || presetIndex >= kPresetCount)
            return LaunchpadLighting::kOff;
        return LaunchpadLighting::colourForPresetPad(
            MoodPresets::all()[static_cast<size_t>(presetIndex)].colour,
            presetIndex == getActivePreset(), isActivePresetModified());
    }

    /** Side button colour (also used by the on-screen view). */
    [[nodiscard]] auto sideColour(int rowIdx) const -> uint8_t {
        const bool edit = getSelectedMode() == OrchestrationMode::Edit;
        if (rowIdx == kTdRow)
            return LaunchpadLighting::colourForAutoTd(TemporalDensity::isAuto());
        if (rowIdx == kFlushRow)
            return LaunchpadLighting::colourForEditOnlyButton(edit, LaunchpadLighting::kFlush);
        if (rowIdx == kResetRow)
            return LaunchpadLighting::colourForEditOnlyButton(edit, LaunchpadLighting::kReset);
        if (rowIdx == kRegisterRow)
            return LaunchpadLighting::colourForAutoTd(RegisterRange::isAuto());
        if (rowIdx == kPresetRow)
            return getActivePreset() < 0 ? LaunchpadLighting::kWhite : LaunchpadLighting::kGrey;
        return LaunchpadLighting::kOff;
    }

    auto refreshPadLed(int rowIdx, int colIdx) -> void {
        if (! set_led || ! isGridPad(rowIdx, colIdx))
            return;
        const auto note = LaunchpadProgrammerMap::noteFromPad(rowIdx, colIdx);
        if (! note.has_value())
            return;

        if (const auto mode = modeForPad(rowIdx, modePadCol(rowIdx, colIdx))) {
            set_led(*note, LaunchpadLighting::colourForModePad(*mode == getSelectedMode()));
            return;
        }

        if (const auto level = tdLevelIndexForPad(rowIdx, colIdx)) {
            const bool selected = ! TemporalDensity::isAuto() && *level == getManualTdLevelIndex();
            set_led(*note, LaunchpadLighting::colourForTdLevel(*level, selected));
            return;
        }

        if (const auto reg = registerForPad(rowIdx, colIdx)) {
            set_led(*note, LaunchpadLighting::colourForRegister(
                               *reg, ! RegisterRange::isAuto() && *reg == RegisterRange::get()));
            return;
        }

        if (const auto polyphony = polyphonyForPad(rowIdx, colIdx)) {
            set_led(*note, LaunchpadLighting::colourForPolyphonyPad(
                               isPolyphonyActive(), *polyphony == getMaxPolyphony()));
            return;
        }

        if (const auto sim = simultaneousModeForPad(rowIdx, colIdx)) {
            set_led(*note, LaunchpadLighting::colourForPolyphonyPad(true, *sim == getSimultaneousMode()));
            return;
        }

        if (const auto preset = presetForPad(rowIdx, colIdx)) {
            set_led(*note, presetPadColour(*preset));
            return;
        }

        if (const auto side = allPadSide(rowIdx, colIdx)) {
            set_led(*note, allPadColour(*side));
            return;
        }

        set_led(*note, instrumentPadColour(rowIdx, colIdx));
        if (const auto side = targetForPad(rowIdx, colIdx); side.has_value() && isInstrumentPad(rowIdx, colIdx))
            refreshPadLed(kAllRow, sideColFirst(*side) + kAllColInSide); // an instrument changed: its side's ALL
    }

    /** The side whose ALL pad this is, or nullopt. */
    [[nodiscard]] static auto allPadSide(int rowIdx, int colIdx) -> std::optional<InstrumentUpdateTarget> {
        if (rowIdx != kAllRow)
            return std::nullopt;
        if (colIdx == kUserColFirst + kAllColInSide)
            return InstrumentUpdateTarget::User;
        if (colIdx == kModelColFirst + kAllColInSide)
            return InstrumentUpdateTarget::Model;
        return std::nullopt;
    }

    /** Every instrument of this side is on. */
    [[nodiscard]] auto allInstrumentsOn(InstrumentUpdateTarget side) const -> bool {
        bool all = true;
        forEachSidePad(side, [this, side, &all](int, int, int32_t id) { all = all && isInstrumentOn(side, id); });
        return all;
    }

    /** ALL pad: white while every instrument of its side is on, grey otherwise; dimmer on the side not controlled. */
    [[nodiscard]] auto allPadColour(InstrumentUpdateTarget side) const -> uint8_t {
        const bool allOn = allInstrumentsOn(side);
        if (side != controlledTarget())
            return LaunchpadLighting::dimmed(LaunchpadLighting::kWhite, allOn ? 1 : 2);
        return allOn ? LaunchpadLighting::kWhite : LaunchpadLighting::dimmed(LaunchpadLighting::kWhite, 1);
    }

    auto refreshTopLed(int idx) -> void {
        if (! set_led || idx < 0 || idx >= kTopCcCount)
            return;
        set_led(kTopCcBase + idx, topLedColours[static_cast<size_t>(idx)]);
    }

    /** Mode shown on the Edit/Jam pads; does not change the orchestration mode itself. */
    auto setSelectedMode(OrchestrationMode mode) -> void {
        selectedMode.store(mode, std::memory_order_relaxed);
        // Accompaniment no longer turns Mono on by itself (Nov 24 2026): the cap is only the Mono pad's.
        refreshPadLed(kModeRow, kEditCol);
        refreshPadLed(kModeRow, kJamCol);
        refreshPadLed(kModeRow, kAccompanimentCol);
        refreshAccompanimentLeds();
        // The pads now control the other side: relight both sides, Flush / Reset; a preset
        // applied to the old side is no longer the active one.
        activePreset.store(-1, std::memory_order_relaxed);
        DensitySplit::presetOd.store(0);
        RegisterMix::Target::set(std::nullopt);
        RegisterRange::setPresetBounds(0, 0);
        refreshInstrumentLeds();
        refreshPresetLeds();
        refreshSideLed(kFlushRow);
        refreshSideLed(kResetRow);
    }

    [[nodiscard]] auto getSelectedMode() const -> OrchestrationMode {
        return selectedMode.load(std::memory_order_relaxed);
    }

    [[nodiscard]] static auto modeForPad(int rowIdx, int colIdx) -> std::optional<OrchestrationMode> {
        if (rowIdx != kModeRow)
            return std::nullopt;
        if (colIdx == kEditCol)
            return OrchestrationMode::Edit;
        if (colIdx == kJamCol)
            return OrchestrationMode::Jam;
        if (colIdx == kAccompanimentCol)
            return OrchestrationMode::Accompaniment;
        return std::nullopt;
    }

    /** Max polyphony 1 for col 4 of row 6 (the monophonic toggle). */
    [[nodiscard]] static auto polyphonyForPad(int rowIdx, int colIdx) -> std::optional<int> {
        if (rowIdx != kAccompRow || colIdx < kPolyphonyColFirst
            || colIdx >= kPolyphonyColFirst + kPolyphonyPadCount)
            return std::nullopt;
        return colIdx - kPolyphonyColFirst + PolyphonyCap::kMinCap;
    }

    [[nodiscard]] auto isAccompanimentActive() const -> bool {
        return getSelectedMode() == OrchestrationMode::Accompaniment;
    }
    /** The Mono pad works in every mode (Step-in too, Nov 24 2026). */
    [[nodiscard]] auto isPolyphonyActive() const -> bool { return true; }
    [[nodiscard]] auto getMaxPolyphony() const -> int {
        return maxPolyphony.load(std::memory_order_relaxed);
    }

    /**
     * Cap the reduction transformers must apply now: the selected max polyphony (Mono = 1), in any
     * mode; 0 = no cap.
     */
    [[nodiscard]] auto effectivePolyphonyCap() const -> int {
        return isPolyphonyActive() ? getMaxPolyphony() : 0;
    }

    auto setMaxPolyphony(int cap) -> void {
        maxPolyphony.store(std::clamp(cap, 0, PolyphonyCap::kMaxCap), std::memory_order_relaxed);
        refreshAccompanimentLeds();
    }

    /** HYBRID / AUTO pads (cols 5, 6 of row 6); MONO is the polyphony pad (col 4). */
    [[nodiscard]] static auto simultaneousModeForPad(int rowIdx, int colIdx) -> std::optional<SimultaneousMode> {
        juce::ignoreUnused(colIdx);
        if (rowIdx != kAccompRow || kPolyphonyPadCount == 0) // layout 6: no MONO / HYBRID / AUTO pads
            return std::nullopt;
        if (colIdx == kHybridCol)
            return SimultaneousMode::Hybrid;
        if (colIdx == kSimultaneousAutoCol)
            return SimultaneousMode::Auto;
        return std::nullopt;
    }

    /** MONO while the cap is 1 (it wins over the hybrid flag), else HYBRID or AUTO by the flag. */
    [[nodiscard]] auto getSimultaneousMode() const -> SimultaneousMode {
        if (getMaxPolyphony() == 1)
            return SimultaneousMode::Mono;
        return UserSettings::simultaneousHybrid() ? SimultaneousMode::Hybrid : SimultaneousMode::Auto;
    }

    /** HYBRID or AUTO: the cap off and the hybrid flag set; MONO: cap 1 (the flag kept for when MONO is cleared). */
    auto setSimultaneousMode(SimultaneousMode mode) -> void {
        if (mode == SimultaneousMode::Mono) {
            setMaxPolyphony(1);
            return;
        }
        UserSettings::setSimultaneousHybrid(mode == SimultaneousMode::Hybrid);
        setMaxPolyphony(0); // refreshes the three pads
    }

    /** Register value (RegisterRange::kLow..kHigh) of the first pads of the register row. */
    [[nodiscard]] static auto registerForPad(int rowIdx, int colIdx) -> std::optional<int> {
        if (rowIdx != kRegisterRow || colIdx < 0 || colIdx >= kRegisterPadCount)
            return std::nullopt;
        return RegisterRange::kLow + colIdx;
    }

    /** Register used when AUTO is off (the last one selected; MEDIUM until one is). */
    [[nodiscard]] auto getManualRegister() const -> int {
        return manualRegister.load(std::memory_order_relaxed);
    }

    [[nodiscard]] static auto tdLevelIndexForPad(int rowIdx, int colIdx) -> std::optional<int> {
        if (rowIdx != kTdRow || colIdx < 0 || colIdx >= kTdLevelCount)
            return std::nullopt;
        return colIdx;
    }

    /** Level used when AUTO_TD is off (index into TemporalDensity::kLevels). */
    [[nodiscard]] auto getManualTdLevelIndex() const -> int {
        return manualTdLevelIndex.load(std::memory_order_relaxed);
    }

    auto refreshSideLed(int rowIdx) -> void {
        if (! set_led || rowIdx < 0 || rowIdx >= kRows)
            return;
        const auto note = LaunchpadProgrammerMap::noteFromPad(rowIdx, kSideCol);
        if (! note.has_value())
            return;
        set_led(*note, sideColour(rowIdx));
    }

    /** Persist and light a top-row button (CC 104+idx). */
    auto setTopLed(int idx, uint8_t paletteColour) -> void {
        if (idx < 0 || idx >= kTopCcCount)
            return;
        topLedColours[static_cast<size_t>(idx)] = paletteColour;
        refreshTopLed(idx);
    }

    [[nodiscard]] auto getTopLedColour(int idx) const -> uint8_t {
        if (idx < 0 || idx >= kTopCcCount)
            return LaunchpadLighting::kOff;
        return topLedColours[static_cast<size_t>(idx)];
    }

    auto refreshAllLeds() -> void {
        for (int row = 0; row < kRows; ++row) {
            refreshSideLed(row);
            for (int col = 0; col < kCols; ++col)
                refreshPadLed(row, col);
        }
        for (int idx = 0; idx < kTopCcCount; ++idx)
            refreshTopLed(idx);
    }

    /** Set pad on/off (not a toggle). Emits InstrumentUpdate and refreshes LED. */
    auto setPadOn(int rowIdx, int colIdx, bool on) -> void {
        if (! isGridPad(rowIdx, colIdx))
            return;
        if (const auto side = targetForPad(rowIdx, colIdx); side.has_value() && isInstrumentPad(rowIdx, colIdx)) {
            for (const int32_t id: membersOf(rowIdx, colIdx)) // every instrument of the pad
                setInstrumentOn(*side, id, on);
            return;
        }

        auto &state = gridState[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
        if (state == on)
            return;
        state = on;

        emitPadUpdate(rowIdx, colIdx);
        refreshPadLed(rowIdx, colIdx);
        if (grid_callback)
            grid_callback(rowIdx, colIdx, on);
    }

    /** MIDI press/release. Only presses toggle/emit. Optional nowMs for tests. */
    auto handleInput(int rowIdx, int colIdx, bool pressed,
                     std::optional<uint32_t> nowMs = std::nullopt) -> void {
        if (! pressed)
            return;

        const uint32_t now = nowMs.value_or(AppTime::counterMs());
        struct PadScope {
            int64_t previous = OpLog::currentPad;
            ~PadScope() { OpLog::currentPad = previous; }
        } padScope;
        if (OpLog::on()) {
            OpLog::currentPad = OpLog::nextPadId();
            OpLog::emit(OpLog::Src::Midi, "PAD_PRESS",
                        {{"p", OpLog::id('p', OpLog::currentPad)}, {"row", rowIdx}, {"col", colIdx},
                         {"source", OpLog::padKey != nullptr ? "keyboard" : "launchpad"},
                         {"key", OpLog::padKey != nullptr ? OpLog::Value(std::string(OpLog::padKey)) : OpLog::Value()}});
        }
        if (layout1.load(std::memory_order_relaxed)) {
            // PAD_PRESS above keeps the layout-1 pad as pressed; act on its layout-2 equivalent
            const auto pad = layout1Pad(rowIdx, colIdx);
            if (! pad.has_value())
                return;
            rowIdx = pad->first;
            colIdx = pad->second;
        }
        if (legacyInstrumentPads.load(std::memory_order_relaxed) && rowIdx >= 2 && rowIdx <= 5 && colIdx >= 0
            && colIdx < kCols) {
            const auto side = colIdx < kModelColFirst ? InstrumentUpdateTarget::User : InstrumentUpdateTarget::Model;
            const int inSide = colIdx - sideColFirst(side);
            if (rowIdx == 5 && inSide == kAllColInSide) { // layout 5's ALL: today's ALL
                rowIdx = kAllRow;
                colIdx = sideColFirst(side) + kAllColInSide;
            } else {
                const auto id = legacyPadInstrument(rowIdx, inSide);
                auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
                if (! id.has_value() || ! isSidePressable(side) || ! acceptPress(lastMs, now))
                    return;
                if (side == controlledTarget())
                    markPresetModified();
                const bool on = ! isInstrumentOn(side, *id);
                setInstrumentOn(side, *id, on);
                emitAction({PerformanceActivity::LaunchpadAction::Kind::InstrumentPad, *id, 0, on,
                            side == InstrumentUpdateTarget::Model});
                return;
            }
        }

        if (const auto mode = modeForPad(rowIdx, modePadCol(rowIdx, colIdx))) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            if (acceptPress(lastMs, now) && mode_callback)
                mode_callback(*mode);
            return;
        }

        if (const auto level = tdLevelIndexForPad(rowIdx, colIdx)) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            if (acceptPress(lastMs, now)) {
                markPresetModified();
                selectTdLevel(*level);
                emitAction({PerformanceActivity::LaunchpadAction::Kind::TdLevel, 0,
                            TemporalDensity::kLevels[static_cast<size_t>(*level)], false, false});
                if (td_callback)
                    td_callback();
            }
            return;
        }

        if (colIdx == kSideCol && rowIdx == kTdRow) {
            auto &lastMs = sideLastAcceptMs[static_cast<size_t>(rowIdx)];
            if (acceptPress(lastMs, now)) {
                markPresetModified();
                setTdAuto(! TemporalDensity::isAuto());
                emitAction({PerformanceActivity::LaunchpadAction::Kind::TdAuto, 0, 0,
                            TemporalDensity::isAuto(), false});
                if (td_callback)
                    td_callback();
            }
            return;
        }

        if (const auto reg = registerForPad(rowIdx, colIdx)) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            if (acceptPress(lastMs, now)) {
                markPresetModified();
                RegisterMix::Target::set(std::nullopt); // a register picked by hand replaces the preset's mix
                RegisterRange::setPresetBounds(0, 0); // and its pitch bounds
                selectRegister(*reg);
                emitAction({PerformanceActivity::LaunchpadAction::Kind::Register, 0, *reg, false, false});
                if (register_callback)
                    register_callback();
                tdAutoForRegister();
            }
            return;
        }

        if (colIdx == kSideCol && rowIdx == kRegisterRow) {
            auto &lastMs = sideLastAcceptMs[static_cast<size_t>(rowIdx)];
            if (acceptPress(lastMs, now)) {
                markPresetModified();
                RegisterMix::Target::set(std::nullopt); // a register picked by hand replaces the preset's mix
                RegisterRange::setPresetBounds(0, 0); // and its pitch bounds
                setRegisterAuto(! RegisterRange::isAuto());
                emitAction({PerformanceActivity::LaunchpadAction::Kind::RegisterAuto, 0, 0,
                            RegisterRange::isAuto(), false});
                if (register_callback)
                    register_callback();
                tdAutoForRegister();
            }
            return;
        }

        if (const auto polyphony = polyphonyForPad(rowIdx, colIdx)) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            if (acceptPress(lastMs, now) && isPolyphonyActive()) {
                // pressing the selected pad again clears the cap
                const int cap = *polyphony == getMaxPolyphony() ? 0 : *polyphony;
                setMaxPolyphony(cap);
                emitAction({PerformanceActivity::LaunchpadAction::Kind::Polyphony, 0, cap, false,
                            false});
                if (accompaniment_callback)
                    accompaniment_callback();
            }
            return;
        }

        if (const auto sim = simultaneousModeForPad(rowIdx, colIdx)) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            if (acceptPress(lastMs, now)) {
                setSimultaneousMode(*sim);
                emitAction({PerformanceActivity::LaunchpadAction::Kind::SimultaneousMode, 0, static_cast<int32_t>(*sim),
                            false, false});
                if (accompaniment_callback)
                    accompaniment_callback();
            }
            return;
        }

        if (colIdx == kSideCol && rowIdx == kPresetRow) {
            auto &lastMs = sideLastAcceptMs[static_cast<size_t>(rowIdx)];
            if (acceptPress(lastMs, now)) {
                applyNoPreset();
                emitAction({PerformanceActivity::LaunchpadAction::Kind::NoPreset, 0, -1, false,
                            controlledTarget() == InstrumentUpdateTarget::Model});
                if (preset_callback)
                    preset_callback(-1);
            }
            return;
        }

        if (colIdx == kSideCol && rowIdx == kFlushRow) {
            auto &lastMs = sideLastAcceptMs[static_cast<size_t>(rowIdx)];
            if (acceptPress(lastMs, now)
                && (getSelectedMode() == OrchestrationMode::Edit || layout1.load(std::memory_order_relaxed))) {
                flushInputToModel();
                emitAction({PerformanceActivity::LaunchpadAction::Kind::Flush, 0, 0, false, false});
            }
            return;
        }

        if (colIdx == kSideCol && rowIdx == kResetRow) {
            auto &lastMs = sideLastAcceptMs[static_cast<size_t>(rowIdx)];
            if (acceptPress(lastMs, now) && getSelectedMode() == OrchestrationMode::Edit) {
                resetModelInstruments();
                emitAction({PerformanceActivity::LaunchpadAction::Kind::Reset, 0, 0, false, false});
            }
            return;
        }

        if (const auto preset = presetForPad(rowIdx, colIdx)) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            if (acceptPress(lastMs, now)) {
                applyPreset(*preset);
                presetSetMs = now == 0 ? 1 : now; // it expires kPresetExpiryMs after this (tickPresetExpiry)
                emitAction({PerformanceActivity::LaunchpadAction::Kind::Preset, 0, *preset,
                            false, controlledTarget() == InstrumentUpdateTarget::Model});
                if (preset_callback)
                    preset_callback(*preset);
            }
            return;
        }

        if (const auto side = allPadSide(rowIdx, colIdx)) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            if (! isSidePressable(*side) || ! acceptPress(lastMs, now))
                return;
            if (*side == controlledTarget())
                markPresetModified();
            const bool on = ! allInstrumentsOn(*side);
            forEachSidePad(*side, [this, side, on](int, int, int32_t id) { setInstrumentOn(*side, id, on); });
            emitAction({PerformanceActivity::LaunchpadAction::Kind::AllInstruments, 0, 0, on,
                        *side == InstrumentUpdateTarget::Model});
            return;
        }

        if (isInstrumentPad(rowIdx, colIdx)) {
            auto &lastMs = gridLastAcceptMs[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
            // Jam / Accompaniment: only the model's side responds. Edit: both sides.
            const auto side = *targetForPad(rowIdx, colIdx);
            if (! isSidePressable(side))
                return;
            if (! acceptPress(lastMs, now))
                return;
            // Presets set the controlled side, so only a press there changes the preset.
            if (side == controlledTarget())
                markPresetModified();

            // a pad's instruments all on, or all off when they all are (a group pad: layout 6)
            bool allOn = true;
            for (const int32_t id: membersOf(rowIdx, colIdx))
                allOn = allOn && isInstrumentOn(side, id);
            const bool on = ! allOn;
            for (const int32_t id: membersOf(rowIdx, colIdx))
                setInstrumentOn(side, id, on);
            refreshPadLed(rowIdx, colIdx);
            emitAction({PerformanceActivity::LaunchpadAction::Kind::InstrumentPad,
                        *padInstruments[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)],
                        0, on, side == InstrumentUpdateTarget::Model});
        }
    }

    /** Top-row CC press: scene_callback(idx), idx in 0..7 (cc - 104). */
    auto handleSceneInput(int idx) -> void {
        if (idx < 0 || idx >= kTopCcCount)
            return;
        struct PadScope {
            int64_t previous = OpLog::currentPad;
            ~PadScope() { OpLog::currentPad = previous; }
        } padScope;
        if (OpLog::on()) {
            OpLog::currentPad = OpLog::nextPadId();
            OpLog::emit(OpLog::Src::Midi, "PAD_PRESS",
                        {{"p", OpLog::id('p', OpLog::currentPad)}, {"top", idx},
                         {"source", OpLog::padKey != nullptr ? "keyboard" : "launchpad"},
                         {"key", OpLog::padKey != nullptr ? OpLog::Value(std::string(OpLog::padKey)) : OpLog::Value()}});
        }

        if (scene_callback)
            scene_callback(idx);
    }

    /** AUTO_TD on / off as its pad does, without the press (the app starts with AUTO on, Nov 30 2026). */
    auto setTdAutoOn(bool on) -> void { setTdAuto(on); }

private:
    auto selectTdLevel(int levelIndex) -> void {
        manualTdLevelIndex.store(levelIndex, std::memory_order_relaxed);
        TemporalDensity::set(TemporalDensity::kLevels[static_cast<size_t>(levelIndex)]);
        refreshTdLeds();
    }

    auto setTdAuto(bool on) -> void {
        TemporalDensity::set(on ? TemporalDensity::kAuto
                                : TemporalDensity::kLevels[static_cast<size_t>(getManualTdLevelIndex())]);
        refreshTdLeds();
    }

    [[nodiscard]] static auto sideColFirst(InstrumentUpdateTarget target) -> int {
        return target == InstrumentUpdateTarget::User ? kUserColFirst : kModelColFirst;
    }

    [[nodiscard]] auto findPadForInstrument(InstrumentUpdateTarget side, int32_t localId) const
        -> std::optional<std::pair<int, int>> {
        const int first = sideColFirst(side);
        for (int row = kInstrumentRowFirst; row < kInstrumentRowFirst + kInstrumentRowCount; ++row)
            for (int col = first; col < first + kColsPerSide; ++col) {
                const auto m = membersOf(row, col);
                if (std::find(m.begin(), m.end(), localId) != m.end())
                    return std::pair{row, col};
            }
        return std::nullopt;
    }

    /** Calls fn(row, col, localId) for every mapped instrument pad of one side. */
    template <typename Fn>
    auto forEachSidePad(InstrumentUpdateTarget side, Fn &&fn) const -> void {
        const int first = sideColFirst(side);
        for (int row = kInstrumentRowFirst; row < kInstrumentRowFirst + kInstrumentRowCount; ++row)
            for (int col = first; col < first + kColsPerSide; ++col)
                if (isInstrumentPad(row, col))
                    for (const int32_t id: membersOf(row, col)) // every instrument (group pads: each member)
                        fn(row, col, id);
    }

    /** Your instruments that are on are added to the model's; yours stay on (layout 1: off). */
    auto flushInputToModel() -> void {
        std::vector<int32_t> flushed;
        forEachSidePad(InstrumentUpdateTarget::User, [this, &flushed](int, int, int32_t localId) {
            if (! isInstrumentOn(InstrumentUpdateTarget::User, localId))
                return;
            setInstrumentOn(InstrumentUpdateTarget::Model, localId, true);
            flushed.push_back(localId);
        });
        if (layout1.load(std::memory_order_relaxed))
            for (const int32_t id: flushed)
                setInstrumentOn(InstrumentUpdateTarget::User, id, false);
    }

    /** Every model instrument switches off. */
    auto resetModelInstruments() -> void {
        forEachSidePad(InstrumentUpdateTarget::Model,
                       [this](int, int, int32_t id) { setInstrumentOn(InstrumentUpdateTarget::Model, id, false); });
    }

    /**
     * The controlled side's instruments become exactly the preset's; then the register and
     * TD (TD after the register, so the register's switch to AUTO TD does not apply).
     */
    auto applyPreset(int presetIndex) -> void {
        const auto &preset = MoodPresets::all()[static_cast<size_t>(presetIndex)];
        const auto side = controlledTarget();
        forEachSidePad(side, [this, side, &preset](int, int, int32_t localId) {
            setInstrumentOn(side, localId, MoodPresets::contains(preset, localId)); // single instruments
        });
        // Nov 27 2026 (Joel): a preset's register is just its pitch bounds ("below X" / "above X"), a mask on every
        // generated note within AUTO's C4 +/- 2.5 octaves; no register value, no register mix
        RegisterMix::Target::set(std::nullopt);
        setRegisterAuto(true);
        RegisterRange::setPresetBounds(preset.above, preset.below);
        if (preset.tdLevelIndex < 0)
            setTdAuto(true);
        else
            selectTdLevel(preset.tdLevelIndex);
        activePreset.store(presetIndex, std::memory_order_relaxed);
        DensitySplit::presetOd.store(preset.odTarget); // the TD pad then sets the total: CD = TD / OD
        activePresetModified.store(false, std::memory_order_relaxed);
        refreshPresetLeds();
    }

    /** NO PRESET (Dec 5 2026: back to AUTO, no restrictions): the controlled side's instruments all on, TD and register
     *  AUTO, no preset bounds / OD. Also a preset's expiry. */
    auto applyNoPreset() -> void {
        const auto side = controlledTarget();
        forEachSidePad(side, [this, side](int, int, int32_t localId) { setInstrumentOn(side, localId, true); });
        presetSetMs = 0;
        RegisterMix::Target::set(std::nullopt);
        setRegisterAuto(true);
        RegisterRange::setPresetBounds(0, 0);
        setTdAuto(true);
        activePreset.store(-1, std::memory_order_relaxed);
        DensitySplit::presetOd.store(0);
        activePresetModified.store(false, std::memory_order_relaxed);
        refreshPresetLeds();
    }

    auto markPresetModified() -> void {
        if (getActivePreset() < 0 || isActivePresetModified())
            return;
        activePresetModified.store(true, std::memory_order_relaxed);
        refreshPresetLeds();
    }

    auto refreshPresetLeds() -> void {
        for (int col = 0; col < kPresetCount; ++col)
            refreshPadLed(kPresetRow, col);
        refreshSideLed(kPresetRow);
    }

    auto refreshInstrumentLeds() -> void {
        for (int row = kInstrumentRowFirst; row < kInstrumentRowFirst + kInstrumentRowCount; ++row)
            for (int col = 0; col < kCols; ++col)
                refreshPadLed(row, col);
    }

    auto emitAction(const PerformanceActivity::LaunchpadAction &action) -> void {
        if (action_callback)
            action_callback(action);
    }

    auto selectRegister(int reg) -> void {
        manualRegister.store(reg, std::memory_order_relaxed);
        RegisterRange::set(reg);
        refreshRegisterLeds();
    }

    auto setRegisterAuto(bool on) -> void {
        RegisterRange::set(on ? RegisterRange::kAuto : getManualRegister());
        refreshRegisterLeds();
    }

    /** A register other than AUTO switches TD to AUTO (a TD level can still be picked after). */
    auto tdAutoForRegister() -> void {
        if (RegisterRange::isAuto() || TemporalDensity::isAuto())
            return;
        setTdAuto(true);
        emitAction({PerformanceActivity::LaunchpadAction::Kind::TdAuto, 0, 0, true, false});
        if (td_callback)
            td_callback();
    }

    auto refreshRegisterLeds() -> void {
        for (int col = 0; col < kRegisterPadCount; ++col)
            refreshPadLed(kRegisterRow, col);
        refreshSideLed(kRegisterRow);
    }

    auto refreshAccompanimentLeds() -> void {
        for (int col = kMonoCol; col <= kSimultaneousAutoCol; ++col)
            refreshPadLed(kAccompRow, col);
    }

    auto refreshTdLeds() -> void {
        for (int col = 0; col < kTdLevelCount; ++col)
            refreshPadLed(kTdRow, col);
        refreshSideLed(kTdRow);
    }

    static auto isGridPad(int row, int col) -> bool {
        return row >= 0 && row < kRows && col >= 0 && col < kCols;
    }

    /** lastMs == 0 means never accepted; updates lastMs on accept. */
    static auto acceptPress(uint32_t &lastMs, uint32_t now) -> bool {
        if (lastMs != 0 && now - lastMs < kBurstMs)
            return false;
        lastMs = now == 0 ? 1 : now;
        return true;
    }

    auto emitPadUpdate(int rowIdx, int colIdx) -> void {
        if (! isGridPad(rowIdx, colIdx))
            return;

        const auto &instrument = padInstruments[static_cast<size_t>(rowIdx)][static_cast<size_t>(colIdx)];
        const auto target = targetForPad(rowIdx, colIdx);
        if (! instrument.has_value() || ! target.has_value())
            return;

        InstrumentUpdate update;
        update.localInstrumentId = *instrument;
        update.target = *target;
        update.state = getEffectiveState(rowIdx, colIdx);
        if (instrumentUpdates != nullptr)
            instrumentUpdates->push(update);
        if (onInstrumentUpdate)
            onInstrumentUpdate(update);
    }

    std::array<std::array<bool, kCols>, kRows> gridState{};
    std::array<std::array<bool, kMaxLocalIds>, 2> instOn{}; // per side (0 yours, 1 the model's), per local instrument
    uint32_t presetSetMs = 0; // when the active preset was pressed (0: none / expired)
    std::atomic<OrchestrationMode> selectedMode{OrchestrationMode::Jam};

    std::atomic<int> manualTdLevelIndex{0}; // TD 8, the default (TemporalDensity::kDefault)
    std::atomic<int> manualRegister{RegisterRange::kMedium};
    std::atomic<int> maxPolyphony{0}; // 0 = no cap
    std::atomic<int> activePreset{-1};
    std::atomic<bool> activePresetModified{false};

    std::array<std::array<uint32_t, kCols>, kRows> gridLastAcceptMs{};
    std::array<uint32_t, kRows> sideLastAcceptMs{};
    std::array<uint8_t, kTopCcCount> topLedColours{};
};
