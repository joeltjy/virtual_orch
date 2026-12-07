#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "VirtualOrch/leadsheet/LeadSheetTracker.h"

/**
 * Layout model of the lead-sheet score viewer (no JUCE, no drawing): a port of the browser viewer
 * orchestration/leadsheet/viewer/app.js (newState, keyTimeline, keySpelling, chunks, renderLeadSheet's
 * bar building). Times in centiseconds (the app clock), positions in ticks, 24 per tracked beat.
 *
 *  - Snapshot: algorithm A's committed output as the viewer gets it (build_viewer.export_A).
 *  - Key: the 7-note scale holding the most sounding time of the last 30 s (ties -> fewer accidentals),
 *    minor when Krumhansl's minor key shares the signature; decided after 30 s, re-checked every 5 s, changed
 *    only when another scale fits > 5 % better, then spelled nearest the current signature.
 *  - View state at clock t: what A had committed by t; the melody line (a rest shorter than half a beat is
 *    absorbed), split onto the grand staff (to the bass staff below A3, back above D4), chord symbols per
 *    half beat, bars from the meter (4/4 from the first beat while provisional), grey heads for notes heard
 *    after the last committed beat (top note per 40 ms onset group, at their extrapolated beat).
 *  - Engraving: per bar and staff the notes and rests split into notatable values (ties, dots, triplets),
 *    accidentals against the key signature and earlier accidentals in the bar, chord symbols (one per tick),
 *    beams per beat (VexFlow's generateBeams rules) and stem directions.
 */
namespace leadsheet {

inline constexpr int kTicksPerBeat = 24;

// ------------------------------------------------------------------ snapshot (build_viewer.export_A)

struct Snapshot {
    struct Beat {
        int32_t t = 0;      // cs
        int32_t commit = 0; // cs
    };
    struct Mel {
        int pitch = 60;
        int beat = 0, num = 0, den = 1;
        int32_t commit = 0;
        bool hasQo = false; // the release quantized: qoNum / qoDen beats, known at qoCommit
        int qoNum = 0, qoDen = 1;
        int32_t qoCommit = 0;
    };
    struct Chord {
        int unit = 0; // half beats
        std::string name;
        int32_t commit = 0;
    };
    struct MeterInfo {
        int beatsPerBar = 4, downbeat = 0;
        int32_t commit = 0;
    };
    std::vector<Beat> beats;
    std::vector<Mel> melody;
    std::vector<Chord> chords; // consecutive equal names merged
    std::optional<MeterInfo> meter;
};

/** export_A: the tracker's committed output in cs (rounded half to even, as the prototype). */
[[nodiscard]] auto exportSnapshot(const LeadSheetTracker &A) -> Snapshot;

// ------------------------------------------------------------------ key and spelling

/** A heard note (onset order, then pitch). */
struct NoteRow {
    int64_t id = 0;
    int32_t onsetCs = 0;
    int32_t durCs = 0;
    int pitch = 60;
};

struct Key {
    int fifths = 0; // -7..7
    int tonic = 0;  // pitch class
    bool minor = false;
    std::array<double, 15> fits{}; // per signature fifths + 7
    [[nodiscard]] auto fit(int f) const -> double { return fits[static_cast<size_t>(f + 7)]; }
};

/** estimateKey over the rows with onset in [t0, t1]; none when fewer than 12 notes. */
[[nodiscard]] auto estimateKey(const std::vector<NoteRow> &rows, double t0, double t1) -> std::optional<Key>;

/** The online key signature (keyTimeline): evaluated every 5 s from 30 s after the first onset. */
class KeyTimeline {
public:
    auto reset() -> void { *this = KeyTimeline{}; }
    /** Evaluate the grid points up to now (rows sorted by onset; firstOnset / lastEnd of all rows). */
    auto update(const std::vector<NoteRow> &rows, int32_t firstOnset, int32_t lastEnd, double nowCs) -> void;
    [[nodiscard]] auto current() const -> const std::optional<Key> & { return cur; }

private:
    bool started = false;
    double next = 0.0;
    std::optional<Key> cur;
};

/** A spelled pitch: letter 0..6 = c..b, accidental -1 / 0 / +1, octave (C4 = middle C). */
struct Spelled {
    int letter = 0;
    int acc = 0;
    int oct = 4;
    /** Staff position, 7 per octave (C4 = 35, as ScoreLayout). */
    [[nodiscard]] auto step() const -> int { return (oct + 1) * 7 + letter; }
};

struct KeySpelling {
    std::array<std::pair<int, int>, 12> map{}; // pc -> (letter, acc)
    std::array<int, 7> acc{};                  // the signature's accidental per letter
    int fifths = 0;
};

/** keySpelling: none for C major (then the chord names decide sharps / flats, as before). */
[[nodiscard]] auto keySpelling(const std::optional<Key> &key) -> std::optional<KeySpelling>;
[[nodiscard]] auto spell(int pitch, bool flats) -> Spelled;
[[nodiscard]] auto spellKey(int pitch, const KeySpelling &ks) -> Spelled;
/** The line-of-fifths position of a chord name's root ("F" -1, "C" 0, "Eb" -3, "F#" 6); nullopt if not a name. */
[[nodiscard]] auto rootFifths(const std::string &name) -> std::optional<int>;
/**
 * A pitch spelled for the chord over it: a note in the key (no key: C major) keeps the key's spelling; any other
 * takes the sharp or flat spelling nearest the root on the line of fifths (over F: Eb, over B: D#; ties: the key's
 * side, flats without a key).
 */
[[nodiscard]] auto spellNearRoot(int pitch, int rootPos, const std::optional<KeySpelling> &ks) -> Spelled;
/** A chord name ("Db", "Ebm7") respelled for the key. */
[[nodiscard]] auto respell(const std::string &name, const std::optional<KeySpelling> &ks) -> std::string;
[[nodiscard]] auto isFlatName(const std::string &name) -> bool;

// ------------------------------------------------------------------ view state (newState)

struct LineNote {
    int s = 0, e = 0; // ticks
    int pitch = 60;
};
struct ChordMark {
    int s = 0;
    std::string name;
    /** false while the chords change too fast to read (chordRateHidden): the name is not drawn; the chord still
     * spells the notes under it. */
    bool shown = true;
};

/**
 * Chord names change too fast to read (Dec 6 2026): walking the beats, the names go off once more than kChordRateOn
 * changes fell in the last kChordRateWindowCs (over 2 per second), and on again once at most kChordRateOff did.
 * changeCs: the time of each chord change (cs, ascending); beatCs: the beat times. Per change: shown?
 */
/** A chord name as the viewer shows it (Dec 6 2026): only a dominant seventh keeps its 7 (C7); Cmaj7 -> C,
 * Cm7 -> Cm, Cø7 / Cdim7 -> Cdim. */
[[nodiscard]] auto triadName(const std::string &name) -> std::string;
inline constexpr double kChordRateWindowCs = 300.0;
inline constexpr int kChordRateOn = 6;
inline constexpr int kChordRateOff = 4;
[[nodiscard]] auto chordRateShown(const std::vector<double> &changeCs, const std::vector<double> &beatCs)
    -> std::vector<bool>;
struct BarSpec {
    int start = 0; // ticks
    int bpb = 4;
};
struct ProvNote {
    int32_t onsetCs = 0;
    int pitch = 60;
    int tick = 0;
};

struct ViewState {
    std::vector<LineNote> treble, bass;
    std::vector<ChordMark> chords;
    std::vector<BarSpec> bars;
    int cutoff = 0; // ticks: nothing committed after this
    bool provisional = true;
    std::optional<Key> key;
    std::vector<ProvNote> prov;
    double nowTick = 0.0;
    int beatsPerBar = 4;
    /** Spelling by chord (Dec 6 2026; false = the prototype): a note outside the key takes the spelling nearest the
     * chord's root on the line of fifths (over F: Eb, not D#), see spellNearRoot. The app sets it. */
    bool chordSpelling = false;
};

/**
 * newState(t): the lead sheet at clock t (cs). `rows`: the heard notes sorted by (onset, pitch). None until
 * two beats are committed.
 *
 * Look-ahead (Dec 5 2026): with clockCs, t is only the horizon (what the run committed up to t is shown, a
 * speculative run's beats past the clock included; rows may hold generated notes up to t) and the nowbar and the
 * bars around it follow clockCs, placed between the committed beats when the clock lies inside them. Without it
 * the clock is t (the prototype).
 * chordSpelling (Dec 6 2026, the app): ViewState::chordSpelling, and a chord whose root is outside the key keeps its
 * own name (Eb in G major stays Eb; the prototype respells it D#).
 * mergeRepeats (Dec 6 2026, the app): consecutive melody notes of one pitch with no rest between them (after the
 * short rests are absorbed) are written as one note.
 * appChords (Dec 6 2026, the app): chord names as triadName gives them (only a dominant seventh keeps its 7), and off
 * while they change too fast (chordRateShown, ChordMark::shown).
 */
[[nodiscard]] auto buildViewState(const Snapshot &A, const std::vector<NoteRow> &rows, const std::optional<Key> &key,
                                  double t, std::optional<double> clockCs = std::nullopt,
                                  bool chordSpelling = false, bool mergeRepeats = false, bool appChords = false)
    -> std::optional<ViewState>;

// ------------------------------------------------------------------ engraving

enum class NoteValue : int { Whole = 1, Half = 2, Quarter = 4, Eighth = 8, Sixteenth = 16, ThirtySecond = 32 };

struct Chunk {
    int start = 0, len = 0; // ticks inside the bar
    NoteValue value = NoteValue::Quarter;
    int dots = 0;
    bool triplet = false;
};

/** chunks(): split [s, e) (ticks inside a bar) into notatable values. */
[[nodiscard]] auto chunks(int s, int e, int bpb, const std::function<bool(int)> &tripletBeat) -> std::vector<Chunk>;

struct EngravedNote {
    int tick = 0; // absolute
    int len = 0;
    NoteValue value = NoteValue::Quarter;
    int dots = 0;
    bool rest = false;
    bool wholeRest = false; // a bar rest, centred
    bool triplet = false;
    int pitch = 0;
    Spelled spelled;
    std::optional<int> accidental; // shown: -1 flat, 0 natural, +1 sharp
    int stem = 0;                  // +1 up, -1 down, 0 none (rests, whole notes)
    int beam = -1;                 // index into the voice's beams
};

struct BeamGroup {
    int first = 0, last = 0; // note indices
    int stem = 1;
};
struct TupletGroup {
    int first = 0, last = 0;
    bool beamed = false; // all of it under one beam: no bracket
};

struct Voice {
    std::vector<EngravedNote> notes;
    std::vector<BeamGroup> beams;
    std::vector<TupletGroup> tuplets;
};

struct EngravedBar {
    int start = 0, bpb = 4;
    bool hasNotes = false; // committed music in it (else empty staves)
    Voice treble, bass;    // staff 0, 1
};

struct NoteRef {
    int bar = 0, staff = 0, index = 0;
};
struct Tie {
    NoteRef from, to;
};
struct ChordSymbol {
    int tick = 0;
    std::string name;
    NoteRef at;
};
struct ProvHead {
    int tick = 0;
    bool bassStaff = false;
    int step = 0;
};

struct Engraving {
    std::vector<EngravedBar> bars;
    std::vector<Tie> ties;
    std::vector<ChordSymbol> symbols; // one per tick, in tick order
    std::vector<ProvHead> prov;
    std::optional<KeySpelling> ks;
    int beatsPerBar = 4; // the time signature of the gutter (the last bar's)
};

/** renderLeadSheet without the drawing: the scrolling strip of a view state. */
[[nodiscard]] auto engrave(const ViewState &st) -> Engraving;

/** VexFlow's staff line of a step (bottom line 1, middle line 3). */
[[nodiscard]] inline auto staffLine(int step, bool bassStaff) -> double {
    return (step - (bassStaff ? 23 : 35)) / 2.0;
}

} // namespace leadsheet
