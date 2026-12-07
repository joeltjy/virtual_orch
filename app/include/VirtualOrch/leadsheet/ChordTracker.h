#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

/**
 * Chord labelling of the lead sheet: a port of orchestration/leadsheet/chords.py (no JUCE).
 *
 * Time is cut into units (half a beat). Each unit gets a pitch-class profile (how long each pitch class
 * sounds inside it, the bass counting extra), every chord template scores
 *   + share on chord tones - LAMBDA x share on other tones - missing tones (a missing fifth costs little)
 *   + a bonus when the bass is a chord tone, more when it is the root - a small cost for sevenths / aug,
 * and a Viterbi pass with a cost per chord change (higher off the beat) picks the sequence. Online, the
 * decoding is fixed-lag (OnlineViterbi): a unit is committed `lag` units after it was pushed and never
 * revised. The parameters are the prototype's final values (chords.P; see leadsheet/DECISIONS.md).
 */
namespace leadsheet::chords {

/** Qualities in the prototype's order: state = root * kQualities + quality. */
enum class Quality : int { Maj, Min, Dim, Aug, Dom7, Maj7, Min7, HalfDim7, Dim7 };
inline constexpr int kQualities = 9;
inline constexpr int kStates = 12 * kQualities; // 108

struct Params {
    double lambda = 1.0;     // LAMBDA
    double miss = 0.25;      // MISS
    double miss5 = 0.08;     // MISS5
    double bassIn = 0.15;    // BASS_IN
    double bassRoot = 0.15;  // BASS_ROOT
    double seventh = 0.12;   // SEVENTH
    double aug = 0.15;       // AUG
    double change = 0.9;     // CHANGE
    double changeOff = 0.6;  // CHANGE_OFF
    double minSound = 0.05;  // MIN_SOUND
    double bassW = 0.5;      // BASS_W
    // the key (Dec 6 2026, not in the prototype): with a key, a chord pays keyStep per circle-of-fifths step from the
    // key to the nearest key it belongs to, and keyUnheard per tone outside the key that is not sounding (E G in F
    // major: C, not Em with an unheard B)
    double keyStep = 0.1;
    double keyUnheard = 0.4;
    double keyDim = 0.2; // with a key, a bare diminished triad (vii°, the least common one; E G in F major: C)
};
inline constexpr Params kParams{};

[[nodiscard]] constexpr auto rootOf(int state) -> int { return state / kQualities; }
[[nodiscard]] constexpr auto qualityOf(int state) -> Quality { return static_cast<Quality>(state % kQualities); }
[[nodiscard]] constexpr auto stateOf(int root, Quality q) -> int { return root * kQualities + static_cast<int>(q); }

/** The chord symbol in the app's convention: Db Eb Ab Bb for major-type roots, C#m / G#m stay sharp. */
[[nodiscard]] auto name(int state) -> std::string;
/** "maj" / "min" / "dim" / "aug" (the triad class used for evaluation). */
[[nodiscard]] auto triadClass(int state) -> const char *;

/** (onset, end, pitch), in any time unit (seconds online, beats offline). */
struct SoundingNote {
    double on = 0.0;
    double end = 0.0;
    int pitch = 60;
};

struct UnitProfile {
    std::array<double, 12> w{}; // sounding time per pitch class / unit length
    int bassPc = -1;            // the lowest pitch covering >= 30 % of the unit, or -1
    double total = 0.0;         // w summed (numpy order)
};

/** chords.unit_profile: the notes overlapping [u0, u1), in the given order. */
[[nodiscard]] auto unitProfile(const std::vector<SoundingNote> &notes, double u0, double u1) -> UnitProfile;

using Scores = std::array<double, kStates>;

/** The key the chords are heard in (the viewer's key estimate). */
struct KeyContext {
    int tonic = 0; // pitch class
    bool minor = false;
};
/**
 * Circle-of-fifths steps (0..6) from the key to the nearest key whose scale holds every tone of the chord: a major
 * scale, or a harmonic minor counted as its relative major (V and vii°7 of a minor key are in it). 6 when none does.
 */
[[nodiscard]] auto keyDistance(int state, const KeyContext &key) -> int;
/** The key's own tones: the major scale, or the natural minor with its raised seventh. */
[[nodiscard]] auto keyTones(const KeyContext &key) -> std::array<bool, 12>;

/** chords.emission: every state's score for one unit (all zero when too little sounds); with a key, the key costs. */
[[nodiscard]] auto emission(const UnitProfile &profile, const Params &p = kParams,
                            const std::optional<KeyContext> &key = std::nullopt) -> Scores;

[[nodiscard]] inline auto changeCost(bool onBeat, const Params &p = kParams) -> double {
    return onBeat ? p.change : p.change + p.changeOff;
}

/** chords.viterbi (offline): the best state per unit. */
[[nodiscard]] auto viterbi(const std::vector<Scores> &e, const std::vector<bool> &onBeat) -> std::vector<int>;

struct Segment {
    double start = 0.0;
    double end = 0.0;
    int state = 0;
};

/** chords.segment_offline: ground-truth style chords of (onset, end, pitch) notes in beats, half-beat units. */
[[nodiscard]] auto segmentOffline(std::vector<SoundingNote> notes, double unit = 0.5) -> std::vector<Segment>;

/** chords.OnlineViterbi: push one unit at a time; the unit `lag` back is committed and pinned. */
class OnlineViterbi {
public:
    explicit OnlineViterbi(int lagUnits = 4) : lag(lagUnits) {}

    struct Commit {
        int unit = 0;
        int state = 0;
    };

    /** Push the scores of the next unit; returns the units committed by it (in order). */
    auto push(const Scores &e, bool onBeat) -> std::vector<Commit>;
    /** Commit every pushed unit not committed yet (end of input). */
    auto flush() -> std::vector<Commit>;
    [[nodiscard]] auto pushed() const -> int { return n; }
    [[nodiscard]] auto committedCount() const -> int { return static_cast<int>(committed.size()); }

private:
    [[nodiscard]] auto traceBack(int fromState, int toUnit) const -> int;
    auto pin(int k, int s) -> void;

    int lag;
    bool started = false;
    Scores delta{};
    std::vector<std::array<int16_t, kStates>> backs; // backs[j - 1]: pointers of unit j (j >= 1)
    std::vector<int> committed;
    int n = 0;
};

} // namespace leadsheet::chords
