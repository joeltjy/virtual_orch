#pragma once

#include "VirtualOrch/reduction/R66Rules.h"

#include <cstdint>
#include <string>
#include <vector>

/**
 * Hybrid v1.6, model 2: the harmony-first R66 model (orchestration docs/v1.6_simultaneous_docs.md; R100 + R101), ported
 * 1:1 from overnight/r66_tok.py (R66_HARM=1 R66_SILTOK=1), harm_label.py and r66_replay.py with samplingV1's flags
 * fixed (--mode r64 --no_off 1 --cut_clash 1 --melafter 1 --topk 8 --seventh3 1 --melsemi 1 --nomaj7 1 --pfit 1
 * --double 0 --minp 0.1 --max_groups 1 --pedonset 1 --melreg 2 --meljump 1 --melshift 1 --melstart 1 --melmin 8).
 * v1.5's R66Rules / R66::Engine are untouched; the shared pieces (SHAPE_N, the chord test, piano fit, voicing) are
 * reused from R66Rules.
 *
 * Stream: as v1.5, except a chord group is [TIME t][DUR d][HARM prog,h][NOTE prog,bass][SHAPE_N][NOTE prog,top] (the
 * second TIME is gone). HARM ids: 55,793 + h (program 48) and 55,933 + h (program 49), h = 0..138 a harmony
 * (harm_label.HARMS: 13 qualities x 12 roots, duplicates dropped) or 139 NONE. SIL_ON 56,073 / SIL_OFF 56,074 (context
 * only: never offered). Vocabulary 56,075.
 */
namespace R66H {

using R66::Event;
using R66::Events;
using R66::Kind;
using R66::Pcs;

constexpr int32_t kHarmBase = 55793; // = v1.5's vocabulary (VOCAB before R100)
constexpr int32_t kHarmonies = 139;
constexpr int32_t kNone = kHarmonies; // harm_label.NONE
constexpr int32_t kNH = kHarmonies + 1;
constexpr int32_t kSilOn = kHarmBase + 2 * kNH;
constexpr int32_t kSilOff = kSilOn + 1;
constexpr int32_t kVocab = kSilOff + 1; // 56,075

// samplingV2 (fixed): samplingV1 + --melmin 8 --mellegato 30 --melcont 0.5 --melphr 0.5
constexpr int32_t kMaxGroups = 1;  // --max_groups 1 (R93)
constexpr double kMinP = 0.1;      // --minp 0.1 (R85): min p(harmony) of the played candidate
constexpr int32_t kMelMin = 10;     // --melmin 8 (R102)
constexpr int32_t kMelLo = 60;     // --melreg 2 (R96): melody in C4..C7
constexpr int32_t kMelHi = 96;
constexpr int32_t kMelLegato = 30; // --mellegato 30 (R104): a sounding melody note held over a gap up to 30 cs
constexpr double kMelCont = 0.5;   // --melcont 0.5 (R106): min p(melody) to continue a phrase at its last note's end
constexpr double kMelPhr = 0.5;    // --melphr 0.5 (R105): min p(melody) for a note that starts a new phrase
constexpr int32_t kPhraseGap = 30; // R105: a new phrase = no melody sounding in the last 30 cs

struct Harmony {
    Pcs pcs = 0;
    int32_t root = 0;
    int32_t quality = 0; // index into harm_label.QUAL
    bool maj7 = false;   // maj7 / mM7 / augM7 (NOMAJ7: never offered)
    std::string name;
};
/** harm_label.HARMS, in id order. */
auto harmonies() -> const std::vector<Harmony> &;
[[nodiscard]] inline auto harmId(int32_t prog, int32_t h) -> int32_t { return kHarmBase + (prog == R66::kOff ? kNH : 0) + h; }
[[nodiscard]] inline auto isHarmToken(int32_t id) -> bool { return id >= kHarmBase && id < kHarmBase + 2 * kNH; }
/** HARM token id -> (prog, h). */
[[nodiscard]] auto idHarm(int32_t id) -> std::pair<int32_t, int32_t>;
/** The harmony's pitch classes (NONE: 0, meaning "any"). */
[[nodiscard]] auto harmPcs(int32_t h) -> Pcs;
[[nodiscard]] auto harmName(int32_t h) -> std::string;
/**
 * A harmony for a group written without one (model 1's mirrored notes; the doubling): the harmonies containing every
 * pitch class, the fewest extra pitch classes first, then the one rooted on the bass, then the lowest id; NONE for one
 * pitch class (harm_label: NONE only for a lone pitch class) or when none contains them.
 */
[[nodiscard]] auto labelOf(Pcs pcs, int32_t bassPitch) -> int32_t;

/** A piano key, as r66_replay's PIANO_W (live: off = INT32_MAX while it is down). */
struct PianoKey {
    int32_t on = 0, off = INT32_MAX, pitch = 0;
};

/** r66_tok.check + r66_replay.viol with MAXG 1 and PEDONSET (orchestra events only; others are ignored). */
[[nodiscard]] auto violations(const Events &ev) -> int32_t;
[[nodiscard]] auto addsViolation(const Events &base, const Event &x) -> bool;
/** r66_replay.harm_allowed: harmonies a new group may take with the sounding chord pitch classes S. */
[[nodiscard]] auto harmAllowed(Pcs sounding) -> std::vector<int32_t>;
/**
 * r66_replay.masks_note: the allowed NOTE / HARM ids of an event at t (programs `progs`; 48 / 49 give HARM ids).
 * `keys`: the piano keys (MELREG, MELSTART). `melHold` / `pedHold`: times of held chords whose melody / pedal waits.
 */
[[nodiscard]] auto allowedNotes(const Events &ev, int32_t t, int32_t lastKey, const std::vector<int32_t> &progs,
                                const std::vector<PianoKey> &keys, const std::vector<int32_t> &melHold,
                                const std::vector<int32_t> &pedHold, int32_t melCutMin = -1) -> std::vector<int32_t>;
/** v1.6 live (Joel, Dec 6 2026): a new melody note may start while the last one sounds once that one has sounded this
 *  long (cs); it is then cut at the new onset (HarmEngine::cutForMelody). samplingV2 masks the melody until 5 cs
 *  before the sounding note ends (melCutMin -1). */
constexpr int32_t kMelCutMin = 25;
/** mask_bass_h: bass NOTE ids inside harmony h that make a chord with the sounding pitch classes. */
[[nodiscard]] auto allowedBass(const Events &ev, int32_t t, int32_t prog, int32_t h) -> std::vector<int32_t>;
/** mask_shape(ev, t, b, h): SHAPE_N ids over bass b inside harmony h (h < 0: no harmony test). */
[[nodiscard]] auto allowedShapes(const Events &ev, int32_t t, int32_t b, int32_t h) -> std::vector<int32_t>;
/** The event's tokens (harmony layout) at stream time t - off, appended to ids / vels. */
auto appendTokens(const Event &e, int32_t off, std::vector<int64_t> &ids, std::vector<int64_t> &vels) -> void;

} // namespace R66H
