#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

/**
 * Chord templates v1 (2026-11-30): orchestrates a WAITed chord without an OT forward pass, by copying the
 * orchestration of the closest chord in a bank mined from SymphonyNet scores (instrument x octave hits per note).
 *
 * C++ port of tools/chord_templates/chord_orch_match.py (the spec; docs/CHORD_TEMPLATES.md is the brief). Same
 * candidates, distance, draw (splitmix64) and transfer, so test_vectors.json reproduces exactly. One addition: an
 * allowed-instrument mask (the user's / model's instrument limits) that removes templates using a disabled instrument
 * while the candidates are collected, i.e. before the draw, so a chord never loses notes.
 */
class ChordTemplates {
public:
    static constexpr int kPrograms = 13;
    static constexpr uint32_t kAllPrograms = (1U << kPrograms) - 1U;

    /** The reference's constants (chord_orch_match.py), tunable from the preset JSON. */
    struct Params {
        double wBass = 1.5;
        double wTop = 1.5;
        double wInner = 1.0;
        double unmatched = 4.0;
        double wDur = 1.5;
        double wSize = 1.0;
        std::vector<int> prefilter{2, 4, 7, 12, 24, 128};
        int minCandidates = 64;
        int maxCandidates = 512;
        int topM = 8;
        double tau = 2.0;
        double sticky = 0.5;
        double repeat = 3.0;
        int recent = 4;
        int maxK = 8;
        /** Added to the velocity before the size target (> 0: fuller chords). Not in the reference (0 = as it). */
        int velocityOffset = 0;
    };

    /** Sticky timbre / no-repeat memory across calls (one per stream; reset on transport start). */
    struct State {
        uint32_t prevInstruments = 0; // 13-bit instrument mask of the previous chord's template
        std::vector<int32_t> recent;  // newest first
        auto reset() -> void {
            prevInstruments = 0;
            recent.clear();
        }
    };

    struct Note {
        int localId = 0;
        int pitch = 0;
        auto operator<(const Note &o) const -> bool { return std::pair(localId, pitch) < std::pair(o.localId, o.pitch); }
        auto operator==(const Note &o) const -> bool { return localId == o.localId && pitch == o.pitch; }
    };

    /** One played hit: the bank's program index (0..12) and the pitch it plays. */
    struct Hit {
        int program = 0;
        int pitch = 0;
    };

    struct Result {
        std::vector<Note> notes; // deduplicated, sorted by (localId, pitch)
        /** Per chord pitch (ascending, deduplicated): its hits, before the deduplication across notes. */
        std::vector<std::pair<int, std::vector<Hit>>> perNote;
        int templateIndex = -1;
        double distance = std::numeric_limits<double>::infinity();
        int candidates = 0;
        /** The (reduced) query and, per query note, its partner in the template (-1: none): for extend(). */
        std::vector<int> query;
        std::vector<int> partner;
    };

    /** A .json or .json.gz bank file; false (and `error`) when unreadable or malformed. */
    auto loadFile(const std::string &path, std::string &error) -> bool;
    /** The bank's JSON text. */
    auto loadJsonText(const std::string &text, std::string &error) -> bool;

    [[nodiscard]] auto empty() const -> bool { return k.empty(); }
    [[nodiscard]] auto size() const -> size_t { return k.size(); }

    /**
     * pitches: the chord (any order, duplicates ignored); vel 1..127; durCs the block's duration; seed: the block's
     * noteId; state: nullptr for a stateless match. allowedPrograms: bit i = program index i may play (kAllPrograms).
     */
    [[nodiscard]] auto orchestrate(const std::vector<int> &pitches, int vel, int durCs, uint64_t seed, State *state,
                                   uint32_t allowedPrograms = kAllPrograms) const -> Result;

    /**
     * A note that belongs to an already orchestrated chord but arrived after it: its hits from the same template, as
     * the transfer gives an unpaired note (the nearest paired note's partner). No new draw, no state change.
     */
    [[nodiscard]] auto extend(const Result &group, int pitch) const -> std::vector<Hit>;

    /** Program-index mask of the given local instrument ids (ids not in the bank are ignored). */
    [[nodiscard]] auto programMaskForLocalIds(const std::vector<int> &localIds) const -> uint32_t;
    [[nodiscard]] auto localIds() const -> const std::array<int, kPrograms> & { return localId; }

    /** The bank's GM program of program index 0..12. */
    [[nodiscard]] auto gmProgram(int program) const -> int { return gm[static_cast<size_t>(program)]; }

    /** Override params from a JSON object with the reference's names (W_BASS, TOP_M, PREFILTER, ...); unknown keys
     * are ignored. False (and `error`) on unparsable text. */
    auto setParamsFromJson(const std::string &json, std::string &error) -> bool;

    /** splitmix64(seed) -> [0, 1): (z >> 11) * 2^-53, as unit_random() in the reference. */
    [[nodiscard]] static auto unitRandom(uint64_t seed) -> double;

    Params params;

private:
    struct Align {
        double cost = 0.0;
        std::vector<std::pair<int, int>> pairs; // (query index, candidate index), ascending
    };
    [[nodiscard]] auto align(const std::vector<int> &a, const int *b, int m, bool wantPairs) const -> Align;
    [[nodiscard]] auto transfer(int32_t ti, const std::vector<int> &q, const std::vector<int> &partner, int p) const
        -> std::vector<Hit>;
    [[nodiscard]] auto reduceK(const std::vector<int> &p) const -> std::vector<int>;
    [[nodiscard]] auto durBucket(int cs) const -> int;
    [[nodiscard]] auto targetSize(int vel) const -> double;
    [[nodiscard]] auto candidates(const std::vector<int> &q, uint32_t allowed) const -> std::vector<int32_t>;
    auto index() -> void;

    // the bank, flattened: chord i has k[i] notes at pitch[offset[i] ..], mask[offset[i] ..]
    std::vector<int32_t> offset;
    std::vector<uint8_t> k;
    std::vector<uint8_t> dur;
    std::vector<int16_t> pitch;
    std::vector<uint64_t> mask;
    std::vector<double> chordSize;   // mean instruments per note
    std::vector<uint32_t> inst;      // 13-bit instrument set
    std::vector<std::vector<int32_t>> byK;   // per k: chord indices sorted by bass (ties: index)
    std::vector<std::vector<int16_t>> bassK; // parallel bass pitches
    std::array<int, kPrograms> localId{};
    std::array<int, kPrograms> gm{};
    std::array<int, kPrograms> lo{};
    std::array<int, kPrograms> hi{};
    std::vector<int> durEdges;
    std::vector<double> sizeQuantiles;
};
