#include "VirtualOrch/reduction/DensePitchBias.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace DensePitchBias {
namespace {

constexpr int denseEventWidth = 4;

auto lastOnsetCs(const std::vector<int32_t> &denseInputData) -> int32_t {
    int32_t last = 0;
    for (size_t i = 0; i + 3 < denseInputData.size(); i += denseEventWidth)
        last = denseInputData[i];
    return last;
}

/**
 * amt_causal offline sampling uses the last onset in the growing prefix as "now"
 * for the 5 s π / s_y window and the τ hold/ramp. Live RT also has a wall clock:
 * take max(clock, lastOnset) so generated-ahead notes stay inside the window (like
 * offline) while silence can still age the window once the clock catches up.
 * Pass nowCs < 0 when there is no clock (tests / offline-style).
 */
auto resolveNowCs(const std::vector<int32_t> &denseInputData, int32_t nowCs) -> int32_t {
    const int32_t last = lastOnsetCs(denseInputData);
    if (nowCs < 0)
        return last;
    return std::max(nowCs, last);
}

auto collectPitchWindowWithNow(const std::vector<int32_t> &denseInputData,
                               int32_t now,
                               int32_t skipProvisionalCs) -> PitchWindowStats {
    PitchWindowStats stats;
    const int32_t cutoff = now - WindowCs;
    const int32_t skipSnapped =
        skipProvisionalCs >= 0 ? DenseQuantize::snapDurationCs(skipProvisionalCs) : -1;

    std::array<int, DenseConfig::MaxPitch> pitchCounts{};
    std::array<int, DeltaBins> deltaCounts{};
    std::vector<int32_t> orderedPitches;
    orderedPitches.reserve(denseInputData.size() / denseEventWidth);

    int inRangeDeltaPairs = 0;
    for (size_t i = 0; i + 3 < denseInputData.size(); i += denseEventWidth) {
        const int32_t onset = denseInputData[i];
        if (onset <= cutoff || onset > now)
            continue;
        if (skipSnapped >= 0) {
            const int32_t durCs = DenseQuantize::snapDurationCs(
                denseInputData[i + 1] - static_cast<int32_t>(DenseVocab::DurOffset));
            if (durCs == skipSnapped)
                continue;
        }
        const int32_t pitch = pitchFromDenseNoteToken(denseInputData[i + 2]);
        if (pitch < 0 || pitch >= DenseConfig::MaxPitch)
            continue;
        ++pitchCounts[static_cast<size_t>(pitch)];
        if (! orderedPitches.empty()) {
            const int delta = pitch - orderedPitches.back();
            // Offline amt_causal: leaps outside [-12, 12] are dropped (not in D / s_y).
            if (isInRangeDelta(delta)) {
                ++deltaCounts[static_cast<size_t>(deltaIndex(delta))];
                ++inRangeDeltaPairs;
            }
        }
        orderedPitches.push_back(pitch);
    }

    stats.noteCount = static_cast<int>(orderedPitches.size());
    if (! orderedPitches.empty())
        stats.lastPitch = orderedPitches.back();

    std::set<int32_t> unique;
    for (const auto p: orderedPitches)
        unique.insert(p);
    stats.uniquePitches.assign(unique.begin(), unique.end());

    std::set<int32_t> uniqueDeltas;
    for (size_t i = 1; i < orderedPitches.size(); ++i) {
        const int delta = orderedPitches[i] - orderedPitches[i - 1];
        if (isInRangeDelta(delta))
            uniqueDeltas.insert(delta);
    }
    stats.uniqueDeltas.assign(uniqueDeltas.begin(), uniqueDeltas.end());

    const float n = static_cast<float>(std::max(stats.noteCount, 0));
    const float piDenom = n + static_cast<float>(DenseConfig::MaxPitch) * UnigramEpsilon;
    for (int p = 0; p < DenseConfig::MaxPitch; ++p) {
        stats.pi[static_cast<size_t>(p)] =
            (static_cast<float>(pitchCounts[static_cast<size_t>(p)]) + UnigramEpsilon) / piDenom;
    }

    const float d = static_cast<float>(std::max(inRangeDeltaPairs, 0));
    const float deltaDenom = d + static_cast<float>(DeltaBins) * DeltaEpsilon;
    for (int i = 0; i < DeltaBins; ++i) {
        stats.sDelta[static_cast<size_t>(i)] =
            (static_cast<float>(deltaCounts[static_cast<size_t>(i)]) + DeltaEpsilon) / deltaDenom;
    }

    return stats;
}

} // namespace

auto collectPitchWindow(const std::vector<int32_t> &denseInputData,
                        int32_t nowCs,
                        int32_t skipProvisionalCs) -> PitchWindowStats {
    return collectPitchWindowWithNow(denseInputData, resolveNowCs(denseInputData, nowCs),
                                     skipProvisionalCs);
}

auto collectPitchWindowAt(const std::vector<int32_t> &denseInputData,
                          int32_t prefixNowCs,
                          int32_t skipProvisionalCs) -> PitchWindowStats {
    return collectPitchWindowWithNow(denseInputData, prefixNowCs, skipProvisionalCs);
}

auto applyNoteLogitsBias(std::vector<float> &logits,
                         const PitchWindowStats &stats,
                         float tau,
                         float tauPrime) -> void {
    if (stats.noteCount <= 0 || stats.lastPitch < 0)
        return;
    if (logits.size() < DenseVocab::VocabSize)
        return;

    for (int instr = 0; instr < DenseConfig::MaxInstr; ++instr) {
        const size_t bandBase =
            DenseVocab::NoteOffset + static_cast<size_t>(instr) * DenseConfig::MaxPitch;
        for (int pitch = 0; pitch < DenseConfig::MaxPitch; ++pitch) {
            float &logit = logits[bandBase + static_cast<size_t>(pitch)];
            if (! std::isfinite(logit))
                continue;

            const float pi = stats.pi[static_cast<size_t>(pitch)];
            logit -= tau * std::log(pi);

            const int delta = pitch - stats.lastPitch;
            if (! isInRangeDelta(delta))
                continue;
            const float sy = stats.sDelta[static_cast<size_t>(deltaIndex(delta))];
            logit -= tauPrime * std::log(sy);
        }
    }
}

auto PitchTauScheduler::evaluate(int32_t nowCs,
                                 const std::vector<int32_t> &uniquePitches,
                                 const std::vector<int32_t> &uniqueDeltas,
                                 float tauBase,
                                 float tauPrimeBase,
                                 bool countNote) -> Result {
    // Same UI-vs-generation race as DurationTauScheduler: never rewind "now".
    if (hasScheduleNow)
        nowCs = std::max(nowCs, lastScheduleNowCs);
    lastScheduleNowCs = nowCs;
    hasScheduleNow = true;

    const auto gainedElement = [](bool hasPrev,
                                  const std::vector<int32_t> &prev,
                                  const std::vector<int32_t> &cur) -> bool {
        if (! hasPrev)
            return true;
        for (const int32_t value: cur) {
            if (! std::binary_search(prev.begin(), prev.end(), value))
                return true;
        }
        return false;
    };

    const auto heldValue = [](int32_t nowCsLocal, int32_t stableSinceCs, int notesSinceReset,
                              float base) -> float {
        const float heldSeconds =
            static_cast<float>(nowCsLocal - stableSinceCs)
            / static_cast<float>(DenseConfig::TimeResolution);
        // Hold until 2 s *or* 10 notes, whichever is earlier.
        if (heldSeconds < TauHoldSeconds && notesSinceReset < TauHoldNotes)
            return base;
        // Capped: unbounded doubling overflows the logits after ~1280 notes.
        return std::min(base * TauRampCapMultiplier,
                        base * std::pow(TauRampBase, static_cast<float>(notesSinceReset) / 10.0f));
    };

    // τ: empty S → base. Else reset when S gains a pitch.
    if (uniquePitches.empty()) {
        lastS.clear();
        hasS = false;
        sNotesSinceReset = 0;
    } else if (gainedElement(hasS, lastS, uniquePitches)) {
        lastS = uniquePitches;
        sStableSinceCs = nowCs;
        sNotesSinceReset = countNote ? 1 : 0;
        hasS = true;
    } else {
        lastS = uniquePitches;
        if (countNote)
            ++sNotesSinceReset;
    }

    // τ′: empty D → base. Else a new in-range interval halves τ′ (Nov 26 2026: it went back to base, so a
    // repeated interval pattern with an occasional variation, -7 +6 with one -8, never ramped): 10 notes back
    // on the ramp (base · 2^(n/10)); below 10 notes the hold applies again, so it is base.
    if (uniqueDeltas.empty()) {
        lastDeltas.clear();
        hasDeltas = false;
        deltaNotesSinceReset = 0;
    } else if (gainedElement(hasDeltas, lastDeltas, uniqueDeltas)) {
        const int kept = hasDeltas ? std::max(0, deltaNotesSinceReset - TauHoldNotes) : 0;
        lastDeltas = uniqueDeltas;
        deltaStableSinceCs = nowCs;
        deltaNotesSinceReset = kept + (countNote ? 1 : 0);
        hasDeltas = true;
    } else {
        lastDeltas = uniqueDeltas;
        if (countNote)
            ++deltaNotesSinceReset;
    }

    return {hasS ? heldValue(nowCs, sStableSinceCs, sNotesSinceReset, tauBase) : tauBase,
            hasDeltas ? heldValue(nowCs, deltaStableSinceCs, deltaNotesSinceReset, tauPrimeBase)
                      : tauPrimeBase};
}

auto PitchTauScheduler::reset() -> void {
    lastS.clear();
    lastDeltas.clear();
    sStableSinceCs = 0;
    deltaStableSinceCs = 0;
    lastScheduleNowCs = 0;
    sNotesSinceReset = 0;
    deltaNotesSinceReset = 0;
    hasS = false;
    hasDeltas = false;
    hasScheduleNow = false;
}

auto MelodyPitchBias::window(const Line &line, int32_t nowCs) -> PitchWindowStats {
    std::vector<int32_t> quads;
    quads.reserve(line.size() * 4);
    for (const auto &[on, p]: line) {
        if (on > nowCs)
            continue;
        quads.insert(quads.end(), {on, static_cast<int32_t>(DenseVocab::DurOffset) + 10,
                                   static_cast<int32_t>(DenseVocab::NoteOffset) + std::clamp(p, 0, DenseConfig::MaxPitch - 1),
                                   static_cast<int32_t>(DenseVocab::VelocityOffset)});
    }
    return collectPitchWindowWithNow(quads, nowCs, -1);
}

auto MelodyPitchBias::apply(std::vector<float> &logits, size_t base, const Line &line, int32_t nowCs, float tauBase)
    -> PitchTauScheduler::Result {
    if (tauBase <= 0.0f || logits.size() < base + 128)
        return {0.0f, 0.0f};
    const auto w = window(line, nowCs);
    const auto taus = scheduler.evaluate(nowCs, w.uniquePitches, w.uniqueDeltas, tauBase, tauBase, false);
    if (w.noteCount <= 0 || w.lastPitch < 0)
        return taus;
    // the melody's own mass before and after: kept (log-sum-exp over the band)
    const auto lse = [&] {
        float mx = -INFINITY;
        for (size_t p = 0; p < 128; ++p)
            if (std::isfinite(logits[base + p]))
                mx = std::max(mx, logits[base + p]);
        if (! std::isfinite(mx))
            return mx;
        double z = 0.0;
        for (size_t p = 0; p < 128; ++p)
            if (std::isfinite(logits[base + p]))
                z += std::exp(static_cast<double>(logits[base + p] - mx));
        return mx + static_cast<float>(std::log(z));
    };
    const float before = lse();
    if (! std::isfinite(before))
        return taus;
    for (int p = 0; p < 128; ++p) {
        float &x = logits[base + static_cast<size_t>(p)];
        if (! std::isfinite(x))
            continue;
        if (p < DenseConfig::MaxPitch)
            x -= taus.tau * std::log(w.pi[static_cast<size_t>(p)]);
        const int delta = p - w.lastPitch;
        if (isInRangeDelta(delta))
            x -= taus.tauPrime * std::log(w.sDelta[static_cast<size_t>(deltaIndex(delta))]);
    }
    const float shift = before - lse();
    for (size_t p = 0; p < 128; ++p)
        if (std::isfinite(logits[base + p]))
            logits[base + p] += shift;
    return taus;
}

auto MelodyPitchBias::count(const Line &line, int32_t nowCs, float tauBase) -> void {
    if (tauBase <= 0.0f)
        return;
    const auto w = window(line, nowCs);
    (void) scheduler.evaluate(nowCs, w.uniquePitches, w.uniqueDeltas, tauBase, tauBase, true);
}

} // namespace DensePitchBias
