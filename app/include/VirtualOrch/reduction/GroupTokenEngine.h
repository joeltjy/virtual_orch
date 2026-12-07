#pragma once

#include "VirtualOrch/DensitySplit.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "VirtualOrch/reduction/DenseDurationBias.h"
#include "VirtualOrch/reduction/DenseOnsetGapBias.h"
#include "VirtualOrch/OpLogDraw.h"
#include "VirtualOrch/reduction/DensePitchBias.h"
#include "VirtualOrch/reduction/ForcedChordNote.h"
#include "VirtualOrch/reduction/GroupChord.h"
#include "VirtualOrch/reduction/StreamingKvCache.h"

/**
 * HYBRID v1.4 (2026-11-26): ChordTokenEngine (v1.2) with the v1.4 GROUP tokens (orchestration
 * docs/model_specs/v14_group_tokens.txt; Python: overnight/pkg/groups4.py, wait4.py, sample_v4.py). A copy, so v1.2
 * stays as it is. What changed from ChordTokenEngine:
 *   - an orchestra event is a quad [onset][dur][pitch][vel] or a GROUP [onset][dur][BASS][SHAPE x N][vel]: after the
 *     pitch the model draws a velocity (single note) or a SHAPE x N (groups4 offset 0..327 at shape0(): continuation
 *     model m1_v4 11768, vocab 12096; group model m2_v4 11911, vocab 12239) and then the velocity;
 *   - the fire / give-up block is [SDUR][BASS][SHAPE x N][SVEL] (main item a group) or [SDUR][PITCH][SVEL] (k = 1, a
 *     single note); K's k = the main item's pitch classes (m2_v4 round 1): SHAPE masked to exactly k pitch classes, a
 *     single note only when k = 1. After [EXPIRED] the model draws a WAIT (re-wait) or SDUR (give up);
 *   - a group / block leaves the engine as ONE OutNote (pitch = bass, shape = offset): it is not decoded into notes
 *     here (the OT / playback expand it, GroupChord::expand);
 *   - chord candidates (precompute): one per anticipated piano pitch (top 5), each decoding its whole block after the
 *     pitch; scored p(pitch) x p(block's BASS and SHAPE); the single-vs-group choices are made once for all branches
 *     (summed over them) so the batch stays aligned; the precomputed leftover is a single note;
 *   - match rule on the block's pitch classes (bass + shape); inference rule: BASS masked to the inferred chord's
 *     pitch classes, SHAPE to that chord's shape over the drawn bass (else to k pitch classes).
 * (ChordTokenEngine's description follows.)
 *
 * Informative WAIT (overnight model 2, 2026-11-23; vocab 11879). Token ids:
 *   onset 0..9999 (cs from the line origin), duration 10000 + d (q5), piano note 11000 + p,
 *   orchestra note 11128 + p, velocity 11640 + v (q8),
 *   [WAIT d] = 11768 + d / 3 - 1 (d = 3..300 cs, 3 cs grid), [COUNT k] = 11868 + k - 1 (k = 1..10),
 *   [EXPIRED] = 11878 (sampler-written, never sampled).
 * [WAIT d][COUNT k] = "the pianist's next onset is d cs after the event right before this WAIT; put k
 * orchestra notes on it". The window is [ref + d - 6, ref + d + 6]: a piano onset in it FIRES the WAIT
 * (first piano note, the k orchestra notes on the piano onset, the rest of the chord); an earlier
 * piano onset is ordinary input (the WAIT stays); none by ref + d + 6 writes [EXPIRED] there.
 *
 * This is the live port of overnight/pkg/sample_overnight.py (orchestration repo), three modes:
 *   Unconstrained   the model's own sampling (orchestra chords, WAITs with any COUNT);
 *   LineLegato (A)  one orchestra line; after each note [t_s, t_e] a PROVISIONAL [WAIT x][COUNT 1] is
 *                   written (x = its duration on the WAIT grid); a piano onset in [t_e - 6, t_e] fires
 *                   it, otherwise it is removed at t_e and the next note starts exactly at t_e;
 *   LineRests (B)   as A, but after a removal the model draws any onset >= t_e (rests) or its own
 *                   [WAIT d] with COUNT forced to 1 (fires / expires as in Unconstrained).
 * Sampling as the Python sampler: masks -> min-p 0.25 (duration / pitch / velocity) -> temperature
 * (onset / WAIT / COUNT 1.0, the rest 0.5) -> top-p 0.98. Piano notes, [EXPIRED] and the provisional
 * WAITs are never sampled. Piano notes within 5 cs of a group's first onset join the group (training
 * merge); a drawn orchestra onset is > 5 cs after the last piano onset, and a piano onset arriving
 * at or before a not-yet-played orchestra onset + 5 cuts that note (the piano goes first, as the
 * sampler's redraw rule).
 *
 * Anticipation (batched precompute): when a WAIT becomes pending, the engine feeds the target onset
 * T = ref + d, takes the most likely duration, and keeps the top-5 piano pitches (batch 1, scratch).
 * It then tiles that KV state to 5 branches and, one batched call per step(), feeds each branch's
 * pitch, its most likely velocity, and draws the k orchestra notes forced onto T. If the pianist's
 * first note at the fire is one of the five and its branch is complete, those notes are emitted at
 * once (no decode on the critical path); otherwise they are decoded then (k x 3 calls).
 *
 * Times are absolute app centiseconds. No JUCE: the transformer wraps it (and tests drive it).
 *
 * CHORD-TOKEN MODE (Settings::chordTokens; model "m2c", vocab 14071, Hybrid v1.2; spec B3f, token layout =
 * orchestration/overnight/pkg/wait3.py):
 *   [WAIT d] 11768 + d/3 - 1 (d 3..300), [K k,+1] 11868 + (k-1)*2 + plus (k = pitch classes 1..4, plus = one
 *   leftover quad follows), [EXPIRED] 11876, [LATE d] 11877 + d/3 - 1 (d 3..99), [DUR?] 11910 (a piano quad's
 *   duration slot), [CHORD] 11911 + (type*12 + root)*10 + (n-1) (VoicingBank::kTypeNames order, n 1..10).
 *   - [WAIT d][K] right after the previous orchestra onset; WAITs under 6 cs are masked (training floor; 12 cs when
 *     plus = 1, so K's plus tokens are masked after a WAIT under 12 cs).
 *   - Fire (B3f CHORD BRANCHES): [all piano quads of T, each DUR?][CHORD][SDUR 10000+q][BASS 11128+p][SVEL 11640+v]
 *     [leftover quad at T if plus]. The block follows the piano notes that came in with the target (the input's
 *     own grouping; no extra wait). The precompute's branches are chord candidates: the top-5 piano pitches each
 *     give p(CHORD | pitch); chord type + root are scored by sum p(pitch) p(chord | pitch), and the top 5 have
 *     their full block decoded after their largest contributor. At the fire a candidate matches if the piano
 *     pitch classes plus its own form a triad, a seventh or fewer than 3 pitch classes (several: the best score);
 *     its block is written as is. Otherwise CHORD's type and root are inferred (ChordTheory::infer), the model
 *     picks n, and SDUR / BASS / SVEL (+ leftover) are decoded live. The context keeps the tokens; the OT gets
 *     the block decoded into notes (VoicingBank, duration q, velocity v).
 *   - Window close (a WAIT's, any d, or a LATE's): the model draws [LATE d] or [EXPIRED] (LATE masked to the values
 *     whose window has not passed; window [close + d - 6, close + d + 6], from the close on; no LATE after
 *     maxLates of them). A piano onset already known to be past the close forces LATE d = its true delay.
 *     After [EXPIRED] the model draws a WAIT (a re-wait: the next draw is a WAIT with the same K) or a CHORD masked
 *     to k (give up: the rest of the block (+ leftover) is decoded at once and plays now with no piano).
 *   - Piano quads are written with [DUR?] at key-down; the release writes the real duration only while no
 *     model-written unit (orchestra quad, WAIT/K, chord block, LATE) follows the quad.
 *   - After a piano onset the orchestra may share it (no 5 cs block, B3f 1g).
 */
class GroupTokenEngine {
public:
    /** The key now (keyWeights over the last ~8 s, ChordTheory::estimateKey): tonic + 12 if minor; -1 with no notes. */
    auto estimatedKey(int32_t atCs) const -> int32_t;
    static constexpr int32_t kOnsetMax = 9999;
    static constexpr int32_t kDur0 = 10000;
    /** No orchestra note in the context under 100 ms (Joel, Dec 6 2026): cuts are written as at least this. */
    static constexpr int32_t kContextMinCs = 10;
    static constexpr int32_t kPiano0 = 11000;
    static constexpr int32_t kOrch0 = 11128;
    static constexpr int32_t kVel0 = 11640;
    static constexpr int32_t kWait0 = 11768;
    static constexpr int32_t kCount0 = 11868;
    static constexpr int32_t kExpired = 11878;
    static constexpr int32_t kVocab = 11879;
    static constexpr int32_t kGrid = 3;
    // The default fire window around a WAIT's predicted onset (Settings::fireWindowCs): +-kEps.
    static constexpr int32_t kEps = 6;
    static constexpr int32_t kMaxWait = 300;
    static constexpr int32_t kMaxCount = 10;
    static constexpr int32_t kMergeCs = 5; // the training merge: piano notes within 5 cs of a group's first note are one onset
    // A fire's chord (match rule, inference) also counts the piano keys still down that went down at most this long
    // before its onset: the first part of a chord the 5 cs merge split (e.g. D5 C4 then A3 9 cs later). Keys down
    // longer are left out: at the fire a sustained note cannot be told from one carried over a little past its end.
    static constexpr int32_t kSplitChordCs = 15;
    static constexpr int kBranches = 5;

    // chord-token model (m2c, wait3.py)
    static constexpr int32_t kK0 = 11868;
    static constexpr int32_t kChordExpired = 11876;
    static constexpr int32_t kLate0 = 11877;
    static constexpr int32_t kLateMax = 99;
    static constexpr int32_t kDurUnknown = 11910;
    static constexpr int32_t kShape0Group = 11911;                       // m2_v4: SHAPE x N after [DUR?]
    static constexpr int32_t kShape0Continuation = 11768;                // m1_v4
    static constexpr int32_t kGroupVocab = kShape0Group + GroupChord::kShapes;               // 12239
    static constexpr int32_t kContinuationVocab = kShape0Continuation + GroupChord::kShapes; // 12096
    static constexpr int32_t kWaitFloor = 6;      // cs, training floor without the leftover
    static constexpr int32_t kWaitFloorPlus = 12; // ... and with it
    static constexpr auto kToken(int32_t k, bool plus) -> int32_t {
        return kK0 + ((k < 1 ? 1 : (k > 4 ? 4 : k)) - 1) * 2 + (plus ? 1 : 0);
    }
    static constexpr auto kOf(int32_t token) -> int32_t { return (token - kK0) / 2 + 1; }
    static constexpr auto plusOf(int32_t token) -> bool { return ((token - kK0) % 2) == 1; }
    /** The chord's notes for a [K k,+1] token: k, + 1 with the leftover. */
    static constexpr auto notesOf(int32_t token) -> int32_t { return kOf(token) + (plusOf(token) ? 1 : 0); }
    static constexpr auto lateToken(int32_t d) -> int32_t {
        const int32_t q = ((d + kGrid / 2) / kGrid) * kGrid;
        return kLate0 + (q < kGrid ? kGrid : (q > kLateMax ? kLateMax : q)) / kGrid - 1;
    }
    static constexpr auto lateValue(int32_t token) -> int32_t { return (token - kLate0 + 1) * kGrid; }

    static constexpr auto waitToken(int32_t d) -> int32_t { return kWait0 + quantizeWait(d) / kGrid - 1; }
    static constexpr auto waitValue(int32_t token) -> int32_t { return (token - kWait0 + 1) * kGrid; }
    /** The longest WAIT allowed (Settings::maxWaitCs on the grid, at most kMaxWait). */
    [[nodiscard]] auto maxWait() const -> int32_t {
        return cfg.maxWaitCs > 0 ? std::clamp(cfg.maxWaitCs / kGrid * kGrid, kGrid, kMaxWait) : kMaxWait;
    }
    static constexpr auto countToken(int32_t k) -> int32_t {
        return kCount0 + (k < 1 ? 1 : (k > kMaxCount ? kMaxCount : k)) - 1;
    }
    static constexpr auto quantizeWait(int32_t d) -> int32_t {
        const int32_t q = ((d + kGrid / 2) / kGrid) * kGrid;
        return q < kGrid ? kGrid : (q > kMaxWait ? kMaxWait : q);
    }
    static auto q5(int32_t d) -> int32_t;
    static auto q8(int32_t v) -> int32_t;

    enum class Mode { Unconstrained, LineLegato, LineRests };

    struct Settings {
        Mode mode = Mode::Unconstrained;
        int32_t bandLow = 55;   // line modes: orchestra pitch band (inclusive)
        int32_t bandHigh = 84;
        float onsetTemperature = 1.0f; // onset / WAIT / COUNT
        /**
         * After an EXPIRED, no new WAIT until the next piano onset (the orchestra goes on). The model's
         * favourite move after an expiry is the shortest WAIT, which live (a pause, a held chord) expires
         * again and again: those retries hit ~25% against ~55% for a WAIT drawn after a note.
         */
        bool noWaitAfterExpiry = false;
        /**
         * A piano onset within the fire window of any of the model's waitTopK most likely WAIT lengths (not
         * only the drawn one) fires; the WAIT token is rewritten to that length (the pending WAIT stays in the
         * KV scratch tail, so the rewrite costs nothing). 1 = the drawn length only.
         */
        int32_t waitTopK = 1;
        /**
         * No WAIT shorter than this (cs), so a drawn WAIT leaves the precompute time to finish: when the onset
         * step draws a shorter [WAIT d], an orchestra note goes in its place (see shortWaitRedraw); the longer
         * WAITs keep their probability, and shorter lengths are not among the waitTopK alternatives.
         * 0 = the model's full range.
         */
        int32_t minWaitCs = 0;
        /**
         * No orchestra and no WAIT drawn for the first startDelayCs after reset() (the piano still goes into the
         * context): the model has never seen a context without orchestra (Hybrid v1.2 preset "startDelayMs").
         */
        int32_t startDelayCs = 0;
        /** A WAIT under minWaitCs: false = the orchestra note at the WAIT's predicted onset, true = an onset redrawn. */
        bool shortWaitRedraw = false;
        /**
         * The fire window: a piano onset within +-fireWindowCs of a WAIT's length fires. Training used +-6 cs
         * (Hybrid v1.1 too, with waitTopK 3); +-10 fires more on live playing (replay: 58% -> 80%).
         */
        int32_t fireWindowCs = kEps;
        /**
         * Live input reaches the engine late (the input stage, a slow step): a WAIT whose window has closed
         * is expired only expiryGraceCs later, so a key that landed in the window but has not arrived yet
         * still fires. The EXPIRED is written at the window's end all the same. A later piano onset decides
         * at once (it shows the window closed empty).
         */
        int32_t expiryGraceCs = 0;
        /**
         * How long a piano group stays open for more notes of its onset (cs from its first note; kMergeCs = the
         * training merge). Nothing is drawn while it is open. Shorter: the WAIT after a piano onset is drawn sooner,
         * but a note arriving after the close starts its own onset (a rolled chord splits). Nov 30 2026.
         */
        int32_t groupCloseCs = kMergeCs;
        /**
         * With groupCloseCs < kMergeCs (the speculative WAIT, Nov 30 2026): a piano note within kMergeCs of a closed
         * group's first note still belongs to that onset, as the training merge has it. What was drawn since the
         * close (a WAIT, its K, notes that have not started) is rolled back, the note joins the group with its onset
         * snapped to the group's, and the group is written again, so the context is the one a kMergeCs close gives
         * and the model draws again from it. When something drawn since has already started, only what follows it
         * is rolled back and the note is written after it, still at the group's onset.
         */
        bool mergeLateNotes = false;
        /** A fired group's close (cs from its first note; -1 = groupCloseCs): after a fire, the next WAIT can be drawn
         * this soon. With mergeLateNotes, a note of the onset after it still joins (up to kMergeCs). Nov 30 2026. */
        int32_t firedGroupCloseCs = -1;
        /**
         * A pending WAIT the piano plays through is dropped (Nov 30 2026): once the piano has played dropWaitOnsets
         * distinct onsets before its window (keys within kMergeCs are one onset) AND dropWaitAfterCs have passed since
         * its reference, the WAIT and its K are removed (as if never drawn; the piano notes stay) and model 2 draws
         * again. 0 = off.
         */
        int32_t dropWaitOnsets = 0;
        int32_t dropWaitAfterCs = 50;
        float otherTemperature = 0.5f; // duration / pitch / velocity
        float minP = 0.25f;            // duration / pitch / velocity (0 = off)
        float topP = 0.98f;
        /**
         * Durations (DUR, and m2's SDUR) only: their own temperature / min-p, instead of otherTemperature / minP
         * (unset = those). orchestration 2026-11-27: at 0.5 / 0.25 the free durations collapse to 10 cs (74% vs the
         * data's 18%) and the long block durations are cut; 1.0 / 0 is close to the data, no more bursts.
         */
        std::optional<float> durationTemperature;
        std::optional<float> durationMinP;
        /**
         * The onset step (m2): WAIT's share of WAIT + orchestra onsets is cut to at most waitCeiling (0 = off); the
         * WAIT lengths keep their relative probabilities, as do the onsets. orchestration 2026-11-27: m2v4_d3 WAITs
         * ~90% on dense piano (the data ~45-80% at the same density); offline 0.7-0.8 gave 64-67%, no bursts. Offline
         * the free side was the onsets before the next piano onset; live that is unknown, so here it is every
         * orchestra onset allowed now (the effect may be weaker). The share is the plain softmax at onsetTemperature (no nucleus).
         */
        float waitCeiling = 0.0f;
        /** The longest WAIT model 2 may draw, cs (0 = kMaxWait, the vocabulary's 3 s); the longer WAITs are masked. */
        int32_t maxWaitCs = 0;
        bool precompute = true;
        /** A fired WAIT whose piano pitch is not in the anticipated top 5 plays the rank-1 branch's notes. */
        bool outsideTopFiveAsRankOne = true;
        /** At most this many notes per fired WAIT, whatever its COUNT (0 = COUNT notes): the polyphony cap. */
        int32_t maxFireNotes = 0;
        /** A drawn orchestra onset is at most this far after now. */
        int32_t maxAheadCs = 300;
        /** Nothing new is drawn while the last written event is this far ahead of now. */
        int32_t drawAheadCs = 50;
        /** A further chord note may join an orchestra onset at most this far in the past. */
        int32_t chordLateCs = 0;
        /**
         * What a piano onset does to the generated notes not yet started (the legacy Hybrid's modes):
         *   Jam: those at or after (onset - 5) go (the piano goes first);
         *   Edit: those editKeepCs or more after the onset go, the rest stay;
         *   Accompaniment: all stay.
         * Kept notes after the piano's onset stay in the context with the piano notes written among
         * them in onset order.
         */
        enum class InputCut { Jam, Edit, Accompaniment };
        InputCut inputCut = InputCut::Jam;
        int32_t editKeepCs = 200;
        /** Earliest onset of a new orchestra note (the polyphony cap's lower bound, absolute cs). */
        int32_t minOnsetCs = INT32_MIN;
        /** Orchestra durations drawn (cs, on the 5 cs grid). */
        int32_t minDurationCs = 10;
        int32_t maxDurationCs = 500;
        /** A chord's next note: at least the previous pitch (true), or any (false). At most maxChordNotes. */
        bool ascendingChords = true;
        int32_t maxChordNotes = 10;
        /** An item stacked on the current onset whose allowed bass pitches (the register) hold less than this share
         *  of the model's own pitch distribution (before any mask or bias) is not drawn: the chord ends
         *  (ForcedChordNote.h, as v1.1 / v1.2; Nov 27 2026). 0 = off. */
        float minChordNoteShare = ForcedChordNote::kDefaultMinShare;
        /** Free notes as one monophonic line (v1.4 simultaneous "hybrid", Nov 27 2026): single plain notes (no group,
         *  no stacking), each starting no earlier than the previous free note ends, at C#4 and up while the register
         *  reaches there. Notes fired by a WAIT are not affected. */
        bool freeMonophonic = false;
        /** Line A: a legato fill whose start is more than this in the past is skipped (the engine is behind). */
        int32_t lagGuardCs = 10;
        /** Context window: past `maxTokens` the oldest events go (re-based to onset 0), down to `keepTokens`. */
        size_t maxTokens = 500;
        size_t keepTokens = 300;
        /**
         * Held keys are written with an estimated duration (the median of the pianist's last 16 released notes,
         * at least the time it has been down). false (default) = never rewritten, so the KV cache never re-feeds;
         * true = rewritten at its note-off (scratch tail), committed after holdCommitCs.
         */
        bool rewriteHeldDurations = false;
        int32_t holdCommitCs = 100;
        uint64_t seed = 0;
        /**
         * Overnight model 1 (continuation, vocab 11768): no WAIT / COUNT / EXPIRED; the piano goes first when a
         * drawn orchestra onset is AT or after a piano onset (gap 0, not 5); an orchestra note may share the piano's
         * onset (the T3'' / v1 rules of sample_overnight.generate for m1). Unconstrained mode only.
         */
        bool continuation = false;
        /**
         * The chord-token model 2 (m2c, vocab 14071; see the class comment). Unconstrained mode only. `voicings`
         * decodes CHORD blocks for the OT (null or empty: the chord tones stacked from the bass).
         */
        bool chordTokens = false; // v1.4: the group model m2_v4 (WAIT blocks with group tokens)
        /** Chord-token mode: LATEs written in a row before [EXPIRED] gives up (training: at most 2). */
        int32_t maxLates = 2;
        /**
         * Chord mode, Nov 29 2026 (Joel): a WAIT is at least waitMinBaseCs + waitMinPerNoteCs x n, n the chord's notes
         * (K's k, + 1 with the leftover): the K drawn after a WAIT of d is masked to the n it allows; the WAIT itself is
         * at least the n = 1 value (the chain's K: its own). 0 / 0 = the training floors only (6 / 12 cs).
         */
        /**
         * Nov 29 2026 (Joel): the CD levers only amplify what the model already wants. beta's bonus on the stack cell, and
         * a positive size bias on a SHAPE x N token, apply only where the model's own probability of that choice
         * (temperature 1, before any bias or mask) is at least this. With alpha and beta at +6, Passionate and Grand were
         * forced into stacked clusters and off-key groups. 0 = off.
         */
        float leverMinShare = 0.05f; // beta (stacking)
        /** The same floor for alpha's size bias (0 = none, Joel Nov 29 2026: a group is a consonant shape on its bass, so
         *  pushing groups bigger adds chord tones; the clashes came from stacking, 0-5 inside groups vs 0-265 between items). */
        float sizeMinShare = 0.0f;
        int32_t waitMinBaseCs = 4;
        int32_t waitMinPerNoteCs = 4;
        /** After a window closes, the longest a LATE waits for the piano (cs): the LATE tokens over it are masked, and a
         *  forced LATE only for a piano onset within it (+ the fire window). */
        int32_t maxLateCs = 30;
        /** After a LATE the window has no end: the next piano onset fires the chord, whatever the LATE's d (the app's
         *  default via UserSettings::lateAnyOnset; false here keeps the engine's own tests on the trained behaviour). */
        bool lateAnyOnset = false;
        /**
         * Dynamic LogitTD (TdController, set by the transformer): the Launchpad TD level (0 = AUTO) and the
         * strength gamma. At an onset draw the onsets lo..hi (c = t - (lo - 1) cs, c >= 1) get
         * gamma x TdOnsetBias::kernelFor(gamma, tdLevel, c), and then a constant so their total probability
         * at the onset temperature is unchanged: gamma never changes P(chord note) or P(WAIT). Empty or AUTO:
         * the model's own onsets.
         */
        int32_t tdLevel = 0;
        std::optional<float> tdGamma;
        /**
         * v1.4 TD lever (Nov 26 2026, HybridGroup's size controller): every SHAPE x N token's logit gets
         * sizeBias x (N - 1), so bigger groups (and a group over a single note) get likelier. 0 = off. Negative
         * (DensitySplit's alpha, Nov 27 2026): smaller groups and plain notes get likelier.
         */
        float sizeBias = 0.0f;
        /**
         * DensitySplit's beta (Nov 27 2026): added to the logit of "another item on the current chord's onset" at an
         * onset draw (in place of LogitTD's chord shift). Empty: off.
         */
        std::optional<float> chordBeta;
        /**
         * The size bias as a tilt x log2 N (DensitySplit, iteration 2): a group of N gets sizeBias x log2 N, a plain note
         * 0, so the bias multiplies the odds by N^x (in place of x (N - 1), which favoured the biggest groups far more).
         */
        bool sizeBiasLog = false;
        /**
         * DensitySplit (CD_OD iteration 3): a new orchestra onset at most this far after the last one (or now, if later);
         * 0 = no limit. Set to TdController's 4 target gaps (4 x 200 / OD target cs): model 1 has no per-draw horizon
         * and drew onsets 4-15 s ahead, the RT then waited for the clock and gamma, frozen while nothing is drawn, could
         * not act.
         */
        int32_t maxGapCs = 0;
        /**
         * OD v2 (Nov 27 2026): the kernel on the real gap (since the last orchestra onset) over this target gap
         * (100 / OD* cs, OD* per second); 0 = the per-2 s kernel on tdLevel.
         */
        float targetGapCs = 0.0f;
        /** OD v2's runaway guard: new onsets only at real gaps in [guardGapLoCs, guardGapHiCs] (stacking allowed); 0 = off. */
        int32_t guardGapLoCs = 0;
        int32_t guardGapHiCs = 0;
        /** DensitySplit iteration 6: gamma as a log-gap tilt -gamma log2(gap / (200 / tdLevel)) (DensitySplit::OdController). */
        bool gammaLogTilt = false;
        /** DensitySplit iteration 7, alpha's length: + durationTilt x log2(d / 10 cs) on the duration draws. */
        float durationTilt = 0.0f;
        /**
         * Under a polyphony cap a new onset waits for a voice to end, so the density is ~200 / duration onsets per
         * 2 s whatever the onset logits say (Max polyphony 1: ~6 per 2 s at any TD, Nov 25 2026). With this on (set
         * by the transformer when a cap is active, LogitTD on and TD > 4) the duration logits get the onsets' fixed
         * taper TdOnsetBias::shift(tdLevel, d): durations beyond the TD's mean gap 200 / tdLevel cs are discouraged,
         * as dense passages in training have short notes (duration p50 40 cs at TD 4, 20 at 16, 15 at 32).
         */
        bool tdDurationTaper = false;
        /**
         * The legacy Hybrid's logit adjustments (AnticipationSampler / TdOnsetBias), on the same dense
         * token layout. History: every orchestra note in the context (own and mirrored).
         *   pitch / duration / onsetGap: the dense biases with their tau (the scheduler ramps them);
         *     the transformer folds in the BiasSettings switch and silence gate;
         *   shortGap: p(c) = -ln(1 + (6 / c)^4) on new onsets, c = t - (lo - 1);
         *   logitTd: the chord shift h(k, n) on the chord slot (TD > 1) and at most 10 notes a chord.
         * WAIT / COUNT logits are never touched.
         */
        bool pitchBias = false;
        bool durationBias = false;
        bool onsetGapBias = false;
        bool shortGap = false;
        bool logitTd = false;
        float pitchTau = DensePitchBias::TauBase;
        float pitchTauPrime = DensePitchBias::TauBase;
        /** v1.6 cont (melodySplit): the melody-only pitch bias's base τ / τ′ (DensePitchBias::MelodyPitchBias); 0 off. */
        float melodyPitchTau = 0.0f;
        float durationTau = DenseDurationBias::TauBase;
        float durationTauPrime = DenseDurationBias::TauPrimeBase;
        /** The duration bias over coarse, roughly log-spaced bins (DenseDurationBias::CoarseEdgesCs) instead of
         *  5 cs steps; τ′ then penalises repeated moves between bins (staying in one included). */
        bool coarseDurationBins = false;
        float onsetGapTau = DenseOnsetGapBias::TauBase;
        /** The Launchpad register range: orchestra pitches drawn in [pitchLow, pitchHigh]. */
        int32_t pitchLow = 21;
        int32_t pitchHigh = 108;
        /** Hybrid v1.6 (model 1): the onset step's top-p (unset = topP); v1.5's cont_sample.py draws onsets with none (1). */
        std::optional<float> onsetTopP;
        /** Hybrid v1.6: while absorbing, a piano onset does not cut the other model's sent notes (they play); as
         *  InformativeWaitEngine's. Off: the cut also runs while absorbing (v1.4). */
        bool keepSentWhileAbsorbing = false;
        /**
         * Hybrid v1.6 model 1, cont_r4 / cont_r5 (orchestration docs/v1.6_continuation_docs.md): the reduction is a melody
         * (11256 + p, never grouped) plus an accompaniment (11128 + p, v1.4 groups). At one onset: melody ascending, then
         * accompaniment items, each above the last bass; no melody after an accompaniment item.
         */
        bool melodySplit = false;
        /**
         * With melodySplit (Joel, Dec 6 2026): an accompaniment item whose top (TOP, else its bass) is above the melody
         * line (the latest melody note at or before its onset, within kMelodyLineCs) ends no later than that melody
         * note, and lasts at least minDurationCs. Shortens only. A long note held over the tune covered it (16:21 log:
         * ~170 long orchestra notes above the melody, nearly all chord groups).
         */
        bool capAboveMelody = true;
        /** cont_r5: a TOP token after an accompaniment group's SHAPE ([BASS][SHAPE x N][TOP][vel]); masked to the bass-top
         *  spans topBank has for that SHAPE x N (none: the shape's pitch classes up to 3 octaves above the bass). */
        bool groupTop = false;
        std::shared_ptr<const GroupChord::VoicingBankV4> topBank;
    };
    static constexpr int32_t kMel0 = 11256; // v1.6 cont: melody pitch tokens (instrument 2)
    /** Hybrid: an orchestra item already in the context (or still to be mirrored in) was shortened after it was sent;
     *  onsetCs / pitch (a group: its bass). Only shortens. True if one was found. */
    auto shortenOrchestraNote(int32_t onsetCs, int32_t pitch, int32_t durationCs, bool longer = false) -> bool;

    struct OutNote {
        int32_t onsetCs = 0;
        int32_t durationCs = 0;
        int32_t pitch = 60;
        int32_t velocity = 64;
        bool precomputed = false; // a fire served from the anticipation branches
        bool fromChord = false;   // chord mode: a WAIT block or its leftover (fire or give-up)
        /** v1.4: a GROUP (pitch = its bass): the SHAPE x N offset 0..327, not decoded here; -1 = a single note. */
        int32_t shape = -1;
        bool melody = false; // v1.6 cont: a melody note (11256 + p)
        int32_t top = -1;    // v1.6 cont_r5: a group's TOP pitch (-1: none)
        /** The draws that made this note (onset, dur, pitch, vel), when draw logging is on (logDraws). */
        std::vector<OpLogDraw::Draw> draws;
    };

    struct Stats {
        int orchestraNotes = 0;
        int pianoGroups = 0;
        int waitsDrawn = 0;       // model-drawn WAITs
        int waitsProvisional = 0; // line modes
        int waitsGe10 = 0;        // model-drawn WAITs with d >= 10 cs
        int fires = 0;
        int expired = 0;          // EXPIRED written (model-drawn WAITs)
        int removed = 0;          // provisional WAITs removed (line modes)
        int earlyPiano = 0;
        int waitSnaps = 0; // fired on another of the top-K WAIT lengths (the WAIT rewritten)
        int cutNotes = 0;         // generated notes cut by an earlier piano onset
        int lateMerges = 0;       // mergeLateNotes: late notes merged into a closed group's onset
        int cappedAboveMelody = 0; // capAboveMelody: accompaniment items shortened to the melody note under them
        int waitsDropped = 0;     // dropWaitOnsets: WAITs the piano played through, dropped
        int anticipated = 0;      // fires scored against an anticipation
        int antTop1 = 0;
        int antTop5 = 0;
        int precomputeStarted = 0;
        int precomputeCompleted = 0;
        int precomputeHits = 0;   // fires served from a complete branch
        int precomputePartial = 0; // fires whose branch had some of the k notes (the rest decoded)
        int fireDecoded = 0;      // fires decoded on the spot
        double precomputeMsTotal = 0;
        double fireDecodeMsTotal = 0;
        int contextRebuilds = 0;
        int lagSkips = 0;         // line A fills skipped because the engine was behind
        int shortWaitsReplaced = 0; // WAITs under minWaitCs drawn, replaced by an orchestra onset
        int waitCeilingCuts = 0;    // onset steps whose WAIT share was cut to waitCeiling
        // chord-token mode
        int lates = 0;       // [LATE d] written
        int lateForced = 0;  // ... with d set from a piano onset already known to be past the close
        int giveUps = 0;     // [EXPIRED] then a CHORD: the chord played with no piano
        int chains = 0;      // [EXPIRED] then a WAIT: a re-wait with the same K
        int expiredChosen = 0; // [EXPIRED] drawn by the model at a close where a LATE was still allowed
        int chordBlocks = 0; // CHORD blocks written (fires and give-ups)
        int voicingFallbacks = 0; // blocks decoded without an exact bank key
        int chordMatched = 0;     // fires served by a precomputed chord candidate (MATCH RULE)
        std::array<int, 5> inferSteps{};
        int pianoPitchDrops = 0;  // plain notes whose pitch step drew a piano pitch: nothing written // fires whose CHORD was inferred from the piano notes, by INFERENCE RULE step 1-4
    };

    /**
     * One record per decision (the transformer logs them; tests read them). "placed" (at the fire's
     * onset): a = the fire's orchestra notes placed, b = microseconds from the firing key landing
     * (noteOn's landedUs; the fire itself when unknown) to the last of them placed; text
     * "precomputed" / "decoded", then "|key" / "|fire" for where the time is counted from.
     */
    struct Event {
        std::string what; // piano, orch, wait, count, fire, expired, removed, provisional, early, cut, anticipate, hit, miss
        int32_t atCs = 0;
        int32_t a = 0;
        int32_t b = 0;
        std::string text;
    };
    std::function<void(const Event &)> onEvent;

    GroupTokenEngine();
    ~GroupTokenEngine();

    /** The engine borrows the backend (owned by the caller) and builds its own cache on it. */
    auto setBackend(StreamingKv::Backend *backend) -> void;
    [[nodiscard]] auto isLoaded() const -> bool { return backend != nullptr; }

    auto setSettings(const Settings &s) -> void;
    [[nodiscard]] auto settings() const -> const Settings & { return cfg; }

    /** Start again at `nowCs` (nothing written; the first piano group starts the context). */
    auto reset(int32_t startCs) -> void;

    /**
     * A key went down (velocity 1..127). `landedUs`: when the key landed (KeyLanding, steady-clock
     * microseconds; -1 = unknown): a WAIT it fires is timed from it to the last orchestra note.
     */
    auto noteOn(int32_t onsetCs, int32_t pitch, int32_t velocity, int64_t landedUs = -1) -> void;
    /** That key went up: its final duration. */
    auto noteOff(int32_t onsetCs, int32_t pitch, int32_t durationCs) -> void;

    /**
     * Apply the input, then do at most one model action (an orchestra event, a WAIT, an expiry, or
     * one anticipation call). Returns the orchestra notes to play (several at a fire).
     */
    auto step(int32_t stepNowCs) -> std::vector<OutNote>;
    /** Hybrid, the model that is not drawing: apply input (piano groups, note-offs, mirrored notes) and nothing else. */
    auto absorb(int32_t stepNowCs) -> void;
    /** Hybrid: a note the OTHER model generated joins this context (applied in onset order at the next step). */
    auto mirrorNote(const OutNote &note) -> void;
    /** Hybrid switch: forget a pending WAIT, its anticipation and any stack still being decoded. */
    auto interrupt() -> void;
    /** Hybrid: generated notes from cutCs on leave the context (they were cut from playback). soundingCs
        (default: the engine's now): free notes that started by then keep sounding, so the free line
        still runs to their end. */
    auto dropGeneratedFrom(int32_t cutCs, int32_t soundingCs = INT32_MIN) -> void;

    /** Generated notes from this onset on were cut (the piano came first): INT32_MAX = none. soundingCs: the
        playback clock now (the step's now is from before the model calls); free notes that started by then
        keep sounding, and the free line still runs to their end. */
    auto takeCancelFrom(int32_t soundingCs = INT32_MIN) -> int32_t;

    [[nodiscard]] auto stats() const -> const Stats & { return st; }
    /**
     * Dynamic LogitTD: the mean sensitivity (TdOnsetBias::sensitivity, d log2 density / d gamma) of the onset
     * draws made with a gamma since the last call, and how many there were; resets.
     */
    auto takeSensitivity() -> std::pair<std::optional<double>, int>;
    /**
     * DensitySplit's predicted slopes since the last call (then cleared): the mean P(same onset) at the onset draws
     * where another item could join the chord's onset, and sum Var(N) / sum E[N] over the SHAPE draws (a plain note
     * N = 1), both under the sampling distribution (temperature, min-p) with every bias on.
     */
    struct SplitStats {
        std::optional<double> betaSlope; // d ln B / d beta: mean P(same onset) / temperature
        std::optional<double> sizeSlope; // d ln N / d size: sum Cov(N, log2 N) / temperature / sum E[N]
        std::optional<double> pSame;     // the mean P(same onset), for the log
        std::optional<double> sizeReach; // the median extra size bias that would make a group drawable (DensitySplit)
        std::optional<DensitySplit::Curve> sizeCurve; // mean E[N] over the size offsets (DensitySplit::curveDelta)
        std::optional<DensitySplit::Curve> sameCurve; // mean P(same onset) over the beta offsets
        int sameDraws = 0;
        std::optional<DensitySplit::Curve> gapCurve;  // mean E[gap | new onset] (cs) over the gamma offsets
        std::optional<DensitySplit::Curve> durCurve;  // mean E[duration] (cs) over the length offsets
        int gapDraws = 0;
        int onsetDraws = 0;
        int shapeDraws = 0;
    };
    auto takeSplitStats() -> SplitStats;
    [[nodiscard]] auto tokens() const -> std::vector<int32_t>;
    [[nodiscard]] auto base() const -> int32_t { return baseCs; }
    [[nodiscard]] auto hasPendingWait() const -> bool { return pending.has_value(); }
    /** The anticipated top-5 piano pitches of the pending WAIT (empty when none yet). */
    [[nodiscard]] auto anticipatedPitches() const -> std::vector<int32_t>;
    [[nodiscard]] auto precomputeComplete() const -> bool;
    /** A precompute is under way: the next step() runs its next model call (the RT should not sleep). */
    [[nodiscard]] auto precomputing() const -> bool { return pending.has_value() && pre.has_value() && ! pre->complete && ! pre->failed; }
    /** Where one precompute's time went (Nov 30 2026, the RT_PRECOMPUTE record): set when it completes or fails. */
    struct PrecomputeTrace {
        bool ok = false;
        bool abandoned = false; // dropped before it finished (a fire / an early piano onset / a cut came first)
        int32_t targetCs = 0;
        int32_t k = 1;
        bool plus = false;
        int calls = 0;
        double inferMs = 0;   // the model calls (precomputeStep), summed
        double wallMs = 0;    // from the precompute's start (the WAIT) to its end
        double inputMs = 0;   // in step(), before the precompute's call: piano input, mirrored notes, long holds
        std::vector<double> callMs; // each precomputeStep
        std::vector<double> gapMs;  // before each: since the start (the first), else since the previous call's end
        /** Call 1 (phase 0), split: the context's state from the cache (it may feed the model first), the copy
         * of that state, the eviction, the 2-token model pass, and the top-5 after it. */
        struct Phase0 {
            bool ran = false;
            double stateMs = 0, copyMs = 0, evictMs = 0, runMs = 0, postMs = 0;
            int cacheCalls = 0;        // model calls the cache made to catch up
            int cacheRollbacks = 0, cacheRebuilds = 0; // what the cache did when its tokens no longer matched
            int64_t fedBefore = 0, fedAfter = 0; // committed tokens in the cache before / after (after < before: rebuilt)
            int64_t tokens = 0, committed = 0;   // the context asked for, and its committed part
            int rows = 0;              // KV rows of the copied state
        } phase0;
    };
    [[nodiscard]] auto lastPrecomputeTrace() const -> const PrecomputeTrace & { return precomputeTrace; }
    /** Incremented whenever lastPrecomputeTrace() changes. */
    [[nodiscard]] auto precomputeTraceCount() const -> int { return precomputeTraceSeq; }
    /** What one engine step did (the RT_WAIT_LAG breakdown). */
    enum class StepKind : uint8_t { Idle, GroupOpen, Input, Fire, Close, Precompute, Draw, Absorb };
    static constexpr int kStepKinds = 8;
    static constexpr std::array<const char *, kStepKinds> kStepKindNames{"idle", "group_open", "input", "fire",
                                                                          "close", "precompute", "draw", "absorb"};
    /**
     * Where the time between a WAIT's reference onset and its draw went (Nov 30 2026, the RT_WAIT_LAG record): set at
     * every WAIT drawn. Wall times end at the WAIT draw's start (drawEvent); the interval starts at the reference
     * onset's first key landing (a piano onset), else at the step that moved the clock to it.
     */
    struct WaitLagTrace {
        int32_t refCs = 0, nowCs = 0, d = 0, k = 1;
        bool chain = false;
        std::string ref;            // "fire" (a fired WAIT's piano onset), "piano" (a piano group closed), "orch" (other)
        int pianoNotes = 0;         // piano keys that arrived at the reference onset (within the merge window)
        double keyMs = -1;          // the first key's landing -> the draw's start (-1: no key / unknown)
        double seenMs = -1;         // this engine first took that key (applyInput) -> the draw's start
        double setMs = -1;          // the step that moved the clock to the reference -> the draw's start
        bool setInSameStep = false; // the clock moved in the draw's own step
        int steps = 0;              // this engine's earlier steps in the interval
        std::array<double, kStepKinds> kindMs{};
        std::array<int, kStepKinds> kindSteps{};
        double outsideMs = 0;       // the interval outside this engine's steps (the RT loop, model 1, outputs, naps)
        double sameStepMs = 0;      // the draw's own step before drawEvent (input, a group closed)
        double drawMs = 0;          // drawEvent until the WAIT and its COUNT are drawn
        double onsetLogitsMs = 0, countLogitsMs = 0;
        int cacheCalls = 0, cacheRollbacks = 0, cacheRebuilds = 0;
        int64_t fedBefore = 0, tokens = 0, committed = 0;
        int64_t fromUs = 0, drawStartUs = 0; // the interval (steady-clock us), for the RT loop's own split
    };
    [[nodiscard]] auto lastWaitLagTrace() const -> const WaitLagTrace & { return waitLagTrace; }
    /** Incremented at every WAIT drawn (lastWaitLagTrace()). */
    [[nodiscard]] auto waitLagTraceCount() const -> int { return waitLagTraceSeq; }
    std::string lastError;
    /** Record every draw (p, p_model, top 10) for the operation log: OutNote::draws, lastWaitDraws(). */
    bool logDraws = false;
    /** The onset-step and COUNT draws of the last WAIT drawn (logDraws). */
    [[nodiscard]] auto lastWaitDraws() const -> const std::vector<OpLogDraw::Draw> & { return waitDraws; }

private:
    /** Chord: a chord-token block [CHORD][SDUR][BASS][SVEL] (token, durationCs = q, pitch = bass, velocity = v). */
    enum class Kind { Piano, Orch, Wait, Count, Expired, Chord, Late };
    static constexpr int32_t kMelodyLineCs = 200; // capAboveMelody: a melody note older than this is no line
    struct Item {
        Kind kind = Kind::Piano;
        int32_t onsetCs = 0; // absolute (WAIT / COUNT / EXPIRED / LATE: the time they refer to)
        int32_t durationCs = 0;
        int32_t pitch = 0;
        int32_t velocity = 0;
        int32_t token = 0;   // WAIT / COUNT / K / LATE / CHORD id
        bool held = false;   // piano: key still down (duration provisional; chord mode: [DUR?] still replaceable)
        bool durUnknown = false; // piano, chord mode: written as [DUR?]
        bool provisional = false; // line-mode WAIT / COUNT that is removed at expiry
        int32_t shape = -1;       // v1.4: Orch = a group's SHAPE x N offset; Chord = the block's (-1: a single note)
        bool melody = false;      // v1.6 cont: a melody note
        int32_t top = -1;         // v1.6 cont_r5: a group's TOP pitch
    };
    /** Tokens of an item: quad 4, group 5, block 3 (single) or 4 (group), WAIT-family 1. */
    static auto width(const Item &it) -> size_t {
        switch (it.kind) {
            case Kind::Piano: return 4;
            case Kind::Orch: return it.shape >= 0 ? (it.top >= 0 ? 6 : 5) : 4;
            case Kind::Chord: return it.shape >= 0 ? 4 : 3;
            default: return 1;
        }
    }
    static auto isEvent(Kind k) -> bool { return k == Kind::Piano || k == Kind::Orch || k == Kind::Chord; }
    /** The sampler's scalar state; one snapshot per item so a cut can restore it. */
    struct Cursor {
        int32_t clockCs = INT32_MIN; // onset of the last written event (piano, orchestra, expiry)
        int32_t floorCs = INT32_MIN; // orchestra onsets >= this ...
        int32_t exclHiCs = INT32_MIN; // ... and > this, unless == chordOnCs
        int32_t chordOnCs = INT32_MIN;
        int32_t chordCount = 0;
        int32_t lastOrchPitch = -1;
        int32_t lastPianoCs = INT32_MIN;
        int32_t freeFloorCs = INT32_MIN; // line B: next free onset >= this
        bool afterExpired = false;       // an EXPIRED since the last piano onset
        int32_t chainK = 0;              // chord mode: [EXPIRED] then a WAIT was drawn; the next draw is that WAIT, this K
        int32_t melHi = -1;              // v1.6 melodySplit: the highest melody pitch at chordOnCs (-1 none) ...
        int32_t accHi = -1;              // ... and the last accompaniment item's bass there
    };
    struct Pending {
        int32_t refCs = 0;
        int32_t d = 0;
        int32_t k = 1;
        bool provisional = false; // line mode: removed (not EXPIRED) at expiry
        size_t waitItem = 0;      // index of the WAIT item
        std::vector<int32_t> alts; // other WAIT lengths that also count (the model's most likely ones)
        int32_t win = kEps;        // the fire window: +-win cs around each length
        // chord mode
        bool plus = false;     // a leftover quad follows the chord block
        int32_t kToken = 0;    // the [K k,+1] written
        int lates = 0;         // LATEs written for this target so far (refCs / d are then the last LATE's)
        bool isLate = false;   // the open window is a LATE's: it starts no earlier than refCs (the close)
        bool anyOnset = false; // lateAnyOnset (Nov 29 2026): after a LATE, the next piano onset fires, whatever d ...
        int32_t anyOnsetHi = INT32_MAX / 4; // ... up to this (the close + maxLateCs)
        int32_t floorLo = INT32_MIN; // the window starts no earlier than this
        int earlyOnsets = 0;                 // dropWaitOnsets: distinct piano onsets before the window so far
        int32_t lastEarlyCs = INT32_MIN / 4; // ... the last one counted
        [[nodiscard]] auto lowest() const -> int32_t {
            int32_t m = d;
            for (const int32_t a: alts)
                m = std::min(m, a);
            return m;
        }
        [[nodiscard]] auto highest() const -> int32_t {
            int32_t m = d;
            for (const int32_t a: alts)
                m = std::max(m, a);
            return m;
        }
        /** Before this, a piano onset is early; after hi, the WAIT has expired (over all the lengths). */
        [[nodiscard]] auto lo() const -> int32_t { return anyOnset ? floorLo : std::max(floorLo, refCs + lowest() - win); }
        [[nodiscard]] auto hi(bool line) const -> int32_t {
            return anyOnset ? anyOnsetHi : line ? refCs + d : refCs + highest() + win;
        }
        /** The length whose window holds this onset (the drawn one first, then the nearest), if any. */
        [[nodiscard]] auto match(int32_t onsetCs) const -> std::optional<int32_t> {
            if (anyOnset)
                return onsetCs >= floorLo && onsetCs <= anyOnsetHi ? std::optional<int32_t>(d) : std::nullopt;
            const auto in = [&](int32_t x) {
                return onsetCs >= std::max(floorLo, refCs + x - win) && onsetCs <= refCs + x + win;
            };
            if (in(d))
                return d;
            std::optional<int32_t> best;
            for (const int32_t a: alts)
                if (in(a) && (! best || std::abs(onsetCs - refCs - a) < std::abs(onsetCs - refCs - *best)))
                    best = a;
            return best;
        }
    };
    struct PianoNote {
        int32_t onsetCs = 0; // arrival onset
        int32_t pitch = 0;
        int32_t velocity = 0;
        int32_t durationCs = -1; // -1 = held
        int64_t landedUs = -1;   // when the key landed (steady-clock us), -1 = unknown
    };
    struct OpenGroup {
        int32_t headCs = 0;
        std::vector<PianoNote> notes; // arrival order
        bool fired = false;           // the head fired a WAIT (rest of the chord goes after the stack)
        bool firePending = false;     // chord mode: fired; the block follows once the onset's notes are all in
        size_t written = 0;           // notes already written by the fire (the rest go in at the group's close)
    };
    struct Branch {
        int32_t pitch = 0;
        int32_t velocity = 0;
        std::vector<std::array<int32_t, 3>> notes; // (duration, pitch, velocity) of the orchestra notes
        // chord mode: a chord candidate. The block's tokens (SDUR, BASS, [SHAPE], SVEL) drawn so far; the leftover
        // goes in `notes`. `pitch` = the anticipated piano pitch it is decoded after.
        std::vector<int32_t> block;
        double score = 0; // p(pitch) x p(BASS) x p(SHAPE | BASS) of the drawn block
    };
    struct Precompute {
        int32_t targetCs = 0;
        int32_t k = 1;
        bool plus = false; // chord mode
        int phase = 0; // 0 top-5 (batch 1), 1 tile + [pitch, velocity, T], then 3 per orchestra note
        // v1.4 group mode: the stages still to draw for every branch (the same for all), in order
        std::vector<int> stages;
        int32_t durationCs = 0;
        std::vector<float> pianoProbs; // 88 keys, p(A0..C8)
        std::vector<Branch> branches;
        StreamingKv::State state; // batch 1: context + T + D (phase 0; chord mode keeps it to tile it again)
        StreamingKv::BatchState kv;
        std::vector<float> logits; // batch x vocab of the last batched call
        bool complete = false;
        bool failed = false;
        double ms = 0; // inference time
        int calls = 0;
        std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
        // the trace (RT_PRECOMPUTE)
        std::vector<double> callMs, gapMs;
        std::chrono::steady_clock::time_point lastEnd = started;
        bool anyCall = false;
        double inputMs = 0;
        PrecomputeTrace::Phase0 phase0;
    };
    PrecomputeTrace precomputeTrace;
    int precomputeTraceSeq = 0;
    // RT_WAIT_LAG
    struct StepRecord {
        int64_t startUs = 0;
        double ms = 0;
        int32_t nowCs = 0;
        StepKind kind = StepKind::Idle;
    };
    struct PianoArrival {
        int32_t onsetCs = 0;
        int64_t landedUs = -1; // the earliest key landing at this onset (-1: unknown)
        int64_t seenUs = 0;    // when this engine first took one of its keys
        int notes = 0;
    };
    std::vector<StepRecord> stepRing; // the recent steps, oldest first (capped)
    std::vector<PianoArrival> pianoArrivals; // recent onsets, oldest first (capped)
    int64_t stepStartUs = 0;   // the current step's start
    int32_t stepClockBefore = INT32_MIN;
    int64_t clockSetUs = 0;    // the step that last moved cur.clockCs (its end; its start when it is the current step)
    int32_t lastFireOnsetCs = INT32_MIN, lastGroupOnsetCs = INT32_MIN;
    WaitLagTrace waitLagTrace;
    int waitLagTraceSeq = 0;
    auto endStep(StepKind kind) -> void;
    auto stepBody(int32_t stepNowCs, StepKind &kind) -> std::vector<OutNote>;
    auto notePianoArrival(const PianoNote &n) -> void;
    auto recordWaitLag(int64_t drawStartUs, int callsBefore, int rollbacksBefore, int rebuildsBefore, int64_t fedBefore,
                       double onsetLogitsMs, double countLogitsMs, int32_t d, int32_t k, bool chain) -> void;
    /** pre.reset(), recording an unfinished precompute's trace first (abandoned). */
    auto dropPrecompute() -> void;

    auto rel(int32_t absCs) const -> int32_t;
    auto isLine() const -> bool { return cfg.mode != Mode::Unconstrained; }
    auto event(const char *what, int32_t at, int32_t a = 0, int32_t b = 0, std::string text = {}) -> void;

    auto append(const Item &item) -> void;
    auto committedLen() const -> size_t;
    auto logitsFor(const std::vector<int32_t> &desired) -> const std::vector<float> *;
    auto pick(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges,
              float temperature, float minP, int32_t step = 1) -> int32_t;
    /** A duration draw: durationTemperature / durationMinP if set, else otherTemperature / minP. */
    auto pickDuration(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges)
        -> int32_t {
        return pick(logits, ranges, cfg.durationTemperature.value_or(cfg.otherTemperature),
                    cfg.durationMinP.value_or(cfg.minP), 5);
    }
    auto pickFrom(std::vector<float> scores, float temperature) -> int32_t;
    /** pickFrom's distribution (temperature, then top-p), for the draw log. */
    auto samplingProbs(const std::vector<float> &scores, float temperature) const -> std::vector<float>;
    /** Dynamic LogitTD on the onsets loRel..hiRel of `logits` (cfg.tdGamma), and their sensitivity. */
    auto applyTdGamma(std::vector<float> &logits, int32_t loRel, int32_t hiRel) -> void;
    /** The duration taper (cfg.tdDurationTaper) on the duration tokens of `logits`. */
    auto applyTdDurationTaper(std::vector<float> &logits) const -> void;
    /** The orchestra notes in the context as dense quads (absolute onsets), for the biases. */
    [[nodiscard]] auto orchestraHistory() const -> std::vector<int32_t>;
    /** As orchestraHistory, with every group decoded into its notes (the pitch bias's statistics, Nov 26 2026). */
    [[nodiscard]] auto orchestraHistoryDecoded() const -> std::vector<int32_t>;
    /**
     * The SHAPE draw's adjustments (Nov 26 2026) on the shape logits after the bass `bassPitch`: the size bias
     * (cfg.sizeBias x (N - 1)) and, with cfg.pitchBias, the pitch bias of the pitches the shape adds over the bass
     * (the mean of their pitch-bias shifts, close position, less the mean over the 11 intervals, so groups as a whole
     * are not favoured over single notes). The schedulers are not advanced (a copy).
     */
    auto applyShapeBias(std::vector<float> &logits, int32_t bassPitch, int32_t onsetCs) const -> void;
    /** The register range applied to [lo, hi]; false if no pitch is left (a chord stacked past its top). */
    auto clampToRegister(int32_t &lo, int32_t &hi) const -> bool;
    /**
     * The duration / pitch bias (cfg.durationBias / cfg.pitchBias) on `logits`, from the statistics of
     * `history` (the committed orchestra notes) at onsetCs, with the τ of `scheduler`. A decoded note passes
     * the engine's schedulers (its draw counts toward the τ hold/ramp); a precomputed branch passes copies,
     * so its uncommitted notes change neither the statistics nor the schedulers.
     */
    auto applyDurationBias(std::vector<float> &logits, const std::vector<int32_t> &history, int32_t onsetCs,
                           DenseDurationBias::DurationTauScheduler &scheduler) const -> void;
    auto applyPitchBias(std::vector<float> &logits, const std::vector<int32_t> &history, int32_t onsetCs,
                        DensePitchBias::PitchTauScheduler &scheduler) const -> void;
    /** A precomputed branch's notes committed at a fire: the τ schedulers count them, as a decoded fire's. */
    auto countCommittedForBias(int32_t onsetCs, int notes) -> void;
    DensePitchBias::PitchTauScheduler pitchScheduler;
    DensePitchBias::MelodyPitchBias melodyBias; // cfg.melodyPitchTau
    [[nodiscard]] auto melodyLine() const -> DensePitchBias::MelodyPitchBias::Line;
    DenseDurationBias::DurationTauScheduler durationScheduler;
    double sensitivitySum = 0.0;
    int sensitivityDraws = 0;
    double pSameSum = 0.0;
    double betaSlopeSum = 0.0;
    int pSameDraws = 0;
    double sizeVarSum = 0.0;
    double sizeMeanSum = 0.0;
    int sizeDraws = 0;
    /** The sampling probabilities pick() would use for `ranges` (min-p, temperature), over the whole vocabulary. */
    [[nodiscard]] auto rangeProbs(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges,
                                  float temperature, float minP, int32_t step = 1) const -> std::vector<float>;
    /** Var(N) and E[N] of the item size under `probs` (velocity tokens: a plain note, N 1; SHAPE x N: N). */
    auto countShapeDraw(const std::vector<float> &probs, float temperature) -> void;
    /** How much more size bias the best group needs to be drawable under min-p (0: one already is). */
    auto countShapeReach(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges) -> void;
    std::vector<double> sizeReaches;
    DensitySplit::Curve sizeCurveSum{};
    int sizeCurveDraws = 0;
    DensitySplit::Curve sameCurveSum{};
    int sameCurveDraws = 0;
    DensitySplit::Curve gapCurveSum{};
    int gapCurveDraws = 0;
    DensitySplit::Curve durCurveSum{};
    int durCurveDraws = 0;
    /** The length tilt on the duration logits [lo, hi) (step 5 cs), and its curve when DensitySplit is on. */
    auto applyDurationTilt(std::vector<float> &logits, int32_t lo, int32_t hi, bool count) -> void;
    /** Iteration 4: E[N] at each size offset for this shape draw (logits as drawn, every bias on). */
    auto countSizeCurve(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges,
                        int32_t bassPitch = -1) -> void;
    /** P(same onset) at each beta offset for this onset draw. */
    auto countSameCurve(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges,
                        int32_t sameToken) -> void;

    auto applyInput() -> std::vector<OutNote>;
    auto onGroupHead(const PianoNote &head) -> std::vector<OutNote>;
    auto closeGroup() -> std::vector<OutNote>;
    auto writePianoNotes(std::vector<PianoNote> notes) -> void;
    auto cutFuture(int32_t pianoOnsetCs) -> void;
    auto truncateTo(size_t index) -> void;
    /**
     * Write piano / orchestra items back after a truncation, in onset order (piano first at a shared onset),
     * moving the cursor as when they were first written. WAIT / COUNT / EXPIRED items are not rewritten.
     */
    auto reappend(std::vector<Item> tail) -> void;
    /** Truncate at the first piano / orchestra item after `onsetCs`; returns what was removed. */
    auto takeAfter(int32_t onsetCs) -> std::vector<Item>;
    auto drawEvent() -> std::vector<OutNote>;
    /** One note's duration, pitch, velocity at onsetCs. pianoAllowed: piano pitches too; one drawn -> nullopt, drewPianoPitch. */
    /** stacked: an item on the current chord onset (the forced-chord-note rule applies; one -> nullopt, drewForcedChordNote). */
    /** freeNote: a free (not WAIT-fired) note (freeMonophonic: no group). */
    auto drawBody(int32_t onsetCs, int32_t minPitch, bool pianoAllowed = false, bool stacked = false, bool freeNote = false)
        -> std::optional<OutNote>;
    /** Cs from the last orchestra onset before the earliest legal new onset (loRel) to the cell before it. */
    [[nodiscard]] auto realGapOffset(int32_t loRel) const -> int32_t;
    bool drewPianoPitch = false;
    bool drewForcedChordNote = false;
    auto fire(const PianoNote &head) -> std::vector<OutNote>;
    /** A pending window closed. `arrivalCs` (chord mode): the piano onset that showed it closed, if one did. */
    auto expire(std::optional<int32_t> arrivalCs = std::nullopt) -> std::vector<OutNote>;
    auto noteAt(int32_t onsetCs) -> std::vector<OutNote>;
    auto addProvisionalWait(const OutNote &note) -> void;
    auto removeProvisionalWait(size_t index) -> void;
    auto startPrecompute() -> void;
    auto precomputeStep() -> void;
    auto scoreAnticipation(int32_t pitch) -> void;
    auto maybeShrinkContext() -> void;
    auto commitLongHolds() -> void;

    Settings cfg;
    StreamingKv::Backend *backend = nullptr;
    std::unique_ptr<StreamingKv::CommittedScratchCache> cache;
    std::mt19937_64 rng;
    std::vector<OpLogDraw::Draw> drawLog; // the draws since the last note (logDraws)
    bool recordDraws = true;              // off while the precompute samples its branches
    std::vector<OpLogDraw::Draw> waitDraws;

    std::vector<Item> items;
    std::vector<Cursor> before; // cursor before items[i]
    Cursor cur;
    int32_t baseCs = 0;
    int32_t nowCs = 0;
    int32_t startedAtCs = 0; // reset() time (cfg.startDelayCs)
    bool started = false;
    std::optional<Pending> pending;
    std::optional<OpenGroup> group;
    /** The last group closed (mergeLateNotes): the group as it was, and where its piano notes start / end in items. */
    struct ClosedGroup {
        OpenGroup g;
        size_t startIdx = 0;
        size_t endIdx = 0;
        bool partial = false; // a late note was written after a playing note: no rewrite of the group any more
    };
    std::optional<ClosedGroup> closedGroup;
    /** When an open group closes (cs after its first note): firedGroupCloseCs for a fired group, else groupCloseCs. */
    [[nodiscard]] auto closeAfterCs(const OpenGroup &g) const -> int32_t {
        return g.fired && cfg.firedGroupCloseCs >= 0 ? cfg.firedGroupCloseCs : cfg.groupCloseCs;
    }
    /** A late note of closedGroup's onset (mergeLateNotes). */
    auto mergeLateNote(const PianoNote &n) -> std::vector<OutNote>;
    std::vector<PianoNote> inbox;                       // arrived, not yet applied
    std::vector<std::array<int32_t, 3>> offs;           // (onset, pitch, duration)
    std::vector<std::pair<int32_t, int32_t>> keysDown;  // (onset, pitch) of the piano keys down now (kSplitChordCs)
    // the WAIT's consonance veto (Nov 29 2026): while a fire / give-up decodes, no orchestra pitch class a semitone from a
    // piano key down (any age) unless the piano plays that pitch class too (doubling). 0 = off.
    uint16_t avoidPcs = 0;
    std::vector<int32_t> releasedDurations;             // the pianist's last released notes (cs)
    int32_t lastPianoVelocity = 64;
    auto estimatedDuration(int32_t heldSoFar) const -> int32_t;
    std::optional<Precompute> pre;
    std::vector<OutNote> mirrored;
    /** freeMonophonic: the free notes this engine drew, {onset, end}. Not part of the Cursor: a cut
        restores the cursor from before the cut note, but playback cannot silence a note that has
        started, so only notes not yet started leave this line (maestro_long_09, Nov 29 2026: a
        free note cut 3 cs after its onset played on, and the next one was drawn on top of it). */
    struct FreeNote {
        int32_t onsetCs = 0;
        int32_t endCs = 0;
        bool cut = false; // cut by an earlier piano onset (cutFuture); settled at takeCancelFrom / absorb
    };
    std::vector<FreeNote> freeLine;
    auto freeLineEndCs() const -> int32_t;
    auto dropFreeLineFrom(int32_t fromCs, int32_t soundingCs) -> void;
    auto settleCutFreeNotes(int32_t soundingCs) -> void;
    auto gap() const -> int32_t { return cfg.continuation ? 0 : kMergeCs; }
    auto vocab() const -> int32_t { return cfg.continuation ? kContinuationVocab : (cfg.chordTokens ? kGroupVocab : kVocab); }
    auto shape0() const -> int32_t { return cfg.continuation ? kShape0Continuation : kShape0Group; }
    /** The SHAPE x N token ids with exactly k pitch classes (k 1..4), as pick ranges. */
    auto shapeRanges(int32_t k) const -> std::vector<std::pair<int32_t, int32_t>>;
    /** The velocity tokens 8..120 one by one (to pick a velocity together with SHAPE tokens, step 1). */
    static auto velocityRanges() -> std::vector<std::pair<int32_t, int32_t>>;
    /** Every SHAPE x N token id. */
    auto allShapes() const -> std::pair<int32_t, int32_t> { return {shape0(), shape0() + GroupChord::kShapes}; }
    auto applyMirrored() -> void;
    struct FireLeft {
        int32_t onsetCs = 0;
        int32_t left = 0;
        int32_t minPitch = 21;
        // chord mode: what of the fire (or give-up) is still to decode, one part per step
        bool chord = false;
        bool needBlock = false;
        bool needLeftover = false;
        int32_t k = 1;
        bool noPiano = false; // a give-up: the notes play at the step's now (the context's onset is the close)
        int32_t firstDur = -1; // a give-up: the SDUR token already drawn after [EXPIRED]
        uint16_t inferMask = 0; // no candidate matched: the inferred chord's pitch classes (BASS / SHAPE masked to it)
    };
    auto chordMode() const -> bool { return cfg.chordTokens; }
    auto expiredToken() const -> int32_t { return chordMode() ? kChordExpired : kExpired; }
    /** BASS ids in [lo, hi] whose pitch class is in `mask` (all of [lo, hi] if none is). */
    static auto bassRanges(uint16_t mask, int32_t lo, int32_t hi) -> std::vector<std::pair<int32_t, int32_t>>;
    /**
     * The block tokens on top of `desired`: SDUR (unless firstDur), BASS, then SHAPE x N (k pitch classes; with
     * inferMask: the inferred chord's shape over the drawn bass) or, when k = 1, a velocity, then SVEL after a
     * SHAPE. Empty on a model failure.
     */
    auto decodeBlock(std::vector<int32_t> desired, int32_t k, int32_t onsetCs, int32_t firstDur = -1,
                     uint16_t inferMask = 0) -> std::vector<int32_t>;
    /** A block's pitch classes (bass + shape, or the bass alone). */
    auto blockMask(const std::vector<int32_t> &block) const -> uint16_t;
    /** Pitch classes a semitone from a piano key down now (any age), minus the pitch classes down (the veto). */
    auto clashMask() const -> uint16_t;
    /** `ranges` without the orchestra pitches (kOrch0 ids) whose pitch class is in `avoid`; other ids are kept. */
    static auto withoutPcs(const std::vector<std::pair<int32_t, int32_t>> &ranges, uint16_t avoid)
        -> std::vector<std::pair<int32_t, int32_t>>;
    /** `ranges` without the SHAPE ids whose pitch classes over `bassPitch` meet `avoid`; other ids are kept. */
    auto withoutShapes(const std::vector<std::pair<int32_t, int32_t>> &ranges, int32_t bassPitch, uint16_t avoid) const
        -> std::vector<std::pair<int32_t, int32_t>>;
    /** Pitch-class weights of the piano + orchestra notes of the last ~8 s before `atCs`, by duration (the key). */
    auto keyWeights(int32_t atCs) const -> std::array<double, 12>;
    /** Append a block item and return its notes for the OT (at `playCs`), capped by maxFireNotes - `already`. */
    auto writeBlock(const std::vector<int32_t> &block, int32_t onsetCs, int32_t playCs, int32_t already, bool precomputed)
        -> std::vector<OutNote>;
    /** Chord mode: the open group fired; all its piano notes, then a matching candidate's block or an inferred one. */
    auto fireChord() -> std::vector<OutNote>;
    /** The next part of a chord-mode fireLeft (the block, then the leftover). */
    auto fireChordStep() -> std::vector<OutNote>;
    /** Chord mode, a window closed: [LATE] or [EXPIRED], then a re-wait or a give-up. `arrivalCs`: a piano onset known past it. */
    auto closeChordWindow(std::optional<int32_t> arrivalCs) -> std::vector<OutNote>;
    /** Chord mode: piano quads still showing a replaceable [DUR?] are frozen (a model-written unit follows them). */
    auto freezeUnknownDurations() -> void;
    int32_t fireNotesOut = 0; // notes of the current chord-mode fire sent to the OT (the polyphony cap)
    std::optional<FireLeft> fireLeft; // stacked notes of a fire still to decode (one per step)
    /** When the firing key landed (else when the fire began), and how many notes are placed ("placed"). */
    int64_t fireFromUs = 0;
    bool fireFromKey = false;
    int32_t firePlaced = 0;
    auto firePlacedEvent(int32_t onsetCs, bool precomputed) -> void;
    int32_t cancelFrom = INT32_MAX;
    std::vector<int32_t> emittedFuture;                 // onsets of generated notes not yet started (for cuts)
    Stats st;
    bool absorbing = false;      // v1.6: the last call was absorb (the other model draws)
    float onsetPickTopP = -1.0f; // v1.6: pickFrom's top-p for the current onset-step pick (< 0: cfg.topP)
    /** An onset-step pick (onset / WAIT / K): cfg.onsetTopP if set. */
    auto pickOnset(const std::vector<float> &logits, const std::vector<std::pair<int32_t, int32_t>> &ranges) -> int32_t;
};
