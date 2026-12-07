#include "VirtualOrch/leadsheet/LeadSheetRunner.h"

#include <cmath>
#include <chrono>

namespace leadsheet {

LeadSheetRunner::LeadSheetRunner(const TrackerParams &p) : params(p), worker([this] { loop(); }) {}

LeadSheetRunner::~LeadSheetRunner() {
    {
        const std::lock_guard<std::mutex> lock(mutex);
        quit = true;
    }
    wake.notify_all();
    worker.join();
}

auto LeadSheetRunner::push(const Command &c) -> void {
    {
        const std::lock_guard<std::mutex> lock(mutex);
        if (c.kind == Command::Kind::Reset) {
            queue.clear(); // nothing before a reset matters
            ++generation;
        }
        queue.push_back(c);
    }
    wake.notify_one();
}

auto LeadSheetRunner::reset() -> void {
    push({Command::Kind::Reset});
}

auto LeadSheetRunner::noteOn(int64_t id, double onS, int pitch, int velocity) -> void {
    push({Command::Kind::On, id, onS, pitch, velocity});
}

auto LeadSheetRunner::noteOff(int64_t id, double offS) -> void {
    push({Command::Kind::Off, id, offS});
}

auto LeadSheetRunner::setKey(double tS, std::optional<chords::KeyContext> key) -> void {
    // pitch: tonic or -1, velocity: minor
    push({Command::Kind::Key, 0, tS, key.has_value() ? key->tonic : -1, key.has_value() && key->minor ? 1 : 0});
}

auto LeadSheetRunner::advanceTo(double nowS) -> void {
    push({Command::Kind::Advance, 0, nowS});
}

auto LeadSheetRunner::setFuture(std::vector<FutureNote> notes, double horizonS) -> void {
    {
        const std::lock_guard<std::mutex> lock(mutex);
        future = std::make_shared<const std::vector<FutureNote>>(std::move(notes));
        futureHorizon = horizonS;
        ++futureSeq;
    }
    wake.notify_one();
}

auto LeadSheetRunner::snapshotHorizon() const -> double {
    const std::lock_guard<std::mutex> lock(mutex);
    return publishedHorizon;
}

auto LeadSheetRunner::snapshotWithHorizon() const -> std::pair<std::shared_ptr<const Snapshot>, double> {
    const std::lock_guard<std::mutex> lock(mutex);
    return {published, publishedHorizon};
}

auto LeadSheetRunner::speculativeRuns() const -> int {
    const std::lock_guard<std::mutex> lock(mutex);
    return specRuns;
}

auto LeadSheetRunner::snapshot() const -> std::shared_ptr<const Snapshot> {
    const std::lock_guard<std::mutex> lock(mutex);
    return published;
}

auto LeadSheetRunner::isCurrent() const -> bool {
    const std::lock_guard<std::mutex> lock(mutex);
    return published != nullptr && publishedGeneration == generation;
}

auto LeadSheetRunner::waitIdle() -> void {
    std::unique_lock<std::mutex> lock(mutex);
    idle.wait(lock, [this] { return queue.empty() && ! busy && futureSeq == futureDone; });
}

auto clipToHorizon(Snapshot s, double horizonS) -> Snapshot {
    const auto h = static_cast<int32_t>(std::lround(horizonS * 100.0));
    std::erase_if(s.beats, [&](const Snapshot::Beat &b) { return b.t > h; });
    const auto nBeats = static_cast<int>(s.beats.size());
    std::erase_if(s.melody, [&](const Snapshot::Mel &m) { return m.beat >= nBeats; });
    std::erase_if(s.chords, [&](const Snapshot::Chord &c) { return c.unit >= 2 * nBeats; });
    for (auto &b: s.beats)
        b.commit = std::min(b.commit, h);
    for (auto &m: s.melody) {
        m.commit = std::min(m.commit, h);
        m.qoCommit = std::min(m.qoCommit, h);
    }
    for (auto &c: s.chords)
        c.commit = std::min(c.commit, h);
    return s;
}

auto LeadSheetRunner::loop() -> void {
    using Clock = std::chrono::steady_clock;
    // a speculative run is rebuilt at once when the future changes; when only the heard run moved on, at most every
    // kSpecEvery (the copy and up to a few seconds of tracking cost tens of ms)
    constexpr auto kSpecEvery = std::chrono::milliseconds(100);
    auto feeder = std::make_unique<TrackerFeeder>(params);
    double heardT = 0.0;
    uint64_t gen = 0;
    size_t lastBeats = 0, lastMelody = 0, lastChords = 0;
    bool lastMeter = false;
    bool lastSpeculative = false;
    auto lastSpec = Clock::time_point{};
    for (;;) {
        std::vector<Command> batch;
        uint64_t batchGen = 0;
        std::shared_ptr<const std::vector<FutureNote>> fut;
        double horizon = 0.0;
        bool futureChanged = false;
        uint64_t seq = 0;
        {
            std::unique_lock<std::mutex> lock(mutex);
            busy = false;
            idle.notify_all();
            wake.wait(lock, [this] { return quit || ! queue.empty() || futureSeq != futureDone; });
            if (quit)
                return;
            batch.swap(queue);
            batchGen = generation;
            fut = future;
            horizon = futureHorizon;
            seq = futureSeq;
            futureChanged = futureSeq != futureDone;
            busy = true;
        }
        bool fresh = false, advanced = false;
        for (const auto &c: batch) {
            switch (c.kind) {
            case Command::Kind::Reset:
                feeder = std::make_unique<TrackerFeeder>(params);
                heardT = 0.0;
                fresh = true;
                break;
            case Command::Kind::On:
                feeder->noteOn(c.id, c.t, c.pitch, c.velocity);
                break;
            case Command::Kind::Off:
                feeder->noteOff(c.id, c.t);
                break;
            case Command::Kind::Key:
                feeder->setKey(c.t, c.pitch >= 0 ? std::optional<chords::KeyContext>{chords::KeyContext{c.pitch, c.velocity != 0}}
                                                 : std::nullopt);
                break;
            case Command::Kind::Advance:
                feeder->advanceTo(c.t);
                heardT = std::max(heardT, c.t);
                advanced = true;
                break;
            }
        }
        gen = batchGen;
        const auto &A = feeder->get();
        const bool heardChanged = fresh || A.beats().size() != lastBeats || A.melody().size() != lastMelody
                                  || A.chordCommits().size() != lastChords || A.meter().has_value() != lastMeter;
        lastBeats = A.beats().size();
        lastMelody = A.melody().size();
        lastChords = A.chordCommits().size();
        lastMeter = A.meter().has_value();
        const bool speculative = fut != nullptr && ! fut->empty() && horizon > heardT;
        std::shared_ptr<const Snapshot> snap;
        double covers = heardT;
        if (speculative) {
            const auto t0 = Clock::now();
            if (futureChanged || heardChanged || fresh || ! lastSpeculative || (advanced && t0 - lastSpec >= kSpecEvery)) {
                TrackerFeeder spec = *feeder; // the checkpoint: everything heard
                for (const auto &n: *fut) {
                    if (n.heldOnly) {
                        spec.noteOff(n.id, n.off); // sounding now: its release, as planned
                        continue;
                    }
                    spec.noteOn(n.id, n.on, n.pitch, n.velocity);
                    if (n.off > n.on)
                        spec.noteOff(n.id, n.off);
                }
                spec.advanceTo(horizon);
                // Dec 6 2026: the copy is finished at its horizon (as the end of a piece), so the tracker commits the
                // last ~1-2 s it would otherwise hold back for more notes; only what lies within the horizon is kept,
                // committed at the horizon. Those last beats assume silence after the horizon; the copy is rebuilt as
                // generation goes on, and the look-ahead is drawn faded.
                spec.finishAll();
                snap = std::make_shared<const Snapshot>(clipToHorizon(exportSnapshot(spec.get()), horizon));
                covers = horizon;
                lastSpec = t0;
            }
        } else if (heardChanged || lastSpeculative) {
            snap = std::make_shared<const Snapshot>(exportSnapshot(A)); // back to the heard run (the look-ahead went)
        }
        const std::lock_guard<std::mutex> lock(mutex);
        futureDone = seq;
        if (snap == nullptr)
            continue;
        lastSpeculative = speculative;
        if (speculative)
            ++specRuns;
        published = std::move(snap);
        publishedGeneration = gen;
        publishedHorizon = covers;
    }
}

} // namespace leadsheet
