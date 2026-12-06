#include "VirtualOrch/leadsheet/LeadSheetRunner.h"

namespace leadsheet {

LeadSheetRunner::LeadSheetRunner() : worker([this] { loop(); }) {}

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

auto LeadSheetRunner::advanceTo(double nowS) -> void {
    push({Command::Kind::Advance, 0, nowS});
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
    idle.wait(lock, [this] { return queue.empty() && ! busy; });
}

auto LeadSheetRunner::loop() -> void {
    auto feeder = std::make_unique<TrackerFeeder>();
    uint64_t gen = 0;
    size_t lastBeats = 0, lastMelody = 0, lastChords = 0;
    bool lastMeter = false;
    for (;;) {
        std::vector<Command> batch;
        uint64_t batchGen = 0;
        {
            std::unique_lock<std::mutex> lock(mutex);
            busy = false;
            idle.notify_all();
            wake.wait(lock, [this] { return quit || ! queue.empty(); });
            if (quit)
                return;
            batch.swap(queue);
            batchGen = generation;
            busy = true;
        }
        bool fresh = false;
        for (const auto &c: batch) {
            switch (c.kind) {
            case Command::Kind::Reset:
                feeder = std::make_unique<TrackerFeeder>();
                fresh = true;
                break;
            case Command::Kind::On:
                feeder->noteOn(c.id, c.t, c.pitch, c.velocity);
                break;
            case Command::Kind::Off:
                feeder->noteOff(c.id, c.t);
                break;
            case Command::Kind::Advance:
                feeder->advanceTo(c.t);
                break;
            }
        }
        gen = batchGen;
        const auto &A = feeder->get();
        const bool changed = fresh || A.beats().size() != lastBeats || A.melody().size() != lastMelody
                             || A.chordCommits().size() != lastChords || A.meter().has_value() != lastMeter;
        if (! changed)
            continue;
        lastBeats = A.beats().size();
        lastMelody = A.melody().size();
        lastChords = A.chordCommits().size();
        lastMeter = A.meter().has_value();
        auto snap = std::make_shared<const Snapshot>(exportSnapshot(A));
        const std::lock_guard<std::mutex> lock(mutex);
        published = std::move(snap);
        publishedGeneration = gen;
    }
}

} // namespace leadsheet
