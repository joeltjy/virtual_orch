#pragma once

// Golden fixtures of the lead-sheet port: written by orchestration/leadsheet/port_fixtures/export_golden.py
// (algorithm A run in Python) and view_golden.js (the browser viewer's view state), see
// test/resources/leadsheet/README.txt.

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef VIRTUAL_ORCH_TEST_RESOURCES
#define VIRTUAL_ORCH_TEST_RESOURCES "test/resources"
#endif

namespace leadsheet_fixtures {

struct Note {
    long long id;
    double on, off;
    int pitch, vel;
};
struct Beat {
    double t, commit;
};
struct Mel {
    long long id;
    int pitch, beat, num, den;
    double commit;
};
struct Chord {
    int unit, state;
    double commit;
    std::string name;
};
struct Golden {
    std::vector<Note> notes;
    std::vector<Beat> beats;
    std::vector<int> grids;
    std::vector<Mel> melody;
    std::vector<Chord> chords;
    bool hasMeter = false;
    int bpb = 0, downbeat = 0;
    double meterCommit = 0.0;
    bool ok = false;
};

inline auto path(const std::string &name) -> std::string {
    return std::string(VIRTUAL_ORCH_TEST_RESOURCES) + "/leadsheet/" + name;
}

inline auto loadGolden(const std::string &name) -> Golden {
    Golden g;
    std::ifstream in(path(name + ".txt"));
    if (! in)
        return g;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string kind;
        s >> kind;
        if (kind == "note") {
            Note n{};
            s >> n.id >> n.on >> n.off >> n.pitch >> n.vel;
            g.notes.push_back(n);
        } else if (kind == "beat") {
            Beat b{};
            s >> b.t >> b.commit;
            g.beats.push_back(b);
        } else if (kind == "grid") {
            int x = 0;
            s >> x;
            g.grids.push_back(x);
        } else if (kind == "mel") {
            Mel m{};
            s >> m.id >> m.pitch >> m.beat >> m.num >> m.den >> m.commit;
            g.melody.push_back(m);
        } else if (kind == "chord") {
            Chord c{};
            s >> c.unit >> c.state >> c.commit >> c.name;
            g.chords.push_back(c);
        } else if (kind == "meter") {
            g.hasMeter = true;
            s >> g.bpb >> g.downbeat >> g.meterCommit;
        }
    }
    g.ok = ! g.notes.empty();
    return g;
}

} // namespace leadsheet_fixtures
