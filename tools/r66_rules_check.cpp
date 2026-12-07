// Hybrid v1.5: the C++ side of the R66 rules cross-check (orchestration/overnight/r66_cpp_fixture.py writes the cases
// and Python's answers; this prints the C++ answers in the same format; diff the two). Not part of the app build:
//   g++ -std=c++17 -O2 -I app/include tools/r66_rules_check.cpp app/source/reduction/R66Rules.cpp -o r66_rules_check
//   ./r66_rules_check cases.txt > cpp.txt && diff py.txt cpp.txt
#include "VirtualOrch/reduction/R66Rules.h"

#include <fstream>
#include <iostream>
#include <sstream>

using namespace R66;

namespace {
auto join(const std::vector<int32_t> &xs) -> std::string {
    std::string s;
    for (const auto x: xs)
        s += " " + std::to_string(x);
    return s;
}
auto pitchOf(int32_t id) -> int32_t { return (id - kNoteOffset) % 128; }
} // namespace

int main(int argc, char **argv) {
    if (argc < 2)
        return 2;
    std::cout << "SHAPES " << shapes().size() << " SN " << shapeNs().size() << " NOCHORD " << noChord() << " VOCAB " << vocab() << "\n";
    for (const auto &s: shapes())
        std::cout << "S" << join(s) << "\n";
    std::ifstream in(argv[1]);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream hs(line);
        std::string tag;
        if (line.rfind("PFITSETS", 0) == 0) { // R89 is_chord over every set, R90 piano fit against these orchestra sets
            hs >> tag;
            std::cout << "ISCHORD ";
            for (int m = 0; m < 4096; ++m)
                std::cout << (isChord(static_cast<Pcs>(m)) ? 1 : 0);
            std::cout << "\n";
            int o = 0;
            while (hs >> o) {
                std::cout << "PFIT " << o << " ";
                for (int m = 0; m < 4096; ++m)
                    std::cout << (pianoFit(static_cast<Pcs>(o), static_cast<Pcs>(m)) ? 1 : 0);
                std::cout << "\n";
            }
            continue;
        }
        int n = 0, t = 0, lastKey = 0;
        hs >> tag >> n >> t >> lastKey;
        std::vector<Event> evs(static_cast<size_t>(n));
        for (auto &e: evs) {
            std::getline(in, line);
            std::istringstream es(line);
            int kind = 0, fb = 0;
            es >> kind >> e.t >> e.d >> e.prog >> e.p >> e.top >> e.shape >> e.n >> e.v >> fb;
            e.kind = static_cast<Kind>(kind == 0 ? 0 : kind == 1 ? 1 : kind == 2 ? 2 : kind == 3 ? 3 : 4);
            e.fb = fb != 0;
        }
        Events ev;
        for (const auto &e: evs)
            ev.push_back(&e);
        std::cout << "CASE " << t << " " << lastKey << "\n";
        std::cout << "NOTES" << join(allowedNotes(ev, t, lastKey, {kPiano, kMel, kPed, kOn})) << "\n";
        const auto n48 = allowedNotes(ev, t, lastKey, {kOn});
        std::cout << "NOTES48" << join(n48) << "\n";
        const bool partner = hasPartner(ev, t);
        std::cout << "PARTNER " << (partner ? 1 : 0) << "\n";
        for (size_t i = 0; i < n48.size() && i < 3; ++i) {
            const int32_t b = pitchOf(n48[i]);
            const auto sm = allowedShapes(ev, t, b);
            std::cout << "SHAPE " << b << join(sm) << "\n";
            const size_t step = std::max<size_t>(1, sm.size() / 3);
            int shown = 0;
            for (size_t j = 0; j < sm.size() && shown < 3; j += step, ++shown) {
                const auto sn = shapeNs()[static_cast<size_t>(sm[j] - kBaseVocab)];
                std::cout << "TOP " << b << " " << sn.shape << " " << sn.n << join(allowedTops(kOn, b, sn.shape, sn.n, partner)) << "\n";
            }
        }
        Events orch, beforeT, afterT;
        for (const auto *e: ev)
            if (e->kind == Kind::Chord || e->kind == Kind::Mel || e->kind == Kind::Ped) {
                orch.push_back(e);
                if (e->t < t)
                    beforeT.push_back(e);
                else if (afterT.size() < 4)
                    afterT.push_back(e);
            }
        std::cout << "VIOL " << violations(orch) << "\n";
        std::cout << "ADDS";
        for (const auto *x: afterT)
            std::cout << " " << (addsViolation(beforeT, *x) ? 1 : 0);
        std::cout << "\n";
        for (const auto *e: ev)
            if (e->kind == Kind::Chord)
                std::cout << "VOICE" << join(voicing(*e)) << "\n";
        std::vector<Event> sorted = evs;
        std::stable_sort(sorted.begin(), sorted.end(), [](const Event &a, const Event &b) { return before(a, b); });
        std::vector<int64_t> ids{kAutoregress}, vels{0};
        for (const auto &e: sorted)
            appendTokens(e, t - 500, ids, vels);
        std::cout << "TOK";
        for (const auto x: ids)
            std::cout << " " << x;
        std::cout << "\nVEL";
        for (const auto x: vels)
            std::cout << " " << x;
        std::cout << "\n";
    }
    return 0;
}
