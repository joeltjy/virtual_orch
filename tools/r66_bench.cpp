// Hybrid v1.5: R66 ONNX call timings (single step, batched branches) at a given context length, CPU only.
//   ./r66_bench MODEL.onnx [rows] [threads]
#include "VirtualOrch/reduction/R66OnnxModel.h"

#include <chrono>
#include <iostream>

int main(int argc, char **argv) {
    const int rows = argc > 2 ? std::stoi(argv[2]) : 600;
    const int threads = argc > 3 ? std::stoi(argv[3]) : 4;
    R66::OnnxModel m;
    std::string err;
    if (! m.init(argv[1], err, threads, false)) {
        std::cerr << err << "\n";
        return 1;
    }
    std::vector<int64_t> ids{R66::kAutoregress}, vels{0};
    for (int i = 1; i < rows; ++i) {
        const int k = i % 3;
        ids.push_back(k == 0 ? 100 + i % 50 : k == 1 ? R66::kDurOffset + 10 : R66::noteId(0, 60 + i % 12));
        vels.push_back(k == 2 ? 9 : 0);
    }
    using C = std::chrono::steady_clock;
    const auto ms = [](C::time_point a) { return std::chrono::duration<double, std::milli>(C::now() - a).count(); };
    R66::Kv empty, kv, p;
    std::vector<float> l, v;
    auto t0 = C::now();
    m.run(empty, ids, vels, kv, l, v);
    std::cout << "prefill " << rows << ": " << ms(t0) << " ms\n";
    for (int r = 0; r < 3; ++r) {
        t0 = C::now();
        m.run(kv, {120}, {0}, p, l, v);
        std::cout << "step b1: " << ms(t0) << " ms\n";
    }
    for (int b: {2, 8}) {
        std::vector<const R66::Kv *> pasts(static_cast<size_t>(b), &kv);
        std::vector<std::vector<int64_t>> bi(static_cast<size_t>(b), {R66::noteId(48, 60), 120}), bv(static_cast<size_t>(b), {9, 0});
        std::vector<R66::Kv> pres;
        std::vector<std::vector<float>> lg;
        for (int r = 0; r < 2; ++r) {
            t0 = C::now();
            m.runBranches(pasts, bi, bv, &pres, lg);
            std::cout << "branches b" << b << " n2 (+presents): " << ms(t0) << " ms\n";
        }
        t0 = C::now();
        std::vector<std::vector<int64_t>> b1(static_cast<size_t>(b), {R66::kBaseVocab + 5}), v1(static_cast<size_t>(b), {0});
        m.runBranches(pasts, b1, v1, nullptr, lg);
        std::cout << "branches b" << b << " n1: " << ms(t0) << " ms\n";
    }
    return 0;
}
