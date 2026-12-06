#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

/**
 * Helpers that reproduce the Python prototype's arithmetic (the .py files of orchestration/leadsheet) bit for bit
 * where it matters for ties: Python's round() and numpy's round are round-half-to-even, numpy's sum is
 * pairwise (8 accumulators per block of up to 128), argmax takes the first maximum.
 */
namespace leadsheet::py {

/** Python round() / np.round: half to even (the default floating-point rounding mode). */
[[nodiscard]] inline auto round(double x) -> double {
    return std::nearbyint(x);
}

[[nodiscard]] inline auto roundInt(double x) -> int {
    return static_cast<int>(std::nearbyint(x));
}

/** numpy's pairwise_sum over n values at a stride (matches np.sum / ndarray.mean exactly). */
[[nodiscard]] inline auto pairwiseSum(const double *a, std::size_t n, std::size_t stride = 1) -> double {
    if (n < 8) {
        double res = 0.0;
        for (std::size_t i = 0; i < n; ++i)
            res += a[i * stride];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (std::size_t j = 0; j < 8; ++j)
            r[j] = a[j * stride];
        std::size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (std::size_t j = 0; j < 8; ++j)
                r[j] += a[(i + j) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i)
            res += a[i * stride];
        return res;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwiseSum(a, n2, stride) + pairwiseSum(a + n2 * stride, n - n2, stride);
}

[[nodiscard]] inline auto sum(const std::vector<double> &v) -> double {
    return pairwiseSum(v.data(), v.size());
}

[[nodiscard]] inline auto mean(const std::vector<double> &v) -> double {
    return v.empty() ? 0.0 : sum(v) / static_cast<double>(v.size());
}

/** np.argmax: the first index of the maximum. */
template <typename It>
[[nodiscard]] auto argmax(It first, It last) -> std::size_t {
    std::size_t best = 0, i = 0;
    for (It it = first; it != last; ++it, ++i)
        if (*it > *(first + static_cast<std::ptrdiff_t>(best)))
            best = i;
    return best;
}

} // namespace leadsheet::py
