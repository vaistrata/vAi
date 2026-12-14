#ifndef INTEL_GEMM_COMMON_H
#define INTEL_GEMM_COMMON_H

/*=============================================================================
  Host-side helpers for the benchmark: random inputs and the error check.
=============================================================================*/

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>
#include "gemm/gemm.h"


inline std::vector<float> randomMatrix(size_t n, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v)
        x = dist(rng);
    return v;
}

// max |C - ref| / max |ref| over a few rows of C, the reference in double on the host.
// A is [M, K], B is [N, K] (nn.Linear weights), both row-major.
inline double relError(const gemm::GemmShape& s, const std::vector<float>& A, const std::vector<float>& B,
                       const std::vector<float>& C)
{
    std::vector<uint32_t> rows = { 0, s.M / 2, s.M - 1 };
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

    double maxDiff = 0.0, maxRef = 0.0;
    std::vector<double> ref(s.N);
    for (uint32_t m : rows)
    {
        const float* a = &A[size_t(m) * s.K];
        for (uint32_t n = 0; n < s.N; ++n)
        {
            const float* b = &B[size_t(n) * s.K];
            double sum = 0.0;
            for (uint32_t k = 0; k < s.K; ++k)
                sum += double(a[k]) * b[k];
            ref[n] = sum;
        }
        for (uint32_t n = 0; n < s.N; ++n)
        {
            maxDiff = std::max(maxDiff, std::abs(C[size_t(m) * s.N + n] - ref[n]));
            maxRef = std::max(maxRef, std::abs(ref[n]));
        }
    }
    return maxRef > 0.0 ? maxDiff / maxRef : maxDiff;
}


#endif   // INTEL_GEMM_COMMON_H
