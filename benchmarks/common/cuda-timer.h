#ifndef BENCHMARKS_COMMON_CUDA_TIMER_H
#define BENCHMARKS_COMMON_CUDA_TIMER_H

#include "bench-utils.h"
#include "common/checkMacros.h"
#include <cuda_runtime.h>

namespace bench {

inline bool checkCuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
    {
        fprintf(stderr, "error: %s: %s\n", operation, cudaGetErrorString(result));
        return false;
    }
    return true;
}


class CudaTimer
{
    struct Event
    {
        cudaEvent_t value{};
        Event() { CUDA_CHECK(cudaEventCreate(&value)); }
        ~Event() { (void)cudaEventDestroy(value); }
        Event(const Event&) = delete;
        Event& operator=(const Event&) = delete;
    };
    Event start_, prefilled_, denoising_, done_;

    static double elapsed(const Event& first, const Event& last)
    {
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, first.value, last.value));
        return ms;
    }

public:
    void start(cudaStream_t stream) { CUDA_CHECK(cudaEventRecord(start_.value, stream)); }
    void prefilled(cudaStream_t stream) { CUDA_CHECK(cudaEventRecord(prefilled_.value, stream)); }
    cudaEvent_t denoiseStart() const { return denoising_.value; }
    cudaEvent_t denoiseEnd() const { return done_.value; }
    VLAStageTimes elapsed() const { return { elapsed(start_, prefilled_), elapsed(denoising_, done_) }; }
};

}   // namespace bench

#endif   // BENCHMARKS_COMMON_CUDA_TIMER_H
