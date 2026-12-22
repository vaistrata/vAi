#ifndef BENCHMARKS_COMMON_HIP_TIMER_H
#define BENCHMARKS_COMMON_HIP_TIMER_H

#include "bench-utils.h"
#include <hip/hip_runtime_api.h>
#include <stdexcept>

namespace bench {

inline void hipCheck(hipError_t status, const char* what)
{
    if (status != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(status));
}

class HipTimer
{
    struct Event
    {
        hipEvent_t value{};
        Event() { hipCheck(hipEventCreate(&value), "hipEventCreate"); }
        ~Event() { (void)hipEventDestroy(value); }
        Event(const Event&) = delete;
        Event& operator=(const Event&) = delete;
    };
    Event start_, prefilled_, done_;

    static double elapsed(const Event& first, const Event& last)
    {
        float ms;
        hipCheck(hipEventElapsedTime(&ms, first.value, last.value), "hipEventElapsedTime");
        return ms;
    }

public:
    void start(hipStream_t stream) { hipCheck(hipEventRecord(start_.value, stream), "record prefill start"); }
    void prefilled(hipStream_t stream) { hipCheck(hipEventRecord(prefilled_.value, stream), "record prefill end"); }
    void done(hipStream_t stream) { hipCheck(hipEventRecord(done_.value, stream), "record denoise end"); }

    VLAStageTimes elapsed() const { return { elapsed(start_, prefilled_), elapsed(prefilled_, done_) }; }
};

}   // namespace bench

#endif   // BENCHMARKS_COMMON_HIP_TIMER_H
