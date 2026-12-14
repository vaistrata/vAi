#include "gemm.h"

#include <oneapi/mkl/blas.hpp>
#include <sycl/sycl.hpp>

namespace gemm::onemkl {

struct Gemm::Impl
{
    sycl::queue queue{ sycl::gpu_selector_v, sycl::property::queue::in_order() };

    GemmShape shape;
    void* A = nullptr;   // sycl::half or float, by shape.dataDtype
    void* B = nullptr;
    void* C = nullptr;   // float when accDtype is fp32
    bool cIsFp32 = false;
};

namespace {

using oneapi::mkl::transpose;
namespace blas = oneapi::mkl::blas::row_major;

void* uploadAs(sycl::queue& q, const float* src, size_t n, Dtype dt)
{
    if (dt == Dtype::FP32)
    {
        float* dst = sycl::malloc_device<float>(n, q);
        q.memcpy(dst, src, n * sizeof(float)).wait();
        return dst;
    }
    std::vector<sycl::half> h(src, src + n);
    sycl::half* dst = sycl::malloc_device<sycl::half>(n, q);
    q.memcpy(dst, h.data(), n * sizeof(sycl::half)).wait();
    return dst;
}

}   // namespace


Gemm::Gemm()
: gemm::Gemm("oneMKL")
, impl_(std::make_unique<Impl>())
{
}

Gemm::~Gemm() = default;

bool Gemm::supports(const GemmShape& shape) const
{
    return !(shape.dataDtype == Dtype::FP32 && shape.accDtype == Dtype::FP16);
}

void Gemm::setup(const GemmShape& shape, const float* A, const float* B)
{
    auto& s = *impl_;
    s.shape = shape;
    s.A = uploadAs(s.queue, A, size_t(shape.M) * shape.K, shape.dataDtype);
    s.B = uploadAs(s.queue, B, size_t(shape.K) * shape.N, shape.dataDtype);

    const size_t nC = size_t(shape.M) * shape.N;
    s.cIsFp32 = shape.accDtype == Dtype::FP32;
    s.C = s.cIsFp32 ? static_cast<void*>(sycl::malloc_device<float>(nC, s.queue))
                    : static_cast<void*>(sycl::malloc_device<sycl::half>(nC, s.queue));
}

void Gemm::enqueue()
{
    auto& s = *impl_;
    const int64_t M = s.shape.M, N = s.shape.N, K = s.shape.K;
    const auto nt = transpose::nontrans;

    if (s.shape.dataDtype == Dtype::FP32)
        blas::gemm(s.queue, nt, nt, M, N, K, 1.0f, static_cast<const float*>(s.A), K,
                   static_cast<const float*>(s.B), N, 0.0f, static_cast<float*>(s.C), N);
    else if (s.cIsFp32)
        blas::gemm(s.queue, nt, nt, M, N, K, 1.0f, static_cast<const sycl::half*>(s.A), K,
                   static_cast<const sycl::half*>(s.B), N, 0.0f, static_cast<float*>(s.C), N);
    else
        blas::gemm(s.queue, nt, nt, M, N, K, sycl::half(1.0f), static_cast<const sycl::half*>(s.A), K,
                   static_cast<const sycl::half*>(s.B), N, sycl::half(0.0f), static_cast<sycl::half*>(s.C), N);
}

void Gemm::sync()
{
    impl_->queue.wait();
}

std::vector<float> Gemm::download()
{
    auto& s = *impl_;
    const size_t n = size_t(s.shape.M) * s.shape.N;
    std::vector<float> out(n);
    if (s.cIsFp32)
        s.queue.memcpy(out.data(), s.C, n * sizeof(float)).wait();
    else
    {
        std::vector<sycl::half> h(n);
        s.queue.memcpy(h.data(), s.C, n * sizeof(sycl::half)).wait();
        for (size_t i = 0; i < n; ++i)
            out[i] = float(h[i]);
    }
    return out;
}

void Gemm::release()
{
    auto& s = *impl_;
    for (void** p : { &s.A, &s.B, &s.C })
    {
        if (*p)
            sycl::free(*p, s.queue);
        *p = nullptr;
    }
}

}   // namespace gemm::onemkl
