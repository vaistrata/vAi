#include "gemm.h"

#include <cstring>
#include <sycl/sycl.hpp>

namespace gemm::dpcpp {

namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
using half = sycl::half;

std::string defaultName(const Params& params)
{
    if (const auto* p = std::get_if<SlmParams>(&params))
        return "DPC++-SLM " + std::to_string(p->tileM()) + "x" + std::to_string(p->tileN()) + "x" +
               std::to_string(p->bk);
    const auto& p = std::get<XmxParams>(params);
    return "DPC++-XMX sg" + std::to_string(p.sgRows) + "x" + std::to_string(p.sgCols) + " r" + std::to_string(p.rm) +
           "x" + std::to_string(p.rn);
}

template <typename T>
auto globalPtr(T* p)
{
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}


/////////////////////////////////////////////////////////////////////////////////////////
// SLM kernel: C = A * B^T, B [N, K]. T: data type (A, B, C), Acc: accumulator type.
// Any M, N, K.
/////////////////////////////////////////////////////////////////////////////////////////
template <typename T, typename Acc>
sycl::event submitSlm(sycl::queue& q, const T* A, const T* B, T* C, uint32_t M, uint32_t N, uint32_t K, const SlmParams& p)
{
    constexpr uint32_t TM = SlmParams::kTM;
    constexpr uint32_t TN = SlmParams::kTN;
    const uint32_t wgM = p.wgM, wgN = p.wgN, BK = p.bk;
    const uint32_t BM = p.tileM(), BN = p.tileN();
    const size_t groupsM = (M + BM - 1) / BM;
    const size_t groupsN = (N + BN - 1) / BN;

    return q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> As(sycl::range<1>(BK * BM), h);   // transposed: As[k * BM + m]
        sycl::local_accessor<float, 1> Bs(sycl::range<1>(BK * BN), h);   // Bs[k * BN + n]

        h.parallel_for(sycl::nd_range<2>({ groupsM * wgM, groupsN * wgN }, { wgM, wgN }), [=](sycl::nd_item<2> it) {
            const uint32_t ty = it.get_local_id(0);   // along M
            const uint32_t tx = it.get_local_id(1);   // along N
            const uint32_t lid = ty * wgN + tx;
            const uint32_t threads = wgM * wgN;
            const uint32_t m0 = it.get_group(0) * BM;
            const uint32_t n0 = it.get_group(1) * BN;

            Acc acc[TM][TN];
            for (uint32_t i = 0; i < TM; ++i)
                for (uint32_t j = 0; j < TN; ++j)
                    acc[i][j] = Acc(0);

            for (uint32_t k0 = 0; k0 < K; k0 += BK)
            {
                for (uint32_t i = lid; i < BM * BK; i += threads)
                {
                    const uint32_t r = i / BK, c = i % BK;
                    const uint32_t gm = m0 + r, gk = k0 + c;
                    As[c * BM + r] = (gm < M && gk < K) ? float(A[size_t(gm) * K + gk]) : 0.0f;
                }
                for (uint32_t i = lid; i < BK * BN; i += threads)
                {
                    const uint32_t r = i / BN, c = i % BN;
                    const uint32_t gk = k0 + r, gn = n0 + c;
                    Bs[i] = (gk < K && gn < N) ? float(B[size_t(gn) * K + gk]) : 0.0f;
                }
                sycl::group_barrier(it.get_group());

                for (uint32_t k = 0; k < BK; ++k)
                {
                    Acc a[TM], b[TN];
                    for (uint32_t i = 0; i < TM; ++i) a[i] = Acc(As[k * BM + ty + i * wgM]);
                    for (uint32_t j = 0; j < TN; ++j) b[j] = Acc(Bs[k * BN + tx + j * wgN]);
                    for (uint32_t i = 0; i < TM; ++i)
                        for (uint32_t j = 0; j < TN; ++j)
                            acc[i][j] += a[i] * b[j];
                }
                sycl::group_barrier(it.get_group());
            }

            for (uint32_t i = 0; i < TM; ++i)
            {
                const uint32_t gm = m0 + ty + i * wgM;
                if (gm >= M)
                    continue;
                for (uint32_t j = 0; j < TN; ++j)
                {
                    const uint32_t gn = n0 + tx + j * wgN;
                    if (gn < N)
                        C[size_t(gm) * N + gn] = T(acc[i][j]);
                }
            }
        });
    });
}


/////////////////////////////////////////////////////////////////////////////////////////
// XMX kernel: joint_matrix straight from global memory. A [Mp, Kp], B [Np, Kp],
// C [Mp, Np] fp16, padded to whole tiles. A work-group of sgRows x sgCols
// sub-groups; each owns RM x RN accumulators of kTM x kTN.
/////////////////////////////////////////////////////////////////////////////////////////
template <typename Acc, int RM, int RN>
class XmxKernel;

template <typename Acc, int RM, int RN>
sycl::event submitXmx(sycl::queue& q, const half* A, const half* B, half* C, uint32_t Mp, uint32_t Np, uint32_t Kp,
               const XmxParams& p)
{
    constexpr size_t TM = XmxParams::kTM, TN = XmxParams::kTN, TK = XmxParams::kTK, SG = XmxParams::kSG;
    const size_t sgRows = p.sgRows, sgCols = p.sgCols;
    const size_t BM = p.tileM(), BN = p.tileN();
    const sycl::nd_range<2> range({ Mp / BM * sgRows, Np / BN * sgCols * SG }, { sgRows, sgCols * SG });

    return q.submit([&](sycl::handler& h) {
    // fp32 accumulators reach fp16 C through one TM x TN fp32 tile per sub-group in
    // local memory (joint_matrix_copy to an fp16 matrix fails in IGC 2026.2).
    sycl::local_accessor<float, 1> stage(sycl::range<1>(std::is_same_v<Acc, half> ? 1 : sgRows * sgCols * TM * TN), h);

    h.parallel_for<XmxKernel<Acc, RM, RN>>(range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(SG)]] {
        sycl::sub_group sg = it.get_sub_group();
        const size_t sgRow = it.get_local_id(0);
        const size_t sgCol = it.get_local_id(1) / SG;
        const size_t m0 = it.get_group(0) * BM + sgRow * RM * TM;
        const size_t n0 = it.get_group(1) * BN + sgCol * RN * TN;

        auto pA = globalPtr(A);
        auto pB = globalPtr(B);
        auto pC = globalPtr(C);

        mx::joint_matrix<sycl::sub_group, Acc, mx::use::accumulator, TM, TN> acc[RM][RN];
        for (int r = 0; r < RM; ++r)
            for (int c = 0; c < RN; ++c)
                mx::joint_matrix_fill(sg, acc[r][c], Acc(0));

        for (size_t k = 0; k < Kp; k += TK)
        {
            mx::joint_matrix<sycl::sub_group, half, mx::use::a, TM, TK, mx::layout::row_major> a[RM];
            for (int r = 0; r < RM; ++r)
                mx::joint_matrix_load(sg, a[r], pA + (m0 + r * TM) * Kp + k, Kp);
            for (int c = 0; c < RN; ++c)
            {
                mx::joint_matrix<sycl::sub_group, half, mx::use::b, TK, TN, mx::layout::col_major> b;
                mx::joint_matrix_load(sg, b, pB + (n0 + c * TN) * Kp + k, Kp);
                for (int r = 0; r < RM; ++r)
                    mx::joint_matrix_mad(sg, acc[r][c], a[r], b, acc[r][c]);
            }
        }

        for (int r = 0; r < RM; ++r)
            for (int c = 0; c < RN; ++c)
            {
                auto dst = pC + (m0 + r * TM) * Np + n0 + c * TN;
                if constexpr (std::is_same_v<Acc, half>)
                    mx::joint_matrix_store(sg, acc[r][c], dst, Np, mx::layout::row_major);
                else
                {
                    float* tile = &stage[(sgRow * sgCols + sgCol) * TM * TN];
                    auto pTile = sycl::address_space_cast<sycl::access::address_space::local_space,
                                                          sycl::access::decorated::no>(tile);
                    mx::joint_matrix_store(sg, acc[r][c], pTile, TN, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    for (size_t i = sg.get_local_linear_id(); i < TM * TN; i += SG)
                        dst[(i / TN) * Np + i % TN] = half(tile[i]);
                    sycl::group_barrier(sg);
                }
            }
    });
    });
}

template <typename Acc>
sycl::event submitXmxDispatch(sycl::queue& q, const half* A, const half* B, half* C, uint32_t Mp, uint32_t Np, uint32_t Kp,
                       const XmxParams& p)
{
    auto withRn = [&]<int RM>() {
        switch (p.rn)
        {
            case 1: return submitXmx<Acc, RM, 1>(q, A, B, C, Mp, Np, Kp, p);
            case 2: return submitXmx<Acc, RM, 2>(q, A, B, C, Mp, Np, Kp, p);
            case 4: return submitXmx<Acc, RM, 4>(q, A, B, C, Mp, Np, Kp, p);
        }
        return sycl::event{};
    };
    switch (p.rm)
    {
        case 1: return withRn.template operator()<1>();
        case 2: return withRn.template operator()<2>();
        case 4: return withRn.template operator()<4>();
    }
    return sycl::event{};
}

bool isRmRn(uint32_t v)
{
    return v == 1 || v == 2 || v == 4;
}

// Whether the device runs fp16 x fp16 joint_matrix at XmxParams' shape accumulating in `acc`.
bool hasXmx(const sycl::device& dev, Dtype acc)
{
    namespace ex = sycl::ext::oneapi::experimental;
    if (!dev.has(sycl::aspect::ext_intel_matrix))
        return false;
    const auto accType = acc == Dtype::FP32 ? mx::matrix_type::fp32 : mx::matrix_type::fp16;
    for (const auto& c : dev.get_info<ex::info::device::matrix_combinations>())
    {
        if (c.atype != mx::matrix_type::fp16 || c.btype != mx::matrix_type::fp16 || c.ctype != accType ||
            c.dtype != accType)
            continue;
        // Per dimension: a fixed size (size != 0) must match, a range (size == 0) must hold it.
        auto fits = [](size_t want, size_t size, size_t maxSize) { return size ? size == want : want <= maxSize; };
        if (fits(XmxParams::kTM, c.msize, c.max_msize) && fits(XmxParams::kTN, c.nsize, c.max_nsize) &&
            fits(XmxParams::kTK, c.ksize, c.max_ksize))
            return true;
    }
    return false;
}

template <typename T>
T* uploadAs(sycl::queue& q, const float* src, uint32_t rows, uint32_t cols, uint32_t rowsP, uint32_t colsP)
{
    std::vector<T> h(size_t(rowsP) * colsP, T(0));
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < cols; ++c)
            h[size_t(r) * colsP + c] = T(src[size_t(r) * cols + c]);
    T* dst = sycl::malloc_device<T>(h.size(), q);
    q.memcpy(dst, h.data(), h.size() * sizeof(T)).wait();
    return dst;
}

uint32_t roundUp(uint32_t v, uint32_t to)
{
    return (v + to - 1) / to * to;
}

}   // namespace


struct Gemm::Impl
{
    sycl::queue queue{ sycl::gpu_selector_v, sycl::property::queue::in_order() };
    // Same device and context (so the same USM buffers), with event profiling for
    // gpuTime(); `queue` stays without it so the host-timed runs pay nothing extra.
    sycl::queue profQueue{ queue.get_context(), queue.get_device(),
                           { sycl::property::queue::in_order(), sycl::property::queue::enable_profiling() } };

    GemmShape shape;
    uint32_t Mp = 0, Np = 0, Kp = 0;   // buffer dims (XMX pads to whole tiles)
    void* A = nullptr;                 // sycl::half or float, by shape.dataDtype
    void* B = nullptr;
    void* C = nullptr;

    // Issues one GEMM on `q`.
    sycl::event submit(const Params& params, sycl::queue& q);
};


Gemm::Gemm(Params params, std::string name)
: gemm::Gemm(name.empty() ? defaultName(params) : name)
, params_(std::move(params))
, customName_(std::move(name))
, impl_(std::make_unique<Impl>())
{
}

Gemm::~Gemm()
{
    release();
}

void Gemm::setParams(Params params)
{
    params_ = std::move(params);
    if (customName_.empty())
        setName(defaultName(params_));
}

bool Gemm::supports(const GemmShape& shape) const
{
    const auto dev = impl_->queue.get_device();
    const size_t maxWg = dev.get_info<sycl::info::device::max_work_group_size>();

    if (const auto* p = std::get_if<XmxParams>(&params_))
    {
        const size_t wg = size_t(p->sgRows) * p->sgCols * XmxParams::kSG;
        return shape.dataDtype == Dtype::FP16 && p->sgRows && p->sgCols && isRmRn(p->rm) && isRmRn(p->rn) &&
               wg <= maxWg && hasXmx(dev, shape.accDtype);
    }

    const auto& p = std::get<SlmParams>(params_);
    if (shape.dataDtype == Dtype::FP32 && shape.accDtype == Dtype::FP16)
        return false;
    if (shape.dataDtype == Dtype::FP16 && !dev.has(sycl::aspect::fp16))
        return false;
    const size_t wg = size_t(p.wgM) * p.wgN;
    const size_t slm = size_t(p.bk) * (p.tileM() + p.tileN()) * sizeof(float);
    return wg && p.bk && wg <= maxWg && slm <= dev.get_info<sycl::info::device::local_mem_size>();
}

void Gemm::setup(const GemmShape& shape, const float* A, const float* B)
{
    auto& s = *impl_;
    s.shape = shape;
    if (const auto* p = std::get_if<XmxParams>(&params_))
    {
        s.Mp = roundUp(shape.M, p->tileM());
        s.Np = roundUp(shape.N, p->tileN());
        s.Kp = roundUp(shape.K, XmxParams::kTK);
    }
    else
    {
        s.Mp = shape.M;
        s.Np = shape.N;
        s.Kp = shape.K;
    }

    const size_t nC = size_t(s.Mp) * s.Np;
    if (shape.dataDtype == Dtype::FP16)
    {
        s.A = uploadAs<half>(s.queue, A, shape.M, shape.K, s.Mp, s.Kp);
        s.B = uploadAs<half>(s.queue, B, shape.N, shape.K, s.Np, s.Kp);   // [N, K]
        s.C = sycl::malloc_device<half>(nC, s.queue);
    }
    else
    {
        s.A = uploadAs<float>(s.queue, A, shape.M, shape.K, s.Mp, s.Kp);
        s.B = uploadAs<float>(s.queue, B, shape.N, shape.K, s.Np, s.Kp);   // [N, K]
        s.C = sycl::malloc_device<float>(nC, s.queue);
    }
}

sycl::event Gemm::Impl::submit(const Params& params, sycl::queue& q)
{
    auto& s = *this;
    const auto& sh = s.shape;

    if (const auto* p = std::get_if<XmxParams>(&params))
    {
        const auto* a = static_cast<const half*>(s.A);
        const auto* b = static_cast<const half*>(s.B);
        auto* c = static_cast<half*>(s.C);
        if (sh.accDtype == Dtype::FP32)
            return submitXmxDispatch<float>(q, a, b, c, s.Mp, s.Np, s.Kp, *p);
        else
            return submitXmxDispatch<half>(q, a, b, c, s.Mp, s.Np, s.Kp, *p);
    }

    const auto& p = std::get<SlmParams>(params);
    if (sh.dataDtype == Dtype::FP32)
        return submitSlm<float, float>(q, static_cast<const float*>(s.A), static_cast<const float*>(s.B),
                                       static_cast<float*>(s.C), sh.M, sh.N, sh.K, p);
    else if (sh.accDtype == Dtype::FP32)
        return submitSlm<half, float>(q, static_cast<const half*>(s.A), static_cast<const half*>(s.B),
                                      static_cast<half*>(s.C), sh.M, sh.N, sh.K, p);
    else
        return submitSlm<half, half>(q, static_cast<const half*>(s.A), static_cast<const half*>(s.B),
                                     static_cast<half*>(s.C), sh.M, sh.N, sh.K, p);
}

void Gemm::enqueue()
{
    impl_->submit(params_, impl_->queue);
}

void Gemm::sync()
{
    impl_->queue.wait();
}

double Gemm::gpuTime(uint32_t iters)
{
    auto& q = impl_->profQueue;
    std::vector<sycl::event> events;
    for (uint32_t i = 0; i < iters; ++i)
    {
        // One run at a time, as vAi's gpuTime() does.
        events.push_back(impl_->submit(params_, q));
        events.back().wait();
    }

    // Kernel start to end, per run.
    double ns = 0.0;
    for (const sycl::event& e : events)
        ns += double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                     e.get_profiling_info<sycl::info::event_profiling::command_start>());
    return ns / 1e6 / iters;
}

std::vector<float> Gemm::download()
{
    auto& s = *impl_;
    const size_t nP = size_t(s.Mp) * s.Np;
    std::vector<float> full(nP);
    if (s.shape.dataDtype == Dtype::FP32)
        s.queue.memcpy(full.data(), s.C, nP * sizeof(float)).wait();
    else
    {
        std::vector<half> h(nP);
        s.queue.memcpy(h.data(), s.C, nP * sizeof(half)).wait();
        for (size_t i = 0; i < nP; ++i)
            full[i] = float(h[i]);
    }

    if (s.Mp == s.shape.M && s.Np == s.shape.N)
        return full;
    std::vector<float> out(size_t(s.shape.M) * s.shape.N);   // drop the padding
    for (uint32_t r = 0; r < s.shape.M; ++r)
        std::memcpy(&out[size_t(r) * s.shape.N], &full[size_t(r) * s.Np], s.shape.N * sizeof(float));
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

}   // namespace gemm::dpcpp
