#ifndef INTEL_GEMM_GEMM_H
#define INTEL_GEMM_GEMM_H

/*=============================================================================
  Gemm - the interface every vendor's GEMM benchmark implements.

    C[M, N] = A[M, K] * B[N, K]^T     (row-major; B as nn.Linear weights)

  A and B arrive as fp32 on the host and each vendor converts them to
  GemmShape::dataDtype on upload. C is stored in dataDtype and handed back
  as fp32. B plays the weight: it is uploaded once in setup() and never
  changes, so a vendor may repack it there (outside the timed region).

  A vendor overrides four steps; MatMul() drives them identically for all:

      setup(shape, A, B)    allocate, upload A/B, build the kernel   (untimed)
      enqueue()             issue one C = A * B, may return before it ends
      sync()                block until everything enqueued has finished
      gpuTime(iters)        optional: run `iters` more GEMMs, each timed on
                            the device (kernel start to end), return the mean
      download()            C as fp32                               (untimed)
      release()             free what setup() took                  (untimed)

  Timing: `warmup` enqueues + sync, then `iters` enqueues + one sync on the
  host clock; ms is that span divided by iters. It includes the submit cost
  of each enqueue. gpuMs is the device time of the kernel alone (Vulkan
  timestamps / SYCL event profiling), or < 0 when the vendor can't report it.

  Naming: every backend is `gemm::<backend>::Gemm`, deriving from gemm::Gemm,
  in gemm/<Backend>/gemm.{h,cpp}; the namespace tells them apart:

      gemm::vai::Gemm        vAi/        Vulkan shaders on eva
      gemm::onednn::Gemm     oneDNN/     oneDNN matmul primitive
      gemm::onemkl::Gemm     oneMKL/     oneMKL SYCL BLAS
      gemm::openvino::Gemm   openVINO/   OpenVINO GPU plugin
      gemm::dpcpp::Gemm      DPCPP/      hand-written SYCL (DPC++) kernel
      gemm::opencl::Gemm     openCL/     hand-written OpenCL C kernel (IGC)
=============================================================================*/

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace gemm {

enum class Dtype
{
    FP16,
    FP32,
};

inline const char* toString(Dtype dt)
{
    return dt == Dtype::FP16 ? "fp16" : "fp32";
}


struct GemmShape
{
    uint32_t M;
    uint32_t N;
    uint32_t K;

    Dtype dataDtype = Dtype::FP16;   // A, B and C
    Dtype accDtype = Dtype::FP16;    // accumulator, where the vendor lets it be chosen

    double flops() const { return 2.0 * M * N * K; }
};


struct BenchOptions
{
    uint32_t warmup = 5;
    uint32_t iters = 20;
};


struct GemmResult
{
    std::vector<float> C;   // [M, N] row-major, fp32
    double ms = 0.0;        // mean time of one GEMM, host clock
    double gpuMs = -1.0;    // mean device time of one GEMM, < 0: not measured

    double tflops(const GemmShape& s) const { return ms > 0.0 ? s.flops() / (ms * 1e9) : 0.0; }
};


class Gemm
{
public:
    explicit Gemm(std::string name)
    : name_(std::move(name))
    {
    }
    virtual ~Gemm() = default;

    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    const std::string& name() const { return name_; }

    // False when this vendor cannot run the shape / dtype combination; MatMul is then skipped.
    virtual bool supports(const GemmShape&) const { return true; }

    // A: [M, K], B: [N, K], both fp32 row-major.
    GemmResult MatMul(const GemmShape& shape, const std::vector<float>& A, const std::vector<float>& B,
                      const BenchOptions& opt = {})
    {
        using Clock = std::chrono::steady_clock;

        setup(shape, A.data(), B.data());

        for (uint32_t i = 0; i < opt.warmup; ++i)
            enqueue();
        sync();

        const auto t0 = Clock::now();
        for (uint32_t i = 0; i < opt.iters; ++i)
            enqueue();
        sync();
        const auto t1 = Clock::now();

        GemmResult r;
        r.ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / opt.iters;
        r.gpuMs = gpuTime(opt.iters);
        r.C = download();
        release();
        return r;
    }

protected:
    void setName(std::string name) { name_ = std::move(name); }

    virtual void setup(const GemmShape& shape, const float* A, const float* B) = 0;
    virtual void enqueue() = 0;
    virtual void sync() = 0;
    virtual double gpuTime(uint32_t /*iters*/) { return -1.0; }
    virtual std::vector<float> download() = 0;
    virtual void release() {}

private:
    std::string name_;
};


/////////////////////////////////////////////////////////////////////////////////////////
// fp32 <-> fp16 (IEEE binary16) on the host, round to nearest even. Shared by the
// vendors whose API takes raw half buffers.
/////////////////////////////////////////////////////////////////////////////////////////
inline uint16_t fp32ToFp16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7fffffffu;

    if (absx >= 0x7f800000u)   // inf / nan
        return uint16_t(sign | 0x7c00u | (absx > 0x7f800000u ? 0x200u : 0u));
    if (absx >= 0x477ff000u)   // rounds past the largest half
        return uint16_t(sign | 0x7c00u);
    if (absx < 0x38800000u)    // half subnormal or zero
    {
        if (absx < 0x33000000u)
            return uint16_t(sign);
        const uint32_t e = absx >> 23;
        const uint32_t m = (absx & 0x7fffffu) | 0x800000u;
        const uint32_t shift = 126u - e;   // 14..24
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u)))
            ++h;
        return uint16_t(sign | h);
    }
    uint32_t h = ((absx - 0x38000000u) >> 13);
    const uint32_t rem = absx & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
        ++h;
    return uint16_t(sign | h);
}

inline float fp16ToFp32(uint16_t h)
{
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t x;
    if (exp == 0)
    {
        if (man == 0)
            x = sign;
        else
        {
            exp = 113;   // 127 - 15 + 1
            while (!(man & 0x400u))
            {
                man <<= 1;
                --exp;
            }
            x = sign | (exp << 23) | ((man & 0x3ffu) << 13);
        }
    }
    else if (exp == 31)
        x = sign | 0x7f800000u | (man << 13);
    else
        x = sign | ((exp + 112u) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline std::vector<uint16_t> toFp16(const float* src, size_t n)
{
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = fp32ToFp16(src[i]);
    return out;
}

inline std::vector<float> fromFp16(const uint16_t* src, size_t n)
{
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = fp16ToFp32(src[i]);
    return out;
}

}   // namespace gemm

#endif   // INTEL_GEMM_GEMM_H
