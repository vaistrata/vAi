#ifndef INTEL_GEMM_DPCPP_GEMM_H
#define INTEL_GEMM_DPCPP_GEMM_H

#include "../gemm.h"
#include <memory>
#include <variant>

namespace gemm::dpcpp {

/*=============================================================================
  gemm::dpcpp::Gemm - hand-written SYCL (DPC++) GEMM on the default GPU queue.
  Needs a SYCL compiler (icpx). The kernel comes from the params:

    SlmParams   vector engines: shared-local-memory tiles, the same scheme as
                vAi's XVE shader
    XmxParams   matrix engines: joint_matrix (sycl_ext_oneapi_matrix) loaded
                straight from global memory, the same scheme as vAi's XMX
                shader (fp16 data only; A/B/C zero-padded to whole tiles)
=============================================================================*/

struct SlmParams
{
    static constexpr uint32_t kTM = 4;   // C rows per work-item (register tile, fixed)
    static constexpr uint32_t kTN = 4;   // C columns per work-item

    uint32_t wgM = 16;   // work-items along M
    uint32_t wgN = 16;   // work-items along N
    uint32_t bk = 16;    // K depth staged per step

    uint32_t tileM() const { return wgM * kTM; }
    uint32_t tileN() const { return wgN * kTN; }
};

struct XmxParams
{
    static constexpr uint32_t kTM = 8;    // joint_matrix shape (Xe2 / Xe3 fp16 XMX)
    static constexpr uint32_t kTN = 16;
    static constexpr uint32_t kTK = 16;
    static constexpr uint32_t kSG = 16;   // sub-group size

    uint32_t sgRows = 2;   // sub-groups along M
    uint32_t sgCols = 2;   // sub-groups along N
    uint32_t rm = 2;       // tiles per sub-group along M: 1, 2 or 4 (compiled variants)
    uint32_t rn = 2;       // tiles per sub-group along N: 1, 2 or 4

    uint32_t tileM() const { return sgRows * rm * kTM; }
    uint32_t tileN() const { return sgCols * rn * kTN; }
};

using Params = std::variant<SlmParams, XmxParams>;


class Gemm : public gemm::Gemm
{
public:
    // name: empty -> "DPC++-SLM <tiling>" / "DPC++-XMX <tiling>"
    explicit Gemm(Params params = SlmParams{}, std::string name = {});
    ~Gemm() override;

    const Params& params() const { return params_; }
    void setParams(Params params);

    bool supports(const GemmShape& shape) const override;

protected:
    void setup(const GemmShape& shape, const float* A, const float* B) override;
    void enqueue() override;
    void sync() override;
    double gpuTime(uint32_t iters) override;
    std::vector<float> download() override;
    void release() override;

private:
    struct Impl;
    Params params_;
    std::string customName_;
    std::unique_ptr<Impl> impl_;
};

}   // namespace gemm::dpcpp

#endif   // INTEL_GEMM_DPCPP_GEMM_H
