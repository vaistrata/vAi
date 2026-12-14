#ifndef INTEL_GEMM_OPENCL_GEMM_H
#define INTEL_GEMM_OPENCL_GEMM_H

#include "../gemm.h"
#include <memory>

namespace gemm::opencl {

/*=============================================================================
  gemm::opencl::Gemm - hand-written OpenCL C GEMM on the first GPU of the first
  OpenCL platform that has one. The Intel OpenCL runtime (NEO) builds the kernel
  at setup() with IGC, so this is the IGC counterpart of vAi's XMX shader (Mesa).

    XmxParams   openCL/gemm-tile-XMX.cl   matrix engines: DPAS
                (cl_intel_subgroup_matrix_multiply_accumulate) with LSC 2D block
                loads / stores (cl_intel_subgroup_2d_block_io) straight from
                global memory, the same tiling as vAi's XMX shader (fp16 data
                only; A/B/C zero-padded to whole tiles)

  Every field is a -D build option, so the program is built once per
  (params, accDtype) and kept; the padded dims are kernel args.
=============================================================================*/

struct XmxParams
{
    static constexpr uint32_t kTM = 8;    // DPAS shape (Xe2 / Xe3 fp16, sub-group 16)
    static constexpr uint32_t kTN = 16;
    static constexpr uint32_t kTK = 16;
    static constexpr uint32_t kSG = 16;   // sub-group size

    uint32_t sgRows = 2;   // sub-groups along M
    uint32_t sgCols = 2;   // sub-groups along N
    uint32_t rm = 2;       // tiles per sub-group along M -> BM = sgRows * rm * kTM
    uint32_t rn = 2;       // tiles per sub-group along N -> BN = sgCols * rn * kTN

    uint32_t tileM() const { return sgRows * rm * kTM; }
    uint32_t tileN() const { return sgCols * rn * kTN; }
};


class Gemm : public gemm::Gemm
{
public:
    // name: empty -> "OpenCL-XMX <tiling>"
    explicit Gemm(XmxParams params = {}, std::string name = {});
    ~Gemm() override;

    const XmxParams& params() const { return params_; }
    void setParams(XmxParams params);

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
    XmxParams params_;
    std::string customName_;
    std::unique_ptr<Impl> impl_;
};

}   // namespace gemm::opencl

#endif   // INTEL_GEMM_OPENCL_GEMM_H
