#ifndef INTEL_GEMM_ONEMKL_GEMM_H
#define INTEL_GEMM_ONEMKL_GEMM_H

#include "../gemm.h"
#include <memory>

namespace gemm::onemkl {

/*=============================================================================
  gemm::onemkl::Gemm - oneMKL SYCL BLAS gemm (row_major) on the default GPU queue.
  Needs a SYCL compiler (icpx). accDtype picks the overload:
    fp16 / fp16   gemm<half, half, half>
    fp16 / fp32   gemm<half, half, float>  (C is written as fp32)
    fp32 / fp32   gemm<float>
=============================================================================*/
class Gemm : public gemm::Gemm
{
public:
    Gemm();
    ~Gemm() override;

    bool supports(const GemmShape& shape) const override;

protected:
    void setup(const GemmShape& shape, const float* A, const float* B) override;
    void enqueue() override;
    void sync() override;
    std::vector<float> download() override;
    void release() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}   // namespace gemm::onemkl

#endif   // INTEL_GEMM_ONEMKL_GEMM_H
