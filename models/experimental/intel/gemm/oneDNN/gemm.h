#ifndef INTEL_GEMM_ONEDNN_GEMM_H
#define INTEL_GEMM_ONEDNN_GEMM_H

#include "../gemm.h"
#include <memory>

namespace gemm::onednn {

/*=============================================================================
  gemm::onednn::Gemm - oneDNN matmul primitive on the GPU engine (index 0).
  accDtype maps to the primitive's accumulation mode (f16 / strict).
=============================================================================*/
class Gemm : public gemm::Gemm
{
public:
    Gemm();
    ~Gemm() override;

protected:
    void setup(const GemmShape& shape, const float* A, const float* B) override;
    void enqueue() override;
    void sync() override;
    double gpuTime(uint32_t iters) override;
    std::vector<float> download() override;
    void release() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}   // namespace gemm::onednn

#endif   // INTEL_GEMM_ONEDNN_GEMM_H
