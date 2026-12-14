#ifndef INTEL_GEMM_OPENVINO_GEMM_H
#define INTEL_GEMM_OPENVINO_GEMM_H

#include "../gemm.h"
#include <memory>

namespace gemm::openvino {

/*=============================================================================
  gemm::openvino::Gemm - a one-MatMul model compiled for the "GPU" plugin.
  A is a Parameter, B a Constant (the plugin may repack it at compile time,
  outside the timed region). A and C live in GPU remote tensors, so a run
  copies nothing to or from the host.
  OpenVINO does not expose the accumulator type: accDtype is ignored.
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
    std::vector<float> download() override;
    void release() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}   // namespace gemm::openvino

#endif   // INTEL_GEMM_OPENVINO_GEMM_H
