#ifndef INTEL_GEMM_VAI_GEMM_H
#define INTEL_GEMM_VAI_GEMM_H

#include "../gemm.h"
#include <memory>
#include <variant>

namespace gemm::vai {

/*=============================================================================
  gemm::vai::Gemm - Vulkan GEMM on eva directly (no vai::NeuralNet).
  The shader and its tiling come from the params it is built with:

    XveParams   shaders/gemm-tile-XVE.comp   vector engines, shared-memory tiles
    XmxParams   shaders/gemm-tile-XMX.comp   matrix engines, cooperative matrix
                                             loaded straight from global memory
                                             (fp16 data only; A/B/C zero-padded
                                             to whole tiles on the device)
                shaders/gemm-tile-XMX-RowMajor.comp
                                             the same with B as [K, N] (rowMajorB)
    XmxNaiveParams
                shaders/gemm-naive-XMX.comp  one subgroup per C tile, unpadded
                                             strides (N, K whole tiles)

  Every field is a specialization constant, so changing one (constructor or
  setParams) only rebuilds the pipeline; supports() rejects a set the device
  cannot hold (workgroup size, shared memory, coopmat shape).

  XMX also takes the padded N and K, its coopMatLoad / coopMatStore strides, as
  specialization constants, so it builds one pipeline per (N, K) padding. That
  lets the driver see constant strides (Mesa ANV only uses LSC 2D block loads
  for those).
=============================================================================*/

struct XveParams
{
    uint32_t wgX = 16;   // invocations along N
    uint32_t wgY = 16;   // invocations along M
    uint32_t tm = 4;     // C rows per invocation     -> BM = wgY * tm
    uint32_t tn = 4;     // C columns per invocation  -> BN = wgX * tn
    uint32_t bk = 16;    // K depth staged per step

    uint32_t tileM() const { return wgY * tm; }
    uint32_t tileN() const { return wgX * tn; }
};

struct XmxParams
{
    uint32_t sgRows = 2;         // subgroups along M
    uint32_t sgCols = 2;         // subgroups along N
    uint32_t rm = 2;             // coopmat tiles per subgroup along M -> BM = sgRows * rm * cmM
    uint32_t rn = 2;             // coopmat tiles per subgroup along N -> BN = sgCols * rn * cmN
                                 // (each subgroup reuses its rm A / rn B tiles from registers)
    uint32_t subgroupSize = 0;   // 0: the device's default
    bool rowMajorB = false;      // B as [K, N], loaded row-major (gemm-tile-XMX-RowMajor.comp, VNNI)
                                 // instead of [N, K] column-major (gemm-tile-XMX.comp, transpose)
};

// The plainest cooperative-matrix GEMM (shaders/gemm-naive-XMX.comp): one subgroup per
// C tile, strides are the true N and K (no padding), so N and K must be whole tiles.
struct XmxNaiveParams
{
    uint32_t subgroupSize = 0;   // 0: the device's default
    bool rowMajorB = false;      // B as [K, N] loaded row-major (VNNI) instead of [N, K]
                                 // loaded column-major (transpose)
};

using Params = std::variant<XveParams, XmxParams, XmxNaiveParams>;


class Gemm : public gemm::Gemm
{
public:
    // name: empty -> "vAi-XVE <tiling>" / "vAi-XMX <tiling>"
    explicit Gemm(Params params, std::string name = {});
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
    std::unique_ptr<Impl> impl_;
};

}   // namespace gemm::vai

#endif   // INTEL_GEMM_VAI_GEMM_H
