#ifndef EXPERIMENTAL_LFM2VL_NODES_PIXEL_UNSHUFFLE_H
#define EXPERIMENTAL_LFM2VL_NODES_PIXEL_UNSHUFFLE_H

#include "vai/nodes/common.h"

namespace model::experimental::lfm2vl::node {

/////////////////////////////////////////////////////////////////////////////////////////
// PixelUnshuffle - space-to-depth downsample of a patch grid
// Input : in0 [gridH * gridW, C]   (patch grid, row-major; the grid set per image)
// Output: out0 [(gridH / f) * (gridW / f), f * f * C]   (f x f neighbourhood folded into channels)
//
// Pure gather. gridH and gridW must be multiples of the factor.
/////////////////////////////////////////////////////////////////////////////////////////
class PixelUnshuffle : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

public:
    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype oDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t gridH;
        uint32_t gridW;
        uint32_t factor = 2;
        uint32_t channels;
    } config_;

    PixelUnshuffle(Config config);

    // The grid of the next forward. The input's row count alone cannot tell a
    // 16 x 20 grid from a 20 x 16 one, so the owner sets it per image.
    void setGrid(uint32_t gridH, uint32_t gridW)
    {
        VAI_ASSERT(gridH % config_.factor == 0 && gridW % config_.factor == 0);
        config_.gridH = gridH;
        config_.gridW = gridW;
    }

    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams_;
};

inline PixelUnshuffle::PixelUnshuffle(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");

    VAI_ASSERT(config_.factor >= 1);
    VAI_ASSERT(config_.gridH % config_.factor == 0 && config_.gridW % config_.factor == 0);
}

inline void PixelUnshuffle::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.shape().size() == 2);
    VAI_ASSERT(inTen.shape()[0] == config_.gridH * config_.gridW);
    VAI_ASSERT(inTen.shape()[1] == config_.channels);

    const PipeParams p = { .iDtype = inTen.dtype(), .oDtype = oDtype };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_LFM2VL_SHADER_OUTPUT_DIR, "pixel-unshuffle", {
            eva::constant_id<SPEC_ID_DTYPE_O>(p.oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(p.iDtype),   // dtypeI
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    const uint32_t f = config_.factor;
    const uint32_t outTokens = (config_.gridH / f) * (config_.gridW / f);
    (*this)["out0"] = vai::Tensor({ outTokens, f * f * config_.channels }, oDtype);
}

inline void PixelUnshuffle::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    descSet_.write({ outBuf, (*this)["in0"].buffer() });

    const uint32_t f = config_.factor;
    struct
    {
        uint32_t gh2, gw2, factor, channels;
    } constants = { config_.gridH / f, config_.gridW / f, f, config_.channels };
    const uint32_t N = constants.gh2 * constants.gw2 * f * f * config_.channels;

    // One thread per element; workgroups past the x limit fold into y (pixel-unshuffle.comp re-linearizes).
    constexpr uint32_t wgSize = 256;   // = local_size_x of pixel-unshuffle
    const uint32_t groups = CEIL_DIV(N, wgSize);
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(groups, limX));
    const uint32_t gx = CEIL_DIV(groups, gy);

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::lfm2vl::node

#endif   // EXPERIMENTAL_LFM2VL_NODES_PIXEL_UNSHUFFLE_H
