#ifndef EXPERIMENTAL_DA3_NODES_UV_POS_EMBED_H
#define EXPERIMENTAL_DA3_NODES_UV_POS_EMBED_H

#include "vai/nodes/common.h"
#include <cmath>
#include <vector>

namespace model::experimental::da3::node {


/*=============================================================================
  UvPosEmbed - Adds DualDPT's UV position embedding to feature maps, in place.
  Input:  in0   [..., C, H, W]
  Params: freqs [C / 4]   1 / 100^(k / (C / 4)), built by the constructor
  Output: out0  in0 + 0.1 * embed(u, v)

  As the original's _add_pos_embed: pixel (y, x) of an H x W map sits at (u, v) of
  a grid that spans the image's aspect ratio, normalized by its diagonal, pixel
  centers spaced as torch.linspace spaces them. Channel quarters hold sin(u * f),
  cos(u * f), sin(v * f) and cos(v * f) over the C / 4 frequencies f.

  out0 aliases in0, so no other node may read in0 after this one.
=============================================================================*/
class UvPosEmbed : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

public:
    struct PipeParams
    {
        vai::Dtype oDtype = vai::Dtype::None;
        bool aligned = false;   // W % 4 == 0: vec4 threads

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t channels;      // C, a multiple of 4
        uint32_t imageHeight;   // the image the maps come from, for its aspect ratio
        uint32_t imageWidth;
    } config_;

    UvPosEmbed(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams_;
};


inline UvPosEmbed::UvPosEmbed(Config config)
: config_(config)
{
    VAI_ASSERT(config_.channels >= 4 && config_.channels % 4 == 0);
    VAI_ASSERT(config_.imageHeight >= 1 && config_.imageWidth >= 1);

    addSlot("out0", vai::NodeSlot::Output);
    addSlot("in0", vai::NodeSlot::Input);
    addSlot("freqs", vai::NodeSlot::Persistent);

    // In fp32, as make_sincos_pos_embed takes them.
    const uint32_t q = config_.channels / 4;
    std::vector<float> freqs(q);
    for (uint32_t k = 0; k < q; ++k)
        freqs[k] = 1.0f / std::pow(100.0f, float(k) / float(q));
    (*this)["freqs"] = vai::Tensor({ q }, vai::Dtype::Fp32).setFloats(std::move(freqs));
}

inline void UvPosEmbed::prepare()
{
    const vai::Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape() && inTen.shape().size() >= 3);
    VAI_ASSERT(inTen.shape()[inTen.shape().size() - 3] == config_.channels);

    (*this)["out0"] = inTen;

    const PipeParams p = {
        .oDtype = inTen.dtype(),
        .aligned =
            inTen.shape().back() % 4 == 0 && inTen.byteOffset() % (4u * vai::bytesPerElement(inTen.dtype())) == 0,
    };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "uv-pos-embed", {
            eva::constant_id<SPEC_ID_ALIGNED>(p.aligned ? 1u : 0u),   // aligned
            eva::constant_id<SPEC_ID_DTYPE_O>(p.oDtype)               // dtypeO
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }
}

inline void UvPosEmbed::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto freqsBuf = (*this)["freqs"].buffer();
    const auto& shape = (*this)["in0"].shape();
    const uint32_t H = shape[shape.size() - 2], W = shape.back();

    // create_uv_grid's span of each axis, in double as Python takes it; the ends of the
    // linspace sit half a pixel inside it.
    const double aspect = double(config_.imageWidth) / double(config_.imageHeight);
    const double diagonal = std::sqrt(aspect * aspect + 1.0);
    auto end = [](double span, uint32_t steps) { return float(span * double(steps - 1) / double(steps)); };
    struct
    {
        uint32_t C, H, W;
        float uEnd, vEnd;
    } constants = { config_.channels, H, W, end(aspect / diagonal, W), end(1.0 / diagonal, H) };

    descSet_.write({ outBuf, freqsBuf });
    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(H * W / (pipeParams_.aligned ? 4u : 1u), 256u), config_.channels, vai::outerSize(shape, 3))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_UV_POS_EMBED_H
