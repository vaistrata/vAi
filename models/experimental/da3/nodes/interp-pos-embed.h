#ifndef EXPERIMENTAL_DA3_NODES_INTERP_POS_EMBED_H
#define EXPERIMENTAL_DA3_NODES_INTERP_POS_EMBED_H

#include "vai/nodes/common.h"
#include <cmath>

namespace model::experimental::da3::node {


/*=============================================================================
  InterpPosEmbed - Adds DINOv2's position table, resampled to the patch grid, in place.
  Input:  in0   [..., T, D]   T = prefixTokens + Gh * Gw, the patches in raster order
  Params: table [prefixTokens + S * S, D]   as the checkpoint's pos_embed holds it
  Output: out0  in0 with each token's position added

  A token ahead of the grid adds its own row of table. A patch at (row, col) samples
  the S x S grid of rows as DINOv2's interpolate_pos_encoding does: bicubic
  (A = -0.75) with half-pixel centers, mapped by the scale factors (G + 0.1) / S,
  borders clamped; a grid of S x S takes the rows as they are.

  setGridWidth gives Gw, as it gives Rope's Grid2D; Gh = (T - prefixTokens) / Gw.
  out0 aliases in0, so no other node may read in0 after this one.
=============================================================================*/
class InterpPosEmbed : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;
    uint32_t gridWidth_ = 0;   // Gw
    uint32_t side_ = 0;        // S

public:
    struct PipeParams
    {
        vai::Dtype oDtype = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t prefixTokens = 0;   // tokens ahead of the grid, each with a row of its own
    } config_;

    InterpPosEmbed();
    InterpPosEmbed(Config config);
    void setGridWidth(uint32_t width);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams_;
};


inline InterpPosEmbed::InterpPosEmbed()
: InterpPosEmbed(Config())
{
}

inline InterpPosEmbed::InterpPosEmbed(Config config)
: config_(config)
{
    addSlot("out0", vai::NodeSlot::Output);
    addSlot("in0", vai::NodeSlot::Input);
    addSlot("table", vai::NodeSlot::Persistent);
}

inline void InterpPosEmbed::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}

inline void InterpPosEmbed::prepare()
{
    const vai::Tensor& inTen = (*this)["in0"];
    const vai::Tensor& table = (*this)["table"];
    VAI_ASSERT(inTen.validShape() && inTen.shape().size() >= 2);
    VAI_ASSERT(gridWidth_ > 0 && "InterpPosEmbed: setGridWidth() was never called");

    const auto& shape = inTen.shape();
    const uint32_t P = config_.prefixTokens;
    VAI_ASSERT(table.shape().size() == 2 && table.shape()[1] == shape.back() && table.shape()[0] > P);
    side_ = uint32_t(std::lround(std::sqrt(double(table.shape()[0] - P))));
    VAI_ASSERT(side_ * side_ == table.shape()[0] - P);

    VAI_ASSERT(shape[shape.size() - 2] > P && (shape[shape.size() - 2] - P) % gridWidth_ == 0);

    (*this)["out0"] = inTen;

    const PipeParams p = { .oDtype = inTen.dtype(), .wDtype = table.dtype() };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "interp-pos-embed", {
            eva::constant_id<0>(P),                        // prefixTokens
            eva::constant_id<SPEC_ID_DTYPE_O>(p.oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_W>(p.wDtype)    // dtypeW
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }
}

inline void InterpPosEmbed::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto tableBuf = (*this)["table"].buffer();
    const auto& shape = (*this)["in0"].shape();
    const uint32_t T = shape[shape.size() - 2];
    const uint32_t gridHeight = (T - config_.prefixTokens) / gridWidth_;

    // A grid index maps to the table at scale * (i + 0.5) - 0.5, the scale in double as
    // torch takes 1 / scale_factor.
    auto scaleOf = [&](uint32_t grid) { return float(1.0 / ((double(grid) + 0.1) / double(side_))); };
    struct
    {
        uint32_t D, T, S, gridW, gridH;
        float scaleH, scaleW;
    } constants = { shape.back(), T, side_, gridWidth_, gridHeight, scaleOf(gridHeight), scaleOf(gridWidth_) };

    descSet_.write({ outBuf, tableBuf });
    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(constants.D, 64u), T, vai::outerSize(shape, 2))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_INTERP_POS_EMBED_H
