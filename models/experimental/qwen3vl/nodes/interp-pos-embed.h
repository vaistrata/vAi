#ifndef EXPERIMENTAL_QWEN3VL_NODES_INTERP_POS_EMBED_H
#define EXPERIMENTAL_QWEN3VL_NODES_INTERP_POS_EMBED_H

#include "vai/nodes/common.h"
#include <cmath>

namespace model::experimental::qwen3vl::node {

/////////////////////////////////////////////////////////////////////////////////////////
// InterpPosEmbed - add a learned position table resampled to the patch grid, in place
// Input: in0 [..., N, D], N = Gh * Gw patches in tileSize x tileSize tiles
// Output: out0 in0 with each patch's sample of table added
//
// table [S * S, D] is an S x S grid of learned rows. A patch at (row, col) of the
// Gh x Gw grid samples it bilinearly with corners aligned, so the image size may
// change from one forward to the next (HF's fast_pos_embed_interpolate).
//
// setGridWidth gives Gw, as it gives Rope's Grid2D; Gh = N / Gw. It is a push
// constant, so a new width re-records, as a new image size does anyway. out0
// aliases in0, so no other node may read in0 after this one.
/////////////////////////////////////////////////////////////////////////////////////////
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
        uint32_t tileSize = 1;   // patch order, as PatchEmbedding lays it; 1 = raster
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
    VAI_ASSERT(config_.tileSize >= 1);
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
    VAI_ASSERT(table.shape().size() == 2 && table.shape()[1] == shape.back());
    side_ = uint32_t(std::lround(std::sqrt(double(table.shape()[0]))));
    VAI_ASSERT(side_ * side_ == table.shape()[0]);

    // N = shape[-2] patches, Gw wide, in T x T tiles.
    VAI_ASSERT(
        shape[shape.size() - 2] % gridWidth_ == 0 && gridWidth_ % config_.tileSize == 0 &&
        (shape[shape.size() - 2] / gridWidth_) % config_.tileSize == 0);

    (*this)["out0"] = inTen;

    const PipeParams p = { .oDtype = inTen.dtype(), .wDtype = table.dtype() };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_QWEN3VL_SHADER_OUTPUT_DIR, "interp-pos-embed", {
            eva::constant_id<0>(config_.tileSize),         // tileSize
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

    struct
    {
        uint32_t D, N, rows, S, gridW;
    } constants = { shape.back(), shape[shape.size() - 2], uint32_t(vai::outerSize(shape)), side_, gridWidth_ };

    descSet_.write({ outBuf, tableBuf });
    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(constants.D, constants.rows)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::qwen3vl::node

#endif   // EXPERIMENTAL_QWEN3VL_NODES_INTERP_POS_EMBED_H
