#ifndef EXPERIMENTAL_DA3_NODES_ROPE_2D_H
#define EXPERIMENTAL_DA3_NODES_ROPE_2D_H

#include "vai/nodes/common.h"
#include "vai/nodes/rope.h"

namespace model::experimental::da3::node {


/*=============================================================================
  Rope2D - Depth Anything 3's 2D rotary position embedding
  Input:  in0 [..., H, Tq, Dh], or [..., Tq, H, Dh] under tokenMajor (Dh % 4 == 0)
  Params: freqs [Dh/2]   per-pair angular frequency, vai::ropeFrequencies' Grid2D
  Output: out0 in0's shape

  vai::node::Rope's Grid2D (cfg.posType Grid2D, tile size 1) with the original's
  RotaryPositionEmbedding2D in two places:
    pairing    the row turns the head's first half and the column its second, each
               half split in two (element j with j + Dh/4), where Rope pairs
               element d with d + Dh/2
    positions  a view is prefixTokens tokens at (0, 0), then a grid setGridWidth()
               wide and setGridHeight() tall, from (1, 1) behind a prefix and from
               (0, 0) without one; the tokens are views one after another.
               sharedGridPos puts every grid token at that first position, as the
               any-view half's global blocks do
  The frequencies and the rotation are Rope's.
=============================================================================*/
class Rope2D : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

    uint32_t gridWidth_ = 0;
    uint32_t gridHeight_ = 0;

public:
    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        vai::RopeConfig cfg;          // Grid2D: the frequencies, as Rope takes them
        uint32_t headDim;             // Dh, a multiple of 4
        uint32_t prefixTokens = 0;    // tokens ahead of each view's grid, at (0, 0)
        bool sharedGridPos = false;   // every grid token at the grid's first position
        bool tokenMajor = false;      // in0 / out0 [..., Tq, H, Dh], as the projection leaves Q and K
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    Rope2D(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

    void setGridWidth(uint32_t width);
    void setGridHeight(uint32_t height);

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams_;
};


inline Rope2D::Rope2D(Config config)
: config_(config)
{
    VAI_ASSERT(config_.cfg.posType == vai::RopePosType::Grid2D && config_.cfg.tileSize == 1);
    VAI_ASSERT(config_.headDim >= 4 && config_.headDim % 4 == 0);

    addSlot("out0");
    addSlot("in0");
    addSlot("freqs");

    (*this)["freqs"] =
        vai::Tensor({ config_.headDim / 2 }, vai::Dtype::Fp32)
            .setFloats(vai::ropeFrequencies(config_.cfg, config_.headDim));
}

inline void Rope2D::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}

inline void Rope2D::setGridHeight(uint32_t height)
{
    if (height == gridHeight_)
        return;
    gridHeight_ = height;
    ownedNet_->invalidateCommandBuffer();
}

inline void Rope2D::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];

    const vai::Dtype iDtype = inTen.dtype();

    const PipeParams p = { .iDtype = iDtype };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "rope-2d", {
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype),   // dtypeI
            eva::constant_id<SPEC_ID_ROPE_POS_TYPE>((uint32_t) config_.cfg.posType),
            eva::constant_id<SPEC_ID_ROPE_TILE_SIZE>(config_.cfg.tileSize),
            eva::constant_id<0>(uint32_t(config_.tokenMajor)),      // tokenMajor
            eva::constant_id<1>(config_.prefixTokens),              // prefixTokens
            eva::constant_id<2>(uint32_t(config_.sharedGridPos))    // sharedGridPos
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    const auto& shape = inTen.shape();
    VAI_ASSERT(shape.size() >= 3);
    VAI_ASSERT(shape.back() == config_.headDim);

    VAI_ASSERT(gridWidth_ > 0 && gridHeight_ > 0 && "Rope2D: setGridWidth() and setGridHeight() give the grid");
    // Tq holds whole views.
    VAI_ASSERT(
        shape[shape.size() - (config_.tokenMajor ? 3 : 2)] % (config_.prefixTokens + gridWidth_ * gridHeight_) == 0);

    (*this)["out0"] = vai::Tensor(shape, oDtype);
}

inline void Rope2D::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto freqsBuf = (*this)["freqs"].buffer();

    // Single set: 0 = O(out), 1 = I(in), 2 = freqs, 3 = positions (null: Grid2D reads none).
    descSet_.write({ outBuf, inBuf, freqsBuf, eva::Buffer() });

    const auto& shape = (*this)["in0"].shape();
    const bool tokenMajor = config_.tokenMajor;
    const uint32_t seqHeads = tokenMajor ? shape[shape.size() - 2] : 0;
    // Token-major: the axes ahead of Tq are sequences, seqHeads heads each.
    const uint32_t H = tokenMajor ? vai::outerSize(shape, 3) * seqHeads : vai::outerSize(shape, 2);

    struct
    {
        uint32_t H, Tq, Dh, gridW, gridH;
        uint32_t seqHeads, iStride;   // token-major only
    } constants = {
        H,
        shape[shape.size() - (tokenMajor ? 3 : 2)],
        shape.back(),
        gridWidth_,
        gridHeight_,
        seqHeads,
        seqHeads * shape.back(),
    };

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(constants.Dh / 2, constants.Tq, constants.H)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_ROPE_2D_H
