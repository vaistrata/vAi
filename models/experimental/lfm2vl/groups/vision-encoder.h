#ifndef EXPERIMENTAL_LFM2VL_GROUPS_VISION_ENCODER_H
#define EXPERIMENTAL_LFM2VL_GROUPS_VISION_ENCODER_H

#include "models/common.h"
#include "models/experimental/lfm2vl/nodes/pixel-unshuffle.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/linear.h"

namespace model::experimental::lfm2vl {

// The SigLIP2 tower, and the connector that hands its patches to the decoder.
// NaFlex takes any grid of 16-pixel patches, one image per pass, so the weights
// pin no resolution (imageSize 0); the position table is resized to each grid.
struct VisionConfig
{
    VisionTransformerConfig tower;
    uint32_t posTableSide = 16;      // the position table is posTableSide^2 rows
    uint32_t downsample = 2;         // pixel-unshuffle: one image token per f x f patches
    uint32_t projHiddenDim = 2048;   // projector_hidden_size
};

// SigLIP2 base over 16-pixel patches: pre-LayerNorm, bidirectional MHA with
// bias, gelu(tanh) MLP.
constexpr VisionConfig siglip2Base16()
{
    return {
        .tower = {
            vai::TransformerConfig{
                .nBlocks = 12,
                .embedDim = 768,
                .headDim = 64,
                .numQHeads = 12,
                .numKVHeads = 12,
                .ffnHiddenDim = 3072,
                .ffnActType = vai::ActType::GeluTanh,
                .normEps = 1e-6f,
            },
            0,    // imageSize
            3,    // imageChannels
            16,   // patchSize
        },
    };
}

// SigLIP's So400m encoder over 16-pixel patches.
constexpr VisionConfig siglip2So400m16()
{
    VisionConfig cfg{ .tower = common::so400m14() };
    cfg.tower.patchSize = 16;
    return cfg;
}

}   // namespace model::experimental::lfm2vl
namespace model::experimental::lfm2vl::group {

using VisionTransformer = vai::group::Transformer<vai::TransformerType::Classic>;


/////////////////////////////////////////////////////////////////////////////////////////
// Connector - the tower's patches to fewer tokens of the decoder's width
// Input : in0 [gridH * gridW, visionDim], the grid set per image (setGrid)
// Output: out0 [(gridH / f) * (gridW / f), outDim]
//
// out0 = linear2(gelu(linear1(unshuffle(in0))))
//
// HF's Lfm2VlMultiModalProjector. Its projector_hidden_act is the exact (erf)
// gelu, where the SigLIP2 tower ahead of it runs the tanh approximation. Both
// projections carry a bias, which the loader fills.
/////////////////////////////////////////////////////////////////////////////////////////
struct Connector : public vai::NodeGroup
{
    struct Config
    {
        VisionConfig base;
        uint32_t outDim;     // the decoder's width
        uint32_t gridSide;   // the grid recorded first; setGrid() moves it
    };

    node::PixelUnshuffle unshuffle;   // [gh * gw, C] -> [(gh / f) * (gw / f), f*f*C]
    vai::node::Linear linear1;        // f*f*C -> projHiddenDim, exact gelu
    vai::node::Linear linear2;        // projHiddenDim -> outDim

    Connector(const Config& config)
    : unshuffle({
          .gridH = config.gridSide,
          .gridW = config.gridSide,
          .factor = config.base.downsample,
          .channels = config.base.tower.embedDim,
      })
    , linear1({
          .inDim = config.base.downsample * config.base.downsample * config.base.tower.embedDim,
          .outDim = config.base.projHiddenDim,
          .actType = vai::ActType::Gelu,
      })
    , linear2({ .inDim = config.base.projHiddenDim, .outDim = config.outDim })
    {
        // clang-format off
        unshuffle - linear1 - linear2;
        // clang-format on

        defineSlot("in0", unshuffle.slot("in0"));
        defineSlot("out0", linear2.slot("out0"));
    }

    void setGrid(uint32_t gridH, uint32_t gridW) { unshuffle.setGrid(gridH, gridW); }
};


/////////////////////////////////////////////////////////////////////////////////////////
// VisionEncoder - the SigLIP2 NaFlex tower and its connector
// Input : in0 [gridH * gridW, P*P*C], one view's patch rows, (ph, pw, c) per row
//         position [gridH * gridW, Dv], the position table resized to the grid
// Output: out0 [(gridH / f) * (gridW / f), outDim], the view's image tokens
//
// The patches come in already cut, as NaFlex's grid follows the image, so
// patchEmbed is a plain Linear over the checkpoint's [Dv, P*P*C] patch weight;
// the position rows ride in as its residual.
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionEncoder : public vai::NodeGroup
{
    struct Config
    {
        VisionConfig base;
        uint32_t outDim;     // the decoder's width
        uint32_t gridSide;   // the grid recorded first; setGrid() moves it
    };

    vai::node::Linear patchEmbed;   // [N, P*P*C] -> [N, Dv], + bias + position
    VisionTransformer encoder;      //            -> [N, Dv]
    Connector connector;            //            -> [N / f^2, outDim]

    VisionEncoder(const Config& config)
    : patchEmbed({
          .inDim = config.base.tower.imageChannels * config.base.tower.patchSize * config.base.tower.patchSize,
          .outDim = config.base.tower.embedDim,
          .acceptResidual = true,
      })
    , encoder({ .base = config.base.tower })
    , connector({ .base = config.base, .outDim = config.outDim, .gridSide = config.gridSide })
    {
        // clang-format off
        patchEmbed - encoder - connector;
        // clang-format on

        defineSlot("in0", patchEmbed.slot("in0"));
        defineSlot("position", patchEmbed.slot("residual"));
        defineSlot("out0", connector.slot("out0"));
    }

    void setGrid(uint32_t gridH, uint32_t gridW) { connector.setGrid(gridH, gridW); }
};

}   // namespace model::experimental::lfm2vl::group

#endif   // EXPERIMENTAL_LFM2VL_GROUPS_VISION_ENCODER_H
