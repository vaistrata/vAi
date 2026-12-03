#ifndef EXPERIMENTAL_GR00T17_GROUPS_VISION_ENCODER_H
#define EXPERIMENTAL_GR00T17_GROUPS_VISION_ENCODER_H

#include "../nodes/interp-pos-embed.h"
#include "vai/groups/feed-forward.h"
#include "vai/groups/patch-embedding.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/reshape.h"
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace model::experimental::gr00t17::group {

// The checkpoint stacks Q, K and V into one weight, hence the Fused layout.
using VisionTransformer = vai::group::Transformer<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


/////////////////////////////////////////////////////////////////////////////////////////
// Connector - the ViT's patches to fewer tokens of the decoder's width
// Input: in0 [B, 4 * N, D], patches in 2 x 2 tiles
// Output: out0 [B * N, outDim], one row per token, images one after another
//
// PatchEmbedding lays each 2 x 2 tile of patches in 4 consecutive rows, top-left,
// top-right, bottom-left, bottom-right, so they join as one 4 * D row with no grid
// size; tokenNorm and projector then take it to the decoder's width (HF's
// Qwen3VLVisionPatchMerger). Only a DeepStack connector has tokenNorm: the main
// one reads patches the ViT's finalNorm already normalized.
/////////////////////////////////////////////////////////////////////////////////////////
struct Connector : public vai::NodeGroup
{
    vai::node::Reshape toTokens;                     // [B, 4 * N, D] -> [B * N, 4 * D]
    std::optional<vai::node::LayerNorm> tokenNorm;   // [B * N, 4 * D]
    vai::group::FeedForward projector;               // -> [B * N, outDim], GELU between

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t mergeSize;   // each mergeSize x mergeSize tile of patches joins to one token
        uint32_t outDim;      // the decoder's width
        bool normTokens;      // a DeepStack connector's: normalize the regrouped row
    };

    Connector(Config config)
    : toTokens({ -1, int64_t(config.mergeSize * config.mergeSize) * config.base.embedDim })
    , projector({
          .inDim = config.mergeSize * config.mergeSize * config.base.embedDim,
          .hiddenDim = config.mergeSize * config.mergeSize * config.base.embedDim,
          .outDim = config.outDim,
          .actType = vai::ActType::Gelu,
      })
    {
        if (config.normTokens)
            tokenNorm.emplace(vai::node::LayerNorm::Config{ .eps = config.base.normEps });

        // clang-format off
        toTokens - tokenNorm - projector;
        // clang-format on

        defineSlot("in0", toTokens.slot("in0"));
        defineSlot("out0", projector.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// VisionEncoder - Qwen3-VL's ViT, its connector and the DeepStack taps
// Input: in0 [B, C, H, W], H and W multiples of 32
// Output: out0 [B * tokensPerImage, outDim], the image tokens, tokensPerImage = (H / 32) * (W / 32)
//         deep0.. [B * tokensPerImage, outDim], one per DeepStack tap
//
// Patches run in 2 x 2 tiles: the 2D RoPE turns each by its (row, column), which
// Rope reads off the patch index with the same tileSize, and posEmbed adds the
// learned position table resampled to the grid in that order. The image size is
// the input's, so the grid width comes from the owner (setGridWidth).
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionEncoder : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;
        uint32_t patchSize;
        uint32_t mergeSize;                  // each mergeSize x mergeSize tile of patches joins to one token
        std::array<uint32_t, 3> deepstack;   // the blocks whose outputs feed decoder blocks 0, 1 and 2
        uint32_t outDim;                     // the decoder's width
    };

    vai::group::PatchEmbedding patchEmbed;   // [B, C, H, W] -> [B, Gh * Gw, D]
    node::InterpPosEmbed posEmbed;           //              -> [B, Gh * Gw, D], in place
    VisionTransformer encoder;               //              -> [B, Gh * Gw, D]
    Connector connector;                     //              -> [B * tokensPerImage, outDim]
    std::vector<Connector> deepConnectors;   // one per DeepStack tap

    VisionEncoder(Config config)
    : patchEmbed({
          .patchSize = config.patchSize,
          .embedDim = config.base.embedDim,
          .tileSize = config.mergeSize,
      })
    , posEmbed({ .tileSize = config.mergeSize })
    , encoder({ .base = config.base })
    , connector({ .base = config.base, .mergeSize = config.mergeSize, .outDim = config.outDim, .normTokens = false })
    {
        VAI_ASSERT(config.base.ropeCfg && config.base.ropeCfg->tileSize == config.mergeSize);

        deepConnectors.reserve(config.deepstack.size());
        for (size_t j = 0; j < config.deepstack.size(); ++j)
            deepConnectors.emplace_back(Connector::Config{
                .base = config.base,
                .mergeSize = config.mergeSize,
                .outDim = config.outDim,
                .normTokens = true,
            });

        // clang-format off
        patchEmbed - posEmbed - encoder - connector;
        for (size_t j = 0; j < deepConnectors.size(); ++j)
            encoder.blocks[config.deepstack[j]] - deepConnectors[j];
        // clang-format on

        defineSlot("in0", patchEmbed.slot("in0"));
        defineSlot("out0", connector.slot("out0"));
        for (size_t j = 0; j < deepConnectors.size(); ++j)
            defineSlot("deep" + std::to_string(j), deepConnectors[j].slot("out0"));
    }

    // width: patches per row, from which posEmbed and the 2D RoPE read each patch's
    // row and column.
    void setGridWidth(uint32_t width)
    {
        posEmbed.setGridWidth(width);
        for (auto& block : encoder.blocks)
            block.mhAttn.setGridWidth(width);
    }
};

}   // namespace model::experimental::gr00t17::group

#endif   // EXPERIMENTAL_GR00T17_GROUPS_VISION_ENCODER_H
