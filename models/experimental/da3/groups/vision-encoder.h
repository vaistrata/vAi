#ifndef EXPERIMENTAL_DA3_GROUPS_VISION_ENCODER_H
#define EXPERIMENTAL_DA3_GROUPS_VISION_ENCODER_H

#include "../nodes/expand.h"
#include "../nodes/interp-pos-embed.h"
#include "../nodes/ref-view-select.h"
#include "transformer.h"
#include "vai/groups/patch-embedding.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace model::experimental::da3::group {


// Whether a block attends across the views: the odd ones of the any-view half.
constexpr bool isGlobalBlock(std::optional<uint32_t> anyViewStart, uint32_t block)
{
    return anyViewStart && block >= *anyViewStart && block % 2 == 1;
}


/////////////////////////////////////////////////////////////////////////////////////////
// VisionEncoder - DINOv2 with Depth Anything 3's any-view half
// Input: in0 [S, 3, H, W]
// Output: feat0 .. feat3 [S, N, featureDim], the patch tokens of the four outLayers
//         camera [S, 2 * embedDim], any-view only: the camera token of the last outLayer
//         refView [S, 1], any-view only: raw uint32, 0 at the reference view and 1 at the others
//
// Blocks ahead of anyViewStart attend within a view. From it on the blocks take base's QK
// norm and 2D RoPE and the camera token takes the class token's place; even blocks stay
// local and odd ones attend across the S views, their RoPE telling the patches from the
// camera token only, and a feature is [local, norm(global)] rather than norm(x). The
// views keep their order: the reference view is only the one that takes the reference
// camera token.
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionEncoder : public vai::NodeGroup
{
    static constexpr float finalNormEps = 1e-5f;   // the closing norm keeps PyTorch's default

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t patchSize;
        std::array<uint32_t, 4> outLayers;      // blocks whose tokens feed the head; any-view: global ones
        std::optional<uint32_t> anyViewStart;   // first block of the any-view half; none: a plain ViT
        uint32_t imageHeight;                   // a view's, a multiple of the patch size
        uint32_t imageWidth;
        RefViewStrategy refViewStrategy = RefViewStrategy::SaddleBalanced;
    };

    const uint32_t gridHeight;   // patch rows of a view
    const uint32_t gridWidth;    // patch columns

    vai::group::PatchEmbedding patchEmbed;   // [S, 3, H, W] -> [S, N, D]
    node::Expand classToken;                 // [1, D]       -> [S, 1, D], one for every view
    vai::node::Concat withClass;             //              -> [S, T, D], ahead of the patches
    node::InterpPosEmbed posEmbed;           //              -> [S, T, D], in place
    std::vector<TransformerBlock> blocks;

    // Any-view only: the camera token over the class token, ahead of block anyViewStart.
    std::optional<node::RefViewSelect> refViewSelect;       // [S, T, D] -> [S, 1], the token each view takes
    std::optional<vai::node::TokenEmbedding> cameraToken;   //           -> [S, 1, D]
    std::optional<vai::node::IndexCopy> cameraCopy;         // x[:, 0] = token; setIndex() names the row

    // One per outLayer.
    std::vector<vai::node::LayerNorm> outNorm;   // norm(x); the four share the checkpoint's one norm
    std::vector<vai::node::Concat> catLocal;     // [S, T, 2D] = [local, norm(x)], any-view only
    std::vector<vai::node::Slice> patchTokens;   // -> [S, N, featureDim], the class token dropped

    // The camera token of the last outLayer, [local, x] before any norm.
    std::optional<vai::node::Slice> cameraLocal;    // [S, 1, D]
    std::optional<vai::node::Slice> cameraGlobal;   // [S, 1, D]
    std::optional<vai::node::Concat> cameraCat;     // [S, 1, 2D]
    std::optional<vai::node::Reshape> cameraFlat;   // [S, 2D]

    VisionEncoder(Config config)
    : gridHeight(config.imageHeight / config.patchSize)
    , gridWidth(config.imageWidth / config.patchSize)
    , patchEmbed({ .patchSize = config.patchSize, .embedDim = config.base.embedDim })
    , classToken({ .sizes = { 1, -1 }, .constantInput = true })
    , withClass({ .axis = -2 })
    , posEmbed({ .prefixTokens = 1 })
    {
        const uint32_t D = config.base.embedDim;
        const uint32_t L = config.base.nBlocks;
        const uint32_t T = 1 + gridHeight * gridWidth;   // tokens of a view
        const bool anyView = config.anyViewStart.has_value();
        const uint32_t start = config.anyViewStart.value_or(L);
        const size_t taps = config.outLayers.size();
        VAI_ASSERT(gridHeight >= 1 && gridHeight * config.patchSize == config.imageHeight);
        VAI_ASSERT(gridWidth >= 1 && gridWidth * config.patchSize == config.imageWidth);
        VAI_ASSERT(!anyView || (start >= 2 && start < L));   // refViewSelect reads block start - 2
        VAI_ASSERT(config.base.ropeCfg.has_value() == anyView && (anyView || !config.base.withQkNorm));
        VAI_ASSERT(!anyView || config.base.ropeCfg->prefixTokens == 1);   // past the camera token

        blocks.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
        {
            const bool global = isGlobalBlock(config.anyViewStart, i);
            vai::TransformerConfig trf = config.base;
            if (i < start)   // ahead of the any-view half: no QK norm, no RoPE
            {
                trf.withQkNorm = false;
                trf.ropeCfg.reset();
            }
            else if (global && trf.ropeCfg)   // every patch at one position
                trf.ropeCfg->sharedGridPos = true;
            blocks.emplace_back(TransformerBlock::Config{
                .base = trf,
                .viewTokens = global ? T : 0,
            });
        }

        outNorm.reserve(taps);
        catLocal.reserve(taps);
        patchTokens.reserve(taps);
        for (size_t k = 0; k < taps; ++k)
        {
            // An any-view tap is a global block: the local tokens are the block's ahead of it.
            VAI_ASSERT(
                config.outLayers[k] < L && (!anyView || isGlobalBlock(config.anyViewStart, config.outLayers[k])));
            outNorm.emplace_back(vai::node::LayerNorm::Config{ .eps = finalNormEps });
            patchTokens.emplace_back(vai::node::Slice::Config{ .axis = 1, .start = 1, .count = T - 1 });
            if (anyView)
                catLocal.emplace_back(vai::node::Concat::Config{ .axis = -1 });
        }

        if (anyView)
        {
            refViewSelect.emplace(node::RefViewSelect::Config{ .strategy = config.refViewStrategy });
            cameraToken.emplace(vai::node::TokenEmbedding::Config{ .vocabSize = 2, .embedDim = D });
            cameraCopy.emplace(vai::node::IndexCopy::Config{ .axis = 1 });

            cameraLocal.emplace(vai::node::Slice::Config{ .axis = 1, .start = 0, .count = 1 });
            cameraGlobal.emplace(vai::node::Slice::Config{ .axis = 1, .start = 0, .count = 1 });
            cameraCat.emplace(vai::node::Concat::Config{ .axis = -1 });
            cameraFlat.emplace(std::vector<int64_t>{ -1, int64_t(2) * D });
        }

        // clang-format off
        patchEmbed - "like"/classToken - "in0"/withClass - posEmbed - blocks[0];
        patchEmbed                     - "in1"/withClass;
        for (uint32_t i = 1; i < L; ++i)
        {
            if (i == start)
                blocks[i - 1] - cameraCopy - blocks[i];
            else
                blocks[i - 1] - blocks[i];
        }

        if (anyView)
            blocks[start - 2] - refViewSelect - cameraToken - "in1"/cameraCopy;

        for (size_t k = 0; k < taps; ++k)
        {
            const uint32_t i = config.outLayers[k];
            if (anyView)
            {
                blocks[i - 1]          - "in0"/catLocal[k];
                blocks[i] - outNorm[k] - "in1"/catLocal[k] - patchTokens[k];
            }
            else
                blocks[i] - outNorm[k] - patchTokens[k];
        }

        if (anyView)
        {
            const uint32_t i = config.outLayers.back();
            blocks[i - 1] - cameraLocal  - "in0"/cameraCat;
            blocks[i]     - cameraGlobal - "in1"/cameraCat - cameraFlat;
        }
        // clang-format on

        defineSlot("in0", patchEmbed.slot("in0"));
        for (size_t k = 0; k < taps; ++k)
            defineSlot("feat" + std::to_string(k), patchTokens[k].slot("out0"));
        if (cameraFlat)
            defineSlot("camera", cameraFlat->slot("out0"));
        if (refViewSelect)
            defineSlot("refView", refViewSelect->slot("out0"));
    }

    // width: patch columns of a view, from which posEmbed and the any-view half's 2D RoPE
    // read each patch's row and column.
    void setGridWidth(uint32_t width)
    {
        posEmbed.setGridWidth(width);
        for (auto& block : blocks)
            block.mhAttn.setGridWidth(width);
    }

    // height: patch rows of a view. A global block takes it: its tokens are the views'
    // grids one after another.
    void setGridHeight(uint32_t height)
    {
        for (auto& block : blocks)
            if (block.toGlobal)
                block.mhAttn.setGridHeight(height);
    }

    // index [1]: the row of a view the camera token goes over.
    void setCameraRow(eva::Buffer buffer)
    {
        if (cameraCopy)
            cameraCopy->setIndex(buffer);
    }
};


}   // namespace model::experimental::da3::group

#endif   // EXPERIMENTAL_DA3_GROUPS_VISION_ENCODER_H
