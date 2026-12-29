#ifndef EXPERIMENTAL_QWEN3VL_GROUPS_TRANSFORMER_H
#define EXPERIMENTAL_QWEN3VL_GROUPS_TRANSFORMER_H

#include "vai/groups/transformer.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/rms-norm.h"
#include <string>
#include <vector>

namespace model::experimental::qwen3vl::group {

using TransformerBlock = vai::group::TransformerBlock<vai::TransformerType::Default, vai::QkvLayout::Fused>;


/////////////////////////////////////////////////////////////////////////////////////////
// Transformer - Qwen3-VL's decoder: the blocks, DeepStack and the closing norm
// Input: in0 [T, embedDim]
//        deep0.. [B * tokensPerImage, embedDim], one DeepStack tap each
//        deepIndex0.. [B * tokensPerImage], the image tokens' rows, in the order the taps hold them
//        positions [T, 3], each token's (t, h, w)
// Output: out0 [1, embedDim], the last row
//
// Block j's output takes tap j at the image tokens' rows before block j + 1 reads
// it. A forward without images leaves the taps unwired and the adds pass through.
//
// RoPE rotates by the positions the model writes per token rather than by the
// cache counter: an image's tokens share a row, so positions run behind it.
/////////////////////////////////////////////////////////////////////////////////////////
struct Transformer : public vai::NodeGroup
{
    std::vector<TransformerBlock> blocks;
    std::vector<vai::node::IndexCopy> deepAdds;
    vai::node::RmsNorm finalNorm;
    vai::node::Identity positions;   // hands positions to every block's attn and cacheMgr

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t kvCacheSize;
        vai::Dtype kvCacheDtype;
        uint32_t deepstackCount;
    };

    Transformer(Config config)
    : finalNorm({ .eps = config.base.normEps, .inPlace = true })
    {
        const vai::TransformerConfig& base = config.base;
        VAI_ASSERT(config.deepstackCount < base.nBlocks);

        blocks.reserve(base.nBlocks);
        for (uint32_t i = 0; i < base.nBlocks; ++i)
            blocks.emplace_back(TransformerBlock::Config{
                .base = base,
                .kvCacheSize = config.kvCacheSize,
                .kvCacheDtype = config.kvCacheDtype,
                .sliceLastRow = i == base.nBlocks - 1,
            });

        deepAdds.reserve(config.deepstackCount);
        for (uint32_t j = 0; j < config.deepstackCount; ++j)
            deepAdds.emplace_back(vai::node::IndexCopy::Config{ .accumulate = true });

        // clang-format off
        for (size_t i = 0; i < blocks.size(); ++i)
        {
            auto& mhAttn = blocks[i].mhAttn;
            positions - "positions"/mhAttn.attn;
            if (mhAttn.cacheMgr)
                positions - "positions"/ *mhAttn.cacheMgr;
            if (i < deepAdds.size())
                blocks[i] - deepAdds[i] - blocks[i + 1];
            else if (i + 1 < blocks.size())
                blocks[i] - blocks[i + 1];
        }
        blocks.back() - finalNorm;
        // clang-format on

        defineSlot("in0", blocks[0].slot("in0"));
        defineSlot("out0", finalNorm.slot("out0"));
        defineSlot("positions", positions.slot("in0"));
        for (size_t j = 0; j < deepAdds.size(); ++j)
        {
            defineSlot("deep" + std::to_string(j), deepAdds[j].slot("src"));
            defineSlot("deepIndex" + std::to_string(j), deepAdds[j].slot("index"));
        }
    }

    void setCausalMask(eva::Buffer buffer)
    {
        for (auto& block : blocks)
            block.mhAttn.attn.setCausalMask(buffer);
    }

    // Empties every block's cache. Call after sync(): the GPU may still be reading the counts.
    void resetCache()
    {
        for (auto& block : blocks)
            if (block.mhAttn.cacheMgr)
                *(uint32_t*)block.mhAttn.cacheMgr->endPos().map() = 0;
    }
};

}   // namespace model::experimental::qwen3vl::group

#endif   // EXPERIMENTAL_QWEN3VL_GROUPS_TRANSFORMER_H
