#ifndef PRODUCTION_GR00T17_GROUPS_LANGUAGE_H
#define PRODUCTION_GR00T17_GROUPS_LANGUAGE_H

#include "vai/groups/transformer.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/rms-norm.h"
#include <string>
#include <vector>

namespace model::production::gr00t17::group {

// The loader stacks q_proj, k_proj and v_proj into one weight, hence the Fused layout.
using TransformerBlock = vai::group::TransformerBlock<vai::TransformerType::Default, vai::QkvLayout::Fused>;


/////////////////////////////////////////////////////////////////////////////////////////
// LanguageEncoder - the backbone's Qwen3 decoder cut at its last kept block: the blocks and DeepStack
// Input: in0 [T, embedDim]
//        deep0.. [B * tokensPerImage, embedDim], one DeepStack tap each
// Output: out0 [T, embedDim], every row, the last block's output
//
// Block j's output takes tap j at the image tokens' rows before block j + 1 reads
// it. The policy reads every token's state once, so no block keeps a KV cache.
// The model's final RMSNorm stays out: the action head reads the last kept
// block's output, which is what hidden_states[-1] holds under the Transformers
// release GR00T N1.7 was trained with.
//
// RoPE rotates by the positions the model writes per token: an image's tokens
// share a row, so positions run behind the token index.
/////////////////////////////////////////////////////////////////////////////////////////
struct LanguageEncoder : public vai::NodeGroup
{
    std::vector<TransformerBlock> blocks;
    std::vector<vai::node::IndexCopy> deepAdds;

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t deepstackCount;
    };

    LanguageEncoder(Config config)
    {
        const vai::TransformerConfig& base = config.base;
        VAI_ASSERT(config.deepstackCount < base.nBlocks);

        blocks.reserve(base.nBlocks);
        for (uint32_t i = 0; i < base.nBlocks; ++i)
            blocks.emplace_back(TransformerBlock::Config{ .base = base });

        deepAdds.reserve(config.deepstackCount);
        for (uint32_t j = 0; j < config.deepstackCount; ++j)
            deepAdds.emplace_back(vai::node::IndexCopy::Config{ .accumulate = true });

        // clang-format off
        for (size_t i = 1; i < blocks.size(); ++i)
        {
            if (i - 1 < deepAdds.size())
                blocks[i - 1] - deepAdds[i - 1] - blocks[i];
            else
                blocks[i - 1] - blocks[i];
        }
        // clang-format on

        defineSlot("in0", blocks[0].slot("in0"));
        defineSlot("out0", blocks.back().slot("out0"));
        for (size_t j = 0; j < deepAdds.size(); ++j)
            defineSlot("deep" + std::to_string(j), deepAdds[j].slot("src"));
    }

    void setCausalMask(eva::Buffer buffer)
    {
        for (auto& block : blocks)
            block.mhAttn.attn.setCausalMask(buffer);
    }

    // positions [T, 3]: each token's (t, h, w).
    void setPositions(const vai::Tensor& positions)
    {
        for (auto& block : blocks)
            block.mhAttn.setPositions(positions);
    }

    // index [B * tokensPerImage]: the image tokens' rows, in the order the taps hold them.
    void setImageIndex(const vai::Tensor& index)
    {
        for (auto& add : deepAdds)
            add.setIndex(index);
    }
};

}   // namespace model::production::gr00t17::group

#endif   // PRODUCTION_GR00T17_GROUPS_LANGUAGE_H
