#ifndef EXPERIMENTAL_GR00T17_GROUPS_ACTION_DIT_H
#define EXPERIMENTAL_GR00T17_GROUPS_ACTION_DIT_H

#include "vai/groups/feed-forward.h"
#include "vai/groups/multi-head-attention.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace model::experimental::gr00t17::group {


/////////////////////////////////////////////////////////////////////////////////////////
// KvProjection - a cross-attention block's keys and values from the context
// Input: in0 [N, contextDim]
// Output: K, V [numQHeads, N, headDim], the layout Attention reads
//
// The context is the backbone's, the same for every denoise step, so the
// projections run once per prefill and the steps read their outputs.
/////////////////////////////////////////////////////////////////////////////////////////
struct KvProjection : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::Linear projK, projV;      // [N, contextDim] -> [N, H * Dh]
    vai::node::Reshape splitK, splitV;   //                 -> [N, H, Dh]
    vai::node::Permute perK, perV;       //                 -> [H, N, Dh]

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t contextDim;
    };

    KvProjection(Config config)
    : projK({ .inDim = config.contextDim, .outDim = config.base.numQHeads * config.base.headDim })
    , projV({ .inDim = config.contextDim, .outDim = config.base.numQHeads * config.base.headDim })
    , splitK({ config.base.numQHeads, config.base.headDim }, 1)
    , splitV({ config.base.numQHeads, config.base.headDim }, 1)
    , perK({ 1, 0, 2 })
    , perV({ 1, 0, 2 })
    {
        // clang-format off
        input - projK - splitK - perK;
        input - projV - splitV - perV;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("K", perK.slot("out0"));
        defineSlot("V", perV.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// CrossAttention - queries from the tokens, keys and values projected beforehand
// Input: in0      [T, embedDim]
//        K, V     [numQHeads, N, headDim], from KvProjection
//        residual [T, embedDim]
// Output: out0 [T, embedDim] = projOut(attention) + residual
/////////////////////////////////////////////////////////////////////////////////////////
struct CrossAttention : public vai::NodeGroup
{
    vai::node::Linear projQ;       // [T, D] -> [T, H * Dh]
    vai::node::Reshape splitQ;     //        -> [T, H, Dh]
    vai::node::Permute perQ;       //        -> [H, T, Dh]
    vai::node::Attention attn;     //        -> [T, H, Dh]
    vai::node::Reshape mergeOut;   //        -> [T, H * Dh]
    vai::node::Linear projOut;     //        -> [T, D]

    struct Config
    {
        vai::TransformerConfig base;
    };

    CrossAttention(Config config)
    : projQ({ .inDim = config.base.embedDim, .outDim = config.base.numQHeads * config.base.headDim })
    , splitQ({ config.base.numQHeads, config.base.headDim }, 1)
    , perQ({ 1, 0, 2 })
    , attn({ .headDim = config.base.headDim, .numQHeads = config.base.numQHeads })
    , mergeOut({ int64_t(config.base.numQHeads) * config.base.headDim }, 2)
    , projOut({
          .inDim = config.base.numQHeads * config.base.headDim,
          .outDim = config.base.embedDim,
          .acceptResidual = true,
      })
    {
        // clang-format off
        projQ - splitQ - perQ - "Q"/attn - mergeOut - projOut;
        // clang-format on

        defineSlot("in0", projQ.slot("in0"));
        defineSlot("K", attn.slot("K"));
        defineSlot("V", attn.slot("V"));
        defineSlot("residual", projOut.slot("residual"));
        defineSlot("out0", projOut.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ActionDiTBlock - a pre-norm block whose first norm a condition modulates
// Input: in0  [T, embedDim]
//        cond [2, embedDim]   scale and shift, one row each, shared by every token
//        K, V [numQHeads, N, headDim], a cross-attention block's context
// Output: out0 the shape of in0
//
// out0 = h + ffn(norm3(h)),  h = in0 + attention(norm1(in0))
// norm1(x) = layerNorm(x) * scale + shift,  norm3 a LayerNorm with no shift
//
// attention is self-attention over the tokens, or with crossAttention cross-
// attention to K and V.
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionDiTBlock : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;
        bool crossAttention;
    };

    vai::node::Identity input;
    vai::node::Identity cond;
    std::array<vai::node::Slice, 2> condRows;   // [scale], [shift]
    vai::node::LayerNorm norm1;
    std::optional<vai::group::MultiHeadAttention<>> selfAttn;
    std::optional<CrossAttention> crossAttn;
    vai::node::LayerNorm norm3;
    vai::group::FeedForward ffn;

    ActionDiTBlock(Config config)
    : condRows{ { { { .start = 0 } },
                  { { .start = 1 } } }, }
    , norm1({ .eps = config.base.normEps, .coeffsAsInputs = true })
    , norm3({ .eps = config.base.normEps })
    , ffn({
          .inDim = config.base.embedDim,
          .hiddenDim = config.base.ffnHiddenDim,
          .outDim = config.base.embedDim,
          .actType = config.base.ffnActType,
          .acceptResidual = true,
      })
    {
        if (config.crossAttention)
            crossAttn.emplace(CrossAttention::Config{ .base = config.base });
        else
            selfAttn.emplace(vai::MultiHeadAttentionConfig{
                .embedDim = config.base.embedDim,
                .headDim = config.base.headDim,
                .numQHeads = config.base.numQHeads,
                .numKVHeads = config.base.numKVHeads,
                .acceptResidual = true,
            });

        // clang-format off
        cond - condRows[0] - "scale"/norm1;
        cond - condRows[1] - "shift"/norm1;

        input - norm1 -               selfAttn -               crossAttn - norm3 -               ffn;
        input -           "residual"/selfAttn -   "residual"/crossAttn -           "residual"/ffn;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("cond", cond.slot("in0"));
        if (crossAttn)
        {
            auto& cross = *crossAttn;
            defineSlot("K", cross.slot("K"));
            defineSlot("V", cross.slot("V"));
        }
        defineSlot("out0", ffn.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ActionDiT - GR00T's flow-matching DiT: ActionDiTBlock, self- and cross-attention
// in turn, then a modulated norm and the output projection
// Input: in0  [T, embedDim]
//        cond [2 * nBlocks + 2, embedDim]   each block's scale and shift, then scale
//             and shift of the final norm
//        K<j>, V<j> [numQHeads, N, headDim], cross-attention block j's context
// Output: out0 [T, outDim]
//
// The even blocks cross-attend, odd ones self-attend. Cross block j (block 2j)
// reads the text tokens when j is even and the image tokens when j is odd.
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionDiT : public vai::NodeGroup
{
    using Block = ActionDiTBlock;

    std::vector<Block> blocks;
    vai::node::LayerNorm finalNorm;
    vai::node::Linear projOut;

    vai::node::Identity cond;
    std::vector<vai::node::Slice> condSubTables;   // each block's [2], then the final norm's [scale], [shift]

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t outDim;
    };

    static constexpr bool crossAttends(uint32_t block) { return block % 2 == 0; }
    static constexpr bool readsImages(uint32_t crossBlock) { return crossBlock % 2 == 1; }

    ActionDiT(Config config)
    : finalNorm({ .eps = 1e-6f, .coeffsAsInputs = true })
    , projOut({ .inDim = config.base.embedDim, .outDim = config.outDim })
    {
        const uint32_t L = config.base.nBlocks;
        VAI_ASSERT(L >= 1);

        blocks.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
            blocks.emplace_back(Block::Config{ .base = config.base, .crossAttention = crossAttends(i) });

        // clang-format off
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - finalNorm - projOut;
        // clang-format on

        condSubTables.reserve(L + 2);
        for (uint32_t i = 0; i < L; ++i)
            condSubTables.emplace_back(vai::node::Slice::Config{ .start = 2 * int64_t(i), .count = 2 });
        condSubTables.emplace_back(vai::node::Slice::Config{ .start = 2 * int64_t(L) });
        condSubTables.emplace_back(vai::node::Slice::Config{ .start = 2 * int64_t(L) + 1 });

        // clang-format off
        for (uint32_t i = 0; i < L; ++i)
            cond - condSubTables[i] - "cond"/blocks[i];
        cond - condSubTables[L]     - "scale"/finalNorm;
        cond - condSubTables[L + 1] - "shift"/finalNorm;
        // clang-format on

        defineSlot("in0", blocks[0].slot("in0"));
        defineSlot("cond", cond.slot("in0"));
        for (uint32_t i = 0; i < L; ++i)
            if (crossAttends(i))
            {
                defineSlot("K" + std::to_string(i / 2), blocks[i].slot("K"));
                defineSlot("V" + std::to_string(i / 2), blocks[i].slot("V"));
            }
        defineSlot("out0", projOut.slot("out0"));
    }
};


}   // namespace model::experimental::gr00t17::group

#endif   // EXPERIMENTAL_GR00T17_GROUPS_ACTION_DIT_H
