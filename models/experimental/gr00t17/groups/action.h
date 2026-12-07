#ifndef EXPERIMENTAL_GR00T17_GROUPS_ACTION_H
#define EXPERIMENTAL_GR00T17_GROUPS_ACTION_H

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
// ActionEncoder - the noisy action chunk to DiT tokens, its timestep and positions added
// Input: in0      [T, actionDim]
//        timeBias [1, embedDim]   W2's timestep half applied to this step's sinusoid, and W2's bias
// Output: out0 [T, embedDim]
//
// out0 = W3 swish(W2 [W1 in0 ; tau]) + positions
//
// tau is one sinusoid per denoise step, so W2's half that reads it is a row the
// host computes once per step, added before the activation. No activation sits
// between W1 and W2's action half, so w12 is their product, one Linear. The learned
// position rows don't change with the step, so w3's bias is [T, embedDim]: W3's
// bias added to each of them.
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionEncoder : public vai::NodeGroup
{
    vai::node::Linear w12;   // [T, actionDim] -> [T, D], swish(... + timeBias)
    vai::node::Linear w3;    //                -> [T, D], + positions

    struct Config
    {
        uint32_t actionDim;
        uint32_t embedDim;
    };

    ActionEncoder(Config config)
    : w12({
          .inDim = config.actionDim,
          .outDim = config.embedDim,
          .acceptResidual = true,
          .residualOrder = vai::ResidualOrder::BeforeActivation,
          .actType = vai::ActType::Silu,
      })
    , w3({ .inDim = config.embedDim, .outDim = config.embedDim })
    {
        // clang-format off
        w12 - w3;
        // clang-format on

        defineSlot("in0", w12.slot("in0"));
        defineSlot("timeBias", w12.slot("residual"));
        defineSlot("out0", w3.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// KvProjection -the keys and values of every cross-attention block reading one context
// Input: in0 [N, contextDim]
// Output: out0 [2 * blocks * H, N, Dh], head-major: block m's H K heads, then its H V heads
//
// The context is the backbone's, the same for every denoise step, so the
// projection runs once per prefill and the steps read its output. The blocks
// share the context, so their weights stack into one, [K0 V0 K1 V1 ...], and one
// Permute lays every head out as Attention reads it. Block m's K and V are then
// the head ranges from kHead(m) and vHead(m), which a Slice takes without a copy.
/////////////////////////////////////////////////////////////////////////////////////////
struct KvProjection : public vai::NodeGroup
{
    vai::node::Linear proj;          // [N, contextDim] -> [N, 2 * blocks * H * Dh]
    vai::node::Reshape splitHeads;   //                 -> [N, 2 * blocks * H, Dh]
    vai::node::Permute perKV;        //                 -> [2 * blocks * H, N, Dh]

    struct Config
    {
        vai::TransformerConfig base;   // the DiT's
        uint32_t contextDim;
        uint32_t blocks;   // cross-attention blocks reading this context
    };

    const uint32_t H;   // heads of one block's K, and of its V

    KvProjection(Config config)
    : proj({ .inDim = config.contextDim, .outDim = 2 * config.blocks * config.base.numQHeads * config.base.headDim })
    , splitHeads({ 2 * config.blocks * config.base.numQHeads, config.base.headDim }, 1)
    , perKV({ 1, 0, 2 })
    , H(config.base.numQHeads)
    {
        // clang-format off
        proj - splitHeads - perKV;
        // clang-format on

        defineSlot("in0", proj.slot("in0"));
        defineSlot("out0", perKV.slot("out0"));
    }

    uint32_t kHead(uint32_t m) const { return 2 * m * H; }
    uint32_t vHead(uint32_t m) const { return (2 * m + 1) * H; }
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
    , attn({ .headDim = config.base.headDim, .numQHeads = config.base.numQHeads })
    , mergeOut({ int64_t(config.base.numQHeads) * config.base.headDim }, 2)
    , projOut({
          .inDim = config.base.numQHeads * config.base.headDim,
          .outDim = config.base.embedDim,
          .acceptResidual = true,
      })
    {
        // clang-format off
        projQ - splitQ - "Q"/attn - mergeOut - projOut;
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
// Input: in0  [1 + actionChunk, embedDim]   the state token, then the action tokens
//        cond [2 * nBlocks + 2, embedDim]   each block's scale and shift, then scale
//             and shift of the final norm
//        K<j>, V<j> [numQHeads, N, headDim], cross-attention block j's context
// Output: out0 [actionChunk, outDim], the action tokens' rows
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
    vai::node::Slice actionRows;   // the state token leads; a view, no copy

    vai::node::Identity cond;
    std::vector<vai::node::Slice> condSubTables;   // each block's [2], then the final norm's [scale], [shift]

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t outDim;
        uint32_t actionChunk;
    };

    static constexpr bool crossAttends(uint32_t block) { return block % 2 == 0; }

    ActionDiT(Config config)
    : finalNorm({ .eps = 1e-6f, .coeffsAsInputs = true, .inPlace = true })
    , projOut({ .inDim = config.base.embedDim, .outDim = config.outDim })
    , actionRows({ .start = 1, .count = config.actionChunk })
    {
        const uint32_t L = config.base.nBlocks;
        VAI_ASSERT(L >= 1);

        blocks.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
            blocks.emplace_back(Block::Config{ .base = config.base, .crossAttention = crossAttends(i) });

        // clang-format off
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - finalNorm - projOut - actionRows;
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
        defineSlot("out0", actionRows.slot("out0"));
    }
};


}   // namespace model::experimental::gr00t17::group

#endif   // EXPERIMENTAL_GR00T17_GROUPS_ACTION_H
