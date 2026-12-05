#ifndef EXPERIMENTAL_DA3_GROUPS_TRANSFORMER_H
#define EXPERIMENTAL_DA3_GROUPS_TRANSFORMER_H

#include "multi-head-attention.h"
#include "vai/groups/feed-forward.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/reshape.h"
#include <cstdint>
#include <optional>
#include <vector>

namespace model::experimental::da3::group {


/////////////////////////////////////////////////////////////////////////////////////////
// TransformerBlock - DINOv2 block; a global one attends across the views
// Input: in0 [..., T, embedDim]
// Output: out0 the shape of in0
//
// out0 = ffn(norm2(h)) + h,  h = mhAttn(norm1(in0)) + in0
//
// base.withQkNorm and base.ropeCfg give the QK norm and the 2D RoPE (the any-view half's).
// The sequences ahead of T attend apart; with viewTokens the block is global: they attend
// as one sequence.
/////////////////////////////////////////////////////////////////////////////////////////
struct TransformerBlock : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;
        uint32_t viewTokens = 0;   // T of a view; nonzero: a global block
    };

    std::optional<vai::node::Reshape> toGlobal;   // global: [S, T, D] -> [1, S * T, D]
    vai::node::Identity input;
    vai::node::LayerNorm norm1;
    MultiHeadAttention mhAttn;   // [..., T, D] -> [..., T, D], + in0
    vai::node::LayerNorm norm2;
    vai::group::FeedForward ffn;                 //             -> [..., T, D], + h
    std::optional<vai::node::Reshape> toLocal;   // global: -> [S, T, D]

    TransformerBlock(Config config)
    : norm1({ .eps = config.base.normEps })
    , mhAttn({
          .base = config.base,
          .qkNorm = config.base.withQkNorm,
          .ropeCfg = config.base.ropeCfg,
      })
    , norm2({ .eps = config.base.normEps })
    , ffn({
          .inDim = config.base.embedDim,
          .hiddenDim = config.base.ffnHiddenDim,
          .outDim = config.base.embedDim,
          .actType = config.base.ffnActType,
          .acceptResidual = true,
      })
    {
        if (config.viewTokens > 0)
        {
            toGlobal.emplace(std::vector<int64_t>{ 1, -1, config.base.embedDim });
            toLocal.emplace(std::vector<int64_t>{ -1, config.viewTokens, config.base.embedDim });
        }

        // clang-format off
        toGlobal - input;
        input - norm1 -    mhAttn - norm2 -    ffn - toLocal;
        input - "residual"/mhAttn -     "residual"/ffn;
        // clang-format on

        defineSlot("in0", toGlobal ? toGlobal->slot("in0") : input.slot("in0"));
        defineSlot("out0", toLocal ? toLocal->slot("out0") : ffn.slot("out0"));
    }
};


}   // namespace model::experimental::da3::group

#endif   // EXPERIMENTAL_DA3_GROUPS_TRANSFORMER_H
