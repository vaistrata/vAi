#ifndef EXPERIMENTAL_GR00T17_GROUPS_VL_SELF_ATTENTION_H
#define EXPERIMENTAL_GR00T17_GROUPS_VL_SELF_ATTENTION_H

#include "vai/groups/transformer.h"
#include "vai/nodes/layer-norm.h"
#include <vector>

namespace model::experimental::gr00t17::group {

using VlBlock = vai::group::TransformerBlock<vai::TransformerType::Classic, vai::QkvLayout::Separate>;


/////////////////////////////////////////////////////////////////////////////////////////
// VlSelfAttention - the action head's pass over the backbone's tokens: a LayerNorm,
// then pre-LayerNorm blocks with no closing norm
// Input: in0 [T, embedDim]
// Output: out0 the shape of in0
//
// The blocks carry no position encoding and no mask, so they treat the tokens as
// a set: reordering the rows of in0 reorders the rows of out0 alike.
/////////////////////////////////////////////////////////////////////////////////////////
struct VlSelfAttention : public vai::NodeGroup
{
    vai::node::LayerNorm norm;
    std::vector<VlBlock> blocks;

    struct Config
    {
        vai::TransformerConfig base;
    };

    VlSelfAttention(Config config)
    : norm({ .eps = config.base.normEps })
    {
        VAI_ASSERT(config.base.nBlocks >= 1);

        blocks.reserve(config.base.nBlocks);
        for (uint32_t i = 0; i < config.base.nBlocks; ++i)
            blocks.emplace_back(VlBlock::Config{ .base = config.base });

        // clang-format off
        norm - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        // clang-format on

        defineSlot("in0", norm.slot("in0"));
        defineSlot("out0", blocks.back().slot("out0"));
    }
};

}   // namespace model::experimental::gr00t17::group

#endif   // EXPERIMENTAL_GR00T17_GROUPS_VL_SELF_ATTENTION_H
