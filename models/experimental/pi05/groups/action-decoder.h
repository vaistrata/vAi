#ifndef EXPERIMENTAL_PI05_GROUPS_ACTION_DECODER_H
#define EXPERIMENTAL_PI05_GROUPS_ACTION_DECODER_H

#include "models/production/pi05/groups/action-decoder.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/ele-affine.h"
#include <array>
#include <vector>

namespace model::experimental::pi05::group {


// The action expert uses one projection for all query, key and value heads.
struct ActionTransformerBlock : public vai::NodeGroup
{
    using Config = production::pi05::group::ActionDecoder::Config;

    vai::node::Identity input;
    vai::node::Identity cond;
    std::array<vai::node::Slice, 6> condRows;   // [scale1], [shift1], [g1], [scale2], [shift2], [g2]
    vai::node::RmsNorm norm1;
    vai::group::MultiHeadAttention<vai::QkvLayout::Fused> mhAttn;
    vai::node::EleAffine fma1;
    vai::node::RmsNorm norm2;
    vai::group::GatedFeedForward ffn;
    vai::node::EleAffine fma2;

    ActionTransformerBlock(Config config)
    : condRows{ { { { .start = 0 } },
                  { { .start = 1 } },
                  { { .start = 2 } },
                  { { .start = 3 } },
                  { { .start = 4 } },
                  { { .start = 5 } } }, }
    , norm1({ .eps = config.base.normEps })
    , mhAttn({
          .embedDim = config.base.embedDim,
          .headDim = config.base.headDim,
          .numQHeads = config.base.numQHeads,
          .numKVHeads = config.base.numKVHeads,
          .kvCacheSize = config.kvCacheSize,
          .kvCacheDtype = config.kvCacheDtype,
          .qkNormEps = config.base.withQkNorm ? config.base.normEps : 0.0f,
          .ropeCfg = config.base.ropeCfg,
      })
    , norm2({ .eps = config.base.normEps })
    , ffn({
          .inDim = config.base.embedDim,
          .hiddenDim = config.base.ffnHiddenDim,
          .outDim = config.base.embedDim,
          .actType = config.base.ffnActType,
          .fuseGlu = config.base.ffnFuseGlu,
      })
    {
        // clang-format off
        cond - condRows[0] - "scale"/norm1;
        cond - condRows[1] - "shift"/norm1;
        cond - condRows[2] - "scale"/fma1;
        cond - condRows[3] - "scale"/norm2;
        cond - condRows[4] - "shift"/norm2;
        cond - condRows[5] - "scale"/fma2;

        input - norm1 - mhAttn - "in0"/fma1 - norm2 - ffn - "in0"/fma2;
        input -                "shift"/fma1 -             "shift"/fma2;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("cond", cond.slot("in0"));
        defineSlot("out0", fma2.slot("out0"));
    }
};


struct ActionDecoder : public vai::NodeGroup
{
    using Block = ActionTransformerBlock;
    using Config = Block::Config;

    std::vector<Block> blocks;
    vai::node::RmsNorm finalNorm;

    vai::node::Identity cond;
    std::vector<vai::node::Slice> condSubTables;   // each block's [6], then the final norm's [scale], [shift]

    ActionDecoder(Config config)
    : finalNorm({ .eps = config.base.normEps })
    {
        const uint32_t L = config.base.nBlocks;
        VAI_ASSERT(L >= 1);

        blocks.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
            blocks.emplace_back(config);

        // clang-format off
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - finalNorm;
        // clang-format on

        condSubTables.reserve(L + 2);
        for (uint32_t i = 0; i < L; ++i)
            condSubTables.emplace_back(vai::node::Slice::Config{ .start = 6ll * i, .count = 6 });
        condSubTables.emplace_back(vai::node::Slice::Config{ .start = 6ll * L });
        condSubTables.emplace_back(vai::node::Slice::Config{ .start = 6ll * L + 1 });

        // clang-format off
        for (uint32_t i = 0; i < L; ++i)
            cond - condSubTables[i] - "cond"/blocks[i];
        cond - condSubTables[L]     - "scale"/finalNorm;
        cond - condSubTables[L + 1] - "shift"/finalNorm;
        // clang-format on

        defineSlot("in0", blocks[0].slot("in0"));
        defineSlot("cond", cond.slot("in0"));
        defineSlot("out0", finalNorm.slot("out0"));
    }
};


}   // namespace model::experimental::pi05::group

#endif   // EXPERIMENTAL_PI05_GROUPS_ACTION_DECODER_H
