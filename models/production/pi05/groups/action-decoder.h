#ifndef PRODUCTION_PI05_GROUPS_ACTION_DECODER_H
#define PRODUCTION_PI05_GROUPS_ACTION_DECODER_H

#include "vai/groups/transformer.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/slice.h"
#include <array>
#include <vector>

namespace model::production::pi05::group {


/////////////////////////////////////////////////////////////////////////////////////////
// ActionTransformerBlock - Gemma's block, its norms and residuals set by a condition
// Input: in0  [Tq, embedDim]
//        cond [6, embedDim]   scale1 shift1 g1 scale2 shift2 g2, one row each, shared by every token
// Output: out0 the shape of in0
//
// out0 = h + g2 * ffn(norm2(h)),  h = in0 + g1 * mhAttn(norm1(in0))
// norm(x) = rms(x) * scale + shift
//
// scale, shift and g come from the flow-matching timestep rather than the checkpoint,
// so the norms read them as inputs. Each gated residual is the output projection's
// (Linear::Config::gatedResidual: g * branch + x), and the attention's projection also
// writes norm2(h) (Linear::normalizeOutput), which norm2 passes through. The FFN's
// projection writes the next block's norm1 the same way (ActionDecoder).
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionTransformerBlock : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;
        uint32_t kvCacheSize;
        vai::Dtype kvCacheDtype;
    };

    vai::node::Identity input;
    vai::node::Identity cond;
    std::array<vai::node::Slice, 6> condRows;   // [scale1], [shift1], [g1], [scale2], [shift2], [g2]
    vai::node::RmsNorm norm1;
    vai::group::MultiHeadAttention<vai::QkvLayout::Fused> mhAttn;   // Q, K and V in one projection
    vai::node::RmsNorm norm2;
    vai::group::GatedFeedForward ffn;

    ActionTransformerBlock(Config config)
    : condRows{ { { { .start = 0 } },
                  { { .start = 1 } },
                  { { .start = 2 } },
                  { { .start = 3 } },
                  { { .start = 4 } },
                  { { .start = 5 } } }, }
    , norm1({ .eps = config.base.normEps, .coeffsAsInputs = true })
    , mhAttn({
          .embedDim = config.base.embedDim,
          .headDim = config.base.headDim,
          .numQHeads = config.base.numQHeads,
          .numKVHeads = config.base.numKVHeads,
          .kvCacheSize = config.kvCacheSize,
          .kvCacheDtype = config.kvCacheDtype,
          .qkNormEps = config.base.withQkNorm ? config.base.normEps : 0.0f,
          .ropeCfg = config.base.ropeCfg,
          .acceptResidual = true,
          .gatedResidual = true,
          .fuseRope = config.base.attnFuseRope,
      })
    , norm2({ .eps = config.base.normEps, .coeffsAsInputs = true })
    , ffn({
          .inDim = config.base.embedDim,
          .hiddenDim = config.base.ffnHiddenDim,
          .outDim = config.base.embedDim,
          .actType = config.base.ffnActType,
          .acceptResidual = true,
          .fuseGlu = config.base.ffnFuseGlu,
          .gatedResidual = true,
      })
    {
        mhAttn.projOut.normalizeOutput(norm2);

        // clang-format off
        cond - condRows[0] - "scale"/norm1;
        cond - condRows[1] - "shift"/norm1;
        cond - condRows[2] - "residualGate"/mhAttn;
        cond - condRows[3] - "scale"/norm2;
        cond - condRows[4] - "shift"/norm2;
        cond - condRows[5] - "residualGate"/ffn;
        condRows[3] - "normScale"/mhAttn.projOut;
        condRows[4] - "normShift"/mhAttn.projOut;

        input - norm1 -    mhAttn - norm2 - ffn;
        input - "residual"/mhAttn - "residual"/ffn;
        mhAttn.projOut/"normalized" - "normalized"/norm2;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("cond", cond.slot("in0"));
        defineSlot("out0", ffn.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ActionDecoder - pi0.5's action expert: a stack of ActionTransformerBlock and
// the conditioned norm that closes it
// Input:  in0  [T, embedDim]
//         cond [6 * nBlocks + 2, embedDim]   each block's six rows in order, then
//              scale and shift of the final norm
// Output: out0 the shape of in0
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionDecoder : public vai::NodeGroup
{
    using Block = ActionTransformerBlock;

    std::vector<Block> blocks;
    vai::node::RmsNorm finalNorm;

    vai::node::Identity cond;
    std::vector<vai::node::Slice> condSubTables;   // each block's [6], then the final norm's [scale], [shift]

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t kvCacheSize;
        vai::Dtype kvCacheDtype;
    };

    ActionDecoder(Config config)
    : finalNorm({ .eps = config.base.normEps, .coeffsAsInputs = true })
    {
        const uint32_t L = config.base.nBlocks;
        VAI_ASSERT(L >= 1);

        blocks.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
            blocks.emplace_back(Block::Config{
                .base = config.base,
                .kvCacheSize = config.kvCacheSize,
                .kvCacheDtype = config.kvCacheDtype,
            });

        // clang-format off
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - finalNorm;
        // clang-format on

        condSubTables.reserve(L + 2);
        for (uint32_t i = 0; i < L; ++i)
            condSubTables.emplace_back(vai::node::Slice::Config{ .start = 6 * i, .count = 6 });
        condSubTables.emplace_back(vai::node::Slice::Config{ .start = 6 * L });
        condSubTables.emplace_back(vai::node::Slice::Config{ .start = 6 * L + 1 });

        // clang-format off
        for (uint32_t i = 0; i < L; ++i)
            cond - condSubTables[i] - "cond"/blocks[i];
        cond - condSubTables[L]     - "scale"/finalNorm;
        cond - condSubTables[L + 1] - "shift"/finalNorm;

        // Each FFN's output projection also writes the next block's norm1 (the last one finalNorm) of its
        // output, from the same condition rows.
        for (uint32_t i = 1; i < L; ++i)
        {
            auto& out = blocks[i - 1].ffn.out;
            out.normalizeOutput(blocks[i].norm1);
            blocks[i].condRows[0] - "normScale"/out;
            blocks[i].condRows[1] - "normShift"/out;
            out/"normalized" - "normalized"/blocks[i].norm1;
        }
        auto& last = blocks.back().ffn.out;
        last.normalizeOutput(finalNorm);
        condSubTables[L]     - "normScale"/last;
        condSubTables[L + 1] - "normShift"/last;
        last/"normalized" - "normalized"/finalNorm;
        // clang-format on

        defineSlot("in0", blocks[0].slot("in0"));
        defineSlot("cond", cond.slot("in0"));
        defineSlot("out0", finalNorm.slot("out0"));
    }

    void setKvCacheCounter(eva::Buffer buffer)
    {
        for (auto& block : blocks)
            block.mhAttn.setKvCacheCounter(buffer);
    }
};


}   // namespace model::production::pi05::group

#endif   // PRODUCTION_PI05_GROUPS_ACTION_DECODER_H
