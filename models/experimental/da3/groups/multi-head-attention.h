#ifndef EXPERIMENTAL_DA3_GROUPS_MULTI_HEAD_ATTENTION_H
#define EXPERIMENTAL_DA3_GROUPS_MULTI_HEAD_ATTENTION_H

#include "vai/groups/transformer.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/cache-manager.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <cstdint>
#include <optional>

namespace model::experimental::da3::group {


/////////////////////////////////////////////////////////////////////////////////////////
// MultiHeadAttention - DINOv2's attention, the any-view half's QK norm and 2D RoPE as options
// Input: in0 [..., T, embedDim];
//        residual of the same shape
// Output: out0 the shape of in0
//
// One projection over Q, K and V, sliced by head, as vai::group::MultiHeadAttention<Fused>
// has it, and RoPE as it sits there: cacheMgr turns K and attn Q. qkNorm puts a LayerNorm
// on each head's Q and K ahead of it. The sequences ahead of T attend apart.
/////////////////////////////////////////////////////////////////////////////////////////
struct MultiHeadAttention : public vai::NodeGroup
{
    static constexpr float qkNormEps = 1e-5f;   // the QK norm keeps PyTorch's default, not base.normEps

    struct Config
    {
        vai::TransformerConfig base;              // the block's: the widths
        bool qkNorm = false;                      // LayerNorm on Q and K, per head
        std::optional<vai::RopeConfig> ropeCfg;   // absent: no position encoding
    };

    uint32_t D;    // embedding dimension
    uint32_t Dh;   // head dimension
    uint32_t H;    // number of heads

    vai::node::Linear projQKV;                 // [..., T, D] -> [..., T, 3D]
    vai::node::Reshape splitHeads;             //             -> [..., T, 3H, Dh]
    vai::node::Permute perQKV;                 //             -> [..., 3H, T, Dh]
    vai::node::Slice sliceQ, sliceK, sliceV;   //             -> [..., H, T, Dh] each
    std::optional<vai::node::LayerNorm> normQ, normK;
    std::optional<vai::node::CacheManager> cacheMgr;
    vai::node::Attention attn;     //             -> [..., T, H, Dh]
    vai::node::Reshape mergeOut;   //             -> [..., T, D]
    vai::node::Linear projOut;     // [..., T, D] -> [..., T, D], + residual

    MultiHeadAttention(Config config)
    : D(config.base.embedDim)
    , Dh(config.base.headDim)
    , H(config.base.numQHeads)
    , projQKV({ .inDim = D, .outDim = 3 * D })
    , splitHeads({ int64_t(3) * H, Dh }, 1)
    , perQKV({ 1, 0, 2 })
    , sliceQ({ .axis = -3, .start = 0, .count = H })
    , sliceK({ .axis = -3, .start = H, .count = H })
    , sliceV({ .axis = -3, .start = int64_t(2) * H, .count = H })
    , attn({ .headDim = Dh, .numQHeads = H, .ropeCfg = config.ropeCfg })
    , mergeOut({ int64_t(H) * Dh }, 2)
    , projOut({ .inDim = D, .outDim = D, .acceptResidual = true })
    {
        // Built in place: a node's slots point back at it, so it cannot be moved in.
        if (config.qkNorm)
        {
            normQ.emplace(vai::node::LayerNorm::Config{ .eps = qkNormEps });
            normK.emplace(vai::node::LayerNorm::Config{ .eps = qkNormEps });
        }

        if (config.ropeCfg)
            cacheMgr.emplace(vai::node::CacheManager::Config{
                .headDim = Dh,
                .numKVHeads = H,
                .ropeCfg = config.ropeCfg,
            });

        // clang-format off
        projQKV - splitHeads - perQKV - sliceQ - normQ                         - "Q"/attn;
                               perQKV - sliceK - normK - "K"/cacheMgr/"outK" - "K"/attn;
                               perQKV - sliceV         - "V"/cacheMgr/"outV" - "V"/attn - mergeOut - projOut;
        // clang-format on

        defineSlot("in0", projQKV.slot("in0"));
        defineSlot("residual", projOut.slot("residual"));
        defineSlot("out0", projOut.slot("out0"));
    }

    // See vai::group::MultiHeadAttention<Separate>::setGridWidth.
    void setGridWidth(uint32_t width)
    {
        attn.setGridWidth(width);
        if (cacheMgr)
            cacheMgr->setGridWidth(width);
    }

    // See vai::group::MultiHeadAttention<Separate>::setGridHeight.
    void setGridHeight(uint32_t height)
    {
        attn.setGridHeight(height);
        if (cacheMgr)
            cacheMgr->setGridHeight(height);
    }
};


}   // namespace model::experimental::da3::group

#endif   // EXPERIMENTAL_DA3_GROUPS_MULTI_HEAD_ATTENTION_H
