#ifndef EXPERIMENTAL_DA3_GROUPS_MULTI_HEAD_ATTENTION_H
#define EXPERIMENTAL_DA3_GROUPS_MULTI_HEAD_ATTENTION_H

#include "../nodes/rope-2d.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <cstdint>
#include <optional>

namespace model::experimental::da3::group {


/////////////////////////////////////////////////////////////////////////////////////////
// MultiHeadAttention - DINOv2's attention, the any-view half's QK norm and 2D RoPE as options
// Input: in0 [..., T, embedDim];
//        optional shift of the same shape, optional scale [embedDim] (projOut's)
// Output: out0 the shape of in0
//
// One projection over Q, K and V, a token row holding Q's heads, then K's, then V's, as
// vai::group::MultiHeadAttention<Fused> has it: attn reads each where it sits. qkNorm puts
// a LayerNorm on each head's Q and K, one weight for Q's heads and one for K's, and rope
// turns them by the original's 2D RoPE (Rope2D) ahead of attn. Either slices the three out
// of the row: the LayerNorm normalizes every row it gets, and attn reads K and V alike.
// The sequences ahead of T attend apart.
/////////////////////////////////////////////////////////////////////////////////////////
struct MultiHeadAttention : public vai::NodeGroup
{
    static constexpr float qkNormEps = 1e-5f;   // the QK norm keeps PyTorch's default, not base.normEps

    struct Config
    {
        vai::TransformerConfig base;                // the block's: the widths
        bool qkNorm = false;                        // LayerNorm on Q and K, per head
        std::optional<node::Rope2D::Config> rope;   // absent: no position encoding
    };

    uint32_t D;    // embedding dimension
    uint32_t Dh;   // head dimension
    uint32_t H;    // number of heads

    vai::node::Linear projQKV;                                // [..., T, D] -> [..., T, 3D]
    vai::node::Reshape splitHeads;                            //             -> [..., T, 3H, Dh]
    std::optional<vai::node::Slice> sliceQ, sliceK, sliceV;   // with qkNorm or rope: -> [..., T, H, Dh] each
    std::optional<vai::node::LayerNorm> normQ, normK;         // in place
    std::optional<node::Rope2D> ropeQ, ropeK;
    vai::node::Attention attn;     //             -> [..., T, H, Dh]
    vai::node::Reshape mergeOut;   //             -> [..., T, D]
    vai::node::Linear projOut;     // [..., T, D] -> [..., T, D]

    MultiHeadAttention(Config config)
    : D(config.base.embedDim)
    , Dh(config.base.headDim)
    , H(config.base.numQHeads)
    , projQKV({ .inDim = D, .outDim = 3 * D })
    , splitHeads({ int64_t(3) * H, Dh }, 1)
    , attn({
          .headDim = Dh,
          .numQHeads = H,
          .kvHeadFirst = false,
          .kHeadOffset = slicesQkv(config) ? 0u : H,
          .vHeadOffset = slicesQkv(config) ? 0u : 2 * H,
      })
    , mergeOut({ int64_t(H) * Dh }, 2)
    , projOut({ .inDim = D, .outDim = D })
    {
        // Built in place: a node's slots point back at it, so it cannot be moved in.
        if (slicesQkv(config))
        {
            sliceQ.emplace(vai::node::Slice::Config{ .axis = -2, .start = 0, .count = H });
            sliceK.emplace(vai::node::Slice::Config{ .axis = -2, .start = H, .count = H });
            sliceV.emplace(vai::node::Slice::Config{ .axis = -2, .start = int64_t(2) * H, .count = H });
        }

        // Nothing else reads the slices, so the norms turn them in place.
        if (config.qkNorm)
        {
            normQ.emplace(vai::node::LayerNorm::Config{ .eps = qkNormEps, .inPlace = true });
            normK.emplace(vai::node::LayerNorm::Config{ .eps = qkNormEps, .inPlace = true });
        }

        if (config.rope)
        {
            node::Rope2D::Config rope = *config.rope;
            rope.tokenMajor = true;   // Q and K as the projection leaves them
            ropeQ.emplace(rope);
            ropeK.emplace(rope);
        }

        // clang-format off
        projQKV - splitHeads - sliceQ - normQ - ropeQ - "Q"/attn;
                  splitHeads - sliceK - normK - ropeK - "K"/attn;
                  splitHeads - sliceV                 - "V"/attn - mergeOut - projOut;
        // clang-format on

        defineSlot("in0", projQKV.slot("in0"));

        defineSlot("shift", projOut.slot("shift"));
        defineSlot("scale", projOut.slot("scale"));

        defineSlot("out0", projOut.slot("out0"));
    }

    // See Rope2D::setGridWidth.
    void setGridWidth(uint32_t width)
    {
        if (ropeQ && ropeK)
        {
            ropeQ->setGridWidth(width);
            ropeK->setGridWidth(width);
        }
    }

    // See Rope2D::setGridHeight.
    void setGridHeight(uint32_t height)
    {
        if (ropeQ && ropeK)
        {
            ropeQ->setGridHeight(height);
            ropeK->setGridHeight(height);
        }
    }

private:
    // The QK norm and the RoPE take Q and K out of the token row, and V with them.
    static bool slicesQkv(const Config& config) { return config.qkNorm || config.rope.has_value(); }
};


}   // namespace model::experimental::da3::group

#endif   // EXPERIMENTAL_DA3_GROUPS_MULTI_HEAD_ATTENTION_H
