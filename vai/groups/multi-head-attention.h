#ifndef VAI_GROUPS_MULTI_HEAD_ATTENTION_H
#define VAI_GROUPS_MULTI_HEAD_ATTENTION_H

#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/rope.h"
#include "vai/nodes/attention.h"

namespace vai {


// How a checkpoint stores the weights that produce Q, K and V. It decides the
// shape of the projection, not what happens after it, so the two layouts carry
// the same config and differ only in how they arrive at three operands.
enum class QkvLayout {
    Separate,   // one projection per operand
    Fused,      // one projection over the three, sliced by head
};


// Both layouts read the same block. A checkpoint that ties headDim to embedDim /
// numQHeads can leave numQHeads at 0, and one without position encoding (a ViT)
// leaves ropeCfg empty.
struct MultiHeadAttentionConfig
{
    uint32_t embedDim;
    uint32_t headDim;
    uint32_t numQHeads = 0;      // 0 -> embedDim / headDim
    uint32_t numKVHeads = 0;     // for GQA; 0 -> Hkv = numQHeads
    uint32_t kvCacheSize = 0;    // tokens the KV cache holds; 0 = no cache
    vai::Dtype kvCacheDtype = vai::Dtype::None;   // K / V cache; required when kvCacheSize > 0
    bool kvCacheRing = false;                     // the cache keeps the last kvCacheSize positions (a sliding window's)
    float qkNormEps = 0.0f;      // per-head RMS norm on Q and K, before RoPE; 0 = none
    std::optional<vai::RopeConfig> ropeCfg;   // absent: no position encoding (e.g. a ViT)
    bool crossAttention = false;              // true: Q / K / V open as separate inputs in place of in0 (Separate only)
    bool acceptResidual = false; // open "residual" and fold its addend into the output projection
    bool gatedResidual = false;  // with it, "residualGate" scales the projection first (Linear::Config::gatedResidual)
    // The projections write Q, K and V head-major with RoPE applied (Linear::Config::headDim and rope),
    // so no Permute or Rope node runs. Needs a Sequential ropeCfg, no QK norm, no crossAttention and
    // in0 [Tq, embedDim], with no axis ahead of Tq (the projections check it).
    bool fuseRope = false;
};


// Whether config's projections write head-major, rotated operands (fuseRope).
inline bool attentionFusesRope(const MultiHeadAttentionConfig& config)
{
    VAI_ASSERT(!config.fuseRope ||
               (config.ropeCfg && config.ropeCfg->posType == RopePosType::Sequential &&
                config.qkNormEps == 0.0f && !config.crossAttention));
    return config.fuseRope;
}


}   // namespace vai


namespace vai::group {


// Declared, never defined: a layout that has no specialization fails to compile
// rather than falling back to something plausible.
template <QkvLayout layout = QkvLayout::Separate>
struct MultiHeadAttention;


/////////////////////////////////////////////////////////////////////////////////////////
// MultiHeadAttention<Separate> - GQA, one projection per operand
// Input: in0 [..., Tq, embedDim];
//        Q / K / V of that shape each in place of in0 with crossAttention;
//        optional residual of the same shape
// Output: out0 the shape of in0
//
// The axes ahead of Tq index sequences that share the projections and attend apart.
// A KV cache holds one position counter for all of them, so a cached block wants one.
//
// Q, K and V are projected apart, so RoPE and the QK norm reach Q and K without
// touching V.
//
// The caller owns the KV-cache counter and hands it to attn and the RoPEs:
// they read the same position.
/////////////////////////////////////////////////////////////////////////////////////////
template<>
struct MultiHeadAttention<QkvLayout::Separate> : public vai::NodeGroup
{
    using Config = MultiHeadAttentionConfig;

    uint32_t D;       // embedding dimension
    uint32_t Dh;      // head dimension
    uint32_t Hq;      // number of query heads
    uint32_t Hkv;     // number of KV heads

    std::optional<vai::node::Identity> input;   // in0, absent with crossAttention
    vai::node::Linear projQ, projK, projV;      // Q: [..., Tq, D] -> [..., Tq, Hq*Dh],  K/V: -> [..., Tq, Hkv*Dh]
    vai::node::Reshape splitQ, splitK, splitV;   // Q: [..., Tq, Hq, Dh],                 K/V: [..., Tq, Hkv, Dh]
    std::optional<vai::node::RmsNorm> normQ, normK;
    vai::node::Permute perQ, perK, perV;   // Q: -> [..., Hq, Tq, Dh],              K/V: -> [..., Hkv, Tq, Dh]
    std::optional<vai::node::Rope> ropeQ, ropeK;
    vai::node::Attention attn;     //    -> [..., Tq, Hq, Dh]
    vai::node::Reshape mergeOut;   //    -> [..., Tq, Hq*Dh]
    vai::node::Linear projOut;     // [..., Tq, Hq*Dh] -> [..., Tq, D]

    MultiHeadAttention(Config config)
    : D(config.embedDim)
    , Dh(config.headDim)
    , Hq(config.numQHeads ? config.numQHeads : config.embedDim / config.headDim)
    , Hkv(config.numKVHeads ? config.numKVHeads : Hq)
    , projQ({ .inDim = D, .outDim = Hq * Dh, .headDim = attentionFusesRope(config) ? Dh : 0u,
               .ropeHeads = attentionFusesRope(config) ? Hq : 0u, .rope = config.ropeCfg })
    , projK({ .inDim = D, .outDim = Hkv * Dh, .headDim = attentionFusesRope(config) ? Dh : 0u,
               .ropeHeads = attentionFusesRope(config) ? Hkv : 0u, .rope = config.ropeCfg })
    , projV({ .inDim = D, .outDim = Hkv * Dh, .headDim = attentionFusesRope(config) ? Dh : 0u })
    , splitQ({ Hq, Dh }, 1)
    , splitK({ Hkv, Dh }, 1)
    , splitV({ Hkv, Dh }, 1)
    , perQ({ 1, 0, 2 })
    , perK({ 1, 0, 2 })
    , perV({ 1, 0, 2 })
    , attn({
          .headDim = Dh,
          .numQHeads = Hq,
          .numKVHeads = Hkv,
          .kvCacheSize = config.kvCacheSize,
          .kvCacheDtype = config.kvCacheDtype,
          .kvCacheRing = config.kvCacheRing,
      })
    , mergeOut({ Hq * Dh }, 2)
    , projOut({ .inDim = Hq * Dh, .outDim = D, .acceptResidual = config.acceptResidual,
                .gatedResidual = config.gatedResidual })
    {
        if (!config.crossAttention)
            input.emplace();

        if (config.qkNormEps > 0.0f)
        {
            normQ.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
            normK.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
        }

        fusedRope = attentionFusesRope(config);
        if (config.ropeCfg && !fusedRope)
        {
            ropeQ.emplace(vai::node::Rope::Config{.cfg = *config.ropeCfg, .headDim = Dh});
            ropeK.emplace(vai::node::Rope::Config{.cfg = *config.ropeCfg, .headDim = Dh});
        }

        // clang-format off
        if (fusedRope)   // the projections write the operands as attn reads them
        {
            input - projQ - "Q"/attn;
            input - projK - "K"/attn;
            input - projV - "V"/attn - mergeOut - projOut;
        }
        else
        {
            input - projQ - splitQ - normQ - perQ - ropeQ - "Q"/attn;
            input - projK - splitK - normK - perK - ropeK - "K"/attn;
            input - projV - splitV         - perV         - "V"/attn - mergeOut - projOut;
        }
        // clang-format on

        if (input)
            defineSlot("in0", input->slot("in0"));
        else
        {
            defineSlot("Q", projQ.slot("in0"));
            defineSlot("K", projK.slot("in0"));
            defineSlot("V", projV.slot("in0"));
        }

        if (config.acceptResidual)
            defineSlot("residual", projOut.slot("residual"));
        if (config.gatedResidual)
            defineSlot("residualGate", projOut.slot("residualGate"));

        defineSlot("out0", projOut.slot("out0"));
    }

    void setKvCacheCounter(eva::Buffer buffer)
    {
        attn.setKvCacheCounter(buffer);
        if (ropeQ)
            ropeQ->setPosParam(buffer);
        if (ropeK)
            ropeK->setPosParam(buffer);
        if (fusedRope)
        {
            projQ.setKvCacheCounter(buffer);
            projK.setKvCacheCounter(buffer);
        }
    }

    // RoPE by the model's per-token positions rather than by the counter (see Rope).
    void setPositions(eva::Buffer buffer)
    {
        if (ropeQ)
            ropeQ->setPositions(buffer);
        if (ropeK)
            ropeK->setPositions(buffer);
    }

    bool fusedRope = false;   // fuseRope: no splitQ / K / V, perQ / K / V or Rope nodes in the graph
};


/////////////////////////////////////////////////////////////////////////////////////////
// MultiHeadAttention<Fused> - GQA, one projection over Q, K and V together
// Input: in0 [..., Tq, embedDim];
//        optional residual of the same shape
// Output: out0 the shape of in0
//
// The checkpoint stacks the three projections into one weight (e.g. GPT-2's
// c_attn), so the heads come out interleaved and a row slice per operand takes
// them apart: Q is [0, Hq), K is [Hq, Hq + Hkv), V the rest.
//
// The split has to happen before RoPE and the QK norm, which touch Q and K
// alone.
//
// The caller owns the KV-cache counter and hands it to attn and the RoPEs:
// they read the same position.
/////////////////////////////////////////////////////////////////////////////////////////
template<>
struct MultiHeadAttention<QkvLayout::Fused> : public vai::NodeGroup
{
    using Config = MultiHeadAttentionConfig;

    uint32_t D;       // embedding dimension
    uint32_t Dh;      // head dimension
    uint32_t Hq;      // number of query heads
    uint32_t Hkv;     // number of KV heads

    vai::node::Linear projQKV;                 // [..., Tq, D] -> [..., Tq, (Hq + 2*Hkv)*Dh]
    vai::node::Reshape splitHeads;             //              -> [..., Tq, Hq + 2*Hkv, Dh]
    vai::node::Permute perQKV;                 //              -> [..., Hq + 2*Hkv, Tq, Dh]
    vai::node::Slice sliceQ, sliceK, sliceV;   //  Q: [..., Hq, Tq, Dh],  K/V: [..., Hkv, Tq, Dh]
    std::optional<vai::node::RmsNorm> normQ, normK;
    std::optional<vai::node::Rope> ropeQ, ropeK;
    vai::node::Attention attn;     //              -> [..., Tq, Hq, Dh]
    vai::node::Reshape mergeOut;   //              -> [..., Tq, Hq*Dh]
    vai::node::Linear projOut;     // [..., Tq, Hq*Dh] -> [..., Tq, D]

    MultiHeadAttention(Config config)
    : D(config.embedDim)
    , Dh(config.headDim)
    , Hq(config.numQHeads ? config.numQHeads : config.embedDim / config.headDim)
    , Hkv(config.numKVHeads ? config.numKVHeads : Hq)
    , projQKV({ .inDim = D, .outDim = (Hq + 2 * Hkv) * Dh, .headDim = attentionFusesRope(config) ? Dh : 0u,
                 .ropeHeads = attentionFusesRope(config) ? Hq + Hkv : 0u, .rope = config.ropeCfg })
    , splitHeads({ Hq + 2 * Hkv, Dh }, 1)
    , perQKV({ 1, 0, 2 })
    , sliceQ({ .axis = -3, .start = 0, .count = Hq })
    , sliceK({ .axis = -3, .start = Hq, .count = Hkv })
    , sliceV({ .axis = -3, .start = Hq + Hkv, .count = Hkv })
    , attn({
          .headDim = Dh,
          .numQHeads = Hq,
          .numKVHeads = Hkv,
          .kvCacheSize = config.kvCacheSize,
          .kvCacheDtype = config.kvCacheDtype,
          .kvCacheRing = config.kvCacheRing,
      })
    , mergeOut({ Hq * Dh }, 2)
    , projOut({ .inDim = Hq * Dh, .outDim = D, .acceptResidual = config.acceptResidual,
                .gatedResidual = config.gatedResidual })
    {
        // One projection reads one input, so it has no Q / K / V of its own.
        VAI_ASSERT(!config.crossAttention);

        // Built in place: a node's slots point back at it, so it cannot be moved in.
        if (config.qkNormEps > 0.0f)
        {
            normQ.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
            normK.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
        }

        fusedRope = attentionFusesRope(config);
        if (config.ropeCfg && !fusedRope)
        {
            ropeQ.emplace(vai::node::Rope::Config{.cfg = *config.ropeCfg, .headDim = Dh});
            ropeK.emplace(vai::node::Rope::Config{.cfg = *config.ropeCfg, .headDim = Dh});
        }

        // clang-format off
        if (fusedRope)   // the projection writes the heads as attn reads them, Q and K rotated
        {
            projQKV - sliceQ - "Q"/attn;
            projQKV - sliceK - "K"/attn;
            projQKV - sliceV - "V"/attn - mergeOut - projOut;
        }
        else
        {
            projQKV - splitHeads - perQKV - sliceQ - normQ - ropeQ - "Q"/attn;
                                   perQKV - sliceK - normK - ropeK - "K"/attn;
                                   perQKV - sliceV                 - "V"/attn - mergeOut - projOut;
        }
        // clang-format on

        defineSlot("in0", projQKV.slot("in0"));

        if (config.acceptResidual)
            defineSlot("residual", projOut.slot("residual"));
        if (config.gatedResidual)
            defineSlot("residualGate", projOut.slot("residualGate"));

        defineSlot("out0", projOut.slot("out0"));
    }

    void setKvCacheCounter(eva::Buffer buffer)
    {
        attn.setKvCacheCounter(buffer);
        if (ropeQ)
            ropeQ->setPosParam(buffer);
        if (ropeK)
            ropeK->setPosParam(buffer);
        if (fusedRope)
            projQKV.setKvCacheCounter(buffer);
    }

    // RoPE by the model's per-token positions rather than by the counter (see Rope).
    void setPositions(eva::Buffer buffer)
    {
        if (ropeQ)
            ropeQ->setPositions(buffer);
        if (ropeK)
            ropeK->setPositions(buffer);
    }

    bool fusedRope = false;   // fuseRope: no splitHeads, perQKV or Rope nodes in the graph
};


}   // namespace vai::group

#endif // VAI_GROUPS_MULTI_HEAD_ATTENTION_H
