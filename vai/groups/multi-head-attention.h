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
#include "vai/nodes/cache-manager.h"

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
};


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
// With kvCacheSize the block owns a cacheMgr: it rotates K, writes K / V into the
// cache and advances its counter, ahead of attn, which reads the whole cache up to
// that count. ropeQ reads the counter's value before this forward (Q passes
// through cacheMgr, so ropeQ runs first).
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
    std::optional<vai::node::Rope> ropeQ, ropeK;   // ropeK only without a cache: cacheMgr turns K
    std::optional<vai::node::CacheManager> cacheMgr;
    vai::node::Attention attn;     //    -> [..., Tq, Hq, Dh]
    vai::node::Reshape mergeOut;   //    -> [..., Tq, Hq*Dh]
    vai::node::Linear projOut;     // [..., Tq, Hq*Dh] -> [..., Tq, D]

    MultiHeadAttention(Config config)
    : D(config.embedDim)
    , Dh(config.headDim)
    , Hq(config.numQHeads ? config.numQHeads : config.embedDim / config.headDim)
    , Hkv(config.numKVHeads ? config.numKVHeads : Hq)
    , projQ({ .inDim = D, .outDim = Hq * Dh })
    , projK({ .inDim = D, .outDim = Hkv * Dh })
    , projV({ .inDim = D, .outDim = Hkv * Dh })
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
          .ringKeys = config.kvCacheRing,
      })
    , mergeOut({ Hq * Dh }, 2)
    , projOut({ .inDim = Hq * Dh, .outDim = D, .acceptResidual = config.acceptResidual })
    {
        if (!config.crossAttention)
            input.emplace();

        if (config.qkNormEps > 0.0f)
        {
            normQ.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
            normK.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
        }

        if (config.kvCacheSize > 0)
            cacheMgr.emplace(vai::node::CacheManager::Config{
                .headDim = Dh,
                .numKVHeads = Hkv,
                .kvCacheSize = config.kvCacheSize,
                .kvCacheDtype = config.kvCacheDtype,
                .kvCacheRing = config.kvCacheRing,
                .ropeCfg = config.ropeCfg,
            });

        if (config.ropeCfg)
        {
            ropeQ.emplace(vai::node::Rope::Config{.cfg = *config.ropeCfg, .headDim = Dh});
            if (!cacheMgr)
                ropeK.emplace(vai::node::Rope::Config{ .cfg = *config.ropeCfg, .headDim = Dh });
        }

        // clang-format off
        input - projQ - splitQ - normQ - perQ - ropeQ - "Q"/cacheMgr/"outQ" - "Q"/attn;
        input - projK - splitK - normK - perK - ropeK - "K"/cacheMgr/"Kc"   - "K"/attn;
        input - projV - splitV         - perV         - "V"/cacheMgr/"Vc"   - "V"/attn - mergeOut - projOut;
        // clang-format on

        if (cacheMgr)
        {
            attn.setKeyCount(cacheMgr->counter());
            if (ropeQ)
                ropeQ->setPosParam(cacheMgr->baseCounter());
        }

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

        defineSlot("out0", projOut.slot("out0"));
    }

    // Write at another counter's value (e.g. pi0.5's action expert at the prefix's end) and leave it be:
    // cacheMgr and ropeQ read it, attn keeps reading cacheMgr's own count.
    void setBaseCounter(eva::Buffer buffer)
    {
        VAI_ASSERT(cacheMgr);
        if (cacheMgr)
            cacheMgr->setBaseCounter(buffer);
        if (ropeQ)
            ropeQ->setPosParam(buffer);
    }

    // RoPE by the model's per-token positions rather than by the counter (see Rope).
    void setPositions(eva::Buffer buffer)
    {
        if (ropeQ)
            ropeQ->setPositions(buffer);
        if (ropeK)
            ropeK->setPositions(buffer);
        if (cacheMgr)
            cacheMgr->setPositions(buffer);
    }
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
// With kvCacheSize the block owns a cacheMgr, as MultiHeadAttention<Separate> does.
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
    std::optional<vai::node::Rope> ropeQ, ropeK;   // ropeK only without a cache: cacheMgr turns K
    std::optional<vai::node::CacheManager> cacheMgr;
    vai::node::Attention attn;     //              -> [..., Tq, Hq, Dh]
    vai::node::Reshape mergeOut;   //              -> [..., Tq, Hq*Dh]
    vai::node::Linear projOut;     // [..., Tq, Hq*Dh] -> [..., Tq, D]

    MultiHeadAttention(Config config)
    : D(config.embedDim)
    , Dh(config.headDim)
    , Hq(config.numQHeads ? config.numQHeads : config.embedDim / config.headDim)
    , Hkv(config.numKVHeads ? config.numKVHeads : Hq)
    , projQKV({ .inDim = D, .outDim = (Hq + 2 * Hkv) * Dh })
    , splitHeads({ Hq + 2 * Hkv, Dh }, 1)
    , perQKV({ 1, 0, 2 })
    , sliceQ({ .axis = -3, .start = 0, .count = Hq })
    , sliceK({ .axis = -3, .start = Hq, .count = Hkv })
    , sliceV({ .axis = -3, .start = Hq + Hkv, .count = Hkv })
    , attn({
          .headDim = Dh,
          .numQHeads = Hq,
          .numKVHeads = Hkv,
          .ringKeys = config.kvCacheRing,
      })
    , mergeOut({ Hq * Dh }, 2)
    , projOut({ .inDim = Hq * Dh, .outDim = D, .acceptResidual = config.acceptResidual })
    {
        // One projection reads one input, so it has no Q / K / V of its own.
        VAI_ASSERT(!config.crossAttention);

        // Built in place: a node's slots point back at it, so it cannot be moved in.
        if (config.qkNormEps > 0.0f)
        {
            normQ.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
            normK.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
        }

        if (config.kvCacheSize > 0)
            cacheMgr.emplace(vai::node::CacheManager::Config{
                .headDim = Dh,
                .numKVHeads = Hkv,
                .kvCacheSize = config.kvCacheSize,
                .kvCacheDtype = config.kvCacheDtype,
                .kvCacheRing = config.kvCacheRing,
                .ropeCfg = config.ropeCfg,
            });

        if (config.ropeCfg)
        {
            ropeQ.emplace(vai::node::Rope::Config{.cfg = *config.ropeCfg, .headDim = Dh});
            if (!cacheMgr)
                ropeK.emplace(vai::node::Rope::Config{ .cfg = *config.ropeCfg, .headDim = Dh });
        }

        // clang-format off
        projQKV - splitHeads - perQKV - sliceQ - normQ - ropeQ - "Q"/cacheMgr/"outQ" - "Q"/attn;
                               perQKV - sliceK - normK - ropeK - "K"/cacheMgr/"Kc"   - "K"/attn;
                               perQKV - sliceV                 - "V"/cacheMgr/"Vc"   - "V"/attn - mergeOut - projOut;
        // clang-format on

        if (cacheMgr)
        {
            attn.setKeyCount(cacheMgr->counter());
            if (ropeQ)
                ropeQ->setPosParam(cacheMgr->baseCounter());
        }

        defineSlot("in0", projQKV.slot("in0"));

        if (config.acceptResidual)
            defineSlot("residual", projOut.slot("residual"));

        defineSlot("out0", projOut.slot("out0"));
    }

    // See MultiHeadAttention<Separate>::setBaseCounter.
    void setBaseCounter(eva::Buffer buffer)
    {
        VAI_ASSERT(cacheMgr);
        if (cacheMgr)
            cacheMgr->setBaseCounter(buffer);
        if (ropeQ)
            ropeQ->setPosParam(buffer);
    }

    // RoPE by the model's per-token positions rather than by the counter (see Rope).
    void setPositions(eva::Buffer buffer)
    {
        if (ropeQ)
            ropeQ->setPositions(buffer);
        if (ropeK)
            ropeK->setPositions(buffer);
        if (cacheMgr)
            cacheMgr->setPositions(buffer);
    }
};


}   // namespace vai::group

#endif // VAI_GROUPS_MULTI_HEAD_ATTENTION_H
