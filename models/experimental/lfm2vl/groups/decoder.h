#ifndef EXPERIMENTAL_LFM2VL_GROUPS_DECODER_H
#define EXPERIMENTAL_LFM2VL_GROUPS_DECODER_H

#include "models/experimental/lfm2vl/nodes/short-conv.h"
#include "vai/groups/gated-feed-forward.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/gate.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/slice.h"
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <vector>

namespace model::experimental::lfm2vl {

// LFM2's attention block, whose width, FFN and norm the conv block shares.
// ffnHiddenDim is the width the checkpoint stores. HF derives it from
// intermediate_size: with block_auto_adjust_ff_dim, 2/3 of it rounded up to
// block_multiple_of (6656 -> 4608, 12288 -> 8192); without, as given (10752).
constexpr vai::TransformerConfig lfm2(uint32_t nBlocks, uint32_t embedDim, uint32_t ffnHiddenDim)
{
    return {
        .nBlocks = nBlocks,
        .embedDim = embedDim,
        .headDim = 64,
        .numQHeads = embedDim / 64,
        .numKVHeads = 8,
        .ffnHiddenDim = ffnHiddenDim,
        .ffnActType = vai::ActType::Silu,
        .normEps = 1e-5f,
        .withQkNorm = true,
        .ropeCfg = vai::RopeConfig{ .base = 1000000.0f },
    };
}

// The attention blocks' indices (layer_types) as the bit mask isGlobalBlock reads.
constexpr uint64_t blockBits(std::initializer_list<uint32_t> blocks)
{
    uint64_t bits = 0;
    for (uint32_t i : blocks)
        bits |= uint64_t(1) << i;
    return bits;
}

}   // namespace model::experimental::lfm2vl
namespace model::experimental::lfm2vl::group {

// Block i is a global (full-attention) block where bit i of the variant's block
// mask (ModelConfig::attentionBlocks, layer_types) is set; every other block is a
// short-convolution block.
constexpr bool isGlobalBlock(uint64_t attentionBlocks, uint32_t block)
{
    return ((attentionBlocks >> block) & 1u) != 0;
}


// The decoder's attention blocks are a plain RMSNorm / SwiGLU block with per-head
// Q / K norm and RoPE.
using AttentionBlock = vai::group::TransformerBlock<vai::TransformerType::Default>;


/////////////////////////////////////////////////////////////////////////////////////////
// ShortConvMixer - LFM2 gated short convolution, the conv block's stand-in for attention
// Input : in0 [T, D], residual [T, D]
// Output: out0 [T, D]
//
// B, C, x = split(in_proj(in0))        (one D -> 3D projection, columns [B | C | x])
// out0 = out_proj(C * shortConv(B * x)) + residual
//
// The split and both gates happen inside the conv kernel, which reads the
// in_proj output as it is.
/////////////////////////////////////////////////////////////////////////////////////////
struct ShortConvMixer : public vai::NodeGroup
{
    vai::node::Linear inProj;    // D -> 3D
    node::ShortConv shortConv;   // C * conv(B * x) (+ carried state)
    vai::node::Linear outProj;   // D -> D, + residual

    ShortConvMixer(uint32_t embedDim, uint32_t convLen)
    : inProj({ .inDim = embedDim, .outDim = 3 * embedDim })
    , shortConv({ .channels = embedDim, .convLen = convLen })
    , outProj({ .inDim = embedDim, .outDim = embedDim, .acceptResidual = true })
    {
        inProj - shortConv - outProj;

        defineSlot("in0", inProj.slot("in0"));
        defineSlot("residual", outProj.slot("residual"));
        defineSlot("out0", outProj.slot("out0"));
    }

    void setKvCacheCounter(eva::Buffer buffer) { shortConv.setKvCacheCounter(buffer); }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ShortConvBlock - the conv decoder block
// Input : in0 [T, D]
// Output: out0 [T, D], its T 1 under sliceLastRow
//
// out0 = ffn(norm2(h)) + h,  h = mixer(norm1(in0)) + in0
//
// The frame of TransformerBlock<Default>, with ShortConvMixer where the
// attention would be; the width, FFN and norm are the attention block's.
/////////////////////////////////////////////////////////////////////////////////////////
struct ShortConvBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::RmsNorm norm1;
    ShortConvMixer mixer;
    std::optional<vai::node::Slice> lastRow;
    vai::node::RmsNorm norm2;
    vai::group::GatedFeedForward ffn;

    ShortConvBlock(const vai::TransformerConfig& base, uint32_t convLen, bool sliceLastRow)
    : norm1({ .eps = base.normEps })
    , mixer(base.embedDim, convLen)
    , norm2({ .eps = base.normEps })
    , ffn({
          .inDim = base.embedDim,
          .hiddenDim = base.ffnHiddenDim,
          .outDim = base.embedDim,
          .actType = base.ffnActType,
          .acceptResidual = true,
          .fuseGlu = base.ffnFuseGlu,
      })
    {
        if (sliceLastRow)
            lastRow.emplace(vai::node::Slice::Config{ .axis = 0, .start = -1 });

        // clang-format off
        input - norm1 -    mixer - lastRow - norm2 -    ffn;
        input - "residual"/mixer - lastRow - "residual"/ffn;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", ffn.slot("out0"));
    }

    void setKvCacheCounter(eva::Buffer buffer) { mixer.setKvCacheCounter(buffer); }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Decoder - the LFM2 block stack and the norm that closes it
// Input : in0 [T, D]
// Output: out0 [T, D], its T 1 under sliceLastRow
//
// vai::group::Transformer with two block kinds: an attention block where
// attentionBlocks has a bit, a conv block elsewhere. Each kind lives in its own
// vector, so the blocks stay owned by value; the chain is wired in block order.
//
// The gate in front of finalNorm closes on a forward whose output nobody reads
// (a chunk of a split prefill, or the text ahead of an image), dropping the norm
// and everything the net hangs past it.
/////////////////////////////////////////////////////////////////////////////////////////
struct Decoder : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;   // the attention block, and the conv block's width, FFN and norm
        uint64_t attentionBlocks;      // bit i set: block i is an attention block
        uint32_t convLen;
        uint32_t kvCacheSize = 0;
        vai::Dtype kvCacheDtype = vai::Dtype::None;
        bool sliceLastRow = false;
    };

    std::vector<ShortConvBlock> convBlocks;
    std::vector<AttentionBlock> attnBlocks;
    vai::node::Gate gate;
    vai::node::RmsNorm finalNorm;

    Decoder(const Config& config)
    : finalNorm({ .eps = config.base.normEps })
    {
        const uint32_t L = config.base.nBlocks;
        if (L < 1 || L > 64)   // attentionBlocks holds one bit per block
            throw std::invalid_argument("LFM2 decoder: nBlocks must be 1 to 64");

        uint32_t numAttn = 0;
        for (uint32_t i = 0; i < L; ++i)
            numAttn += isGlobalBlock(config.attentionBlocks, i);
        attnBlocks.reserve(numAttn);
        convBlocks.reserve(L - numAttn);

        vai::NodeGroup* prev = nullptr;
        for (uint32_t i = 0; i < L; ++i)
        {
            const bool slice = config.sliceLastRow && i == L - 1;

            vai::NodeGroup* block;
            if (isGlobalBlock(config.attentionBlocks, i))
                block = &attnBlocks.emplace_back(AttentionBlock::Config{
                    .base = config.base,
                    .kvCacheSize = config.kvCacheSize,
                    .kvCacheDtype = config.kvCacheDtype,
                    .sliceLastRow = slice,
                });
            else
                block = &convBlocks.emplace_back(config.base, config.convLen, slice);

            if (prev)
                *prev - *block;
            else
                defineSlot("in0", block->slot("in0"));
            prev = block;
        }
        *prev - gate / "then" - finalNorm;

        defineSlot("out0", finalNorm.slot("out0"));
    }

    // The conv blocks' count of the tokens ahead of a forward, which the caller writes.
    // Each attention block's cache advances a count of its own.
    void setKvCacheCounter(eva::Buffer buffer)
    {
        for (auto& block : convBlocks)
            block.setKvCacheCounter(buffer);
    }

    // Empties every attention block's cache. Call after sync(): the GPU may still be reading the counts.
    void resetCache()
    {
        for (auto& block : attnBlocks)
            if (block.mhAttn.cacheMgr)
                *(uint32_t*)block.mhAttn.cacheMgr->endPos().map() = 0;
    }

    void setCausalMask(eva::Buffer buffer)
    {
        for (auto& block : attnBlocks)
            block.mhAttn.attn.setCausalMask(buffer);
    }

    void setGateOpen(bool open) { gate.setOpen(open); }
};


}   // namespace model::experimental::lfm2vl::group

#endif   // EXPERIMENTAL_LFM2VL_GROUPS_DECODER_H
