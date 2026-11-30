/*=============================================================================
  Written by   Shivanshyyy (github.com/Shivanshyyy)
  Model        Whisper
  Group        Decoder (tokens + cross K / V -> next token, greedy)
=============================================================================*/

#ifndef EXPERIMENTAL_WHISPER_GROUPS_DECODER_H
#define EXPERIMENTAL_WHISPER_GROUPS_DECODER_H

#include "vai/groups/feed-forward.h"
#include "vai/groups/multi-head-attention.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/argmax.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <string>
#include <vector>

namespace model::experimental::whisper::group {


/////////////////////////////////////////////////////////////////////////////////////////
// DecoderLayer - causal self-attention, cross-attention, MLP, each pre-LayerNorm
// Input:  in0 [T, D]; crossK / crossV [H, Tk, Dh] from the encoder
// Output: out0 [T, D]
//
// out0 = ffn(ffnNorm(h2)) + h2
//   h2 = crossAttn(crossNorm(h1), crossK, crossV) + h1
//   h1 = selfAttn(selfNorm(in0)) + in0
//
// Each residual add is folded into its branch's last projection.
/////////////////////////////////////////////////////////////////////////////////////////
struct DecoderLayer : public vai::NodeGroup
{
    using MultiHeadAttention = vai::group::MultiHeadAttention<vai::QkvLayout::Separate>;

    vai::node::Identity input;
    vai::node::LayerNorm selfNorm;
    MultiHeadAttention selfAttn;
    vai::node::LayerNorm crossNorm;
    vai::node::Linear crossQ;         // [T, D]
    vai::node::Reshape splitQ;        // [T, H, Dh]
    vai::node::Permute perQ;          // [H, T, Dh]
    vai::node::Attention crossAttn;   // [T, H, Dh]
    vai::node::Reshape mergeOut;      // [T, D]
    vai::node::Linear crossOut;
    vai::node::LayerNorm ffnNorm;
    vai::group::FeedForward ffn;

    DecoderLayer(const vai::TransformerConfig& base, uint32_t kvCacheSize, vai::Dtype kvCacheDtype)
    : selfNorm({ .eps = base.normEps })
    , selfAttn({
          .embedDim = base.embedDim,
          .headDim = base.headDim,
          .numQHeads = base.numQHeads,
          .numKVHeads = base.numKVHeads,
          .kvCacheSize = kvCacheSize,
          .kvCacheDtype = kvCacheDtype,
          .acceptResidual = true,
      })
    , crossNorm({ .eps = base.normEps })
    , crossQ({ .inDim = base.embedDim, .outDim = base.embedDim })
    , splitQ(std::vector<int64_t>{ -1, base.numQHeads, base.headDim })
    , perQ(std::vector<uint32_t>{ 1, 0, 2 })
    , crossAttn({ .headDim = base.headDim, .numQHeads = base.numQHeads })
    , mergeOut(std::vector<int64_t>{ -1, base.embedDim })
    , crossOut({ .inDim = base.embedDim, .outDim = base.embedDim, .acceptResidual = true })
    , ffnNorm({ .eps = base.normEps })
    , ffn({
          .inDim = base.embedDim,
          .hiddenDim = base.ffnHiddenDim,
          .outDim = base.embedDim,
          .actType = base.ffnActType,
          .acceptResidual = true,
      })
    {
        // clang-format off
        input - selfNorm - selfAttn - crossNorm - crossQ - splitQ - perQ - "Q"/crossAttn - mergeOut - crossOut - ffnNorm - ffn;
        input - "residual"/selfAttn - "residual"/crossOut - "residual"/ffn;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("crossK", crossAttn.slot("K"));
        defineSlot("crossV", crossAttn.slot("V"));
        defineSlot("out0", ffn.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Decoder - tokens + cross K / V -> next token (greedy)
// Input:  in0 [T] token ids; crossK<i> / crossV<i> [H, audioContext, Dh]
// Output: out0 [1] next token id
//
// Each self-attention's cache advances its own count, which the position table reads.
// The caller owns the causal mask and hands it over with setCausalMask().
/////////////////////////////////////////////////////////////////////////////////////////
struct Decoder : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;   // the decoder stack
        uint32_t vocabSize;
        uint32_t textContext;   // learned position rows, and the KV cache's size
        vai::Dtype kvCacheDtype;
    };

    vai::node::TokenEmbedding embedding;   // token + learned position
    std::vector<DecoderLayer> layers;
    vai::node::LayerNorm finalNorm;
    vai::node::Slice lastRow;   // only the last position predicts
    vai::node::Linear lmHead;   // tied to the token embedding
    vai::node::Argmax argmax;

    Decoder(Config config)
    : embedding({
          .vocabSize = config.vocabSize,
          .embedDim = config.base.embedDim,
          .posTableSize = config.textContext,
      })
    , finalNorm({ .eps = config.base.normEps })
    , lastRow({ .start = -1 })
    , lmHead({ .inDim = config.base.embedDim, .outDim = config.vocabSize })
    {
        const uint32_t L = config.base.nBlocks;

        layers.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
            layers.emplace_back(config.base, config.textContext, config.kvCacheDtype);

        // clang-format off
        embedding - layers[0];
        for (size_t i = 1; i < layers.size(); ++i)
            layers[i - 1] - layers[i];
        layers.back() - finalNorm - lastRow - lmHead - argmax;
        // clang-format on

        defineSlot("in0", embedding.slot("in0"));
        for (uint32_t i = 0; i < L; ++i)
        {
            defineSlot("crossK" + std::to_string(i), layers[i].slot("crossK"));
            defineSlot("crossV" + std::to_string(i), layers[i].slot("crossV"));
        }
        defineSlot("out0", argmax.slot("out0"));

        if (const auto& cacheMgr = layers.front().selfAttn.cacheMgr)
            embedding.setKvCacheCounter(cacheMgr->counter());
    }

    // Empties every layer's cache. Call after sync(): the GPU may still be reading the counts.
    void resetCache()
    {
        for (auto& layer : layers)
            if (layer.selfAttn.cacheMgr)
                *(uint32_t*)layer.selfAttn.cacheMgr->counter().map() = 0;
    }

    void setCausalMask(eva::Buffer buffer)
    {
        for (auto& layer : layers)
            layer.selfAttn.attn.setCausalMask(buffer);
    }
};


}   // namespace model::experimental::whisper::group

#endif   // EXPERIMENTAL_WHISPER_GROUPS_DECODER_H
