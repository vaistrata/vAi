/*=============================================================================
  Written by   Shivanshyyy (github.com/Shivanshyyy)
  Model        Whisper
  Group        Encoder (log-mel -> encoder states -> every decoder layer's cross K / V)
=============================================================================*/

#ifndef EXPERIMENTAL_WHISPER_GROUPS_ENCODER_H
#define EXPERIMENTAL_WHISPER_GROUPS_ENCODER_H

#include "vai/groups/transformer.h"
#include "vai/nodes/add.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include <string>
#include <vector>

namespace model::experimental::whisper::group {


using EncoderTransformer = vai::group::Transformer<vai::TransformerType::Classic, vai::QkvLayout::Separate>;


/////////////////////////////////////////////////////////////////////////////////////////
// Encoder - log-mel -> encoder states -> every decoder layer's cross K / V
// Input:  in0 [numMels, 1, 3000], one 30 s window
//         positions [audioContext, embedDim], the sinusoid table (no node holds a
//                   constant addend, so it rides in as an input)
// Output: crossK<i> / crossV<i> [H, audioContext, headDim], one pair per decoder layer
//
// Conv1d(k=3, pad=1) is a 3x3 same-padded Convolution over a 1-pixel-high image
// whose kernel rows above and below are zero (see openai-weights.h).
// Linear accumulates in fp32 by default, which Whisper's activation outliers need.
/////////////////////////////////////////////////////////////////////////////////////////
struct Encoder : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;   // the encoder stack
        uint32_t numMels;
        uint32_t decoderLayers;   // cross K / V pairs, one per decoder layer
    };

    vai::node::Convolution conv1;    // [M, 1, 3000] -> [D, 1, 3000]
    vai::node::Convolution conv2;    //              -> [D, 1, 1500]
    vai::node::Reshape dropHeight;   //              -> [D, 1500]
    vai::node::Permute toTokens;     //              -> [1500, D]
    vai::node::Add addPositions;
    EncoderTransformer transformer;

    std::vector<vai::node::Linear> crossK, crossV;    // [1500, D]
    std::vector<vai::node::Reshape> splitK, splitV;   // [1500, H, Dh]
    std::vector<vai::node::Permute> perK, perV;       // [H, 1500, Dh]

    Encoder(Config config)
    : conv1({
          .inChannels = config.numMels,
          .outChannels = config.base.embedDim,
          .kernelSize = 3,
          .stride = 1,
          .actType = vai::ActType::Gelu,
      })
    , conv2({
          .inChannels = config.base.embedDim,
          .outChannels = config.base.embedDim,
          .kernelSize = 3,
          .stride = 2,
          .actType = vai::ActType::Gelu,
      })
    , dropHeight(std::vector<int64_t>{ config.base.embedDim, -1 })
    , toTokens(std::vector<uint32_t>{ 1, 0 })
    , transformer({ .base = config.base })
    {
        const uint32_t D = config.base.embedDim, H = config.base.numQHeads, Dh = config.base.headDim;
        const uint32_t L = config.decoderLayers;

        // clang-format off
        conv1 - conv2 - dropHeight - toTokens - "in0"/addPositions - transformer;
        // clang-format on

        // Built in place: wired nodes must not move
        for (auto* v : { &crossK, &crossV })
            v->reserve(L);
        for (auto* v : { &splitK, &splitV })
            v->reserve(L);
        for (auto* v : { &perK, &perV })
            v->reserve(L);

        for (uint32_t i = 0; i < L; ++i)
        {
            crossK.emplace_back(vai::node::Linear::Config{ .inDim = D, .outDim = D });
            crossV.emplace_back(vai::node::Linear::Config{ .inDim = D, .outDim = D });
            splitK.emplace_back(std::vector<int64_t>{ -1, H, Dh });
            splitV.emplace_back(std::vector<int64_t>{ -1, H, Dh });
            perK.emplace_back(std::vector<uint32_t>{ 1, 0, 2 });
            perV.emplace_back(std::vector<uint32_t>{ 1, 0, 2 });

            // clang-format off
            transformer - crossK[i] - splitK[i] - perK[i];
            transformer - crossV[i] - splitV[i] - perV[i];
            // clang-format on

            defineSlot("crossK" + std::to_string(i), perK[i].slot("out0"));
            defineSlot("crossV" + std::to_string(i), perV[i].slot("out0"));
        }

        defineSlot("in0", conv1.slot("in0"));
        defineSlot("positions", addPositions.slot("in1"));
    }

    // The mask that makes the transformer bidirectional (all-zero causal mask)
    void setCausalMask(eva::Buffer buffer) { transformer.setCausalMask(buffer); }
};


}   // namespace model::experimental::whisper::group

#endif   // EXPERIMENTAL_WHISPER_GROUPS_ENCODER_H
