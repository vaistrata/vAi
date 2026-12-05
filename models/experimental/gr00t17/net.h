/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        GR00T N1.7 (3B VLA — Cosmos-Reason2-2B cut to 16 blocks and a
               flow-matching DiT action head)
=============================================================================*/

#ifndef EXPERIMENTAL_GR00T17_NET_H
#define EXPERIMENTAL_GR00T17_NET_H

#include "config.h"
#include "groups/action-dit.h"
#include "groups/action-encoder.h"
#include "groups/transformer.h"
#include "groups/vision-encoder.h"
#include "nodes/index-select.h"
#include "vai/groups/feed-forward.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/cyclic-table-reader.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::gr00t17 {


using VlSelfAttention = vai::group::Transformer<vai::TransformerType::Classic>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - GR00T N1.7 (3B VLA) - a Qwen3-VL backbone and a DiT action head
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;                                 // checkpoint folder under data/ckpts/gr00t17/nvidia/
    Embodiment embodiment;                               // the robot: its weight slices, pre- and post-processing
    uint32_t patchSize = 16;                             // pixels per patch side
    uint32_t mergeSize = 2;                              // patches per image token side
    uint32_t vocabSize = 151936;                         // tokenizer vocabulary
    uint32_t imageTokenId = 151655;                      // <|image_pad|>, one placeholder per image token
    std::array<uint32_t, 3> deepstack = { 5, 11, 17 };   // the vision blocks feeding decoder blocks 0, 1 and 2
    uint32_t stateDim = 132;                             // the state's width, padded
    uint32_t actionDim = 132;                            // one action's width, padded
    uint32_t actionChunk = 40;                           // actions one chunk carries
    uint32_t hiddenDim = 1024;                           // the DiT's output, the state encoder's and decoder's hidden

    vai::TransformerConfig vision = vm(24, 1024, 4096);     // the vision tower
    vai::TransformerConfig language = lm(16, 2048, 6144);   // the language decoder, 16 blocks of Cosmos-Reason2-2B
    vai::TransformerConfig context = head(4, 2048, 8192);   // the VL self-attention over the backbone's tokens
    vai::TransformerConfig action = head(32, 1536, 6144);   // the action DiT

    // Rows of the DiT's condition: scale and shift of every block's first norm, then
    // scale and shift of its final norm.
    constexpr uint32_t condRows() const { return 2 * action.nBlocks + 2; }

    constexpr uint32_t crossBlocks() const { return (action.nBlocks + 1) / 2; }

    static constexpr ModelConfig get(std::string_view embodiment)
    {
        return {
            .variant = "3B",
            .embodiment = findEmbodiment(embodiment),
        };
    }

private:
    // Qwen3-VL's ViT: 16 heads and the axial 2D RoPE over mergeSize x mergeSize tiles.
    // The image size is the run's, so the weights pin none.
    static constexpr vai::TransformerConfig vm(uint32_t nBlocks, uint32_t embedDim, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = embedDim / 16,
            .ffnHiddenDim = ffnHiddenDim,
            .ffnActType = vai::ActType::GeluTanh,
            .normEps = 1e-6f,
            .ropeCfg =
                vai::RopeConfig{
                    .posType = vai::RopePosType::Grid2D,
                    .base = 10000.0f,
                    .tileSize = 2,
                },
        };
    }

    // Qwen3's decoder at the 2B width: 16 heads over 8 KV heads, QK-normed, SwiGLU,
    // and the interleaved MRoPE.
    static constexpr vai::TransformerConfig lm(uint32_t nBlocks, uint32_t embedDim, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = embedDim / 16,
            .numKVHeads = 8,
            .ffnHiddenDim = ffnHiddenDim,
            .ffnActType = vai::ActType::Silu,
            .normEps = 1e-6f,
            .withQkNorm = true,
            .ropeCfg =
                vai::RopeConfig{
                    .posType = vai::RopePosType::MRoPE,
                    .base = 5000000.0f,
                    .mropeSection = { 24, 20, 20 },
                },
        };
    }

    // The action head's stacks, the VL self-attention and the DiT: 32 heads, gelu(tanh) MLP.
    // Neither closes with a plain norm: the VL self-attention ends on its last block, and
    // the DiT's closing norm is its own, set by the timestep.
    static constexpr vai::TransformerConfig head(uint32_t nBlocks, uint32_t embedDim, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = embedDim / 32,
            .ffnHiddenDim = ffnHiddenDim,
            .ffnActType = vai::ActType::GeluTanh,
            .finalNorm = false,
        };
    }
};


struct RuntimeConfig
{
    uint32_t maxTokens = 1024;   // backbone tokens, images and text, the prompt buffers hold
    uint32_t actionChunk = 0;    // 0: the model's (trained) chunk, which is advised; > 0: override
    uint32_t denoiseSteps = 4;
};


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t actionChunk;   // runtimeCfg's, or the model's when it is 0

    group::VisionEncoder visionEncoder;
    vai::node::IndexCopy imageCopy;

    vai::node::TokenEmbedding embedding;
    group::Transformer languageEncoder;

    vai::node::LayerNorm vlln;         // the action head's norm on the backbone's tokens
    VlSelfAttention vlSelfAttention;   // no position encoding, no mask: a set of tokens
    node::IndexSelect imageTokens;
    node::IndexSelect textTokens;
    std::vector<group::KvProjection> crossKv;   // one per cross-attention block of the DiT

    vai::group::FeedForward stateEncoder;

    vai::node::CyclicTableReader stepTable;
    vai::node::Slice ditCond;
    vai::node::Slice timeBias;
    vai::node::Slice positions;
    group::ActionEncoder actionEncoder;
    vai::node::Concat catStateActions;
    group::ActionDiT actionDiT;
    vai::node::Slice actionRows;
    vai::node::Linear actionDecoder;
    vai::node::Linear velocityHead;

    eva::Buffer causalMask;
    eva::Buffer imageIndex;       // the image tokens' rows
    eva::Buffer tokenPositions;   // [T, 3], each token's MRoPE (t, h, w)

    // What the prefill leaves for the denoise steps.
    vai::Tensor stateFeatures;   // [1, action.embedDim]
    std::vector<vai::Tensor> crossK, crossV;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , actionChunk(runtimeCfg.actionChunk ? runtimeCfg.actionChunk : modelCfg.actionChunk)
    , visionEncoder({
          .base = modelCfg.vision,
          .patchSize = modelCfg.patchSize,
          .mergeSize = modelCfg.mergeSize,
          .deepstack = modelCfg.deepstack,
          .outDim = modelCfg.language.embedDim,
      })
    , embedding({
          .vocabSize = modelCfg.vocabSize,
          .embedDim = modelCfg.language.embedDim,
      })
    , languageEncoder({
          .base = modelCfg.language,
          .deepstackCount = uint32_t(modelCfg.deepstack.size()),
      })
    , vlln({ .eps = modelCfg.context.normEps })
    , vlSelfAttention({ .base = modelCfg.context })
    , stateEncoder({
          .inDim = modelCfg.stateDim,
          .hiddenDim = modelCfg.hiddenDim,
          .outDim = modelCfg.action.embedDim,
          .actType = vai::ActType::Relu,
      })
    , stepTable({ .numRows = runtimeCfg.denoiseSteps })
    , ditCond({ .start = 0, .count = modelCfg.condRows() })
    , timeBias({ .start = modelCfg.condRows() })
    , positions({ .start = modelCfg.condRows() + 1, .count = actionChunk })
    , actionEncoder({ .actionDim = modelCfg.actionDim, .embedDim = modelCfg.action.embedDim })
    , actionDiT({ .base = modelCfg.action, .outDim = modelCfg.hiddenDim })
    , actionRows({ .start = 1, .count = actionChunk })   // the state token leads
    , actionDecoder({
          .inDim = modelCfg.hiddenDim,
          .outDim = modelCfg.hiddenDim,
          .actType = vai::ActType::Relu,
      })
    , velocityHead({
          .inDim = modelCfg.hiddenDim,
          .outDim = modelCfg.actionDim,
          .acceptResidual = true,
          .scalarScale = 1.0f / runtimeCfg.denoiseSteps,
      })
    {
        const Embodiment& emb = modelCfg.embodiment;
        VAI_ASSERT(emb.stateWidth() <= modelCfg.stateDim);
        VAI_ASSERT(emb.actionWidth() <= modelCfg.actionDim);

        const uint32_t crossBlocks = modelCfg.crossBlocks();
        crossKv.reserve(crossBlocks);
        for (uint32_t j = 0; j < crossBlocks; ++j)
            crossKv.emplace_back(group::KvProjection::Config{
                .base = modelCfg.action,
                .contextDim = modelCfg.context.embedDim,
            });
        crossK.resize(crossBlocks);
        crossV.resize(crossBlocks);

        // clang-format off
        input("inTokenIds") - embedding -   "in0"/imageCopy;
        input("inImages") - visionEncoder - "in1"/imageCopy;
        imageCopy - languageEncoder - vlln - vlSelfAttention;

        for (size_t j = 0; j < modelCfg.deepstack.size(); ++j)
        {
            const std::string tap = "deep" + std::to_string(j);
            visionEncoder/tap - tap/languageEncoder;
        }

        input("inImageRows") - "indices"/imageTokens;
        vlSelfAttention -                imageTokens;
        input("inTextRows")  - "indices"/textTokens;
        vlSelfAttention -                textTokens;

        for (uint32_t j = 0; j < crossBlocks; ++j)
        {
            const std::string n = std::to_string(j);
            (group::ActionDiT::readsImages(j) ? imageTokens : textTokens) - crossKv[j];
            crossKv[j]/"K" - output("outCrossK" + n);
            crossKv[j]/"V" - output("outCrossV" + n);

            input("inCrossK" + n) - ("K" + n)/actionDiT;
            input("inCrossV" + n) - ("V" + n)/actionDiT;
        }

        input("inState") - stateEncoder - output("outStateFeatures");

        input("inStateFeatures") -           "in0"/catStateActions;
        input("inActions") - actionEncoder - "in1"/catStateActions;
        input("inActions") -                            "residual"/velocityHead;
        catStateActions - actionDiT - actionRows - actionDecoder - velocityHead - output("outActions");

        input("inActions") - stepTable;
        stepTable - ditCond -   "cond"/actionDiT;
        stepTable - timeBias -   "timeBias"/actionEncoder;
        stepTable - positions - "positions"/actionEncoder;
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        languageEncoder.setCausalMask(causalMask);

        imageIndex = hostBuffer(runtimeCfg.maxTokens);
        imageCopy.setIndex(imageIndex);
        languageEncoder.setImageIndex(imageIndex);

        tokenPositions = hostBuffer(runtimeCfg.maxTokens * 3);
        languageEncoder.setPositions(tokenPositions);

        velocityHead.setODtype(vai::Dtype::Fp32, dtypeKey());
    }

    // Input: images [B, C, H, W], every camera frame of the observation, H and W
    //        multiples of 32. promptTokenIds [T], on the host. state [1, stateDim],
    //        normalized and padded.
    // Images must match placeholder blocks in prompt order.
    void prefill(const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state)
    {
        VAI_ASSERT(promptTokenIds.hasHostData());

        const auto& shape = images.shape();
        const uint32_t pixelsPerToken = modelCfg.patchSize * modelCfg.mergeSize;
        VAI_ASSERT(shape.size() == 4 && shape[0] == modelCfg.embodiment.frameCount());
        VAI_ASSERT(shape[1] == 3);
        VAI_ASSERT(shape[2] % pixelsPerToken == 0 && shape[3] % pixelsPerToken == 0);

        const uint32_t total = promptTokenIds.shape()[0];
        VAI_ASSERT(total <= runtimeCfg.maxTokens);

        sync();   // The GPU may still be reading the positions and imageIndex.

        // A text token takes the next position on all three axes. An image's tokens
        // share t, spread over h and w by their row and column of its th x tw token
        // grid, and move the text after them on by the longer side.
        const uint32_t* ids = static_cast<const uint32_t*>(promptTokenIds.hostData());
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        uint32_t* index = (uint32_t*)imageIndex.map();
        const uint32_t imageCount = shape[0];
        const uint32_t th = shape[2] / pixelsPerToken;
        const uint32_t tw = shape[3] / pixelsPerToken;
        const uint32_t tokensPerImage = th * tw;

        std::vector<uint32_t> imageRows, textRows;
        uint32_t p = 0;
        uint32_t image = 0;
        for (uint32_t n = 0; n < total;)
        {
            if (ids[n] != modelCfg.imageTokenId)
            {
                uint32_t* at = pos + 3 * size_t(n);
                at[0] = at[1] = at[2] = p++;
                textRows.push_back(n);
                ++n;
                continue;
            }

            if (imageCount == image || total - n < tokensPerImage ||
                !std::all_of(
                    ids + n, ids + n + tokensPerImage, [&](uint32_t id) { return id == modelCfg.imageTokenId; }))
                throw std::runtime_error("GR00T N1.7 image placeholders do not match the image batch");

            for (uint32_t r = 0; r < th; ++r)
                for (uint32_t c = 0; c < tw; ++c)
                {
                    const uint32_t k = n + r * tw + c;
                    uint32_t* at = pos + 3 * size_t(k);
                    at[0] = p;
                    at[1] = p + r;
                    at[2] = p + c;
                    *index++ = k;
                    imageRows.push_back(k);
                }

            p += std::max(th, tw);
            n += tokensPerImage;
            ++image;
        }

        if (image != imageCount || textRows.empty())
            throw std::runtime_error("GR00T N1.7 image placeholders do not match the image batch");

        visionEncoder.setGridWidth(tw * modelCfg.mergeSize);

        vai::TensorRefDict outputs = { { "outStateFeatures", &stateFeatures } };
        for (size_t j = 0; j < crossK.size(); ++j)
        {
            outputs.emplace("outCrossK" + std::to_string(j), &crossK[j]);
            outputs.emplace("outCrossV" + std::to_string(j), &crossV[j]);
        }

        // clang-format off
        (*this)({
            { "inImages", images },
            { "inTokenIds", promptTokenIds },
            { "inImageRows", vai::Tensor({ uint32_t(imageRows.size()) }).setData(imageRows.data()) },
            { "inTextRows", vai::Tensor({ uint32_t(textRows.size()) }).setData(textRows.data()) },
            { "inState", state },
        }, std::move(outputs), false);
        // clang-format on
    }

    // Rows one denoise step reads: the condition, the action encoder's time bias and
    // its position rows.
    uint32_t stepRows() const { return modelCfg.condRows() + 1 + actionChunk; }

    // Input: action [actionChunk, actionDim], initialized with noise.
    // Output: denoised actions in the same GPU tensor.
    void decode(vai::Tensor* action)
    {
        VAI_ASSERT(action);

        sync();   // The GPU may still be reading stepTable's counter.
        stepTable.rewind();

        for (uint32_t step = 0; step < runtimeCfg.denoiseSteps; ++step)
        {
            vai::TensorDict inputs = { { "inActions", *action }, { "inStateFeatures", stateFeatures } };
            for (size_t j = 0; j < crossK.size(); ++j)
            {
                inputs.emplace("inCrossK" + std::to_string(j), crossK[j]);
                inputs.emplace("inCrossV" + std::to_string(j), crossV[j]);
            }

            (*this)(std::move(inputs), { { "outActions", action } }, false);
        }
    }

private:
    eva::Buffer hostBuffer(uint32_t words)
    {
        return device().createBuffer({
            .size = words * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
    }
};


}   // namespace model::experimental::gr00t17

#endif   // EXPERIMENTAL_GR00T17_NET_H
