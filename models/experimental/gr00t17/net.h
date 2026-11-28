/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        GR00T N1.7 (3B VLA — Cosmos-Reason2-2B cut to 16 blocks and a
               flow-matching DiT action head)
=============================================================================*/

#ifndef EXPERIMENTAL_GR00T17_NET_H
#define EXPERIMENTAL_GR00T17_NET_H

#include "groups/action-dit.h"
#include "groups/action-encoder.h"
#include "groups/transformer.h"
#include "groups/vision-encoder.h"
#include "groups/vl-self-attention.h"
#include "nodes/index-select.h"
#include "vai/groups/feed-forward.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/cyclic-table-reader.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::gr00t17 {


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - GR00T N1.7 (3B VLA) - a Qwen3-VL backbone and a DiT action head
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;         // checkpoint folder under data/ckpts/gr00t17/nvidia/
    uint32_t maxTokens = 1024;   // backbone tokens, images and text
    uint32_t vocabSize = 151936;
    uint32_t imageTokenId = 151655;    // <|image_pad|>, the placeholder an image's tokens replace
    uint32_t numEmbodiments = 32;      // weight sets the state encoder, action encoder and decoder keep
    uint32_t stateDim = 132;           // the state, padded
    uint32_t actionDim = 132;          // one action, padded
    uint32_t actionHorizon = 40;       // actions one chunk carries
    uint32_t hiddenDim = 1024;         // the DiT's output, and the state encoder's and decoder's hidden width
    uint32_t timestepBuckets = 1000;   // the flow-matching time t in [0, 1) as an integer step

    VisionConfig vision = vm(24, 1024, 4096, { 5, 11, 17 });
    vai::TransformerConfig languageTrf = lm(16, 2048, 16, 6144);   // Cosmos-Reason2-2B's first 16 blocks
    vai::TransformerConfig vlTrf = {
        .nBlocks = 4,
        .embedDim = 2048,
        .headDim = 64,
        .numQHeads = 32,
        .numKVHeads = 32,
        .ffnHiddenDim = 8192,
        .ffnActType = vai::ActType::GeluTanh,
    };
    vai::TransformerConfig actionTrf = {
        .nBlocks = 32,
        .embedDim = 1536,
        .headDim = 48,
        .numQHeads = 32,
        .numKVHeads = 32,
        .ffnHiddenDim = 6144,
        .ffnActType = vai::ActType::GeluTanh,
    };

    // Rows of the DiT's condition: scale and shift of every block's first norm, then
    // scale and shift of its final norm.
    constexpr uint32_t condRows() const { return 2 * actionTrf.nBlocks + 2; }

    // Rows one denoise step reads: the condition, the action encoder's time bias and
    // its position rows.
    constexpr uint32_t stepRows() const { return condRows() + 1 + actionHorizon; }

    constexpr uint32_t crossBlocks() const { return (actionTrf.nBlocks + 1) / 2; }

    static constexpr ModelConfig _3B()
    {
        return {
            .variant = "3B",
        };
    }
};


struct RuntimeConfig
{
    uint32_t embodiment = 24;   // embodiment_id.json: 24 oxe_droid_relative_eef_relative_joint
    uint32_t denoiseSteps = 4;
};


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;

    group::VisionEncoder visionEncoder;
    vai::node::TokenEmbedding embedding;
    vai::node::IndexCopy imageCopy;
    group::Transformer languageEncoder;
    group::VlSelfAttention vlSelfAttention;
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
    eva::Buffer gridWidth;        // [1], patches per row of an image

    // What the prefill leaves for the denoise steps.
    vai::Tensor stateFeatures;   // [1, actionTrf.embedDim]
    std::vector<vai::Tensor> crossK, crossV;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , visionEncoder({ .base = modelCfg.vision, .outDim = modelCfg.languageTrf.embedDim })
    , embedding({
          .vocabSize = modelCfg.vocabSize,
          .embedDim = modelCfg.languageTrf.embedDim,
      })
    , languageEncoder({
          .base = modelCfg.languageTrf,
          .deepstackCount = uint32_t(modelCfg.vision.deepstack.size()),
      })
    , vlSelfAttention({ .base = modelCfg.vlTrf })
    , imageTokens({})
    , textTokens({})
    , stateEncoder({
          .inDim = modelCfg.stateDim,
          .hiddenDim = modelCfg.hiddenDim,
          .outDim = modelCfg.actionTrf.embedDim,
          .actType = vai::ActType::Relu,
      })
    , stepTable({ .numRows = runtimeCfg.denoiseSteps })
    , ditCond({ .start = 0, .count = modelCfg.condRows() })
    , timeBias({ .start = modelCfg.condRows() })
    , positions({ .start = modelCfg.condRows() + 1, .count = modelCfg.actionHorizon })
    , actionEncoder({ .actionDim = modelCfg.actionDim, .embedDim = modelCfg.actionTrf.embedDim })
    , actionDiT({ .base = modelCfg.actionTrf, .outDim = modelCfg.hiddenDim })
    , actionRows({ .start = 1, .count = modelCfg.actionHorizon })   // the state token leads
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
        const uint32_t crossBlocks = modelCfg.crossBlocks();
        crossKv.reserve(crossBlocks);
        for (uint32_t j = 0; j < crossBlocks; ++j)
            crossKv.emplace_back(group::KvProjection::Config{
                .base = modelCfg.actionTrf,
                .contextDim = modelCfg.vlTrf.embedDim,
            });
        crossK.resize(crossBlocks);
        crossV.resize(crossBlocks);

        // clang-format off
        input("inTokenIds") - embedding -   "in0"/imageCopy;
        input("inImages") - visionEncoder - "in1"/imageCopy;
        imageCopy - languageEncoder - vlSelfAttention;

        for (size_t j = 0; j < modelCfg.vision.deepstack.size(); ++j)
        {
            const std::string tap = "deep" + std::to_string(j);
            visionEncoder/tap - tap/languageEncoder;
        }

        vlSelfAttention - imageTokens;   input("inImageRows") - "indices"/imageTokens;
        vlSelfAttention - textTokens;    input("inTextRows")  - "indices"/textTokens;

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

        input("inActions") -                                       "residual"/velocityHead;
        input("inActions") - actionEncoder -                 "in1"/catStateActions;
        input("inStateFeatures") -                           "in0"/catStateActions;
        catStateActions - actionDiT - actionRows - actionDecoder - velocityHead - output("outActions");

        input("inActions") - stepTable;
        stepTable - ditCond -   "cond"/actionDiT;
        stepTable - timeBias -  "timeBias"/actionEncoder;
        stepTable - positions - "positions"/actionEncoder;
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        languageEncoder.setCausalMask(causalMask);

        imageIndex = hostBuffer(modelCfg.maxTokens);
        imageCopy.setIndex(imageIndex);
        languageEncoder.setImageIndex(imageIndex);

        tokenPositions = hostBuffer(modelCfg.maxTokens * 3);
        languageEncoder.setPositions(tokenPositions);

        gridWidth = vai::createKvCacheCounter(device());   // a host-visible uniform uint
        visionEncoder.setGridWidth(gridWidth);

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
        const uint32_t pixelsPerToken = modelCfg.vision.trf.patchSize * VisionConfig::mergeSize;
        VAI_ASSERT(shape.size() == 4 && shape[0] >= 1);
        VAI_ASSERT(shape[1] == modelCfg.vision.trf.imageChannels);
        VAI_ASSERT(shape[2] % pixelsPerToken == 0 && shape[3] % pixelsPerToken == 0);

        const uint32_t total = promptTokenIds.shape()[0];
        VAI_ASSERT(total <= modelCfg.maxTokens);

        sync();   // The GPU may still be reading the positions, imageIndex and gridWidth.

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
                pos[3 * n] = pos[3 * n + 1] = pos[3 * n + 2] = p++;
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
                    pos[3 * k] = p;
                    pos[3 * k + 1] = p + r;
                    pos[3 * k + 2] = p + c;
                    *index++ = k;
                    imageRows.push_back(k);
                }

            p += std::max(th, tw);
            n += tokensPerImage;
            ++image;
        }

        if (image != imageCount || textRows.empty())
            throw std::runtime_error("GR00T N1.7 image placeholders do not match the image batch");

        *(uint32_t*)gridWidth.map() = tw * VisionConfig::mergeSize;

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

    // Input: action [actionHorizon, actionDim], initialized with noise.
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
