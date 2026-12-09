/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        GR00T N1.7 (3B VLA — Cosmos-Reason2-2B cut to 16 blocks and a
               flow-matching DiT action head)
=============================================================================*/

#ifndef EXPERIMENTAL_GR00T17_NET_H
#define EXPERIMENTAL_GR00T17_NET_H

#include "config.h"
#include "groups/action.h"
#include "groups/language.h"
#include "groups/vision.h"
#include "vai/groups/feed-forward.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/cyclic-table-reader.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/index-select.h"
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


// The loader stacks to_q, to_k and to_v into one weight, hence the Fused layout.
using VlSelfAttention = vai::group::Transformer<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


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

    constexpr uint32_t crossBlocks() const { return action.nBlocks / 2; }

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
    std::vector<uint32_t> promptTokenIds;   // the prompt, its image placeholders expanded
    uint32_t imageWidth = 0;                // every camera frame's, a multiple of 32
    uint32_t imageHeight = 0;               // ... and its height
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
    vai::node::TokenEmbedding embedding;
    vai::node::IndexCopy imageCopy;
    group::LanguageEncoder languageEncoder;

    vai::node::LayerNorm vlln;         // the action head's norm on the backbone's tokens
    VlSelfAttention vlSelfAttention;   // no position encoding, no mask: a set of tokens
    vai::node::IndexSelect textTokens;
    vai::node::IndexSelect imageTokens;
    group::KvProjection textKv;                     // K / V of the cross-attention blocks reading the text
    group::KvProjection imageKv;                    // ... and of those reading the images
    std::vector<vai::node::Slice> sliceK, sliceV;   // cross block j's K / V heads of its context's projection

    vai::group::FeedForward stateEncoder;

    vai::node::CyclicTableReader stepTable;
    vai::node::Slice ditCond;
    vai::node::Slice timeBias;
    vai::group::FeedForward actionEncoder;   // fc1 W1 and W2's action half folded, timeBias its bias; fc2 W3
    vai::node::Concat catStateActions;
    group::ActionDiT actionDiT;
    vai::group::FeedForward actionDecoder;   // fc1 proj_out_2 folded in; the velocity v, then x + v / denoiseSteps

    eva::Buffer causalMask;
    eva::Buffer imageIndex;       // the image tokens' rows
    eva::Buffer textIndex;        // the text tokens' rows
    eva::Buffer tokenPositions;   // [T, 3], each token's MRoPE (t, h, w)

    vai::Tensor promptTokens;   // [T] runtimeCfg's prompt, which every prefill reads

    // What the prefill leaves for the denoise steps.
    vai::Tensor stateFeatures;           // [1, action.embedDim]
    vai::Tensor textKvOut, imageKvOut;   // textKv's and imageKv's outputs

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg)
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
    , vlln({ .eps = modelCfg.context.normEps, .inPlace = true })
    , vlSelfAttention({ .base = modelCfg.context })
    , textKv({
          .base = modelCfg.action,
          .contextDim = modelCfg.context.embedDim,
          .blocks = modelCfg.crossBlocks() / 2,
      })
    , imageKv({
          .base = modelCfg.action,
          .contextDim = modelCfg.context.embedDim,
          .blocks = modelCfg.crossBlocks() / 2,
      })
    , stateEncoder({
          .inDim = modelCfg.stateDim,
          .hiddenDim = modelCfg.hiddenDim,
          .outDim = modelCfg.action.embedDim,
          .actType = vai::ActType::Relu,
      })
    , stepTable({ .numRows = runtimeCfg.denoiseSteps })
    , ditCond({ .start = 0, .count = modelCfg.condRows() })
    , timeBias({ .start = modelCfg.condRows() })
    , actionEncoder({
          .inDim = modelCfg.actionDim,
          .hiddenDim = modelCfg.action.embedDim,
          .outDim = modelCfg.action.embedDim,
          .actType = vai::ActType::Silu,
      })
    , actionDiT({
          .base = modelCfg.action,
          .actionChunk = actionChunk,
      })
    , actionDecoder({
          .inDim = modelCfg.action.embedDim,
          .hiddenDim = modelCfg.hiddenDim,
          .outDim = modelCfg.actionDim,
          .actType = vai::ActType::Relu,
          .scalarScale = 1.0f / runtimeCfg.denoiseSteps,
      })
    {
        const Embodiment& emb = modelCfg.embodiment;
        VAI_ASSERT(emb.stateWidth() <= modelCfg.stateDim);
        VAI_ASSERT(emb.actionWidth() <= modelCfg.actionDim);

        // Cross block j reads the text when j is even and the images when odd, as the
        // (j / 2)-th block of that context's projection.
        const uint32_t crossBlocks = modelCfg.crossBlocks();
        sliceK.reserve(crossBlocks);
        sliceV.reserve(crossBlocks);
        for (uint32_t j = 0; j < crossBlocks; ++j)
        {
            const group::KvProjection& kv = j % 2 ? imageKv : textKv;
            sliceK.emplace_back(vai::node::Slice::Config{ .start = kv.kHead(j / 2), .count = kv.H });
            sliceV.emplace_back(vai::node::Slice::Config{ .start = kv.vHead(j / 2), .count = kv.H });
        }

        // clang-format off
        input("inImages") -       visionEncoder - "src"/imageCopy;
        input("inPromptTokenIds") - embedding - "in0"/imageCopy - languageEncoder;
        for (size_t j = 0; j < modelCfg.deepstack.size(); ++j)
        {
            const std::string tap = "deep" + std::to_string(j);
            visionEncoder/tap - tap/languageEncoder;
        }

        languageEncoder - vlln - vlSelfAttention;
        vlSelfAttention - textTokens  - textKv  - output("outTextKv");
        vlSelfAttention - imageTokens - imageKv - output("outImageKv");

        input("inState") - stateEncoder - output("outStateFeatures");

        // The action decode, i.e. the denoise steps, starts here.
        for (uint32_t j = 0; j < crossBlocks; ++j)
        {
            const std::string n = std::to_string(j);
            const char* kv = j % 2 ? "inImageKv" : "inTextKv";
            input(kv) - sliceK[j] - ("K" + n)/actionDiT;
            input(kv) - sliceV[j] - ("V" + n)/actionDiT;
        }

        input("inActions") - stepTable;
        stepTable - timeBias - "bias"/actionEncoder.fc1;
        stepTable - ditCond - "cond"/actionDiT;

        input("inStateFeatures") -                      "in0"/catStateActions;
        input("inActions") -            actionEncoder - "in1"/catStateActions;
        catStateActions - actionDiT -   actionDecoder - output("outActions");
        input("inActions") - "residual"/actionDecoder;
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        languageEncoder.setCausalMask(causalMask);

        imageIndex = hostBuffer(runtimeCfg.maxTokens);
        imageCopy.setIndex(imageIndex);
        languageEncoder.setImageIndex(imageIndex);
        textIndex = hostBuffer(runtimeCfg.maxTokens);

        tokenPositions = hostBuffer(runtimeCfg.maxTokens * 3);
        languageEncoder.setPositions(tokenPositions);

        actionDecoder.fc2.setODtype(vai::Dtype::Fp32, dtypeKey());

        init();
    }

    // Lays out what runtimeCfg's prompt and image size fix, for every prefill to read:
    // each token's MRoPE position, the image and text tokens' rows, and the ViT's grid
    // width. The constructor calls it; call it again after changing either.
    void init()
    {
        const std::vector<uint32_t>& promptIds = runtimeCfg.promptTokenIds;
        const uint32_t total = uint32_t(promptIds.size());
        VAI_ASSERT(total > 0 && total <= runtimeCfg.maxTokens);

        const uint32_t pixelsPerToken = modelCfg.patchSize * modelCfg.mergeSize;
        VAI_ASSERT(runtimeCfg.imageWidth % pixelsPerToken == 0 && runtimeCfg.imageHeight % pixelsPerToken == 0);

        sync();   // The GPU may still be reading the positions and the indexes.

        // A text token takes the next position on all three axes. An image's tokens
        // share t, spread over h and w by their row and column of its th x tw token
        // grid, and move the text after them on by the longer side.
        const uint32_t* ids = promptIds.data();
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        uint32_t* imageRows = (uint32_t*)imageIndex.map();
        uint32_t* textRows = (uint32_t*)textIndex.map();
        const uint32_t imageCount = modelCfg.embodiment.frameCount();
        const uint32_t th = runtimeCfg.imageHeight / pixelsPerToken;
        const uint32_t tw = runtimeCfg.imageWidth / pixelsPerToken;
        const uint32_t tokensPerImage = th * tw;

        uint32_t textCount = 0;
        uint32_t p = 0;
        uint32_t image = 0;
        for (uint32_t n = 0; n < total;)
        {
            if (ids[n] != modelCfg.imageTokenId)
            {
                uint32_t* at = pos + 3 * size_t(n);
                at[0] = at[1] = at[2] = p++;
                textRows[textCount++] = n;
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
                    *imageRows++ = k;
                }

            p += std::max(th, tw);
            n += tokensPerImage;
            ++image;
        }

        if (image != imageCount || textCount == 0)
            throw std::runtime_error("GR00T N1.7 image placeholders do not match the image batch");

        visionEncoder.setGridWidth(tw * modelCfg.mergeSize);
        textTokens.setIndex(textIndex, textCount);
        imageTokens.setIndex(imageIndex, imageCount * tokensPerImage);

        promptTokens = vai::Tensor({ total }).setData(ids);
    }

    // Input: images [B, C, H, W], every camera frame of the observation, H and W
    //        runtimeCfg's. state [1, stateDim], normalized and padded.
    // Images must match the prompt's placeholder blocks in order.
    void prefill(const vai::Tensor& images, const vai::Tensor& state)
    {
        const auto& shape = images.shape();
        VAI_ASSERT(shape.size() == 4 && shape[0] == modelCfg.embodiment.frameCount());
        VAI_ASSERT(shape[1] == 3 && shape[2] == runtimeCfg.imageHeight && shape[3] == runtimeCfg.imageWidth);

        // clang-format off
        (*this)({
            { "inImages", images },
            { "inPromptTokenIds", promptTokens },
            { "inState", state },
        }, {
            { "outStateFeatures", &stateFeatures },
            { "outTextKv", &textKvOut },
            { "outImageKv", &imageKvOut },
        }, false);
        // clang-format on
    }

    // Rows one denoise step reads: the condition and the action encoder's time bias.
    uint32_t stepRows() const { return modelCfg.condRows() + 1; }

    // Input: action [actionChunk, actionDim], initialized with noise.
    // Output: denoised actions in the same GPU tensor.
    void decode(vai::Tensor* action)
    {
        VAI_ASSERT(action);

        sync();   // The GPU may still be reading stepTable's counter.
        stepTable.rewind();

        for (uint32_t step = 0; step < runtimeCfg.denoiseSteps; ++step)
        {
            vai::TensorDict inputs = {
                { "inActions", *action },
                { "inStateFeatures", stateFeatures },
                { "inTextKv", textKvOut },
                { "inImageKv", imageKvOut },
            };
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
