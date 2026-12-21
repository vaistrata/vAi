/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        GR00T N1.7 (3B VLA — Cosmos-Reason2-2B cut to 16 blocks and a
               flow-matching DiT action head)
=============================================================================*/

#ifndef PRODUCTION_GR00T17_NET_H
#define PRODUCTION_GR00T17_NET_H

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


namespace model::production::gr00t17 {


using VlSelfAttention = vai::group::Transformer<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


struct ModelConfig
{
    const char* variant;     // checkpoint folder under data/ckpts/gr00t17/nvidia/
    Embodiment embodiment;   // the robot: its weight slices, pre- and post-processing
    uint32_t patchSize = 16;
    uint32_t mergeSize = 2;   // patches per image token side
    uint32_t vocabSize = 151936;
    std::array<uint32_t, 3> deepstack = { 5, 11, 17 };   // the vision blocks feeding language blocks 0, 1 and 2
    uint32_t stateDim = 132;                             // the state's width, padded
    uint32_t actionDim = 132;                            // one action's width, padded
    uint32_t actionChunk = 40;
    uint32_t hiddenDim = 1024;   // the state encoder's and the action decoder's hidden width

    vai::TransformerConfig vision = vm(24, 1024, 4096);
    vai::TransformerConfig language = lm(16, 2048, 6144);   // Cosmos-Reason2-2B's first 16 blocks
    vai::TransformerConfig context = head(4, 2048, 8192);   // the VL self-attention over the backbone's tokens
    vai::TransformerConfig action = head(32, 1536, 6144);

    // Rows of the DiT's condition: scale and shift of every block's first norm, then
    // scale and shift of its final norm.
    constexpr uint32_t condRows() const { return 2 * action.nBlocks + 2; }

    constexpr uint32_t crossBlocks() const { return action.nBlocks / 2; }

    // Tokens one camera frame turns into: its vision input in patchSize x mergeSize tiles.
    constexpr uint32_t tokensPerImage() const
    {
        const ImageSize size = embodiment.visionInputSize();
        const uint32_t pixels = patchSize * mergeSize;
        return (size.width / pixels) * (size.height / pixels);
    }

    // The chat template's tokens (processing.h's chatPrompt).
    static const uint32_t promptHeadTokens = 3;    // <|im_start|> user \n, ahead of the first image
    static const uint32_t imageWrapTokens = 2;     // <|vision_start|> and <|vision_end|>, around each image
    static const uint32_t imageTokenId = 151655;   // <|image_pad|>, one placeholder per image token

    // The first prompt token past the last image.
    constexpr uint32_t imagesEnd() const
    {
        return promptHeadTokens + embodiment.frameCount() * (imageWrapTokens + tokensPerImage());
    }

    static constexpr ModelConfig get(std::string_view embodiment)
    {
        return {
            .variant = "3B",
            .embodiment = findEmbodiment(embodiment),
        };
    }

private:
    // The axial 2D RoPE's tiles are mergeSize x mergeSize.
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

    // Shared by the VL self-attention and the DiT. Neither closes with a plain norm: the VL
    // self-attention ends on its last block, and the DiT's closing norm is its own, set by
    // the timestep.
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
    uint32_t actionChunk = 0;    // 0: the model's trained chunk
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
    vai::Tensor imageIndex;       // every image token's row
    vai::Tensor textIndex;        // every text token's row; a prefill reads as many as its prompt has
    eva::Buffer tokenPositions;   // [maxTokens, 3], each token's MRoPE (t, h, w)

    // What the prefill leaves for the denoise steps.
    vai::Tensor stateFeatures;   // [1, action.embedDim]
    vai::Tensor textKvOut, imageKvOut;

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
        input("inImages") - visionEncoder -     "src"/imageCopy;
        input("inPromptTokenIds") - embedding - "in0"/imageCopy - languageEncoder;
        for (size_t j = 0; j < modelCfg.deepstack.size(); ++j)
        {
            const std::string tap = "deep" + std::to_string(j);
            visionEncoder/tap - tap/languageEncoder;
        }

        languageEncoder - vlln - vlSelfAttention;
        vlSelfAttention - textTokens  - textKv  - output("outTextKv", config().oDefaultDtype);
        vlSelfAttention - imageTokens - imageKv - output("outImageKv", config().oDefaultDtype);

        input("inState") - stateEncoder - output("outStateFeatures", config().oDefaultDtype);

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

        input("inStateFeatures") -                    "in0"/catStateActions;
        input("inActions") -          actionEncoder - "in1"/catStateActions;
        catStateActions - actionDiT - actionDecoder - output("outActions");
        input("inActions") -  "shift"/actionDecoder;
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        tokenPositions = hostBuffer(runtimeCfg.maxTokens * 3);

        visionEncoder.setGridWidth(modelCfg.embodiment.visionInputSize().width / modelCfg.patchSize);
        languageEncoder.setCausalMask(causalMask);
        languageEncoder.setPositions(tokenPositions);

        writeConstantBuffer();
    }

    // Writes the prompt layout every prefill reads: each token's MRoPE position and the
    // image and text tokens' rows. The task's rows and positions run on to maxTokens, so a
    // prompt of any length reads them as they are.
    void writeConstantBuffer()
    {
        const ImageSize input = modelCfg.embodiment.visionInputSize();
        const uint32_t pixelsPerToken = modelCfg.patchSize * modelCfg.mergeSize;
        const uint32_t th = input.height / pixelsPerToken;
        const uint32_t tw = input.width / pixelsPerToken;
        const uint32_t frames = modelCfg.embodiment.frameCount();
        VAI_ASSERT(modelCfg.imagesEnd() < runtimeCfg.maxTokens);

        // A text token takes the next position on all three axes. An image's tokens
        // share t, spread over h and w by their row and column of its th x tw token
        // grid, and move the text after them on by the longer side.
        auto* pos = (std::array<uint32_t, 3>*)tokenPositions.map();
        std::vector<uint32_t> imageRows(frames * th * tw);
        std::vector<uint32_t> textRows(runtimeCfg.maxTokens - imageRows.size());
        uint32_t* imageRow = imageRows.data();
        uint32_t* textRow = textRows.data();
        uint32_t p = 0;
        const auto text = [&](uint32_t n) {
            pos[n] = { p, p, p++ };
            *textRow++ = n;
        };
        const auto image = [&](uint32_t n, uint32_t r, uint32_t c) {
            pos[n] = { p, p + r, p + c };
            *imageRow++ = n;
        };

        uint32_t n = 0;
        for (; n < ModelConfig::promptHeadTokens; ++n)
            text(n);
        for (uint32_t f = 0; f < frames; ++f)
        {
            text(n++);
            for (uint32_t r = 0; r < th; ++r)
                for (uint32_t c = 0; c < tw; ++c)
                    image(n++, r, c);
            p += std::max(th, tw);
            text(n++);
        }
        for (; n < runtimeCfg.maxTokens; ++n)
            text(n);

        imageIndex = vai::Tensor({ uint32_t(imageRows.size()) }).setData(imageRows.data());
        textIndex = vai::Tensor({ uint32_t(textRows.size()) }).setData(textRows.data());
        
        imageCopy.setIndex(imageIndex);
        languageEncoder.setImageIndex(imageIndex);
        imageTokens.setIndex(imageIndex);
    }

    // Input: images [B, C, H, W], every camera frame of the observation, H and W the
    //        embodiment's vision input size. promptTokenIds [T], on the host.
    //        state [1, stateDim], normalized and padded.
    // The prompt follows writeConstantBuffer()'s layout. A prompt not yet uploaded (a new tensor, or new
    // data set on it) is checked against the layout; one already uploaded costs nothing.
    void prefill(const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state)
    {
        const uint32_t frames = modelCfg.embodiment.frameCount();
        const auto& shape = images.shape();
        VAI_ASSERT(shape.size() == 4 && shape[0] == frames && shape[1] == 3);
        VAI_ASSERT(shape[2] == modelCfg.embodiment.visionInputSize().height);
        VAI_ASSERT(shape[3] == modelCfg.embodiment.visionInputSize().width);
        VAI_ASSERT(promptTokenIds.hasHostData());

        const uint32_t total = promptTokenIds.shape()[0];
        const uint32_t imageTokenCount = frames * modelCfg.tokensPerImage();
        VAI_ASSERT(modelCfg.imagesEnd() < total && total <= runtimeCfg.maxTokens);
        if (!promptTokenIds.hostUploaded())
            checkPrompt(static_cast<const uint32_t*>(promptTokenIds.hostData()), total);
        textTokens.setIndex(textIndex.view({ total - imageTokenCount }, 0));

        // clang-format off
        (*this)({
            { "inImages", images },
            { "inPromptTokenIds", promptTokenIds },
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

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;

private:
    // Checks a new prompt's image placeholders sit where writeConstantBuffer() laid them out.
    void checkPrompt(const uint32_t* ids, uint32_t total) const
    {
        const uint32_t head = ModelConfig::promptHeadTokens;
        const uint32_t block = ModelConfig::imageWrapTokens + modelCfg.tokensPerImage();
        const uint32_t imagesEnd = modelCfg.imagesEnd();
        for (uint32_t n = 0; n < total; ++n)
        {
            const uint32_t i = n - head;
            const bool image = head <= n && n < imagesEnd && i % block != 0 && i % block != block - 1;
            if ((ids[n] == ModelConfig::imageTokenId) != image)
                throw std::runtime_error("GR00T N1.7 image placeholders do not sit where the chat template puts them");
        }
    }

    eva::Buffer hostBuffer(uint32_t words)
    {
        return device().createBuffer({
            .size = words * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps =
                eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
                eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
    }
};


}   // namespace model::production::gr00t17

#endif   // PRODUCTION_GR00T17_NET_H
