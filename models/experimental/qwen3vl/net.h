/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        Qwen3-VL (2B / 4B / 8B, Instruct)
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN3VL_NET_H
#define EXPERIMENTAL_QWEN3VL_NET_H

#include "groups/vision-encoder.h"
#include "groups/transformer.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/token-embedding.h"
#include "vai/nodes/topk-sampling.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::qwen3vl {


struct ModelConfig
{
    const char* variant;                   // checkpoint folder under data/ckpts/qwen3vl/qwen/
    uint32_t patchSize = 16;
    uint32_t mergeSize = 2;                // patches per image token side
    uint32_t vocabSize = 151936;
    uint32_t imageTokenId = 151655;        // <|image_pad|>, one placeholder per image token
    uint32_t maxTrainedContext = 262144;   // the trained context, which caps the KV cache
    std::array<uint32_t, 3> deepstack;     // the vision blocks feeding decoder blocks 0, 1 and 2
    bool tiedHead;                         // lmHead shares the token embedding's weights

    vai::TransformerConfig vision;
    vai::TransformerConfig language;

    static constexpr ModelConfig _2B()
    {
        return {
            .variant = "2B",
            .deepstack = { 5, 11, 17 },
            .tiedHead = true,
            .vision = vm(24, 1024, 4096),
            .language = lm(28, 2048, 16, 6144),
        };
    }
    static constexpr ModelConfig _4B()
    {
        return {
            .variant = "4B",
            .deepstack = { 5, 11, 17 },
            .tiedHead = true,
            .vision = vm(24, 1024, 4096),
            .language = lm(36, 2560, 32, 9728),
        };
    }
    static constexpr ModelConfig _8B()
    {
        return {
            .variant = "8B",
            .deepstack = { 8, 16, 24 },
            .tiedHead = false,
            .vision = vm(27, 1152, 4304),
            .language = lm(36, 4096, 32, 12288),
        };
    }

private:
    // The axial 2D RoPE's tiles are mergeSize x mergeSize. The image size is the run's,
    // so the weights pin none.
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

    static constexpr vai::TransformerConfig lm(
        uint32_t nBlocks, uint32_t embedDim, uint32_t numQHeads, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = 128,
            .numQHeads = numQHeads,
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
};


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;
    uint32_t maxRuntimeContext = uint32_t(-1);
    uint32_t imageSize = 768;   // every image is squashed to this square, a multiple of 32
};


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;

    group::VisionEncoder visionEncoder;
    vai::node::IndexCopy imageCopy;

    vai::node::TokenEmbedding embedding;
    group::Transformer decoder;
    vai::node::Linear lmHead;
    vai::node::TopKSampling topkSampling;

    eva::Buffer causalMask;
    vai::Tensor imageIndex;       // the image tokens' rows in this forward, fed as inImageIndex
    eva::Buffer tokenPositions;   // [T, 3], each token's MRoPE (t, h, w)

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
    , visionEncoder({
          .base = modelCfg.vision,
          .patchSize = modelCfg.patchSize,
          .mergeSize = modelCfg.mergeSize,
          .deepstack = modelCfg.deepstack,
          .imageSize = runtimeCfg.imageSize,
          .outDim = modelCfg.language.embedDim,
      })
    , embedding({
          .vocabSize = modelCfg.vocabSize,
          .embedDim = modelCfg.language.embedDim,
      })
    , decoder({
          .base = modelCfg.language,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .deepstackCount = uint32_t(modelCfg.deepstack.size()),
      })
    , lmHead({ .inDim = modelCfg.language.embedDim, .outDim = modelCfg.vocabSize })
    {
        this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

        // clang-format off
        input("inTokenIds") - embedding -   "in0"/imageCopy;
        input("inImages") - visionEncoder - "src"/imageCopy;
        input("inImageIndex") -             "index"/imageCopy;
        imageCopy - decoder - lmHead - topkSampling - output("nextTokenId");

        for (size_t j = 0; j < modelCfg.deepstack.size(); ++j)
        {
            const std::string tap = "deep" + std::to_string(j);
            visionEncoder/tap - tap/decoder;
            input("inImageIndex") - ("deepIndex" + std::to_string(j))/decoder;
        }
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);

        tokenPositions = hostBuffer(maxRuntimeContext * 3);
        decoder.setPositions(tokenPositions);

        visionEncoder.setGridWidth(visionEncoder.patchesPerSide);
    }

    uint32_t tokensSoFar_ = 0;
    uint32_t nextPosition_ = 0;   // the MRoPE position the next text token takes

    // Input: images [B, C, S, S]; empty for text only. promptTokenIds [T], on the host.
    // Output: nextTokenId [1], the first generated token.
    // Images must match placeholder blocks in prompt order.
    void prefill(const vai::Tensor& images, const vai::Tensor& promptTokenIds, vai::Tensor* nextTokenId)
    {
        VAI_ASSERT(nextTokenId);
        VAI_ASSERT(promptTokenIds.hasHostData());

        const uint32_t total = promptTokenIds.shape()[0];
        const auto& shape = images.shape();
        const uint32_t imageCount = images.validShape() ? shape[0] : 0;
        VAI_ASSERT(tokensSoFar_ + total <= maxRuntimeContext);

        if (imageCount > 0)
        {
            VAI_ASSERT(shape.size() == 4);
            VAI_ASSERT(shape[1] == 3);
            VAI_ASSERT(shape[2] == runtimeCfg.imageSize && shape[3] == runtimeCfg.imageSize);
        }

        sync();   // The GPU may still be reading the positions.

        // A text token takes the next position on all three axes. An image's tokens
        // share t, spread over h and w by their row and column of its th x tw token
        // grid, and move the text after them on by the longer side.
        const uint32_t* ids = static_cast<const uint32_t*>(promptTokenIds.hostData());
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        uint32_t p = nextPosition_;
        uint32_t image = 0;
        const uint32_t pixelsPerToken = modelCfg.patchSize * modelCfg.mergeSize;
        const uint32_t th = imageCount > 0 ? shape[2] / pixelsPerToken : 0;
        const uint32_t tw = imageCount > 0 ? shape[3] / pixelsPerToken : 0;
        const uint32_t tokensPerImage = th * tw;
        std::vector<uint32_t> rows(imageCount * tokensPerImage);
        uint32_t* row = rows.data();

        for (uint32_t n = 0; n < total;)
        {
            if (ids[n] != modelCfg.imageTokenId)
            {
                pos[3 * n] = pos[3 * n + 1] = pos[3 * n + 2] = p++;
                ++n;
                continue;
            }

            if (imageCount == image || total - n < tokensPerImage ||
                !std::all_of(
                    ids + n, ids + n + tokensPerImage, [&](uint32_t id) { return id == modelCfg.imageTokenId; }))
                throw std::runtime_error("Qwen3-VL image placeholders do not match the image batch");

            for (uint32_t r = 0; r < th; ++r)
                for (uint32_t c = 0; c < tw; ++c)
                {
                    const uint32_t k = n + r * tw + c;
                    pos[3 * k] = p;
                    pos[3 * k + 1] = p + r;
                    pos[3 * k + 2] = p + c;
                    *row++ = k;
                }

            p += std::max(th, tw);
            n += tokensPerImage;
            ++image;
        }

        if (image != imageCount)
            throw std::runtime_error("Qwen3-VL image placeholders do not match the image batch");
        if (imageCount > 0)
        {
            if (!imageIndex.isShapeOf(rows.size()))
                imageIndex = vai::Tensor({ uint32_t(rows.size()) });
            imageIndex.setData(rows.data());
        }

        nextPosition_ = p;
        step(images, promptTokenIds, nextTokenId);
    }

    // Input/output: inoutTokenId [1], previous token replaced by the next token.
    void decode(vai::Tensor* inoutTokenId)
    {
        VAI_ASSERT(inoutTokenId);

        sync();   // The GPU may still be reading the positions.
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        pos[0] = pos[1] = pos[2] = nextPosition_++;

        step({}, *inoutTokenId, inoutTokenId);
    }

    void resetCache()
    {
        sync();   // The GPU may still be reading the caches' counts.
        tokensSoFar_ = 0;
        nextPosition_ = 0;
        decoder.resetCache();
    }

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;

private:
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

    // Each call continues after the cached tokens: the caches advance their counts on the GPU.
    void step(const vai::Tensor& inImages, const vai::Tensor& inTokenIds, vai::Tensor* nextTokenId)
    {
        tokensSoFar_ += inTokenIds.shape()[0];

        vai::TensorRefDict outputs = { { "nextTokenId", nextTokenId } };

        vai::TensorDict inputs = { { "inTokenIds", inTokenIds } };
        if (inImages.validShape())
        {
            inputs.emplace("inImages", inImages);
            inputs.emplace("inImageIndex", imageIndex);
        }

        (*this)(std::move(inputs), std::move(outputs), false);
    }
};


}   // namespace model::experimental::qwen3vl

#endif   // EXPERIMENTAL_QWEN3VL_NET_H
