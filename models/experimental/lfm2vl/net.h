/*=============================================================================
  Written by   zzennllee@gmail.com
  Model        LFM2.5-VL (450M / 1.6B / 3B)
=============================================================================*/

#ifndef EXPERIMENTAL_LFM2VL_NET_H
#define EXPERIMENTAL_LFM2VL_NET_H

#include "groups/decoder.h"
#include "groups/projector.h"
#include "processing.h"
#include "models/common.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/token-embedding.h"
#include "vai/nodes/topk-sampling.h"
#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>


namespace model::experimental::lfm2vl {


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - LFM2.5-VL (450M / 1.6B / 3B): SigLIP2 NaFlex and the LFM2 hybrid decoder
/////////////////////////////////////////////////////////////////////////////////////////
// The SigLIP2 tower, and the projector that hands its patches to the decoder.
// NaFlex takes any grid of 16-pixel patches, one image per pass, so the weights
// pin no resolution (imageSize 0); the position table is resized to each grid.
struct VisionConfig
{
    VisionTransformerConfig tower;
    uint32_t posTableSide = 16;      // the position table is posTableSide^2 rows
    uint32_t downsample = 2;         // pixel-unshuffle: one image token per f x f patches
    uint32_t projHiddenDim = 2048;   // projector_hidden_size
};


struct ModelConfig
{
    const char* variant;   // checkpoint folder under data/ckpts/lfm2vl/liquid/
    VisionConfig vision;
    vai::TransformerConfig trf;   // the decoder's attention block; the conv block shares its width, FFN and norm
    uint32_t vocabSize;
    uint32_t maxTrainedContext;
    uint32_t imageTokenId;   // <image>, one per image token of the prompt

    // The decoder interleaves two block kinds (layer_types): attention where a
    // bit of attentionBlocks is set, LFM2's gated short convolution elsewhere.
    uint64_t attentionBlocks;
    uint32_t convLen = 3;   // conv_L_cache
    ProcessorConfig processorCfg;

    bool isAttentionBlock(uint32_t i) const { return group::Decoder::isAttention(attentionBlocks, i); }

    static ModelConfig get(std::string_view variant)
    {
        if (variant == "450M")
            return {
                .variant = "450M",
                .vision = { .tower = siglip2Base16() },
                .trf = lfm2(16, 1024, 4608),
                .vocabSize = 65536,
                .maxTrainedContext = 128000,
                .imageTokenId = 396,
                .attentionBlocks = blockBits({ 2, 5, 8, 10, 12, 14 }),
            };
        if (variant == "1.6B")
            return {
                .variant = "1.6B",
                .vision = { .tower = siglip2So400m16() },
                .trf = lfm2(16, 2048, 8192),
                .vocabSize = 65536,
                .maxTrainedContext = 128000,
                .imageTokenId = 396,
                .attentionBlocks = blockBits({ 2, 5, 8, 10, 12, 14 }),
            };
        if (variant == "3B")
            return {
                .variant = "3B",
                .vision = { .tower = siglip2So400m16() },
                .trf = lfm2(30, 2048, 10752),
                .vocabSize = 128000,
                .maxTrainedContext = 32768,
                .imageTokenId = 124907,
                .attentionBlocks = blockBits({ 2, 5, 9, 13, 17, 21, 24, 27 }),
                .processorCfg = { .resample = Resample::Bicubic },
            };
        throw std::invalid_argument("unknown LFM2.5-VL variant");
    }

private:
    static constexpr uint64_t blockBits(std::initializer_list<uint32_t> blocks)
    {
        uint64_t bits = 0;
        for (uint32_t i : blocks)
            bits |= uint64_t(1) << i;
        return bits;
    }

    // SigLIP2 base over 16-pixel patches: pre-LayerNorm, bidirectional MHA with
    // bias, gelu(tanh) MLP.
    static constexpr VisionTransformerConfig siglip2Base16()
    {
        return {
            vai::TransformerConfig{
                .nBlocks = 12,
                .embedDim = 768,
                .headDim = 64,
                .numQHeads = 12,
                .numKVHeads = 12,
                .ffnHiddenDim = 3072,
                .ffnActType = vai::ActType::GeluTanh,
                .normEps = 1e-6f,
            },
            0,   // imageSize
            3,   // imageChannels
            16   // patchSize
        };
    }

    // SigLIP's So400m encoder over 16-pixel patches.
    static constexpr VisionTransformerConfig siglip2So400m16()
    {
        VisionTransformerConfig cfg = common::so400m14();
        cfg.patchSize = 16;
        return cfg;
    }

    // ffnHiddenDim is the width the checkpoint stores. HF derives it from
    // intermediate_size: with block_auto_adjust_ff_dim, 2/3 of it rounded up to
    // block_multiple_of (6656 -> 4608, 12288 -> 8192); without, as given (10752).
    static constexpr vai::TransformerConfig lfm2(uint32_t nBlocks, uint32_t embedDim, uint32_t ffnHiddenDim)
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
};


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;
    uint32_t maxRuntimeContext = uint32_t(-1);
    uint32_t prefillChunk = 0;   // text tokens per forward (0: unsplit); a view's forward is never split
};


using VisionTransformer = vai::group::Transformer<vai::TransformerType::Classic>;


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;

    vai::node::Linear patchEmbed;   // [N, P*P*3] -> [N, Dv], + bias + the grid's position rows
    VisionTransformer encoder;
    group::Projector projector;

    vai::node::TokenEmbedding embedding;
    vai::node::Concat catTokens;   // [image tokens ; prompt tokens], the image optional
    group::Decoder decoder;
    vai::node::Linear lmHead;   // Weights are shared with embedding.

    vai::node::TopKSampling topkSampling;

    eva::Buffer kvCacheCounter;
    eva::Buffer causalMask;   // the decoder's, causal throughout; the SigLIP2 encoder takes none

    std::vector<float> posTable;   // [posTableSide^2, Dv], the checkpoint's; loadWeights fills it

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
    , patchEmbed({
          .inDim =
              modelCfg.vision.tower.imageChannels * modelCfg.vision.tower.patchSize * modelCfg.vision.tower.patchSize,
          .outDim = modelCfg.vision.tower.embedDim,
          .acceptResidual = true,
      })
    , encoder({ .base = modelCfg.vision.tower })
    , projector({
          .visionDim = modelCfg.vision.tower.embedDim,
          .hiddenDim = modelCfg.vision.projHiddenDim,
          .lmDim = modelCfg.trf.embedDim,
          .factor = modelCfg.vision.downsample,
          .gridSide = modelCfg.processorCfg.tileSize / modelCfg.vision.tower.patchSize,
      })
    , embedding({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.trf.embedDim })
    , catTokens({ .allowPartialInputs = true })
    , decoder({
          .base = modelCfg.trf,
          .attentionBlocks = modelCfg.attentionBlocks,
          .convLen = modelCfg.convLen,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .sliceLastRow = true,
      })
    , lmHead({ .inDim = modelCfg.trf.embedDim, .outDim = modelCfg.vocabSize })
    {
        this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

        // clang-format off
        input("inPatches")  - patchEmbed - encoder - projector - "in0"/catTokens;
        input("inPosition") - "residual"/patchEmbed;
        input("inTokenIds")                        - embedding - "in1"/catTokens;
        catTokens - decoder - lmHead - topkSampling - output("nextTokenId");
        // clang-format on

        kvCacheCounter = vai::createKvCacheCounter(device());
        decoder.setKvCacheCounter(kvCacheCounter);

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);

        VAI_ASSERT(modelCfg.processorCfg.patchSize == modelCfg.vision.tower.patchSize);
        VAI_ASSERT(modelCfg.processorCfg.downsample == modelCfg.vision.downsample);
    }

    // Input: views, one [gridH, gridW, P*P*3] per ImageView of processImage, or
    //        none; promptTokenIds [T], a run of imageTokenId where each view goes,
    //        one id per image token (imagePrompt), the runs in the order of views.
    // Output: nextTokenId [1], the first generated token.
    //
    // LFM2-VL puts the image mid-prompt, but its decoder is causal throughout, so
    // the prompt goes in as pieces: the text ahead of the first view, then each
    // view with the text up to the next one (the view's rows ahead of the text, as
    // the Concat lays them). Each view is its own forward, so it attends to its
    // own patches only, as HF's padding mask has it.
    void prefill(const std::vector<vai::Tensor>& views, const vai::Tensor& promptTokenIds, vai::Tensor* nextTokenId)
    {
        VAI_ASSERT(nextTokenId);

        const uint32_t total = promptTokenIds.shape()[0];
        if (views.empty() && (runtimeCfg.prefillChunk == 0 || runtimeCfg.prefillChunk >= total))
        {
            step({}, promptTokenIds, nextTokenId);
            return;
        }

        VAI_ASSERT(promptTokenIds.hasHostData());
        const uint32_t* ids = (const uint32_t*)promptTokenIds.hostData();

        // Each run of image tokens, [first, second), in prompt order.
        std::vector<std::pair<uint32_t, uint32_t>> runs;
        for (uint32_t i = 0; i < total; ++i)
        {
            if (ids[i] != modelCfg.imageTokenId)
                continue;
            if (runs.empty() || runs.back().second != i)
                runs.emplace_back(i, i);
            runs.back().second = i + 1;
        }
        if (runs.size() != views.size())
            throw std::invalid_argument(
                "lfm2vl::Net::prefill: " + std::to_string(views.size()) + " views, but the prompt has " +
                std::to_string(runs.size()) + " runs of image tokens");

        if (views.empty())
        {
            stepText(ids, total, nextTokenId);
            return;
        }

        stepText(ids, runs[0].first, nullptr);
        for (size_t i = 0; i < views.size(); ++i)
        {
            const uint32_t f = modelCfg.vision.downsample;
            const uint32_t viewTokens = (views[i].shape()[0] / f) * (views[i].shape()[1] / f);
            if (runs[i].second - runs[i].first != viewTokens)
                throw std::invalid_argument(
                    "lfm2vl::Net::prefill: view " + std::to_string(i) + " makes " + std::to_string(viewTokens) +
                    " image tokens, its run in the prompt has " + std::to_string(runs[i].second - runs[i].first));

            const bool last = i + 1 == views.size();
            const uint32_t from = runs[i].second;
            const uint32_t to = last ? total : runs[i + 1].first;
            VAI_ASSERT(to > from);   // the chat template puts text after every view

            vai::Tensor text = vai::Tensor({ to - from }).setData(ids + from);
            step(views[i], text, last ? nextTokenId : nullptr);
        }
    }

    // Input: promptTokenIds [T], text only.
    // Output: nextTokenId [1], the first generated token.
    void prefill(const vai::Tensor& promptTokenIds, vai::Tensor* nextTokenId)
    {
        prefill({}, promptTokenIds, nextTokenId);
    }

    // Input/output: inoutTokenId [1], previous token replaced by the next token.
    void decode(vai::Tensor* inoutTokenId)
    {
        VAI_ASSERT(inoutTokenId);
        step({}, *inoutTokenId, inoutTokenId);
    }

    void resetCache()
    {
        sync();   // The GPU may still be reading kvCacheCounter.
        tokensSoFar_ = 0;
        *(uint32_t*)kvCacheCounter.map() = 0;
    }

private:
    uint32_t tokensSoFar_ = 0;
    std::pair<uint32_t, uint32_t> grid_{ 0, 0 };                       // the last view's
    std::map<std::pair<uint32_t, uint32_t>, vai::Tensor> positions_;   // per grid, [gridH*gridW, Dv]

    // Text ids [0, n) in prefillChunk pieces, the last one yielding nextTokenId.
    void stepText(const uint32_t* ids, uint32_t n, vai::Tensor* nextTokenId)
    {
        const uint32_t chunk = runtimeCfg.prefillChunk ? runtimeCfg.prefillChunk : n;
        for (uint32_t off = 0; off < n; off += chunk)
        {
            const uint32_t len = std::min(chunk, n - off);
            vai::Tensor text = vai::Tensor({ len }).setData(ids + off);
            step({}, text, off + len == n ? nextTokenId : nullptr);
        }
    }

    // A view's patch rows and its grid's position rows, as the graph's inputs.
    // Returns the view's token count.
    uint32_t addView(const vai::Tensor& view, vai::TensorDict& inputs)
    {
        const VisionTransformerConfig& vit = modelCfg.vision.tower;
        const uint32_t side = modelCfg.vision.posTableSide;
        const uint32_t f = modelCfg.vision.downsample;

        VAI_ASSERT(view.shape().size() == 3);
        const uint32_t gridH = view.shape()[0], gridW = view.shape()[1];
        VAI_ASSERT(view.shape()[2] == vit.imageChannels * vit.patchSize * vit.patchSize);
        VAI_ASSERT(!posTable.empty());

        // A grid of the same row count leaves the input shapes as they were,
        // but not the unshuffle's gather, so record anew.
        if (grid_ != std::make_pair(gridH, gridW))
        {
            grid_ = { gridH, gridW };
            projector.setGrid(gridH, gridW);
            invalidateCommandBuffer();
        }

        // An image brings at most two grids, its tiles' and its own, so a short
        // cache covers a run of images; past that it starts over, once the
        // forward in flight is done reading.
        if (positions_.size() >= 8 && !positions_.count(grid_))
        {
            sync();
            positions_.clear();
        }
        // The position rows are patchEmbed's residual, so they take its output dtype.
        auto [it, added] = positions_.try_emplace(grid_);
        if (added)
            it->second =
                vai::Tensor({ gridH * gridW, vit.embedDim }, config().oDefaultDtype)
                    .setFloats(resizeGrid(posTable.data(), side, side, vit.embedDim, gridH, gridW));

        inputs.emplace("inPatches", view.reshape({ gridH * gridW, view.shape()[2] }));
        inputs.emplace("inPosition", it->second);
        return (gridH / f) * (gridW / f);
    }

    // One forward: an optional view, then its text. A step that yields no token
    // closes the decoder's gate.
    void step(const vai::Tensor& view, const vai::Tensor& inTokenIds, vai::Tensor* nextTokenId)
    {
        vai::TensorDict inputs = { { "inTokenIds", inTokenIds } };
        uint32_t rows = inTokenIds.shape()[0];
        if (view.validShape())
            rows += addView(view, inputs);

        sync();   // The GPU may still be reading kvCacheCounter.

        *(uint32_t*)kvCacheCounter.map() = tokensSoFar_;
        tokensSoFar_ += rows;

        decoder.setGateOpen(nextTokenId != nullptr);

        if (nextTokenId)
            topkSampling.setUniform((float)std::rand() / ((float)RAND_MAX + 1.0f));

        vai::TensorRefDict outputs;
        if (nextTokenId)
            outputs.emplace("nextTokenId", nextTokenId);

        (*this)(std::move(inputs), std::move(outputs), false);
    }
};


}   // namespace model::experimental::lfm2vl

#endif   // EXPERIMENTAL_LFM2VL_NET_H
