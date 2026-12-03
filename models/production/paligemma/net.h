/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        PaliGemma (3B, 224 / 448)
=============================================================================*/

#ifndef PRODUCTION_PALIGEMMA_NET_H
#define PRODUCTION_PALIGEMMA_NET_H

#include "models/common.h"
#include "vai/nodes/token-embedding.h"
#include "vai/groups/patch-embedding.h"
#include "vai/nodes/concat.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/topk-sampling.h"
#include <algorithm>
#include <cmath>


namespace model::production::paligemma {


using VisionTransformer = vai::group::Transformer<vai::TransformerType::Classic>;
using LanguageTransformer = vai::group::Transformer<vai::TransformerType::Default>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - PaliGemma (3B, 224 / 448) - SigLIP So400m/14 and the Gemma 2B decoder
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;                 // checkpoint folder under data/ckpts/paligemma/google/
    uint32_t imageSize;                  // the square image's side, fixed by the position table
    uint32_t patchSize = 14;             // pixels per patch side
    uint32_t vocabSize = 257152;         // tokenizer vocabulary: 256000 text, 1024 <loc*> and 128 <seg*>
    uint32_t maxTrainedContext = 8192;   // the trained context, which caps the KV cache

    vai::TransformerConfig vision = common::so400m();        // the vision tower
    vai::TransformerConfig language = common::gemma("2B");   // the language decoder

    // Soft tokens one image adds to the context.
    constexpr uint32_t numPatches() const { return (imageSize / patchSize) * (imageSize / patchSize); }

    static constexpr ModelConfig _3B_224() { return { .variant = "3B-224", .imageSize = 224 }; }
    static constexpr ModelConfig _3B_448() { return { .variant = "3B-448", .imageSize = 448 }; }
};


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;
    uint32_t maxRuntimeContext = uint32_t(-1);
};


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;

    vai::group::PatchEmbedding patchEmbed;
    VisionTransformer encoder;
    vai::node::Linear projector;
    vai::node::Concat catTokens;

    vai::node::TokenEmbedding embedding;
    LanguageTransformer decoder;
    vai::node::Linear lmHead;   // Weights are shared with embedding.
    vai::node::TopKSampling topkSampling;


    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
    , patchEmbed({ .patchSize = modelCfg.patchSize, .embedDim = modelCfg.vision.embedDim })
    , encoder({ .base = modelCfg.vision })
    , projector({ .inDim = modelCfg.vision.embedDim, .outDim = modelCfg.language.embedDim })
    , catTokens({ .allowPartialInputs = true })
    , embedding({
          .vocabSize = modelCfg.vocabSize,
          .embedDim = modelCfg.language.embedDim,
          .scale = std::sqrt(float(modelCfg.language.embedDim)),
      })
    , decoder({
          .base = modelCfg.language,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .sliceLastRow = true,
      })
    , lmHead({ .inDim = modelCfg.language.embedDim, .outDim = modelCfg.vocabSize })
    {
        this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

        // clang-format off
        input("inImage")  - patchEmbed - encoder - projector - "in0"/catTokens;
        input("inTokenIds")                      - embedding - "in1"/catTokens;
        catTokens - decoder - lmHead - topkSampling - output("nextTokenId");
        // clang-format on
    }

    // Input: image [C, S, S] (or empty), promptTokenIds [T].
    // Output: nextTokenId [1], the first generated token.
    void prefill(const vai::Tensor& image, const vai::Tensor& promptTokenIds, vai::Tensor* nextTokenId)
    {
        VAI_ASSERT(nextTokenId);
        step(image, promptTokenIds, nextTokenId);
    }

    // Input/output: inoutTokenId [1], previous token replaced by the next token.
    void decode(vai::Tensor* inoutTokenId)
    {
        VAI_ASSERT(inoutTokenId);
        step({}, *inoutTokenId, inoutTokenId);
    }

    void resetCache()
    {
        sync();   // The GPU may still be reading the caches' counts.
        decoder.resetCache();
    }

private:
    // The caches advance their counts on the GPU, one forward after another.
    void step(const vai::Tensor& inImage, const vai::Tensor& inTokenIds, vai::Tensor* nextTokenId)
    {
        vai::TensorRefDict outputs = { { "nextTokenId", nextTokenId } };

        vai::TensorDict inputs = { { "inTokenIds", inTokenIds } };
        if (inImage.validShape())
            inputs.emplace("inImage", inImage);

        (*this)(std::move(inputs), std::move(outputs), false);
    }
};


}   // namespace model::production::paligemma

#endif   // PRODUCTION_PALIGEMMA_NET_H
