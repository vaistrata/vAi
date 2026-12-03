/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        pi0.5 (3B VLA — PaliGemma 3B and a 300M action expert on adaRMS)
=============================================================================*/

#ifndef PRODUCTION_PI05_NET_H
#define PRODUCTION_PI05_NET_H

#include "groups/action-decoder.h"
#include "models/common.h"
#include "vai/nodes/token-embedding.h"
#include "vai/groups/patch-embedding.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/cyclic-table-reader.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/linear.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>


namespace model::production::pi05 {


using VisionEncoder = vai::group::Transformer<vai::TransformerType::Classic>;
using LanguageEncoder = vai::group::Transformer<vai::TransformerType::Default>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - pi0.5 (3B VLA) - PaliGemma 3B and a Gemma 300M action expert
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;              // checkpoint folder under data/ckpts/pi05/lerobot/
    uint32_t maxCameras = 3;          // image slots the policy was trained with
    uint32_t imageSize = 224;         // the square image's side, fixed by the position table
    uint32_t patchSize = 14;          // pixels per patch side
    uint32_t vocabSize = 257152;      // tokenizer vocabulary: 256000 text, 1024 <loc*> and 128 <seg*>
    uint32_t maxPromptTokens = 200;   // prompt tokens: the task and the discretized state
    uint32_t actionDim = 32;          // one action's width, padded; the state pads to it too
    uint32_t actionChunk = 50;        // actions one chunk carries

    vai::TransformerConfig vision = common::so400m();        // the vision tower
    vai::TransformerConfig language = common::gemma("2B");   // the language decoder
    vai::TransformerConfig action = common::gemma("300M");   // the action expert

    constexpr uint32_t numPatches() const { return (imageSize / patchSize) * (imageSize / patchSize); }

    // Rows of the action expert's condition: scale, shift and gate for both
    // norms of every block, then scale and shift of its final norm.
    constexpr uint32_t condRows() const { return 6 * action.nBlocks + 2; }

    static constexpr ModelConfig get() { return { .variant = "3B" }; }
};

static_assert(
    [] {
        constexpr ModelConfig c = ModelConfig::get();
        return c.language.nBlocks == c.action.nBlocks && c.language.headDim == c.action.headDim &&
               c.language.numKVHeads == c.action.numKVHeads;
    }(),
    "The language and action stacks attend jointly, block for block, over one K/V cache");


struct RuntimeConfig
{
    uint32_t numCameras = 1;    // image slots to fill, at most the model's maxCameras
    uint32_t actionChunk = 0;   // 0: the model's (trained) chunk, which is advised; > 0: override
    uint32_t denoiseSteps = 10;
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;
};


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;

    vai::group::PatchEmbedding patchEmbed;
    VisionEncoder visionEncoder;
    vai::node::Linear projector;
    vai::node::Reshape mergeCameras;

    vai::node::TokenEmbedding promptEmbed;
    vai::node::Concat catCamsPrompt;
    LanguageEncoder languageEncoder;

    vai::node::Linear actionProj;
    vai::node::CyclicTableReader condTable;
    group::ActionDecoder actionDecoder;
    vai::node::Linear velocityHead;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , maxRuntimeContext(maxContext(modelCfg, runtimeCfg))
    , patchEmbed({ .patchSize = modelCfg.patchSize, .embedDim = modelCfg.vision.embedDim })
    , visionEncoder({ .base = modelCfg.vision })
    , projector({
          .inDim = modelCfg.vision.embedDim,
          .outDim = modelCfg.language.embedDim,
      })
    , mergeCameras({ -1, modelCfg.language.embedDim })
    , promptEmbed({
          .vocabSize = modelCfg.vocabSize,
          .embedDim = modelCfg.language.embedDim,
          .scale = std::sqrt(float(modelCfg.language.embedDim)),
      })
    , languageEncoder({
          .base = modelCfg.language,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .gatingLastOut = true,
      })   // Only the prefix KV cache is used.
    , actionProj({
          .inDim = modelCfg.actionDim,
          .outDim = modelCfg.action.embedDim,
      })
    , condTable({ .numRows = runtimeCfg.denoiseSteps })
    , actionDecoder({
          .base = modelCfg.action,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
      })
    , velocityHead({
          .inDim = modelCfg.action.embedDim,
          .outDim = modelCfg.actionDim,
          .acceptResidual = true,
          .scalarScale = -1.0f / runtimeCfg.denoiseSteps,
      })
    {
        // clang-format off
        input("inImages") - patchEmbed - visionEncoder - projector - mergeCameras - "in0"/catCamsPrompt;
        input("inPromptTokens")                                     - promptEmbed - "in1"/catCamsPrompt;
        catCamsPrompt - languageEncoder;

        input("inActions") -                         "residual"/velocityHead;
        input("inActions") - actionProj -       actionDecoder - velocityHead - output("outActions");
        input("inActions") - condTable - "cond"/actionDecoder;
        // clang-format on

        languageEncoder.setGateOpen(false);

        // The expert writes its tokens after the prefix into the prefix's cache, every step at the same
        // rows: it reads where to start from the prefix's count and leaves that count be.
        for (uint32_t i = 0; i < modelCfg.language.nBlocks; ++i)
        {
            auto& enc = languageEncoder.blocks[i].mhAttn;
            auto& dec = actionDecoder.blocks[i].mhAttn;
            VAI_ASSERT(enc.cacheMgr && dec.cacheMgr);
            if (!enc.cacheMgr || !dec.cacheMgr)
                continue;
            (*dec.cacheMgr)["K_cache"] = (*enc.cacheMgr)["K_cache"];
            (*dec.cacheMgr)["V_cache"] = (*enc.cacheMgr)["V_cache"];
            dec.setStartPos(enc.cacheMgr->endPos());
        }

        velocityHead.setODtype(vai::Dtype::Fp32, dtypeKey());
    }

    // Input: images [cameras, C, S, S], promptTokenIds [T] carrying task and state.
    void prefill(const vai::Tensor& images, const vai::Tensor& promptTokenIds)
    {
        const uint32_t cameras = images.shape()[0];
        if (cameras < 1 || cameras > runtimeCfg.numCameras)
            throw std::runtime_error("pi05::Net::prefill: more cameras than runtimeCfg.numCameras");
        VAI_ASSERT(promptTokenIds.shape()[0] <= modelCfg.maxPromptTokens);
        sync();   // The GPU may still be reading the caches' counts.

        languageEncoder.resetCache();
        condTable.rewind();

        (*this)({ { "inImages", images }, { "inPromptTokens", promptTokenIds } }, {}, false);
    }

    // Input: action [actionChunk, actionDim], initialized with noise.
    // Output: denoised actions in the same GPU tensor.
    void decode(vai::Tensor* action)
    {
        VAI_ASSERT(action);

        for (uint32_t step = 0; step < runtimeCfg.denoiseSteps; ++step)
            (*this)({ { "inActions", *action } }, { { "outActions", action } }, false);
    }

    static uint32_t maxContext(const ModelConfig& model, const RuntimeConfig& runtime)
    {
        uint32_t actionChunk = runtime.actionChunk ? runtime.actionChunk : model.actionChunk;
        if (model.maxCameras < runtime.numCameras)
            throw std::runtime_error("Runtime numCameras exceeds the model's maxCameras");

        return runtime.numCameras * model.numPatches() + model.maxPromptTokens + actionChunk;
    }
};


}   // namespace model::production::pi05

#endif   // PRODUCTION_PI05_NET_H
