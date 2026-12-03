/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        pi0 (3B VLA — PaliGemma 3B and a 300M action expert)
=============================================================================*/

#ifndef PRODUCTION_PI0_NET_H
#define PRODUCTION_PI0_NET_H

#include "models/common.h"
#include "vai/nodes/token-embedding.h"
#include "vai/groups/patch-embedding.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/cyclic-table-reader.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/linear.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>


namespace model::production::pi0 {


using VisionEncoder = vai::group::Transformer<vai::TransformerType::Classic>;
using LanguageEncoder = vai::group::Transformer<vai::TransformerType::Default>;
using ActionDecoder = vai::group::Transformer<vai::TransformerType::Default>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - pi0 (3B VLA) - PaliGemma 3B and a Gemma 300M action expert
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;             // checkpoint folder under data/ckpts/pi0/lerobot/
    uint32_t maxCameras = 3;         // image slots the policy was trained with
    uint32_t imageSize = 224;        // the square image's side, fixed by the position table
    uint32_t patchSize = 14;         // pixels per patch side
    uint32_t vocabSize = 257152;     // tokenizer vocabulary: 256000 text, 1024 <loc*> and 128 <seg*>
    uint32_t maxPromptTokens = 48;   // prompt tokens: the task
    uint32_t actionDim = 32;         // one action's width, padded; the state pads to it too
    uint32_t actionChunk = 50;       // actions one chunk carries

    vai::TransformerConfig vision = common::so400m();        // the vision tower
    vai::TransformerConfig language = common::gemma("2B");   // the language decoder
    vai::TransformerConfig action = common::gemma("300M");   // the action expert

    constexpr uint32_t numPatches() const { return (imageSize / patchSize) * (imageSize / patchSize); }

    static constexpr ModelConfig get() { return { .variant = "3B" }; }
};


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

    vai::node::Linear stateProj;
    vai::node::Linear actionProj;
    vai::node::CyclicTableReader stepTimeBias;
    vai::node::Linear actionTimeIn;
    vai::node::Linear actionTimeOut;
    vai::node::Concat catStateActs;
    ActionDecoder actionDecoder;
    vai::node::Slice sliceActions;
    vai::node::Linear velocityHead;

    eva::Buffer actionMask;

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
    , stateProj({
          .inDim = modelCfg.actionDim,
          .outDim = modelCfg.action.embedDim,
      })
    , actionProj({
          .inDim = modelCfg.actionDim,
          .outDim = modelCfg.action.embedDim,
      })
    , stepTimeBias({ .numRows = runtimeCfg.denoiseSteps })
    , actionTimeIn({
          .inDim = modelCfg.action.embedDim,
          .outDim = modelCfg.action.embedDim,
          .acceptResidual = true,
          .residualOrder = vai::ResidualOrder::BeforeActivation,
          .actType = vai::ActType::Silu,
      })
    , actionTimeOut({
          .inDim = modelCfg.action.embedDim,
          .outDim = modelCfg.action.embedDim,
      })
    , actionDecoder({
          .base = modelCfg.action,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
      })
    , sliceActions({
          .start = 1,
          .count = runtimeCfg.actionChunk ? runtimeCfg.actionChunk : modelCfg.actionChunk,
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

        input("inState") - stateProj - output("outStateToken");

        input("inStateToken")                                                       - "in0"/catStateActs;
        input("inActions") - actionProj              - actionTimeIn - actionTimeOut - "in1"/catStateActs;
        input("inActions") - stepTimeBias - "residual"/actionTimeIn;
        input("inActions")               - "residual"/velocityHead;
        catStateActs - actionDecoder - sliceActions - velocityHead - output("outActions");
        // clang-format on

        languageEncoder.setGateOpen(false);

        actionMask = vai::createCausalMask(device(), 0, { 1 });
        actionDecoder.setCausalMask(actionMask);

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

    uint32_t prefixLength_ = 0;
    vai::Tensor stateToken_;

    // Input: images [cameras, C, S, S], promptTokenIds [T], state [1, actionDim].
    void prefill(const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state)
    {
        const uint32_t cameras = images.shape()[0];
        if (cameras < 1 || cameras > runtimeCfg.numCameras)
            throw std::runtime_error("pi0::Net::prefill: more cameras than runtimeCfg.numCameras");
        VAI_ASSERT(promptTokenIds.shape()[0] <= modelCfg.maxPromptTokens);
        sync();   // The GPU may still be reading the caches' counts.

        prefixLength_ = cameras * modelCfg.numPatches() + promptTokenIds.shape()[0];
        languageEncoder.resetCache();
        stepTimeBias.rewind();

        (*this)({ { "inImages", images }, { "inPromptTokens", promptTokenIds }, { "inState", state } },
                { { "outStateToken", &stateToken_ } },
                false);
    }

    // Input: action [actionChunk, actionDim], initialized with noise.
    // Output: denoised actions in the same GPU tensor.
    void decode(vai::Tensor* action)
    {
        VAI_ASSERT(action);

        for (uint32_t step = 0; step < runtimeCfg.denoiseSteps; ++step)
            (*this)({ { "inStateToken", stateToken_ }, { "inActions", *action } }, { { "outActions", action } }, false);
    }

    static uint32_t maxContext(const ModelConfig& model, const RuntimeConfig& runtime)
    {
        uint32_t actionChunk = runtime.actionChunk ? runtime.actionChunk : model.actionChunk;
        if (model.maxCameras < runtime.numCameras)
            throw std::runtime_error("Runtime numCameras exceeds the model's maxCameras");

        return runtime.numCameras * model.numPatches() + model.maxPromptTokens + 1 + actionChunk;
    }
};


}   // namespace model::production::pi0

#endif   // PRODUCTION_PI0_NET_H
