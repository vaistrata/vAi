/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        pi0.5 (3B VLA) on two nets

  The prefill and the decode each keep their own command buffer, so a
  prefill - decode - prefill loop re-records nothing after its first round.
=============================================================================*/

#ifndef EXPERIMENTAL_PI05_NET_H
#define EXPERIMENTAL_PI05_NET_H

#include "groups/action-decoder.h"
#include "models/production/pi05/net.h"
#include <memory>


namespace model::experimental::pi05 {


using LanguageEncoder = vai::group::Transformer<vai::TransformerType::Default, vai::QkvLayout::Fused>;
using production::pi05::ModelConfig;
using production::pi05::RuntimeConfig;
using VisionEncoder = vai::group::Transformer<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


struct PrefillNet : public vai::NeuralNet
{
    vai::group::PatchEmbedding patchEmbed;
    VisionEncoder visionEncoder;
    vai::node::Linear projector;
    vai::node::Reshape mergeCameras;

    vai::node::TokenEmbedding promptEmbed;
    vai::node::Concat catCamsPrompt;
    LanguageEncoder languageEncoder;

    PrefillNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg)
    : NeuralNet(netCfg)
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
          .kvCacheSize = production::pi05::Net::maxContext(modelCfg, runtimeCfg),
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .gatingLastOut = true,
      })   // Only its KV cache is read; its output is gated off.
    {
        // clang-format off
        input("inImages") - patchEmbed - visionEncoder - projector - mergeCameras - "in0"/catCamsPrompt;
        input("inPromptTokenIds")                                   - promptEmbed - "in1"/catCamsPrompt;
        catCamsPrompt - languageEncoder;
        // clang-format on

        languageEncoder.setGateOpen(false);
    }

    uint32_t prefixLength_ = 0;

    // Input: images [cameras, C, S, S], promptTokenIds [T] carrying task and state.
    void prefill(
        const vai::Tensor& images, const vai::Tensor& promptTokenIds, const ModelConfig& modelCfg,
        const RuntimeConfig& runtimeCfg)
    {
        const uint32_t cameras = images.shape()[0];
        if (cameras < 1 || cameras > runtimeCfg.numCameras)
            throw std::runtime_error("pi05::PrefillNet::prefill: more cameras than runtimeCfg.numCameras");
        VAI_ASSERT(promptTokenIds.shape()[0] <= modelCfg.maxPromptTokens);
        sync();   // The GPU may still be reading the caches' counts.

        prefixLength_ = cameras * modelCfg.numPatches() + promptTokenIds.shape()[0];
        languageEncoder.resetCache();

        (*this)({ { "inImages", images }, { "inPromptTokenIds", promptTokenIds } }, {}, false);
    }

    // One specialization per dtype name, in dtypes.h; selectDtypes<Name>() picks it.
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;
};


struct DecodeNet : public vai::NeuralNet
{
    vai::node::Linear actionProj;
    vai::node::CyclicTableReader condTable;
    group::ActionDecoder actionDecoder;
    vai::node::Linear velocityHead;

    DecodeNet(
        const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg,
        PrefillNet& prefillNet)
    : NeuralNet(netCfg)
    , actionProj({
          .inDim = modelCfg.actionDim,
          .outDim = modelCfg.action.embedDim,
      })
    , condTable({ .numRows = runtimeCfg.denoiseSteps })
    , actionDecoder({
          .base = modelCfg.action,
          .kvCacheSize = production::pi05::Net::maxContext(modelCfg, runtimeCfg),
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
      })
    , velocityHead({
          .inDim = modelCfg.action.embedDim,
          .outDim = modelCfg.actionDim,
          .scalarScale = -1.0f / runtimeCfg.denoiseSteps,
      })
    {
        // clang-format off
        input("inActions") -                         "residual"/velocityHead;
        input("inActions") - actionProj -       actionDecoder - velocityHead - output("outActions");
        input("inActions") - condTable - "cond"/actionDecoder;
        // clang-format on

        // The prefill's cache, shared across the two nets: whichever runs first binds it. The expert writes
        // its tokens after the prefix, every step at the same rows: it reads where to start from the
        // prefix's count and leaves that count be.
        for (uint32_t i = 0; i < modelCfg.language.nBlocks; ++i)
        {
            auto& enc = prefillNet.languageEncoder.blocks[i].mhAttn;
            auto& dec = actionDecoder.blocks[i].mhAttn;
            VAI_ASSERT(enc.cacheMgr && dec.cacheMgr);
            if (!enc.cacheMgr || !dec.cacheMgr)
                continue;
            (*dec.cacheMgr)["K_cache"] = (*enc.cacheMgr)["K_cache"];
            (*dec.cacheMgr)["V_cache"] = (*enc.cacheMgr)["V_cache"];
            dec.setStartPos(enc.cacheMgr->endPos());
        }
    }

    // Input: action [actionChunk, actionDim], initialized with noise.
    // Output: denoised actions in the same GPU tensor.
    void decode(vai::Tensor* action, uint32_t denoiseSteps)
    {
        VAI_ASSERT(action);

        for (uint32_t step = 0; step < denoiseSteps; ++step)
            (*this)({ { "inActions", *action } }, { { "outActions", action } }, false);
    }

    // One specialization per dtype name, in dtypes.h; selectDtypes<Name>() picks it.
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;
};


struct Net
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;

    PrefillNet prefillNet;
    DecodeNet decodeNet;

    // production::pi05::Net's members, aliased into the two nets.
    vai::group::PatchEmbedding& patchEmbed = prefillNet.patchEmbed;
    VisionEncoder& visionEncoder = prefillNet.visionEncoder;
    vai::node::Linear& projector = prefillNet.projector;
    vai::node::TokenEmbedding& promptEmbed = prefillNet.promptEmbed;
    LanguageEncoder& languageEncoder = prefillNet.languageEncoder;
    vai::node::Linear& actionProj = decodeNet.actionProj;
    vai::node::CyclicTableReader& condTable = decodeNet.condTable;
    group::ActionDecoder& actionDecoder = decodeNet.actionDecoder;
    vai::node::Linear& velocityHead = decodeNet.velocityHead;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , prefillNet(sharePipelines(netCfg), modelCfg, runtimeCfg)
    , decodeNet(prefillNet.config(), modelCfg, runtimeCfg, prefillNet)
    {
    }

    const vai::NeuralNetConfig& config() const { return prefillNet.config(); }

    void prefill(const vai::Tensor& images, const vai::Tensor& promptTokenIds)
    {
        const uint32_t recordedPrefix = prefillNet.prefixLength_;
        prefillNet.prefill(images, promptTokenIds, modelCfg, runtimeCfg);

        // The decode recording tuned its attention for the prefix it was recorded over.
        if (prefillNet.prefixLength_ != recordedPrefix)
            decodeNet.invalidateCommandBuffer();
    }

    void decode(vai::Tensor* action) { decodeNet.decode(action, runtimeCfg.denoiseSteps); }

    // Input: images and promptTokenIds as prefill() takes them, action as decode() takes it.
    // Output: the action chunk in the same GPU tensor.
    void predict(const vai::Tensor& images, const vai::Tensor& promptTokenIds, vai::Tensor* action)
    {
        prefill(images, promptTokenIds);
        decode(action);
    }

    void sync()
    {
        prefillNet.sync();
        decodeNet.sync();
    }

    template <vai::FixedString Name = "profile0">
    void enableProfile()
    {
        prefillNet.enableProfile<Name>();
        decodeNet.enableProfile<Name>();
    }

    void resetProfileRecords()
    {
        prefillNet.resetProfileRecords();
        decodeNet.resetProfileRecords();
    }

private:
    // The device and the pipeline pool, so decodeNet takes the same ones from
    // prefillNet.config(). The buffer pool is not shared: the prefill's scratch,
    // back in the pool once recorded, could become the decode's action tensor,
    // and the next prefill would overwrite it.
    static vai::NeuralNetConfig sharePipelines(vai::NeuralNetConfig netCfg)
    {
        if (!netCfg.device)
            netCfg.device = vai::getVaiDevice();
        if (!netCfg.pipelinePool)
            netCfg.pipelinePool = std::make_shared<vai::PipelinePool>(netCfg.device);
        return netCfg;
    }
};


}   // namespace model::experimental::pi05

#endif
