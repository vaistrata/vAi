/*=============================================================================
  Written by   oneway@vaistrata.com
  Model        GR00T N1.7 (3B VLA) on two nets

  The prefill and the decode each keep their own command buffer, so a
  prefill - decode - prefill loop re-records nothing after its first round.
=============================================================================*/

#ifndef EXPERIMENTAL_GR00T17_NET_H
#define EXPERIMENTAL_GR00T17_NET_H

#include "models/production/gr00t17/net.h"
#include <memory>


namespace model::experimental::gr00t17 {


using production::gr00t17::Embodiment;
using production::gr00t17::ImageSize;
using production::gr00t17::ModelConfig;
using production::gr00t17::numEmbodiments;
using production::gr00t17::RuntimeConfig;
using production::gr00t17::VlSelfAttention;
namespace group = production::gr00t17::group;


struct PrefillNet : public vai::NeuralNet
{
    group::VisionEncoder visionEncoder;
    vai::node::TokenEmbedding embedding;
    vai::node::IndexCopy imageCopy;
    group::LanguageEncoder languageEncoder;

    vai::node::LayerNorm vlln;         // the action head's norm on the backbone's tokens
    VlSelfAttention vlSelfAttention;   // no position encoding, no mask: a set of tokens
    vai::node::IndexSelect textTokens;
    vai::node::IndexSelect imageTokens;
    group::KvProjection textKv;    // K / V of the cross-attention blocks reading the text
    group::KvProjection imageKv;   // ... and of those reading the images

    vai::group::FeedForward stateEncoder;

    eva::Buffer causalMask;
    vai::Tensor imageIndex;       // every image token's row
    vai::Tensor textIndex;        // every text token's row; a prefill reads as many as its prompt has
    eva::Buffer tokenPositions;   // [maxTokens, 3], each token's MRoPE (t, h, w)

    // What the prefill leaves for the denoise steps.
    vai::Tensor stateFeatures;   // [1, action.embedDim]
    vai::Tensor textKvOut, imageKvOut;

    PrefillNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg)
    : NeuralNet(netCfg)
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
    {
        const Embodiment& emb = modelCfg.embodiment;
        VAI_ASSERT(emb.stateWidth() <= modelCfg.stateDim);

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
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        tokenPositions = hostBuffer(runtimeCfg.maxTokens * 3);

        visionEncoder.setGridWidth(emb.visionInputSize().width / modelCfg.patchSize);
        languageEncoder.setCausalMask(causalMask);
        languageEncoder.setPositions(tokenPositions);

        writeConstantBuffer(modelCfg, runtimeCfg);
    }

    // Writes the prompt layout every prefill reads: each token's MRoPE position and the
    // image and text tokens' rows. The task's rows and positions run on to maxTokens, so a
    // prompt of any length reads them as they are.
    void writeConstantBuffer(const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg)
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
    void prefill(
        const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state,
        const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg)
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
            checkPrompt(static_cast<const uint32_t*>(promptTokenIds.hostData()), total, modelCfg);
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

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;

private:
    // Checks a new prompt's image placeholders sit where writeConstantBuffer() laid them out.
    static void checkPrompt(const uint32_t* ids, uint32_t total, const ModelConfig& modelCfg)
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


struct DecodeNet : public vai::NeuralNet
{
    std::vector<vai::node::Slice> sliceK, sliceV;   // cross block j's K / V heads of its context's projection

    vai::node::CyclicTableReader stepTable;
    vai::node::Slice ditCond;
    vai::node::Slice timeBias;
    vai::group::FeedForward actionEncoder;   // fc1 W1 and W2's action half folded, timeBias its bias; fc2 W3
    vai::node::Concat catStateActions;
    group::ActionDiT actionDiT;
    vai::group::FeedForward actionDecoder;   // fc1 proj_out_2 folded in; the velocity v, then x + v / denoiseSteps

    DecodeNet(
        const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg,
        const PrefillNet& prefillNet)
    : NeuralNet(netCfg)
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
          .actionChunk = runtimeCfg.actionChunk ? runtimeCfg.actionChunk : modelCfg.actionChunk,
      })
    , actionDecoder({
          .inDim = modelCfg.action.embedDim,
          .hiddenDim = modelCfg.hiddenDim,
          .outDim = modelCfg.actionDim,
          .actType = vai::ActType::Relu,
      })
    {
        VAI_ASSERT(modelCfg.embodiment.actionWidth() <= modelCfg.actionDim);

        // Cross block j reads the text when j is even and the images when odd, as the
        // (j / 2)-th block of that context's projection.
        const uint32_t crossBlocks = modelCfg.crossBlocks();
        sliceK.reserve(crossBlocks);
        sliceV.reserve(crossBlocks);
        for (uint32_t j = 0; j < crossBlocks; ++j)
        {
            const group::KvProjection& kv = j % 2 ? prefillNet.imageKv : prefillNet.textKv;
            sliceK.emplace_back(vai::node::Slice::Config{ .start = kv.kHead(j / 2), .count = kv.H });
            sliceV.emplace_back(vai::node::Slice::Config{ .start = kv.vHead(j / 2), .count = kv.H });
        }

        // clang-format off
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
        input("inActions") -    "shift"/actionDecoder;
        // clang-format on
    }

    // Input: action [actionChunk, actionDim], initialized with noise.
    // Output: denoised actions in the same GPU tensor.
    void decode(vai::Tensor* action, const PrefillNet& prefillNet, uint32_t denoiseSteps)
    {
        VAI_ASSERT(action);

        for (uint32_t step = 0; step < denoiseSteps; ++step)
        {
            vai::TensorDict inputs = {
                { "inActions", *action },
                { "inStateFeatures", prefillNet.stateFeatures },
                { "inTextKv", prefillNet.textKvOut },
                { "inImageKv", prefillNet.imageKvOut },
            };
            (*this)(std::move(inputs), { { "outActions", action } }, false);
        }
    }

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;
};


struct Net
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t actionChunk;   // runtimeCfg's, or the model's when it is 0

    PrefillNet prefillNet;
    DecodeNet decodeNet;

    // production::gr00t17::Net's members, aliased into the two nets.
    group::VisionEncoder& visionEncoder = prefillNet.visionEncoder;
    vai::node::TokenEmbedding& embedding = prefillNet.embedding;
    vai::node::IndexCopy& imageCopy = prefillNet.imageCopy;
    group::LanguageEncoder& languageEncoder = prefillNet.languageEncoder;
    vai::node::LayerNorm& vlln = prefillNet.vlln;
    VlSelfAttention& vlSelfAttention = prefillNet.vlSelfAttention;
    vai::node::IndexSelect& textTokens = prefillNet.textTokens;
    vai::node::IndexSelect& imageTokens = prefillNet.imageTokens;
    group::KvProjection& textKv = prefillNet.textKv;
    group::KvProjection& imageKv = prefillNet.imageKv;
    vai::group::FeedForward& stateEncoder = prefillNet.stateEncoder;
    vai::node::CyclicTableReader& stepTable = decodeNet.stepTable;
    vai::group::FeedForward& actionEncoder = decodeNet.actionEncoder;
    vai::node::Concat& catStateActions = decodeNet.catStateActions;
    group::ActionDiT& actionDiT = decodeNet.actionDiT;
    vai::group::FeedForward& actionDecoder = decodeNet.actionDecoder;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , actionChunk(runtimeCfg.actionChunk ? runtimeCfg.actionChunk : modelCfg.actionChunk)
    , prefillNet(sharePipelines(netCfg), modelCfg, runtimeCfg)
    , decodeNet(prefillNet.config(), modelCfg, runtimeCfg, prefillNet)
    {
    }

    const vai::NeuralNetConfig& config() const { return prefillNet.config(); }

    void prefill(const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state)
    {
        prefillNet.prefill(images, promptTokenIds, state, modelCfg, runtimeCfg);
    }

    // Rows one denoise step reads: the condition and the action encoder's time bias.
    uint32_t stepRows() const { return modelCfg.condRows() + 1; }

    void decode(vai::Tensor* action) { decodeNet.decode(action, prefillNet, runtimeCfg.denoiseSteps); }

    // Input: images, promptTokenIds and state as prefill() takes them, action as decode() takes it.
    // Output: the action chunk in the same GPU tensor.
    void predict(
        const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state, vai::Tensor* action)
    {
        prefill(images, promptTokenIds, state);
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


}   // namespace model::experimental::gr00t17

#endif   // EXPERIMENTAL_GR00T17_NET_H
