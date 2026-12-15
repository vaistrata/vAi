/*=============================================================================
  Written by   Shivanshyyy (github.com/Shivanshyyy)
  Model        Whisper (tiny / base / small / medium / large-v3 / large-v3-turbo)
=============================================================================*/

#ifndef EXPERIMENTAL_WHISPER_NET_H
#define EXPERIMENTAL_WHISPER_NET_H

#include "groups/decoder.h"
#include "groups/encoder.h"
#include "vai/engine/neural-net.h"
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::whisper {


struct ModelConfig
{
    const char* variant;            // checkpoint folder under data/ckpts/whisper/openai/
    uint32_t numMels;               // mel bins of the input spectrogram
    uint32_t vocabSize;
    uint32_t audioContext = 1500;   // encoder positions: 30 s of 10 ms frames, halved by conv2
    uint32_t textContext = 448;     // decoder positions, the learned table's rows

    vai::TransformerConfig encoder;
    vai::TransformerConfig decoder;

    constexpr uint32_t embedDim() const { return encoder.embedDim; }
    constexpr uint32_t numHeads() const { return encoder.numQHeads; }
    constexpr uint32_t headDim() const { return encoder.headDim; }

    static constexpr ModelConfig tiny()
    {
        return {
            .variant = "tiny",
            .numMels = 80,
            .vocabSize = 51865,
            .encoder = lm(4, 384),
            .decoder = lm(4, 384),
        };
    }
    static constexpr ModelConfig base()
    {
        return {
            .variant = "base",
            .numMels = 80,
            .vocabSize = 51865,
            .encoder = lm(6, 512),
            .decoder = lm(6, 512),
        };
    }
    static constexpr ModelConfig small()
    {
        return {
            .variant = "small",
            .numMels = 80,
            .vocabSize = 51865,
            .encoder = lm(12, 768),
            .decoder = lm(12, 768),
        };
    }
    static constexpr ModelConfig medium()
    {
        return {
            .variant = "medium",
            .numMels = 80,
            .vocabSize = 51865,
            .encoder = lm(24, 1024),
            .decoder = lm(24, 1024),
        };
    }
    static constexpr ModelConfig largeV3()
    {
        return {
            .variant = "large-v3",
            .numMels = 128,
            .vocabSize = 51866,
            .encoder = lm(32, 1280),
            .decoder = lm(32, 1280),
        };
    }
    static constexpr ModelConfig largeV3Turbo()
    {
        return {
            .variant = "large-v3-turbo",
            .numMels = 128,
            .vocabSize = 51866,
            .encoder = lm(32, 1280),
            .decoder = lm(4, 1280),
        };
    }

private:
    static constexpr vai::TransformerConfig lm(uint32_t nBlocks, uint32_t embedDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = 64,
            .ffnHiddenDim = embedDim * 4,
            .ffnActType = vai::ActType::Gelu,
        };
    }
};


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;   // decoder self-attention cache
};


// The encoder runs once per 30 s window; the decoder once per token. Each call feeds
// only one side's inputs, so only that side runs. The cross K / V are encoder outputs
// handed to the decoder as inputs, so they stay on the GPU and keep their buffers.
struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;

    group::Encoder encoder;
    group::Decoder decoder;

    vai::Tensor positions;   // the encoder's sinusoid table, filled by the weight loader
    std::vector<vai::Tensor> crossK, crossV;

    eva::Buffer bidirectionalMask;
    eva::Buffer causalMask;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , encoder({
          .base = modelCfg.encoder,
          .numMels = modelCfg.numMels,
          .decoderLayers = modelCfg.decoder.nBlocks,
      })
    , decoder({
          .base = modelCfg.decoder,
          .vocabSize = modelCfg.vocabSize,
          .textContext = modelCfg.textContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
      })
    {
        const uint32_t L = modelCfg.decoder.nBlocks;

        // clang-format off
        input("inMel") - encoder;
        input("inPositions") - "positions"/encoder;
        input("inTokenIds") - decoder - output("nextTokenId");
        for (uint32_t i = 0; i < L; ++i)
        {
            const std::string n = std::to_string(i);
            encoder/("crossK" + n) - output("outCrossK" + n, config().oDefaultDtype);
            encoder/("crossV" + n) - output("outCrossV" + n, config().oDefaultDtype);
            input("inCrossK" + n) - ("crossK" + n)/decoder;
            input("inCrossV" + n) - ("crossV" + n)/decoder;
        }
        // clang-format on

        bidirectionalMask = vai::createCausalMask(device(), 0);
        encoder.setCausalMask(bidirectionalMask);

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);

        selectDtypes<"base">();
    }

    // Input: mel [numMels, 1, 3000]. Starts a new transcript; the cross K / V stay valid
    // until the next encode().
    void encode(const vai::Tensor& mel)
    {
        const uint32_t L = modelCfg.decoder.nBlocks;
        crossK.resize(L);
        crossV.resize(L);

        vai::TensorRefDict outs;
        for (uint32_t i = 0; i < L; ++i)
        {
            outs["outCrossK" + std::to_string(i)] = &crossK[i];
            outs["outCrossV" + std::to_string(i)] = &crossV[i];
        }

        sync();   // The GPU may still be reading the caches' counts and the old cross K / V.
        tokensSoFar = 0;
        decoder.resetCache();

        (*this)({ { "inMel", mel }, { "inPositions", positions } }, outs);
    }

    // Input: promptTokenIds [T]. Output: nextTokenId [1], the first generated token.
    void prefill(const vai::Tensor& promptTokenIds, vai::Tensor* nextTokenId) { step(promptTokenIds, nextTokenId); }

    // Input/output: inoutTokenId [1], previous token replaced by the next token.
    void decode(vai::Tensor* inoutTokenId)
    {
        VAI_ASSERT(inoutTokenId);
        step(*inoutTokenId, inoutTokenId);
    }

    uint32_t tokensSoFar = 0;

    // One specialization per profile name, in profile.h; enableProfile<Name>() calls it.
    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;

    // One specialization per dtype name, "base" below; selectDtypes<Name>() picks it.
    template <vai::FixedString Name>
    void tuneDtypes(vai::DtypeTuner& tune) = delete;

private:
    // Feeds tokenIds [T] after the cached ones; nextTokenId [1] gets the prediction
    void step(const vai::Tensor& tokenIds, vai::Tensor* nextTokenId)
    {
        VAI_ASSERT(nextTokenId);
        VAI_ASSERT(crossK.size() == modelCfg.decoder.nBlocks);
        VAI_ASSERT(tokensSoFar + tokenIds.shape()[0] <= modelCfg.textContext);

        vai::TensorDict ins = { { "inTokenIds", tokenIds } };
        for (size_t i = 0; i < crossK.size(); ++i)
        {
            ins["inCrossK" + std::to_string(i)] = crossK[i];
            ins["inCrossV" + std::to_string(i)] = crossV[i];
        }

        tokensSoFar += tokenIds.shape()[0];

        (*this)(ins, { { "nextTokenId", nextTokenId } }, false);
    }
};


// The constructor picks it. Whisper's activation outliers make fp16 sums lose accuracy,
// so every Linear accumulates in fp32.
template <>
inline void Net::tuneDtypes<"base">(vai::DtypeTuner& tune)
{
    auto fp32 = [&tune](vai::node::Linear& lin) { tune(lin.accDtype(), vai::Dtype::Fp32); };

    for (auto& b : encoder.transformer.blocks)
    {
        fp32(b.mhAttn.projQ);
        fp32(b.mhAttn.projK);
        fp32(b.mhAttn.projV);
        fp32(b.mhAttn.projOut);
        fp32(b.ffn.fc1);
        fp32(b.ffn.fc2);
    }
    for (size_t i = 0; i < encoder.crossK.size(); ++i)
    {
        fp32(encoder.crossK[i]);
        fp32(encoder.crossV[i]);
    }
    for (auto& b : decoder.layers)
    {
        fp32(b.selfAttn.projQ);
        fp32(b.selfAttn.projK);
        fp32(b.selfAttn.projV);
        fp32(b.selfAttn.projOut);
        fp32(b.crossQ);
        fp32(b.crossOut);
        fp32(b.ffn.fc1);
        fp32(b.ffn.fc2);
    }
    fp32(decoder.lmHead);
}


}   // namespace model::experimental::whisper

#endif   // EXPERIMENTAL_WHISPER_NET_H
