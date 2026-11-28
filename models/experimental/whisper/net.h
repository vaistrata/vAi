/*=============================================================================
  Written by   Shivanshyyy (github.com/Shivanshyyy)
  Model        Whisper (tiny / base / small / medium / large-v3 / large-v3-turbo)
  Net          one NeuralNet: Encoder (log-mel -> every decoder layer's cross K / V) and
               Decoder (tokens + cross K / V -> next token, greedy)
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


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - Whisper (tiny / base / small / medium / large-v3 / large-v3-turbo)
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;   // checkpoint folder name
    uint32_t numMels;
    uint32_t vocabSize;
    uint32_t audioContext = 1500;   // encoder positions: 30 s of 10 ms frames, halved by conv2
    uint32_t textContext = 448;     // decoder positions (learned table rows)
    vai::TransformerConfig encoderCfg;
    vai::TransformerConfig decoderCfg;

    static ModelConfig tiny() { return make("tiny", 384, 4, 4, 80, 51865); }
    static ModelConfig base() { return make("base", 512, 6, 6, 80, 51865); }
    static ModelConfig small() { return make("small", 768, 12, 12, 80, 51865); }
    static ModelConfig medium() { return make("medium", 1024, 24, 24, 80, 51865); }
    static ModelConfig largeV3() { return make("large-v3", 1280, 32, 32, 128, 51866); }
    static ModelConfig largeV3Turbo() { return make("large-v3-turbo", 1280, 32, 4, 128, 51866); }

    static ModelConfig byName(const std::string& name)
    {
        for (auto cfg : { tiny(), base(), small(), medium(), largeV3(), largeV3Turbo() })
            if (name == cfg.variant)
                return cfg;
        throw std::runtime_error("unknown Whisper variant: " + name);
    }

    uint32_t embedDim() const { return encoderCfg.embedDim; }
    uint32_t numHeads() const { return encoderCfg.numQHeads; }
    uint32_t headDim() const { return encoderCfg.headDim; }

private:
    // Pre-LayerNorm blocks with exact GELU; head dim is 64 at every size
    static vai::TransformerConfig stack(uint32_t nBlocks, uint32_t embedDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = 64,
            .numQHeads = embedDim / 64,
            .numKVHeads = embedDim / 64,
            .ffnHiddenDim = embedDim * 4,
            .ffnActType = vai::ActType::Gelu,
        };
    }

    static ModelConfig make(
        const char* variant, uint32_t embedDim, uint32_t encoderLayers, uint32_t decoderLayers, uint32_t numMels,
        uint32_t vocabSize)
    {
        return {
            .variant = variant,
            .numMels = numMels,
            .vocabSize = vocabSize,
            .encoderCfg = stack(encoderLayers, embedDim),
            .decoderCfg = stack(decoderLayers, embedDim),
        };
    }
};


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;   // decoder self-attention cache
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - the encoder and the decoder in one graph
//
// The encoder runs once per 30 s window; the decoder once per token. Each call feeds
// only one side's inputs, so only that side runs. The cross K / V are encoder outputs
// handed to the decoder as inputs, so they stay on the GPU and keep their buffers.
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;

    group::Encoder encoder;
    group::Decoder decoder;

    vai::Tensor positions;   // the encoder's sinusoid table, filled by the weight loader
    std::vector<vai::Tensor> crossK, crossV;

    eva::Buffer bidirectionalMask;
    eva::Buffer kvCacheCounter;
    eva::Buffer causalMask;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , encoder({
          .base = modelCfg.encoderCfg,
          .numMels = modelCfg.numMels,
          .decoderLayers = modelCfg.decoderCfg.nBlocks,
      })
    , decoder({
          .base = modelCfg.decoderCfg,
          .vocabSize = modelCfg.vocabSize,
          .textContext = modelCfg.textContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
      })
    {
        const uint32_t L = modelCfg.decoderCfg.nBlocks;

        // clang-format off
        input("inMel") - encoder;
        input("inPositions") - "positions"/encoder;
        input("inTokenIds") - decoder - output("nextTokenId");
        for (uint32_t i = 0; i < L; ++i)
        {
            const std::string n = std::to_string(i);
            encoder/("crossK" + n) - output("outCrossK" + n);
            encoder/("crossV" + n) - output("outCrossV" + n);
            input("inCrossK" + n) - ("crossK" + n)/decoder;
            input("inCrossV" + n) - ("crossV" + n)/decoder;
        }
        // clang-format on

        bidirectionalMask = vai::createCausalMask(device(), 0);
        encoder.setCausalMask(bidirectionalMask);

        kvCacheCounter = vai::createKvCacheCounter(device());
        decoder.setKvCacheCounter(kvCacheCounter);

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);
    }

    // Input: mel [numMels, 1, 3000]. Starts a new transcript; the cross K / V stay valid
    // until the next encode().
    void encode(const vai::Tensor& mel)
    {
        const uint32_t L = modelCfg.decoderCfg.nBlocks;
        crossK.resize(L);
        crossV.resize(L);

        vai::TensorRefDict outs;
        for (uint32_t i = 0; i < L; ++i)
        {
            outs["outCrossK" + std::to_string(i)] = &crossK[i];
            outs["outCrossV" + std::to_string(i)] = &crossV[i];
        }

        sync();   // The GPU may still be reading kvCacheCounter and the old cross K / V.
        tokensSoFar = 0;
        *(uint32_t*)kvCacheCounter.map() = 0;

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

private:
    // Feeds tokenIds [T] after the cached ones; nextTokenId [1] gets the prediction
    void step(const vai::Tensor& tokenIds, vai::Tensor* nextTokenId)
    {
        VAI_ASSERT(nextTokenId);
        VAI_ASSERT(crossK.size() == modelCfg.decoderCfg.nBlocks);
        VAI_ASSERT(tokensSoFar + tokenIds.shape()[0] <= modelCfg.textContext);

        vai::TensorDict ins = { { "inTokenIds", tokenIds } };
        for (size_t i = 0; i < crossK.size(); ++i)
        {
            ins["inCrossK" + std::to_string(i)] = crossK[i];
            ins["inCrossV" + std::to_string(i)] = crossV[i];
        }

        sync();   // The GPU may still be reading kvCacheCounter.
        *(uint32_t*)kvCacheCounter.map() = tokensSoFar;
        tokensSoFar += tokenIds.shape()[0];

        (*this)(ins, { { "nextTokenId", nextTokenId } }, false);
    }
};


}   // namespace model::experimental::whisper

#endif   // EXPERIMENTAL_WHISPER_NET_H
