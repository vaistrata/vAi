#ifndef VAI_NODES_TOKEN_EMBEDDING_H
#define VAI_NODES_TOKEN_EMBEDDING_H

// Token (+ optional positional) embedding lookup.
#include "common.h"

namespace vai::node {


/*=============================================================================
  TokenEmbedding - token embedding, optionally fused with positional embedding
  Input : in0  token IDs   [..., T] (uint32)
  Output: out0 embedding   [..., T, D] (fp32)

  Leading axes are more sequences swept in one dispatch, the way a Linear takes its
  leading axes as more rows, so the output keeps the input's rank.

  posTableSize == 0 : O[n] = scale * W[ids[n]]                       (e.g. Llama3 — RoPE)
  posTableSize  > 0 : O[n] = scale * W[ids[n]] + posW[cachedCount + n]  (e.g. GPT-2)

  Only Gemma uses scale (sqrt(D)). It stays out of the weights because a tied LM head
  reads the same table. posTableSize > 0 adds a "posWeight" [posTableSize, D] slot
  and needs setKvCacheCounter() to supply cachedCount; positions restart at each
  sequence, which the kernel only has to work out when there is more than one.

  A quantized table is the "weight" tensor a Linear takes ([V, D], a quantized
  dtype), so a tied head shares it. The kernel dequantizes the rows it gathers.
=============================================================================*/
class TokenEmbedding : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;
    eva::Buffer kvCacheCounter;       // position offset; only used with a positional table

public:
    struct PipeParams {
        bool batched = false;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        uint32_t vocabSize;
        uint32_t embedDim;
        uint32_t posTableSize = 0;          // learned positional table rows; 0 = token only
        float scale = 1.0f;                 // multiplies the looked-up embedding
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    TokenEmbedding(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

    // Position offset for incremental (KV-cache) decoding; only used with a positional table.
    void setKvCacheCounter(eva::Buffer buffer) { kvCacheCounter = buffer; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams;
};


inline TokenEmbedding::TokenEmbedding(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
    addSlot("weight");
    if (config_.posTableSize)
        addSlot("posWeight");
}

inline void TokenEmbedding::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen   = (*this)["in0"];
    const Tensor& wTen = (*this)["weight"];

    VAI_ASSERT(inTen.validShape());
    VAI_ASSERT(wTen.isShapeOf(config_.vocabSize, config_.embedDim));

    const bool quant = isQuantDtype(wTen.dtype());
    VAI_ASSERT(!quant || wTen.dtype() == Dtype::Qint8 || wTen.dtype() == Dtype::Qint4);   // the kernel reads these two
    Dtype wDtype = wTen.dtype();   // a quantized W alone leaves dtypeW unread
    if (config_.posTableSize)
    {
        const Tensor& posWTen = (*this)["posWeight"];
        VAI_ASSERT(!isQuantDtype(posWTen.dtype()));
        VAI_ASSERT(quant || posWTen.dtype() == wTen.dtype());
        VAI_ASSERT(posWTen.isShapeOf(config_.posTableSize, config_.embedDim));
        wDtype = posWTen.dtype();
    }

    const auto& inShape = inTen.shape();
    const uint32_t seqCount = outerSize(inShape);
    std::vector<uint32_t> outShape = inShape;
    outShape.push_back(config_.embedDim);
    (*this)["out0"] = Tensor(outShape, oDtype);

    // Only more than one sequence makes a position wrap. The flag is baked in, so
    // a lone sequence runs the kernel it always did.
    const PipeParams p = { .batched = seqCount > 1 };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("token-embedding", {
            eva::constant_id<0>(config_.posTableSize ? 1u : 0u),                      // hasPosEmbed
            eva::constant_id<1>(p.batched ? 1u : 0u),                                 // batched
            eva::constant_id<2>(config_.vocabSize),                                   // V (where a quantized W's scales start)
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),                                // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_W>(wDtype),                                // dtypeW (a float W & posW)
            eva::constant_id<SPEC_ID_QUANTIZE>(quant ? wTen.dtype() : Dtype::None)    // quantize (W's quantized dtype)
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }
}

inline void TokenEmbedding::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf  = (*this)["out0"].buffer();
    auto inBuf   = (*this)["in0"].buffer();
    auto wBuf = (*this)["weight"].buffer();
    auto posWBuf = config_.posTableSize ? (*this)["posWeight"].buffer() : eva::Buffer();

    // Single set: 0=O(out), 1=tokenIds, 2=W, 3=posW, 4=kvCacheCount.
    // Without positional embedding, posW and the counter are bound empty.
    descSet.write({
        outBuf,
        inBuf,
        wBuf,
        config_.posTableSize ? posWBuf : eva::Buffer(),
        config_.posTableSize ? kvCacheCounter : eva::Buffer(),
    });

    const auto& inShape = (*this)["in0"].shape();
    const uint32_t T = inShape.back(), rows = outerSize(inShape) * T;

    struct {
        uint32_t rows, T, D;
        float scale;
    } constants = { rows, T, config_.embedDim, config_.scale };

    cmdBuff
        .bindPipeline(pipe)
        .bindDescSets({descSet})
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(config_.embedDim, rows)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif // VAI_NODES_TOKEN_EMBEDDING_H
