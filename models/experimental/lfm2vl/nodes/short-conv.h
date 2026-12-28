#ifndef EXPERIMENTAL_LFM2VL_NODES_SHORT_CONV_H
#define EXPERIMENTAL_LFM2VL_NODES_SHORT_CONV_H

#include "vai/nodes/common.h"
#include <vector>

namespace model::experimental::lfm2vl::node {

/////////////////////////////////////////////////////////////////////////////////////////
// ShortConv - LFM2 gated depthwise causal short convolution, fused
// Input : in0 [T, 3C]  (in_proj output, columns [B | C | x])
// Params: weight [C, L]  (depthwise kernel; L = conv_L_cache)
// State : convState [C, L-1] fp32  (B * x of the previous L-1 tokens)
// Output: out0 [T, C] = C * conv(B * x), the conv running over [state ; B * x]
//
// One kernel does the gate, the conv and the second gate, so the operator is
// in_proj -> this -> out_proj rather than three projections and two Muls.
//
// The state is carried in its own buffer and updated in place each forward, so
// a chunked prefill and single-token decode continue seamlessly. The KV-cache
// counter holds the tokens ahead of this forward and marks where a sequence
// starts: at a count of 0 the stored state is ignored (read as zero), so a
// reset zeroes the counter and never has to touch this buffer. Without a
// counter every forward starts a sequence.
/////////////////////////////////////////////////////////////////////////////////////////
class ShortConv : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;
    eva::Buffer kvCacheCounter_;

public:
    static constexpr uint32_t maxConvLen = 9;   // the shader's MAX_L
    static constexpr uint32_t tileT = 16;       // tokens per workgroup row

    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;
        vai::Dtype oDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t channels;                      // C (= hidden size)
        uint32_t convLen = 3;                   // L (conv_L_cache); L-1 tokens carried
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    ShortConv(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

    // The tokens ahead of this forward, 0 at a sequence start: a count the host writes
    // before the forward. A CacheManager's endPos will not do, as a cache ahead of this
    // node has already advanced it by the time the node runs.
    void setKvCacheCounter(eva::Buffer buffer) { kvCacheCounter_ = buffer; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams_;
};

inline ShortConv::ShortConv(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
    addSlot("weight");
    addSlot("convState");

    VAI_ASSERT(config_.convLen >= 2 && config_.convLen <= maxConvLen);

    // The node's own state, not a checkpoint tensor.
    const uint32_t lm1 = config_.convLen - 1u;
    (*this)["convState"] =
        vai::Tensor({ config_.channels, lm1 }, vai::Dtype::Fp32)
            .setFloats(std::vector<float>(size_t(config_.channels) * lm1, 0.0f));
}

inline void ShortConv::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];
    const vai::Tensor& wTen = (*this)["weight"];

    VAI_ASSERT(inTen.shape().size() == 2);
    VAI_ASSERT(inTen.shape()[1] == 3 * config_.channels);
    VAI_ASSERT(wTen.isShapeOf(config_.channels, config_.convLen));

    const PipeParams p = { .iDtype = inTen.dtype(), .wDtype = wTen.dtype(), .oDtype = oDtype };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_LFM2VL_SHADER_OUTPUT_DIR, "short-conv", {
            eva::constant_id<0>(config_.convLen),          // convLen (L)
            eva::constant_id<1>(tileT),                    // tileT
            eva::constant_id<SPEC_ID_DTYPE_O>(p.oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(p.iDtype),   // dtypeI
            eva::constant_id<SPEC_ID_DTYPE_W>(p.wDtype),   // dtypeW
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    (*this)["out0"] = vai::Tensor({ inTen.shape()[0], config_.channels }, oDtype);
}

inline void ShortConv::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto stateBuf = (*this)["convState"].buffer();

    descSet_.write({
        outBuf,
        (*this)["in0"].buffer(),
        stateBuf,
        (*this)["weight"].buffer(),
        kvCacheCounter_,
    });

    const uint32_t T = (*this)["in0"].shape()[0];
    struct
    {
        uint32_t T, C;
    } constants = { T, config_.channels };

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(config_.channels, 64u), CEIL_DIV(T, tileT))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / stateBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::lfm2vl::node

#endif   // EXPERIMENTAL_LFM2VL_NODES_SHORT_CONV_H
