#ifndef EXPERIMENTAL_DA3_NODES_EXP_H
#define EXPERIMENTAL_DA3_NODES_EXP_H

#include "vai/nodes/common.h"
#include <algorithm>

namespace model::experimental::da3::node {


/*=============================================================================
  Exp - Applies an element-wise exponential, then adds a constant.
  Input:  in0  [any shape]
  Output: out0 [same shape] = exp(in0) + offset

  The head's logits become depth with offset 0 and confidence with offset 1.
=============================================================================*/
class Exp : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

public:
    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        float offset = 0.0f;
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    Exp();
    Exp(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams_;
};


inline Exp::Exp()
: Exp(Config())
{
}

inline Exp::Exp(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
}

inline void Exp::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape());

    const vai::Dtype iDtype = inTen.dtype();

    const PipeParams p = { .iDtype = iDtype };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "exp", {
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype)    // dtypeI
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    (*this)["out0"] = vai::Tensor(inTen.shape(), oDtype);
}

inline void Exp::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();

    descSet_.write({ outBuf, inBuf });

    struct
    {
        uint32_t N;
        float offset;
    } constants = { uint32_t((*this)["out0"].numElements()), config_.offset };

    // One thread per element; workgroups past the x limit fold into y (exp.comp re-linearizes).
    constexpr uint32_t wgSize = 256;   // = local_size_x of exp
    const uint32_t groups = CEIL_DIV(constants.N, wgSize);
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(groups, limX));
    const uint32_t gx = CEIL_DIV(groups, gy);

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_EXP_H
