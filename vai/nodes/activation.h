#ifndef VAI_NODES_ACTIVATION_H
#define VAI_NODES_ACTIVATION_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  Activation - Applies an element-wise activation.
  Input: in0 [any shape]
  Output: activation(in0); optionally in-place

  The inPlace option aliases the output to the input, at its dtype. Otherwise, the
  output uses separate storage.
=============================================================================*/
class Activation : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        vai::ActType actType = vai::ActType::None;
        bool inPlace = false;
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    Activation(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams;
};


inline Activation::Activation(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
}

inline void Activation::prepare()
{
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape());

    const Dtype iDtype = inTen.dtype();
    VAI_ASSERT(!config_.inPlace || oDtype_ == Dtype::None);   // out0 is in0, at its dtype
    const Dtype oDtype = config_.inPlace ? iDtype : (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;

    const PipeParams p = { .iDtype = iDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("activation", {
            eva::constant_id<0>(config_.inPlace ? 1u : 0u),      // inPlace
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype),           // dtypeI
            eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t) config_.actType)   // actType
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    if (config_.inPlace)
        (*this)["out0"] = inTen;
    else
        (*this)["out0"] = Tensor(inTen.shape(), oDtype);
}

inline void Activation::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf  = config_.inPlace ? eva::Buffer() : (*this)["in0"].buffer();

    descSet.write({ outBuf, inBuf });

    uint32_t N = (*this)["out0"].numElements();

    struct {
        uint32_t N;
    } constants = { N };

    // One thread per element; workgroups past the x limit fold into y (activation.comp re-linearizes).
    constexpr uint32_t wgSize = 256;   // = local_size_x of activation
    const uint32_t groups = CEIL_DIV(N, wgSize);
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(groups, limX));
    const uint32_t gx = CEIL_DIV(groups, gy);

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif // VAI_NODES_ACTIVATION_H
