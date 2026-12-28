#ifndef EXPERIMENTAL_RTDETRV2_NODES_ADD_H
#define EXPERIMENTAL_RTDETRV2_NODES_ADD_H

#include "vai/nodes/common.h"

namespace model::experimental::rtdetrv2::node {

/*=============================================================================
  Add - element-wise addition for residual connections
  Input: in0, in1 [same shape]
  Output: in0 + in1

  Inputs must have identical shapes and dtypes.
=============================================================================*/
class Add : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

public:
    struct Config
    {
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    Add();
    Add(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
};


inline Add::Add()
: Add(Config())
{
}

inline Add::Add(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
    addSlot("in1");
}

inline void Add::prepare()
{
    const vai::Tensor& in0Ten = (*this)["in0"];
    const vai::Tensor& in1Ten = (*this)["in1"];

    const vai::Dtype oDtype = oDtype_ == vai::Dtype::None ? oDefaultDtype() : oDtype_;
    pipe_ = pipelinePool().request(
        "add",
        {
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),          // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(in0Ten.dtype())   // dtypeI (in0 & in1)
        });
    if (!descSet_)
        descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    VAI_ASSERT(in1Ten.dtype() == in0Ten.dtype());
    VAI_ASSERT(in1Ten.shape() == in0Ten.shape());

    (*this)["out0"] = vai::Tensor(in0Ten.shape(), oDtype);
}

inline void Add::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto in0Buf = (*this)["in0"].buffer();
    auto in1Buf = (*this)["in1"].buffer();

    descSet_.write({ outBuf, in0Buf, in1Buf });

    uint32_t N = (*this)["in0"].numElements();

    // One thread per element; workgroups past the x limit fold into y (add.comp re-linearizes).
    constexpr uint32_t wgSize = 64;   // = local_size_x of add
    const uint32_t groups = CEIL_DIV(N, wgSize);
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(groups, limX));
    const uint32_t gx = CEIL_DIV(groups, gy);

    cmdBuff.bindPipeline(pipe_)
        .setPushConstants(0, sizeof(N), &N)
        .bindDescSets({ descSet_ })
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::rtdetrv2::node

#endif   // EXPERIMENTAL_RTDETRV2_NODES_ADD_H
