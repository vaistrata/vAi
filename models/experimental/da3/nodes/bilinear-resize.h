#ifndef EXPERIMENTAL_DA3_NODES_BILINEAR_RESIZE_H
#define EXPERIMENTAL_DA3_NODES_BILINEAR_RESIZE_H

#include "vai/nodes/common.h"

namespace model::experimental::da3::node {


/*=============================================================================
  BilinearResize - Resamples the two trailing axes bilinearly, corners aligned.
  Input:  in0  [..., Hi, Wi]
  Output: out0 [..., outHeight, outWidth]

  As torch.nn.functional.interpolate(mode="bilinear", align_corners=True): the
  corner pixels of the two grids coincide. An output axis of size 1 reads the
  first input row or column.
=============================================================================*/
class BilinearResize : public vai::Node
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
        uint32_t outHeight;
        uint32_t outWidth;
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    BilinearResize(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams_;
};


inline BilinearResize::BilinearResize(Config config)
: config_(config)
{
    VAI_ASSERT(config_.outHeight >= 1u && config_.outWidth >= 1u);

    addSlot("out0");
    addSlot("in0");
}

inline void BilinearResize::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape());
    VAI_ASSERT(inTen.shape().size() >= 2);

    const vai::Dtype iDtype = inTen.dtype();

    const PipeParams p = { .iDtype = iDtype };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "bilinear-resize", {
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype)    // dtypeI
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    std::vector<uint32_t> outShape = inTen.shape();
    outShape[outShape.size() - 2] = config_.outHeight;
    outShape[outShape.size() - 1] = config_.outWidth;
    (*this)["out0"] = vai::Tensor(outShape, oDtype);
}

inline void BilinearResize::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();

    descSet_.write({ outBuf, inBuf });

    const auto& shape = (*this)["in0"].shape();
    const uint32_t Hi = shape[shape.size() - 2];
    const uint32_t Wi = shape[shape.size() - 1];
    const uint32_t Ho = config_.outHeight;
    const uint32_t Wo = config_.outWidth;

    struct
    {
        uint32_t planes, Hi, Wi, Ho, Wo;
        float scaleY, scaleX;
    } constants = {
        vai::outerSize(shape, 2),
        Hi,
        Wi,
        Ho,
        Wo,
        Ho > 1u ? float(Hi - 1u) / float(Ho - 1u) : 0.0f,
        Wo > 1u ? float(Wi - 1u) / float(Wo - 1u) : 0.0f,
    };

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(Wo, Ho, constants.planes)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_BILINEAR_RESIZE_H
