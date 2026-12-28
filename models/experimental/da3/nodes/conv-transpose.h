#ifndef EXPERIMENTAL_DA3_NODES_CONV_TRANSPOSE_H
#define EXPERIMENTAL_DA3_NODES_CONV_TRANSPOSE_H

#include "vai/nodes/common.h"

namespace model::experimental::da3::node {


/*=============================================================================
  ConvTranspose - Transposed 2D convolution whose stride is its kernel size.
  Input:  in0    [..., Ci, H, W]
  Params: weight [Ci, Co, k, k]   as torch.nn.ConvTranspose2d stores it
          bias   [Co]             optional
  Output: out0   [..., Co, H * k, W * k]

  As torch.nn.functional.conv_transpose2d(stride=k, padding=0). With the stride
  the kernel size the input pixels' k x k tiles do not overlap: output pixel
  (y, x) reads input pixel (y / k, x / k) alone, through kernel tap (y % k, x % k).
  Every axis ahead of the channels is one more plane.
=============================================================================*/
class ConvTranspose : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

public:
    static constexpr uint32_t tile = 64;   // pixels and output columns a workgroup covers

    struct PipeParams
    {
        vai::Dtype oDtype = vai::Dtype::None;
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;
        bool hasBias = false;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t inChannels;
        uint32_t outChannels;
        uint32_t kernelSize;                    // k, the stride as well
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    ConvTranspose(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams_;
};


inline ConvTranspose::ConvTranspose(Config config)
: config_(config)
{
    VAI_ASSERT(config_.inChannels >= 1u && config_.outChannels >= 1u && config_.kernelSize >= 1u);

    addSlot("out0");
    addSlot("in0");
    addSlot("weight");
    addSlot("bias");
}

inline void ConvTranspose::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];
    const vai::Tensor& weight = (*this)["weight"];
    const vai::Tensor& bias = (*this)["bias"];
    const uint32_t k = config_.kernelSize;
    VAI_ASSERT(inTen.validShape() && inTen.shape().size() >= 3);
    VAI_ASSERT(inTen.shape()[inTen.shape().size() - 3] == config_.inChannels);
    VAI_ASSERT(weight.isShapeOf(config_.inChannels, config_.outChannels, k, k));
    VAI_ASSERT(weight.dtype() == vai::Dtype::Fp32 || weight.dtype() == vai::Dtype::Fp16);
    VAI_ASSERT(!bias.validShape() || (bias.isShapeOf(config_.outChannels) && bias.dtype() == weight.dtype()));

    const PipeParams p = {
        .oDtype = oDtype,
        .iDtype = inTen.dtype(),
        .wDtype = weight.dtype(),
        .hasBias = bias.validShape(),
    };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "conv-transpose", {
            eva::constant_id<0>(uint32_t(p.hasBias)),      // hasBias
            eva::constant_id<SPEC_ID_DTYPE_O>(p.oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(p.iDtype),   // dtypeI
            eva::constant_id<SPEC_ID_DTYPE_W>(p.wDtype)    // dtypeW
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    std::vector<uint32_t> outShape = inTen.shape();
    outShape[outShape.size() - 3] = config_.outChannels;
    outShape[outShape.size() - 2] *= k;
    outShape[outShape.size() - 1] *= k;
    (*this)["out0"] = vai::Tensor(outShape, oDtype);
}

inline void ConvTranspose::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto weightBuf = (*this)["weight"].buffer();
    // Without a bias the weight stands in at its binding, which the kernel then does not read.
    auto biasBuf = pipeParams_.hasBias ? (*this)["bias"].buffer() : weightBuf;

    descSet_.write({ outBuf, inBuf, weightBuf, biasBuf });

    const auto& shape = (*this)["in0"].shape();
    struct
    {
        uint32_t Ci, Co, H, W, k;
    } constants = {
        config_.inChannels, config_.outChannels, shape[shape.size() - 2], shape.back(), config_.kernelSize,
    };
    const uint32_t columns = config_.outChannels * config_.kernelSize * config_.kernelSize;

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(CEIL_DIV(constants.H * constants.W, tile), CEIL_DIV(columns, tile), vai::outerSize(shape, 3))
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_CONV_TRANSPOSE_H
