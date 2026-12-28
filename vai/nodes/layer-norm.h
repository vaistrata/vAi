#ifndef VAI_NODES_LAYER_NORM_H
#define VAI_NODES_LAYER_NORM_H

#include "common.h"

namespace vai::node {

/*=============================================================================
  LayerNorm - layer normalization over the feature axis, single kernel
  Input : activations [..., D]
  Output: normalized  [..., D]
  scale           [D] (or [1, D] as an input)
  shift           [D] (or [1, D] as an input), or out0's shape (e.g. the
                 residual stream a post-norm adds back); applies when present
                 Parameters the loader fills, or inputs wired from upstream (e.g.
                 DiT's adaLN), each at its own dtype.

  O[i, j] = (I[i, j] - mean(I[i, :])) * rsqrt(var(I[i, :]) + eps) * scale[j] + shift[i, j]

  One workgroup per row (layer-norm); the row statistics come from a
  shifted 1-pass reduction (Chan–Golub–LeVeque) accumulated in fp32
  regardless of I/O dtypes. Two spec-selected variants share the kernel:

  - reduction: subgroupAdd two-level when the device has subgroup arithmetic
    (subgroup size pinned to max — Intel varies it otherwise), shared-memory
    tree fallback everywhere else.
  - loads: four features at once (vec4 / f16vec4) when featSize % 4 == 0,
    scalar otherwise.

  Geometry / reduction / vec4 are selected per (featSize, device) in
  lnTuning(); the workgroup size depends on featSize, so the pipeline is
  requested in prepare() once the shape is known, and a tuning change
  re-requests it from the pool (no-op while the tuning stays put).

  inPlace: out0 is in0, at its dtype; in0 must not be read past this node.
=============================================================================*/
class LayerNorm : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams {
        uint32_t   wgSize   = 0;      // threads per row, ~4 elements each
        uint32_t   sgSize   = 0;      // forced subgroup size (0 = don't force; Intel)
        bool       sgReduce = false;  // subgroupAdd two-level reduction instead of the shared tree
        bool aligned = false;         // four-feature loads and stores (featSize % 4 == 0)
        vai::Dtype iDtype   = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        float eps = 1e-5f;
        bool inPlace = false;                   // out0 is in0
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    LayerNorm(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

    // The loader filled it, or the graph wires it.
    bool hasShift() const { return (*this)["shift"].validShape(); }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams;
    uint32_t modShift_ = 0;   // shift elements before it repeats (0: out0's shape)
};


// Workgroup geometry / kernel variants from device queries + shape:
// wgSize = pow2ceil(featSize / 4) in [sg, min(16 * sg, 1024)], subgroupAdd
// when supported (subgroup size pinned — Intel varies it otherwise).
inline LayerNorm::PipeParams lnTuning(uint32_t featSize, Dtype iDtype, Dtype wDtype, Dtype oDtype, eva::Device device)
{
    const uint32_t sg = device.maxSubgroupSize();

    // TODO (eva): maxComputeWorkGroupInvocations limit query — until then
    //             cap at 1024 (common desktop value; spec guarantees 128)
    const uint32_t cap = std::min(16u * sg, 1024u);
    uint32_t wg = sg;
    while (wg * 4u < featSize && wg < cap) wg *= 2u;        // pow2ceil(featSize / 4), [sg, cap]

    LayerNorm::PipeParams t;
    t.wgSize   = wg;
    t.sgReduce = device.supportsSubgroupArithmetic();
    t.aligned = featSize % 4u == 0u;
    t.sgSize   = t.sgReduce ? sg : 0u;
    t.iDtype   = iDtype;
    t.wDtype = wDtype;
    return t;
}


inline LayerNorm::LayerNorm(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
    addSlot("scale");
    addSlot("shift");
}

inline void LayerNorm::prepare()
{
    const Tensor& inTen = (*this)["in0"];
    const Tensor& scaleTen = (*this)["scale"];
    const Tensor* shiftTen = hasShift() ? &(*this)["shift"] : nullptr;

    uint32_t batchSize = outerSize(inTen.shape());
    uint32_t featSize  = inTen.shape().back();

    VAI_ASSERT(inTen.shape().size() >= 2);
    // run() folds rows over grid x/y; x*y covers any int batch on spec-minimum
    // (65535 per axis) devices, so this is defense against a broken query.
    VAI_ASSERT(
        uint64_t(batchSize) <=
        uint64_t(device().maxComputeWorkGroupCount()[0]) * device().maxComputeWorkGroupCount()[1]);
    const Dtype wDtype = scaleTen.dtype();
    VAI_ASSERT(scaleTen.shape().back() == featSize && scaleTen.numElements() == featSize);

    const Dtype iDtype = inTen.dtype();
    VAI_ASSERT(!config_.inPlace || oDtype_ == Dtype::None);   // out0 is in0, at its dtype
    const Dtype oDtype = config_.inPlace ? iDtype : (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;

    const Dtype shiftDtype = shiftTen ? shiftTen->dtype() : Dtype::None;
    modShift_ = 0;
    if (shiftTen)
    {
        const bool repeats = shiftTen->shape().back() == featSize && shiftTen->numElements() == featSize;
        VAI_ASSERT(repeats || shiftTen->shape() == inTen.shape());
        modShift_ = repeats ? featSize : 0u;
    }

    const PipeParams p = lnTuning(featSize, iDtype, wDtype, oDtype, device());
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("layer-norm", {
            eva::constant_id<0>(p.wgSize),                      // wgSize
            eva::constant_id<1>(p.sgReduce ? 1u : 0u),          // sgReduce
            eva::constant_id<2>(shiftTen ? 1u : 0u),            // hasShift
            eva::constant_id<3>(shiftDtype),                    // dtypeShift
            eva::constant_id<4>(config_.inPlace ? 1u : 0u),     // inPlace
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),          // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype),          // dtypeI
            eva::constant_id<SPEC_ID_DTYPE_W>(wDtype),          // dtypeW (scale)
            eva::constant_id<SPEC_ID_ALIGNED>(p.aligned ? 1u : 0u)  // aligned (four-feature loads)
        }, { .requiredSubgroupSize = p.sgSize });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    if (config_.inPlace)
        (*this)["out0"] = inTen;
    else
        (*this)["out0"] = Tensor(inTen.shape(), oDtype);
}

inline void LayerNorm::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = config_.inPlace ? eva::Buffer() : (*this)["in0"].buffer();
    auto scaleBuf = (*this)["scale"].buffer();
    auto shiftBuf = hasShift() ? (*this)["shift"].buffer() : eva::Buffer();

    descSet.write({ outBuf, inBuf, scaleBuf, shiftBuf });

    const auto& shape = (*this)["in0"].shape();
    uint32_t batchSize = outerSize(shape);
    uint32_t featSize  = shape.back();

    // One workgroup per row, rows folded over grid x/y — x alone caps at 65535
    // on some devices (Intel), below a long prefill's row count. gy stays 1
    // (gx = batchSize, today's geometry) until the batch outgrows the x limit.
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy   = std::max(1u, CEIL_DIV(batchSize, limX));
    const uint32_t gx   = CEIL_DIV(batchSize, gy);

    struct {
        uint32_t batchSize, featSize;
        float eps;
        uint32_t gridX, modShift;
    } constants = { batchSize, featSize, config_.eps, gx, modShift_ };

    cmdBuff
        .bindPipeline(pipe)
        .setPushConstants(0, sizeof(constants), &constants)
        .bindDescSets({descSet})
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif // VAI_NODES_LAYER_NORM_H
