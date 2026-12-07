#ifndef VAI_NODES_RMS_NORM_H
#define VAI_NODES_RMS_NORM_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  RmsNorm - RMS normalization over the feature axis, single kernel
  Input : in0    activations [..., D]
  Output: out0   normalized  [..., D]
  scale / shift   [D] (or [1, D] as an input), each applied when present: a
                 parameter the loader filled, or an input wired upstream under
                 Config::coeffsAsInputs (e.g. pi0.5's adaRMS)
  residual       [..., D] as out0, added to the output when wired

  O[i, j] = I[i, j] * rsqrt(mean(I[i, :]^2) + eps) (* scale[j]) (+ shift[j]) (+ residual[i, j])

  The row statistic is a 1-pass sum of squares accumulated in fp32 regardless
  of I/O dtypes. The workgroup size depends on D, so the pipeline is requested in
  prepare() once the shape is known.

  inPlace: out0 is in0, at its dtype; in0 must not be read past this node.
  rowCount > 0: in0 is [..., N, D] and only rows [rowOffset, rowOffset +
  rowCount) of each N are normalized (e.g. a fused projection's Q and K
  heads), out0 [..., rowCount, D], or in0 with the rest untouched under
  inPlace. scale / shift may then be [rowCount, D], one for each row.
=============================================================================*/
class RmsNorm : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams {
        uint32_t   wgSize   = 0;      // threads per row, ~4 elements each
        uint32_t   sgSize   = 0;      // forced subgroup size (0 = don't force; Intel)
        bool       sgReduce = false;  // subgroupAdd two-level reduction instead of the shared tree
        bool       aligned  = false;  // vec4 I/O loads (fp32, featSize % 4 == 0)
        vai::Dtype iDtype   = vai::Dtype::None;
        vai::Dtype wDtype   = vai::Dtype::None;
        bool hasScale = false;
        bool hasShift = false;
        bool hasResidual = false;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        float eps = 1e-5f;
        bool coeffsAsInputs = false;   // scale / shift are inputs, not parameters
        bool inPlace = false;          // out0 is in0
        uint32_t rowOffset = 0;        // with rowCount: rows of each [N, D] ahead of the first normalized
        uint32_t rowCount = 0;         // rows normalized of each [N, D]; 0: every row
    } config_;

    RmsNorm(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    // The loader filled it, or under coeffsAsInputs it is wired.
    bool hasScale() const { return (*this)["scale"].validShape(); }
    bool hasShift() const { return (*this)["shift"].validShape(); }
    // The graph wires it.
    bool hasResidual() const { return (*this)["residual"].validShape(); }

private:
    PipeParams pipeParams;
    uint32_t rows_ = 0;          // rows normalized
    uint32_t blockRows_ = 1;     // rows of an in0 block (N with rowCount, else 1)
    uint32_t scaleStride_ = 0;   // scale / shift elements from one row normalized to the next (0: shared)
};


// Workgroup geometry / kernel variants from device queries + shape:
// wgSize = pow2ceil(featSize / 4) in [sg, min(16 * sg, 1024)], subgroupAdd
// when supported (subgroup size pinned — Intel varies it otherwise).
inline RmsNorm::PipeParams rmsTuning(uint32_t featSize, Dtype iDtype, Dtype wDtype, Dtype oDtype, eva::Device device)
{
    const uint32_t sg = device.maxSubgroupSize();

    // TODO (eva): maxComputeWorkGroupInvocations limit query — until then
    //             cap at 1024 (common desktop value; spec guarantees 128)
    const uint32_t cap = std::min(16u * sg, 1024u);
    uint32_t wg = sg;
    while (wg * 4u < featSize && wg < cap) wg *= 2u;        // pow2ceil(featSize / 4), [sg, cap]

    RmsNorm::PipeParams t;
    t.wgSize   = wg;
    t.sgReduce = device.supportsSubgroupArithmetic();
    t.aligned  = (iDtype == Dtype::Fp32 && oDtype == Dtype::Fp32 && featSize % 4u == 0u);
    t.sgSize   = t.sgReduce ? sg : 0u;
    t.iDtype   = iDtype;
    t.wDtype   = wDtype;
    return t;
}


inline RmsNorm::RmsNorm(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    const NodeSlot::Type wSlot = config_.coeffsAsInputs ? NodeSlot::input : NodeSlot::persistent;
    addSlot("scale", wSlot);
    addSlot("shift", wSlot);
    addSlot("residual", NodeSlot::input);
}

inline void RmsNorm::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    const Tensor* scaleTen = hasScale() ? &(*this)["scale"] : nullptr;
    const Tensor* shiftTen = hasShift() ? &(*this)["shift"] : nullptr;

    const auto& shape = inTen.shape();
    VAI_ASSERT(shape.size() >= 2);
    const uint32_t featSize = shape.back();
    const uint32_t count = config_.rowCount;
    // Rows of each [N, D]: count of them from rowOffset, else every row its own block.
    blockRows_ = count ? shape[shape.size() - 2] : 1u;
    VAI_ASSERT(!count || config_.rowOffset + count <= blockRows_);
    rows_ = uint32_t(outerSize(shape)) / blockRows_ * (count ? count : 1u);
    std::vector<uint32_t> outShape = shape;
    if (count)
        outShape[shape.size() - 2] = count;

    // run() folds rows over grid x/y; x*y covers any int batch on spec-minimum
    // (65535 per axis) devices, so this is defense against a broken query.
    VAI_ASSERT(
        uint64_t(rows_) <= uint64_t(device().maxComputeWorkGroupCount()[0]) * device().maxComputeWorkGroupCount()[1]);
    // scale / shift share typeW: the loader's dtype, or the producer's under coeffsAsInputs.
    // Neither present: None, typeW unread. With rowCount, one for each row or one for all.
    const Dtype wDtype = scaleTen ? scaleTen->dtype() : shiftTen ? shiftTen->dtype() : Dtype::None;
    for (const Tensor* t : {scaleTen, shiftTen})
    {
        if (!t) continue;
        VAI_ASSERT(t->dtype() == wDtype);
        VAI_ASSERT(
            t->shape().back() == featSize &&
            (t->numElements() == featSize || (count && t->numElements() == size_t(count) * featSize)));
    }
    const Tensor* coeffTen = scaleTen ? scaleTen : shiftTen;
    scaleStride_ = coeffTen && coeffTen->numElements() > featSize ? featSize : 0u;
    VAI_ASSERT(!scaleTen || !shiftTen || scaleTen->numElements() == shiftTen->numElements());

    const Dtype iDtype = inTen.dtype();
    if (config_.inPlace)   // in-place reads and writes the same buffer
        VAI_ASSERT(oDtype == iDtype);
    if (hasResidual())
    {
        const Tensor& rTen = (*this)["residual"];
        VAI_ASSERT(rTen.shape() == (config_.inPlace ? shape : outShape));
        VAI_ASSERT(rTen.dtype() == iDtype);
    }

    PipeParams p = rmsTuning(featSize, iDtype, wDtype, config_.inPlace ? iDtype : oDtype, device());
    p.hasScale = scaleTen != nullptr;
    p.hasShift = shiftTen != nullptr;
    p.hasResidual = hasResidual();
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("rms-norm", {
            eva::constant_id<0>(p.wgSize),                       // wgSize
            eva::constant_id<1>(p.sgReduce ? 1u : 0u),           // sgReduce
            eva::constant_id<2>(p.hasScale ? 1u : 0u),           // hasScale
            eva::constant_id<3>(p.hasShift ? 1u : 0u),           // hasShift
            eva::constant_id<4>(p.hasResidual ? 1u : 0u),        // hasResidual
            eva::constant_id<5>(config_.inPlace ? 1u : 0u),      // inPlace
            eva::constant_id<SPEC_ID_TYPE_O>(config_.inPlace ? iDtype : oDtype),   // typeO
            eva::constant_id<SPEC_ID_TYPE_I>(iDtype),            // typeI
            eva::constant_id<SPEC_ID_TYPE_W>(wDtype),            // typeW (scale & shift)
            eva::constant_id<SPEC_ID_ALIGNED>(p.aligned ? 1u : 0u)  // aligned (vec4 loads)
        }, { .requiredSubgroupSize = p.sgSize });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    (*this)["out0"] = config_.inPlace ? inTen : Tensor(outShape, oDtype);
}

inline void RmsNorm::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = config_.inPlace ? eva::Buffer() : (*this)["in0"].buffer();
    auto scaleBuf = pipeParams.hasScale ? (*this)["scale"].buffer() : eva::Buffer();
    auto shiftBuf = pipeParams.hasShift ? (*this)["shift"].buffer() : eva::Buffer();
    auto resBuf = pipeParams.hasResidual ? (*this)["residual"].buffer() : (config_.inPlace ? outBuf : inBuf);

    descSet.write({ outBuf, inBuf, scaleBuf, shiftBuf, resBuf });

    const uint32_t featSize = (*this)["in0"].shape().back();
    const uint32_t count = config_.rowCount ? config_.rowCount : 1u;

    // One workgroup per row, rows folded over grid x/y — x alone caps at 65535
    // on some devices (Intel), below a long prefill's row count. gy stays 1
    // (gx = rows, today's geometry) until the rows outgrow the x limit.
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(rows_, limX));
    const uint32_t gx = CEIL_DIV(rows_, gy);

    struct {
        uint32_t batchSize, featSize;
        float eps;
        uint32_t gridX, blockRows, rowOffset, rowCount, scaleStride;
    } constants = { rows_, featSize, config_.eps, gx, blockRows_, config_.rowOffset, count, scaleStride_ };

    cmdBuff
        .bindPipeline(pipe)
        .setPushConstants(0, sizeof(constants), &constants)
        .bindDescSets({descSet})
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif // VAI_NODES_RMS_NORM_H
