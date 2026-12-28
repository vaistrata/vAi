#ifndef VAI_NODES_RMS_NORM_H
#define VAI_NODES_RMS_NORM_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  RmsNorm - RMS normalization over the feature axis, single kernel
  Input : in0    activations [..., D]
  Output: out0   normalized  [..., D]
  scale           [D] (or [1, D] as an input)
  shift           [D] (or [1, D] as an input), or out0's shape (e.g. the
                 residual stream a post-norm adds back)
                 Each applies when present: a parameter the loader filled, or an
                 input wired from upstream (e.g. pi0.5's adaRMS), at its own dtype.

  O[i, j] = I[i, j] * rsqrt(mean(I[i, :]^2) + eps) (* scale[j]) (+ shift[i, j])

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
        vai::Dtype wDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        float eps = 1e-5f;
        bool inPlace = false;     // out0 is in0
        uint32_t rowOffset = 0;   // with rowCount: rows of each [N, D] ahead of the first normalized
        uint32_t rowCount = 0;    // rows normalized of each [N, D]; 0: every row
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    RmsNorm(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

    // The loader filled it, or the graph wires it.
    bool hasScale() const { return (*this)["scale"].validShape(); }
    bool hasShift() const { return (*this)["shift"].validShape(); }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams;
    uint32_t rows_ = 0;          // rows normalized
    uint32_t blockRows_ = 1;     // rows of an in0 block (N with rowCount, else 1)
    uint32_t scaleStride_ = 0;   // scale elements from one row normalized to the next (0: shared)
    uint32_t modShift_ = 0;      // shift elements before it repeats (0: out0's shape)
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
    addSlot("out0");
    addSlot("in0");
    addSlot("scale");
    addSlot("shift");
}

inline void RmsNorm::prepare()
{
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
    // With rowCount, scale and shift may be one for each row or one for all.
    auto repeats = [&](const Tensor& t) {
        const size_t elems = t.numElements();
        return t.shape().back() == featSize && (elems == featSize || (count && elems == size_t(count) * featSize));
    };
    const Dtype wDtype = scaleTen ? scaleTen->dtype() : Dtype::None;
    VAI_ASSERT(!scaleTen || repeats(*scaleTen));
    scaleStride_ = scaleTen && scaleTen->numElements() > featSize ? featSize : 0u;

    const Dtype iDtype = inTen.dtype();
    VAI_ASSERT(!config_.inPlace || oDtype_ == Dtype::None);   // out0 is in0, at its dtype
    const Dtype oDtype = config_.inPlace ? iDtype : (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;

    const Dtype shiftDtype = shiftTen ? shiftTen->dtype() : Dtype::None;
    modShift_ = 0;
    if (shiftTen)
    {
        VAI_ASSERT(repeats(*shiftTen) || shiftTen->shape() == (config_.inPlace ? shape : outShape));
        modShift_ = repeats(*shiftTen) ? uint32_t(shiftTen->numElements()) : 0u;
    }

    const PipeParams p = rmsTuning(featSize, iDtype, wDtype, oDtype, device());
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("rms-norm", {
            eva::constant_id<0>(p.wgSize),                       // wgSize
            eva::constant_id<1>(p.sgReduce ? 1u : 0u),           // sgReduce
            eva::constant_id<2>(scaleTen ? 1u : 0u),             // hasScale
            eva::constant_id<3>(shiftTen ? 1u : 0u),             // hasShift
            eva::constant_id<4>(shiftDtype),                     // dtypeShift
            eva::constant_id<5>(config_.inPlace ? 1u : 0u),      // inPlace
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),           // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype),           // dtypeI
            eva::constant_id<SPEC_ID_DTYPE_W>(wDtype),           // dtypeW (scale)
            eva::constant_id<SPEC_ID_ALIGNED>(p.aligned ? 1u : 0u)  // aligned (vec4 loads)
        }, { .requiredSubgroupSize = p.sgSize });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    if (config_.inPlace)
        (*this)["out0"] = inTen;
    else
        (*this)["out0"] = Tensor(outShape, oDtype);
}

inline void RmsNorm::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = config_.inPlace ? eva::Buffer() : (*this)["in0"].buffer();
    auto scaleBuf = hasScale() ? (*this)["scale"].buffer() : eva::Buffer();
    auto shiftBuf = hasShift() ? (*this)["shift"].buffer() : eva::Buffer();

    descSet.write({ outBuf, inBuf, scaleBuf, shiftBuf });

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
        uint32_t gridX, blockRows, rowOffset, rowCount, scaleStride, modShift;
    } constants = { rows_, featSize, config_.eps, gx, blockRows_, config_.rowOffset, count, scaleStride_, modShift_ };

    cmdBuff
        .bindPipeline(pipe)
        .setPushConstants(0, sizeof(constants), &constants)
        .bindDescSets({descSet})
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif // VAI_NODES_RMS_NORM_H
