#ifndef VAI_NODES_INDEX_COPY_H
#define VAI_NODES_INDEX_COPY_H

#include "common.h"

namespace vai::node {

/*=============================================================================
  IndexCopy - write source slices where an index says, as torch.index_copy
  Input:  in0   [d0, .., d(r-1)]
          src   in0's shape with d(axis) replaced by N
          index [N]   uint32 in 4-byte slots, as token ids ride
  Output: out0  in0 with out0[.., index[n], ..] = src[.., n, ..] along axis

  An entry past d(axis) leaves its slice unwritten.

  out0 aliases in0 and only the N slices are written (= index_copy_), so no
  other node may read in0 after this one. src may be left out of a recording,
  and out0 then aliases in0 with nothing recorded. src is converted to in0's
  dtype when the two differ.

  With accumulate, src is added instead, and the index must hold no repeats.
=============================================================================*/
class IndexCopy : public Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;
    uint32_t vecElems_ = 0;   // elements one thread moves: 4, 2 or 1
    uint32_t rowUnits_ = 0;   // a slice row (the axes behind axis) in vecElems_ units
    uint32_t count_ = 0;      // N
    uint32_t axisSize_ = 0;   // d(axis)
    uint32_t rows_ = 0;       // source rows: outer * N
    bool passthrough_ = false;

public:
    struct Config {
        uint32_t axis = 0;
        bool accumulate = false;   // out0[.., index[n], ..] += src[.., n, ..], as torch.index_put_(accumulate=True)
    } config_;

    IndexCopy();
    IndexCopy(Config config);
    void setIndex(Tensor index);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
};


inline IndexCopy::IndexCopy() : IndexCopy(Config()) {}

inline IndexCopy::IndexCopy(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
    addSlot("src");
    addSlot("index");
    flags_ |= partialInputs;
}

// The recording binds the index's buffer, so a change re-records.
// One without a buffer is set before the first forward, which records anyway.
inline void IndexCopy::setIndex(Tensor index)
{
    Tensor& current = (*this)["index"];
    if (current.gpuBufferBound() && index.gpuBufferBound() &&
        (current.buffer().buffer != index.buffer().buffer || current.baseOffset() != index.baseOffset()))
        ownedNet_->invalidateCommandBuffer();
    current = std::move(index);
}

inline void IndexCopy::prepare()
{
    const Tensor& dst = (*this)["in0"];
    const Tensor& src = (*this)["src"];
    VAI_ASSERT(dst.validShape());

    (*this)["out0"] = dst;

    passthrough_ = !src.validShape();
    if (passthrough_)
        return;

    const auto& dstShape = dst.shape();
    const auto& srcShape = src.shape();
    const uint32_t axis = config_.axis;
    VAI_ASSERT(axis < dstShape.size() && srcShape.size() == dstShape.size());
    for (size_t i = 0; i < dstShape.size(); ++i)
        VAI_ASSERT(i == axis || srcShape[i] == dstShape[i]);

    count_ = srcShape[axis];
    axisSize_ = dstShape[axis];
    rows_ = outerSize(srcShape, srcShape.size() - axis - 1);
    const Tensor& idx = (*this)["index"];
    VAI_ASSERT(idx.validShape() && idx.shape().size() == 1 && idx.dtype() == Dtype::Fp32);
    VAI_ASSERT(idx.shape()[0] == count_);

    const uint64_t rowElems = src.numElements() / rows_;
    vecElems_ = rowElems % 4 == 0 ? 4 : rowElems % 2 == 0 ? 2 : 1;
    rowUnits_ = uint32_t(rowElems / vecElems_);

    // clang-format off
    pipe_ = pipelinePool().request("index-copy", {
        eva::constant_id<0>(vecElems_),                   // vecElems
        eva::constant_id<1>(config_.accumulate),          // accumulate
        eva::constant_id<SPEC_ID_DTYPE_O>(dst.dtype()),   // dtypeO
        eva::constant_id<SPEC_ID_DTYPE_I>(src.dtype())    // dtypeI
    });
    // clang-format on
    if (!descSet_)
        descSet_ = gVaiDestSetPool(pipe_.descSetLayout(0));
}

inline void IndexCopy::run(eva::CommandBuffer cmdBuff)
{
    if (passthrough_)
        return;

    auto outBuf = (*this)["out0"].buffer();
    auto srcBuf = (*this)["src"].buffer();
    auto indexBuf = (*this)["index"].buffer();

    struct {
        uint32_t rowUnits, count, axisSize, rows;
    } constants = { rowUnits_, count_, axisSize_, rows_ };

    descSet_.write({ outBuf, srcBuf, indexBuf });
    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(rowUnits_, rows_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif // VAI_NODES_INDEX_COPY_H
