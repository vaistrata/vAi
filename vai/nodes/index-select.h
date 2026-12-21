#ifndef VAI_NODES_INDEX_SELECT_H
#define VAI_NODES_INDEX_SELECT_H

#include "common.h"
#include <algorithm>
#include <limits>

namespace vai::node {

/*=============================================================================
  IndexSelect - read the rows an index lists, as torch.index_select along axis 0
  Input:  in0   [N, d1, .., dn]   (fp32 or fp16)
          index [K]               uint32 in 4-byte slots, as token ids ride
  Output: out0  [K, d1, .., dn]   out0[k] = in0[index[k]], in0's dtype

  Rows come in index order, repeats kept. An entry past N gives a zero row.
=============================================================================*/
class IndexSelect : public Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;
    uint32_t vecElems_ = 0;   // elements one thread moves: 4, 2 or 1
    uint32_t rowUnits_ = 0;   // a row (the axes behind axis 0) in vecElems_ units
    uint32_t rows_ = 0;       // N
    uint32_t count_ = 0;      // K

public:
    struct Config
    {
    } config_;

    IndexSelect();
    IndexSelect(Config config);
    void setIndex(Tensor index);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
};


inline IndexSelect::IndexSelect()
: IndexSelect(Config())
{
}

inline IndexSelect::IndexSelect(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
    addSlot("index");
}

// The recording binds the index's buffer and sizes out0 by K, so a change to either re-records.
// One without a buffer is set before the first forward, which records anyway.
inline void IndexSelect::setIndex(Tensor index)
{
    Tensor& current = (*this)["index"];
    if (current.gpuBufferBound() && index.gpuBufferBound() &&
        (current.buffer().buffer != index.buffer().buffer || current.baseOffset() != index.baseOffset() ||
         current.shape() != index.shape()))
        ownedNet_->invalidateCommandBuffer();
    current = std::move(index);
}

inline void IndexSelect::prepare()
{
    const Tensor& in = (*this)["in0"];
    VAI_ASSERT(in.validShape());
    VAI_ASSERT(in.dtype() == Dtype::Fp32 || in.dtype() == Dtype::Fp16);
    const Tensor& idx = (*this)["index"];
    VAI_ASSERT(idx.validShape() && idx.shape().size() == 1 && idx.dtype() == Dtype::Fp32);
    count_ = idx.shape()[0];

    const auto& shape = in.shape();
    rows_ = shape[0];
    VAI_ASSERT(rows_ > 0 && count_ > 0);
    VAI_ASSERT(count_ <= device().maxComputeWorkGroupCount()[1]);   // a row of workgroups per index entry

    const uint64_t rowElems = in.numElements() / rows_;
    vecElems_ = rowElems % 4 == 0 ? 4 : rowElems % 2 == 0 ? 2 : 1;
    rowUnits_ = uint32_t(rowElems / vecElems_);
    VAI_ASSERT(uint64_t(std::max(rows_, count_)) * rowUnits_ <= std::numeric_limits<uint32_t>::max());

    // clang-format off
    pipe_ = pipelinePool().request("index-select", {
        eva::constant_id<0>(vecElems_),                 // vecElems
        eva::constant_id<SPEC_ID_DTYPE_I>(in.dtype())   // dtypeI (in0 and out0)
    });
    // clang-format on
    if (!descSet_)
        descSet_ = gVaiDestSetPool(pipe_.descSetLayout(0));

    std::vector<uint32_t> outShape = shape;
    outShape[0] = count_;
    (*this)["out0"] = Tensor(outShape, in.dtype());
}

inline void IndexSelect::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto indexBuf = (*this)["index"].buffer();

    struct
    {
        uint32_t rowUnits, rows, count;
    } constants = { rowUnits_, rows_, count_ };

    descSet_.write({ outBuf, inBuf, indexBuf });
    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(rowUnits_, count_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_INDEX_SELECT_H
