#ifndef VAI_NODES_INDEX_SELECT_H
#define VAI_NODES_INDEX_SELECT_H

#include "common.h"
#include <algorithm>
#include <limits>

namespace vai::node {

/*=============================================================================
  IndexSelect - read the rows an index lists, as torch.index_select along axis 0
  Input:  in0   [N, d1, .., dn]   (fp32 or fp16)
          index [K] with indexSlot: uint32 in 4-byte slots, as token ids ride
  Output: out0  [K, d1, .., dn]   out0[k] = in0[index[k]], in0's dtype

  The index is K uint32: by default in a host-visible buffer the model owns and
  hands over with setIndex(buffer, K), or with indexSlot the input "index" (e.g.
  one the GPU computes). It is read at dispatch time, so rewriting the buffer
  after sync() needs no re-recording; a new K does, as out0's shape follows it.

  Rows come in index order, repeats kept. An entry past N gives a zero row.
  With constantInput, in0 is a parameter the loader fills (e.g. a lookup table).
=============================================================================*/
class IndexSelect : public Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;
    eva::Buffer index_;
    uint32_t vecElems_ = 0;   // elements one thread moves: 4, 2 or 1
    uint32_t rowUnits_ = 0;   // a row (the axes behind axis 0) in vecElems_ units
    uint32_t rows_ = 0;       // N
    uint32_t count_ = 0;      // K

public:
    struct Config
    {
        bool constantInput = false;   // in0 is a parameter, not an input
        bool indexSlot = false;       // the index is the input "index", not setIndex's buffer
    } config_;

    IndexSelect();
    IndexSelect(Config config);
    void setIndex(eva::Buffer buffer, uint32_t entries);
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
    addSlot("out0", NodeSlot::Output);
    addSlot("in0", config_.constantInput ? NodeSlot::Persistent : NodeSlot::Input);
    if (config_.indexSlot)
        addSlot("index", NodeSlot::Input);
}

// The recording binds the buffer and sizes out0 by K, so a change to either re-records.
inline void IndexSelect::setIndex(eva::Buffer buffer, uint32_t entries)
{
    VAI_ASSERT(!config_.indexSlot);
    if (buffer != index_ || entries != count_)
        ownedNet_->invalidateCommandBuffer();
    index_ = buffer;
    count_ = entries;
}

inline void IndexSelect::prepare()
{
    const Tensor& in = (*this)["in0"];
    VAI_ASSERT(in.validShape());
    VAI_ASSERT(in.dtype() == Dtype::Fp32 || in.dtype() == Dtype::Fp16);
    if (config_.indexSlot)
    {
        const Tensor& idx = (*this)["index"];
        VAI_ASSERT(idx.validShape() && idx.shape().size() == 1 && idx.dtype() == Dtype::Fp32);
        count_ = idx.shape()[0];
    }
    else
    {
        VAI_ASSERT(index_ && "IndexSelect: setIndex() was never called");
        VAI_ASSERT(index_.size() >= uint64_t(count_) * sizeof(uint32_t));
    }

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
    auto indexBuf = config_.indexSlot ? (*this)["index"].buffer() : eva::BufferRange(index_);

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
