#ifndef EXPERIMENTAL_DA3_NODES_EXPAND_H
#define EXPERIMENTAL_DA3_NODES_EXPAND_H

#include "vai/nodes/common.h"
#include <algorithm>

namespace model::experimental::da3::node {


/*=============================================================================
  Expand - Repeats a tensor along its size-1 axes, as torch.Tensor.expand.
  Input:  in0  [any shape]   (a parameter under constantInput)
          like [L.., ...]    optional; required under constantInput
  Output: out0 [L.., sizes..]

  sizes are out0's trailing axes, -1 keeping in0's size on that axis. The axes
  ahead of them are like's axes ahead of its last sizes.size(), or without like
  in0's own. in0 lines up with out0 from the right: each of its axes has out0's
  size or is 1 and repeats, and the axes it lacks are new ones.

  A parameter has no place of its own in the graph, so under constantInput
  like is also what schedules the node. With nothing to repeat out0 aliases an
  input in0.

  sizes holds at most maxRank axes. A run of neighbouring axes that all repeat,
  or that in0 all has, is merged into one, and out0 has at most maxRank then.
=============================================================================*/
class Expand : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;
    bool skip_ = false;   // out0 is in0 itself -> nothing for run() to record

public:
    static constexpr uint32_t maxRank = 8;   // limited by hardcoded layout in shader

    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        uint32_t rank = 0;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        std::vector<int64_t> sizes;   // out0's trailing axes; -1 keeps in0's
        bool constantInput = false;   // in0 is a stored tensor instead of a graph input
    } config_;

    Expand(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams_;
    std::vector<uint32_t> outDims_;     // out0 as the kernel sees it: size-1 axes dropped, runs merged
    std::vector<uint32_t> inStrides_;   // the in0 stride each of them contributes; 0 where it repeats
};


inline Expand::Expand(Config config)
: config_(std::move(config))
{
    VAI_ASSERT(!config_.sizes.empty() && config_.sizes.size() <= maxRank);

    addSlot("out0", vai::NodeSlot::Output);
    addSlot("in0", config_.constantInput ? vai::NodeSlot::Persistent : vai::NodeSlot::Input);
    addSlot("like", vai::NodeSlot::Input);
}

inline void Expand::prepare()
{
    const vai::Dtype oDtype = (oDtype_ == vai::Dtype::None) ? oDefaultDtype() : oDtype_;
    const vai::Tensor& inTen = (*this)["in0"];
    const vai::Tensor& likeTen = (*this)["like"];
    VAI_ASSERT(inTen.validShape());
    VAI_ASSERT(likeTen.validShape() || !config_.constantInput);

    const std::vector<uint32_t>& inShape = inTen.shape();
    const size_t k = config_.sizes.size();

    const std::vector<uint32_t>& leadFrom = likeTen.validShape() ? likeTen.shape() : inShape;
    const size_t lead = leadFrom.size() > k ? leadFrom.size() - k : 0;
    std::vector<uint32_t> outShape(leadFrom.begin(), leadFrom.begin() + lead);
    for (size_t i = 0; i < k; ++i)
    {
        int64_t size = config_.sizes[i];
        if (size == -1)   // in0's axis in that place
        {
            VAI_ASSERT(k - i <= inShape.size());
            size = inShape[inShape.size() - (k - i)];
        }
        VAI_ASSERT(size >= 1);
        outShape.push_back(uint32_t(size));
    }
    VAI_ASSERT(inShape.size() <= outShape.size());

    // Size-1 axes carry no offset, and a run of neighbouring axes that all repeat, or
    // that in0 all has, is merged into one: the kernel sees only the merged runs.
    const size_t newAxisCount = outShape.size() - inShape.size();   // the axes in0 lacks
    bool anyRepeat = false;
    bool runRepeats = false;   // the run at hand
    uint32_t inStride = 1;     // in0 stride of the axis at hand
    outDims_.clear();
    inStrides_.clear();
    for (size_t axis = outShape.size(); axis-- > 0;)
    {
        const uint32_t outSize = outShape[axis];
        const uint32_t inSize = axis >= newAxisCount ? inShape[axis - newAxisCount] : 1;
        VAI_ASSERT(inSize == outSize || inSize == 1);
        if (outSize == 1)
            continue;

        // Collected inner to outer, so a run's stride is that of the axis that opens it.
        const bool axisRepeats = inSize == 1;
        if (outDims_.empty() || axisRepeats != runRepeats)
        {
            outDims_.push_back(outSize);
            inStrides_.push_back(axisRepeats ? 0 : inStride);
            runRepeats = axisRepeats;
        }
        else
            outDims_.back() *= outSize;

        anyRepeat |= axisRepeats;
        inStride *= inSize;
    }
    if (outDims_.empty())   // a single element
    {
        outDims_.push_back(1);
        inStrides_.push_back(0);
    }
    std::reverse(outDims_.begin(), outDims_.end());
    std::reverse(inStrides_.begin(), inStrides_.end());
    const uint32_t rank = uint32_t(outDims_.size());
    VAI_ASSERT(rank <= maxRank);

    const vai::Dtype iDtype = inTen.dtype();
    skip_ = !anyRepeat && !config_.constantInput && iDtype == oDtype;
    if (skip_)
    {
        (*this)["out0"] = inTen.reshape(outShape);
        return;
    }

    const PipeParams p = { .iDtype = iDtype, .rank = rank };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "expand", {
            eva::constant_id<0>(rank),                   // rank
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype)    // dtypeI
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    (*this)["out0"] = vai::Tensor(outShape, oDtype);
}

inline void Expand::run(eva::CommandBuffer cmdBuff)
{
    if (skip_)
        return;

    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();

    descSet_.write({ outBuf, inBuf });

    struct
    {
        uint32_t outDims[maxRank];
        uint32_t inStrides[maxRank];
        uint32_t totalElements;
    } constants = {};
    std::copy(outDims_.begin(), outDims_.end(), constants.outDims);
    std::copy(inStrides_.begin(), inStrides_.end(), constants.inStrides);
    constants.totalElements = uint32_t((*this)["out0"].numElements());

    // One thread per element; workgroups past the x limit fold into y (expand.comp re-linearizes).
    constexpr uint32_t wgSize = 64;   // = local_size_x of expand
    const uint32_t groups = CEIL_DIV(constants.totalElements, wgSize);
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(groups, limX));
    const uint32_t gx = CEIL_DIV(groups, gy);

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_EXPAND_H
