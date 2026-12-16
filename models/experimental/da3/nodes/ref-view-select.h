#ifndef EXPERIMENTAL_DA3_NODES_REF_VIEW_SELECT_H
#define EXPERIMENTAL_DA3_NODES_REF_VIEW_SELECT_H

#include "vai/nodes/common.h"

namespace model::experimental::da3 {

// How an any-view pass of three views or more picks its reference view, as the original's
// ref_view_strategy; values match ref-view-select.comp's STRATEGY_*.
enum class RefViewStrategy : uint32_t {
    First,            // the first view
    Middle,           // the middle one: for views in the order they were taken
    SaddleBalanced,   // the one nearest the middle of the views on three statistics
    SaddleSimRange,   // the one whose similarity to the others spans the widest range
};

}   // namespace model::experimental::da3


namespace model::experimental::da3::node {


/*=============================================================================
  RefViewSelect - Picks the reference view among the views of a scene.
  Input:  in0  [S, T, D] (the views' tokens, class token first; S <= 64)
  Output: out0 [S, 1] (raw uint32 in 4-byte slots: 0 at the chosen view, 1 at
                       the others)

  out0 is each view's row of the two camera tokens, ids as a TokenEmbedding
  reads them. The choice reads the class tokens only, as Depth Anything 3's
  select_reference_view (ref-view-select.comp has the formulas), in fp32
  whatever in0's dtype is. A tie goes to the lower index. Fewer than minViews
  views: the first is it.
=============================================================================*/
class RefViewSelect : public vai::Node
{
    eva::ComputePipeline pipe_;
    eva::DescriptorSet descSet_;

public:
    static constexpr uint32_t maxViews = 64;   // one kernel thread per view

    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        RefViewStrategy strategy = RefViewStrategy::First;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        RefViewStrategy strategy = RefViewStrategy::SaddleBalanced;
        uint32_t minViews = 3;   // fewer views: the first is the reference
    } config_;

    RefViewSelect();
    RefViewSelect(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams_;
};


inline RefViewSelect::RefViewSelect()
: RefViewSelect(Config())
{
}

inline RefViewSelect::RefViewSelect(Config config)
: config_(config)
{
    addSlot("out0", vai::NodeSlot::Output);
    addSlot("in0", vai::NodeSlot::Input);
}

inline void RefViewSelect::prepare()
{
    const vai::Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape());
    VAI_ASSERT(inTen.shape().size() == 3);
    VAI_ASSERT(inTen.shape()[0] <= maxViews && inTen.shape()[2] >= 2);

    const vai::Dtype iDtype = inTen.dtype();
    const RefViewStrategy strategy = inTen.shape()[0] >= config_.minViews ? config_.strategy : RefViewStrategy::First;

    const PipeParams p = { .iDtype = iDtype, .strategy = strategy };
    if (!pipe_ || p != pipeParams_)
    {
        pipeParams_ = p;
        // clang-format off
        pipe_ = pipelinePool().request(EXPERIMENTAL_DA3_SHADER_OUTPUT_DIR, "ref-view-select", {
            eva::constant_id<0>(uint32_t(strategy)),    // strategy
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype)   // dtypeI
        });
        // clang-format on
        if (!descSet_)
            descSet_ = vai::gVaiDestSetPool(pipe_.descSetLayout(0));
    }

    // Raw uint32 (Dtype has no integer kind, so fp32 stands in as the 4-byte slot).
    (*this)["out0"] = vai::Tensor({ inTen.shape()[0], 1 }, vai::Dtype::Fp32);
}

inline void RefViewSelect::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();

    descSet_.write({ outBuf, inBuf });

    const auto& shape = (*this)["in0"].shape();
    struct
    {
        uint32_t S, T, D;
    } constants = { shape[0], shape[1], shape[2] };

    cmdBuff.bindPipeline(pipe_)
        .bindDescSets({ descSet_ })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(1)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace model::experimental::da3::node

#endif   // EXPERIMENTAL_DA3_NODES_REF_VIEW_SELECT_H
