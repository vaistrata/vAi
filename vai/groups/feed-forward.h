#ifndef VAI_GROUPS_FEED_FORWARD_H
#define VAI_GROUPS_FEED_FORWARD_H

#include "vai/nodes/linear.h"

namespace vai::group {


/////////////////////////////////////////////////////////////////////////////////////////
// FeedForward - two-layer MLP, the activation fused into the first projection
// Input: in0 [..., inDim], optional shift [..., outDim], optional scale [outDim]
// Output: out0 [..., outDim] = scale * fc2(activation(fc1(in0))) + shift
//
// The activation rides fc1's activation, so the hidden tensor is written once.
//
// A wired "shift", the block's skip, folds its add into fc2. A block that
// normalizes its branch output has to add outside instead, and leaves it unwired.
// "scale" is, e.g., the dt of an Euler step x + dt * v.
/////////////////////////////////////////////////////////////////////////////////////////
struct FeedForward : public vai::NodeGroup
{
    vai::node::Linear fc1;   // [..., inDim] -> [..., hiddenDim]
    vai::node::Linear fc2;   // [..., hiddenDim] -> [..., outDim]

    struct Config {
        uint32_t inDim;
        uint32_t hiddenDim;
        uint32_t outDim;
        vai::ActType actType = vai::ActType::None;
        vai::Dtype oDtype = vai::Dtype::None;   // fc2's; None: the net's oDefaultDtype
    };

    FeedForward(Config config)
    : fc1({ .inDim = config.inDim, .outDim = config.hiddenDim, .actType = config.actType })
    , fc2({ .inDim = config.hiddenDim, .outDim = config.outDim, .oDtype = config.oDtype })
    {
        // clang-format off
        fc1 - fc2;
        // clang-format on

        defineSlot("in0", fc1.slot("in0"));
        defineSlot("shift", fc2.slot("shift"));
        defineSlot("scale", fc2.slot("scale"));
        defineSlot("out0", fc2.slot("out0"));
    }
};


}   // namespace vai::group

#endif // VAI_GROUPS_FEED_FORWARD_H
