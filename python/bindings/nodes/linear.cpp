#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/linear.h"
#include <cstdint>

namespace pyvai {

static void bindLinear(nb::module_& m)
{
    using C = vai::node::Linear::Config;
    bindNode<vai::node::Linear>(
        m,
        "LinearNode",
        "Dense layer: out0 = scale * activation(in0 W^T + bias) + shift. "
        "`bias` and `scale` apply when they are set or wired (inputs then, e.g. a "
        "per-step row ahead of the activation, or a gate), the `shift` input "
        "(e.g. a block's skip) when it is wired; bias, scale and shift are each [..., out_dim] or "
        "rows that repeat over the output, such as [out_dim]. split_size is the K "
        "length per split-K span (0 = the kernel's heuristic, otherwise >= 32) and "
        "only matters past 8 input rows.",
        required("in_dim", &C::inDim),
        required("out_dim", &C::outDim),
        field("act_type", &C::actType),
        // The core asserts (aborts) on the tile path.
        field("split_size", &C::splitSize).check([](uint32_t s) { return s == 0 || s >= 32; }, "must be 0 or >= 32"),
        field("o_dtype", &C::oDtype));
}
PYVAI_NODE_BINDING(bindLinear);

}   // namespace pyvai
