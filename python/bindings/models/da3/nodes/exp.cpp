#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/exp.h"

namespace pyvai {

static void bindExp(nb::module_& m)
{
    using C = model::experimental::da3::node::Exp::Config;
    bindNode<model::experimental::da3::node::Exp>(
        m,
        "ExpNode",
        "Depth Anything 3 element-wise exponential plus a constant: out0 = exp(in0) + "
        "offset, in0's shape. The depth head's logits become depth with offset 0 and "
        "confidence with offset 1.",
        field("offset", &C::offset),
        field("o_dtype", &C::oDtype));
}
PYVAI_MODEL_NODE_BINDING(da3, bindExp);

}   // namespace pyvai
