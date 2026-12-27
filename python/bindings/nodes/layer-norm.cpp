#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/layer-norm.h"

namespace pyvai {

static void bindLayerNorm(nb::module_& m)
{
    using C = vai::node::LayerNorm::Config;
    bindNode<vai::node::LayerNorm>(
        m,
        "LayerNormNode",
        "Normalize an [..., feature] input (rank >= 2) over its last axis: "
        "(x - mean) * rsqrt(var + eps) * scale + shift. `scale` and `shift` are "
        "[feature] parameters, or inputs once wired from upstream; shift "
        "applies when it is set or wired, and may also have out0's shape (e.g. a "
        "residual stream added back). Row "
        "statistics accumulate in fp32 whatever the I/O dtypes. in_place makes "
        "out0 the input itself.",
        field("eps", &C::eps),
        field("in_place", &C::inPlace),
        field("o_dtype", &C::oDtype).check(unsetInPlace, "must be None with in_place"));
}
PYVAI_NODE_BINDING(bindLayerNorm);

}   // namespace pyvai
