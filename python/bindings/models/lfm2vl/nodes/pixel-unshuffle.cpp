#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/lfm2vl/nodes/pixel-unshuffle.h"
#include <cstdint>

namespace pyvai {

static void bindPixelUnshuffle(nb::module_& m)
{
    using Node = model::experimental::lfm2vl::node::PixelUnshuffle;
    using C = Node::Config;
    bindNode<Node>(
        m,
        "PixelUnshuffleNode",
        "Space-to-depth over a patch grid. in0 [grid_h * grid_w, channels], row-major; "
        "out0 [(grid_h / f) * (grid_w / f), f * f * channels], each f x f neighbourhood "
        "folded into the channels (row offset outer, then column offset, then channel).",
        required("grid_h", &C::gridH).check(atLeast(1u), "must be >= 1"),
        required("grid_w", &C::gridW).check(atLeast(1u), "must be >= 1"),
        required("channels", &C::channels).check(atLeast(1u), "must be >= 1"),
        field("factor", &C::factor)
            .check(atLeast(1u), "must be >= 1")
            .check([](uint32_t f, const C& c) { return c.gridH % f == 0u && c.gridW % f == 0u; },
                   "must divide grid_h and grid_w"));
}
PYVAI_MODEL_NODE_BINDING(lfm2vl, bindPixelUnshuffle);

}   // namespace pyvai
