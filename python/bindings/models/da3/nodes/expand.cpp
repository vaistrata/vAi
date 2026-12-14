#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/expand.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace pyvai {

static void bindExpand(nb::module_& m)
{
    using Expand = model::experimental::da3::node::Expand;
    using C = Expand::Config;
    bindNode<Expand>(
        m,
        "ExpandNode",
        "Depth Anything 3 expand, as torch.Tensor.expand: in0 repeated along its size-1 "
        "axes. `sizes` are out0's trailing axes, -1 keeping in0's size there; the axes ahead "
        "of them are slot like's axes ahead of its last len(sizes), or without like in0's "
        "own. in0 lines up with out0 from the right: each of its axes has out0's size or is "
        "1, and the axes it lacks are new. With constant_input, in0 is a parameter slot set "
        "before the first forward and like must be wired. With nothing to repeat out0 "
        "aliases an input in0.",
        required("sizes", &C::sizes)
            .check(
                [](const std::vector<int64_t>& sizes) {
                    return !sizes.empty() && sizes.size() <= Expand::maxRank &&
                           std::all_of(sizes.begin(), sizes.end(), [](int64_t s) { return s == -1 || s >= 1; });
                },
                "must hold between 1 and " + std::to_string(Expand::maxRank) + " sizes, each positive or -1"),
        field("constant_input", &C::constantInput));
}
PYVAI_MODEL_NODE_BINDING(da3, bindExpand);

}   // namespace pyvai
