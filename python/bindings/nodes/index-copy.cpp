#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/index-copy.h"

namespace pyvai {

static void bindIndexCopy(nb::module_& m)
{
    using C = vai::node::IndexCopy::Config;
    bindNode<vai::node::IndexCopy>(
        m,
        "IndexCopyNode",
        "torch.index_copy along `axis`: out0 is in0 with slice index[n] taken from "
        "slice n of src, which is in0's shape with that axis replaced by N. "
        "src may be fp32 or fp16 either way; in0's dtype is kept. out0 aliases in0, so no other node may read in0 "
        "after this one; a forward without src passes in0 through. An index past "
        "in0's axis leaves its slice unwritten. With `accumulate`, src is added "
        "instead (torch.index_add_), and the index must hold no repeats. `index` "
        "[N] is raw uint32 in 4-byte fp32 slots.",
        field("axis", &C::axis),
        field("accumulate", &C::accumulate))
        .def(
            "set_index",
            [](vai::node::IndexCopy& self, const vai::Tensor& index) { self.setIndex(index); },
            nb::arg("index"),
            "Where each slice of src lands, set in place of wiring `index`. A change re-records the net.");
}
PYVAI_NODE_BINDING(bindIndexCopy);

}   // namespace pyvai
