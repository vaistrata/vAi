#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/index-select.h"

namespace pyvai {

static void bindIndexSelect(nb::module_& m)
{
    bindNode<vai::node::IndexSelect>(
        m,
        "IndexSelectNode",
        "Row gather along axis 0, as torch.index_select: in0 [N, d1, ..., dn] fp32 or fp16; "
        "out0 [K, d1, ..., dn] = in0[index], in0's dtype, K the index's length. An entry >= N "
        "gives a zero row. `index` [K] is raw uint32 in 4-byte fp32 slots (as token ids ride).")
        .def(
            "set_index",
            [](vai::node::IndexSelect& self, const vai::Tensor& index) { self.setIndex(index); },
            nb::arg("index"),
            "The rows to read, set in place of wiring `index`. A change re-records the net.");
}
PYVAI_NODE_BINDING(bindIndexSelect);

}   // namespace pyvai
