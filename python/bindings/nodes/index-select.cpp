#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/index-select.h"
#include <cstdint>
#include <cstring>
#include <vector>

namespace pyvai {

namespace {

// An index select reads its index from a host-visible buffer its owner holds: a
// C++ model sizes one for its rows, a node built from Python its own, held here
// and grown to fit.
struct PyIndexSelect : vai::node::IndexSelect
{
    eva::Buffer index;
    size_t capacity = 0;   // uint32 entries

    explicit PyIndexSelect(Config config)
    : vai::node::IndexSelect(config)
    {
    }
    ~PyIndexSelect()
    {
        if (index)
            index.destroy();
    }

    void writeIndex(const std::vector<uint32_t>& entries)
    {
        // The GPU may still be reading the index. A node only holds its net const.
        const_cast<vai::NeuralNet*>(ownedNet_)->sync();
        if (entries.size() > capacity)
        {
            if (index)
                index.destroy();
            index = device().createBuffer(
                { .size = entries.size() * sizeof(uint32_t),
                  .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
                  .reqMemProps =
                      eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
                      eva::MEMORY_PROPERTY::HOST_COHERENT });
            capacity = entries.size();
        }
        std::memcpy(index.map(), entries.data(), entries.size() * sizeof(uint32_t));
        setIndex(index, uint32_t(entries.size()));   // re-records on a new buffer or length
    }
};

}   // namespace


static void bindIndexSelect(nb::module_& m)
{
    using C = vai::node::IndexSelect::Config;
    bindNode<PyIndexSelect>(
        m,
        "IndexSelectNode",
        "Row gather along axis 0, as torch.index_select: in0 [N, d1, ..., dn] fp32 or fp16; "
        "out0 [K, d1, ..., dn] = in0[index], in0's dtype, K the index's length. An entry >= N "
        "gives a zero row. The index comes from set_index, or with index_slot from the `index` "
        "input [K], raw uint32 in 4-byte fp32 slots (as token ids ride). With constant_input, "
        "in0 is a parameter slot set before the first forward.",
        field("constant_input", &C::constantInput),
        field("index_slot", &C::indexSlot))
        .def(
            "set_index",
            [](PyIndexSelect& self, const std::vector<uint32_t>& index) {
                if (self.config_.indexSlot)
                    throw nb::value_error("IndexSelectNode.set_index: index_slot takes the index as an input");
                if (index.empty())
                    throw nb::value_error("IndexSelectNode.set_index: index must not be empty");
                self.writeIndex(index);
            },
            nb::arg("index"),
            "The rows of in0 to read, in order; required before a forward without index_slot. "
            "It waits for the GPU and is read at dispatch, so a rewrite of the same length "
            "within the buffer re-records nothing.");
}
PYVAI_NODE_BINDING(bindIndexSelect);

}   // namespace pyvai
