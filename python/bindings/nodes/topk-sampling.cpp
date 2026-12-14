#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/topk-sampling.h"
#include <cstdint>
#include <string>

namespace pyvai {

static void bindTopKSampling(nb::module_& m)
{
    using C = vai::node::TopKSampling::Config;
    constexpr uint32_t maxK = vai::node::TopKSampling::maxK;   // for the message
    bindNode<vai::node::TopKSampling>(
        m,
        "TopKSamplingNode",
        "Top-k sampling over fp32 or fp16 logits [..., vocab] (rank >= 2), k <= 128. out0 [...] holds one "
        "raw uint32 index per row: read it with Tensor.to_u32().",
        field("k", &C::k)
            .check([](uint32_t k) { return k >= 1 && k <= vai::node::TopKSampling::maxK; },
                   "must be in [1, " + std::to_string(maxK) + "]"),
        field("temperature", &C::temperature),
        field("seed", &C::seed))
        .def("rewind",
             &vai::node::TopKSampling::rewind,
             "Start the draws over from the seed, so the next forwards sample as the "
             "first ones after construction did. Call it when no forward is in flight.");
}
PYVAI_NODE_BINDING(bindTopKSampling);

}   // namespace pyvai
