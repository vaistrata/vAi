#include "python/bindings/nodes/bind-node.h"
#include "python/bindings/nodes/kvcache-counter.h"
#include "models/experimental/lfm2vl/nodes/short-conv.h"
#include <cstdint>

namespace pyvai {

static void bindShortConv(nb::module_& m)
{
    using Node = model::experimental::lfm2vl::node::ShortConv;
    using C = Node::Config;
    bindNode<Node>(
        m,
        "ShortConvNode",
        "LFM2 gated depthwise causal short convolution. in0 [T, 3C] holds the columns "
        "[B | C | x]; out0 [T, C] = C * conv(B * x), conv a depthwise causal convolution "
        "of conv_len taps over the stream. Slot weight [C, conv_len], oldest tap first. "
        "The last conv_len - 1 B * x rows carry over to the next forward when the net's "
        "KV-cache counter is past 0; without one every forward starts a sequence.",
        required("channels", &C::channels).check(atLeast(1u), "must be >= 1"),
        field("conv_len", &C::convLen)
            .check([](uint32_t v) { return v >= 2u && v <= Node::maxConvLen; }, "must be in [2, 9]"))
        .def(
            "set_kv_cache_counter",
            [](Node& self, KVCacheCounter& counter) { self.setKvCacheCounter(counter.buf); },
            nb::arg("counter"),
            // The counter's dtor destroys its buffer — pin it to the node.
            nb::keep_alive<1, 2>(),
            "Bind the KV-cache token counter: at a count past 0 a forward continues the "
            "stream from the carried state, at 0 it starts a sequence.");
}
PYVAI_MODEL_NODE_BINDING(lfm2vl, bindShortConv);

}   // namespace pyvai
