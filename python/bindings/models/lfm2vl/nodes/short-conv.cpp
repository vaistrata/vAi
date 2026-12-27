#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/lfm2vl/nodes/short-conv.h"
#include <cstdint>

namespace pyvai {

namespace {

// A short conv reads the count of the tokens ahead of a forward from a buffer
// its owner holds: the C++ net keeps one for its conv blocks, a node built from
// Python its own, held here to write.
struct PyShortConv : model::experimental::lfm2vl::node::ShortConv
{
    eva::Buffer counter;

    explicit PyShortConv(Config config)
    : ShortConv(config)
    , counter(device().createBuffer({
          .size = sizeof(uint32_t),
          .usage = eva::BUFFER_USAGE::UNIFORM_BUFFER,
          .reqMemProps =
              eva::MEMORY_PROPERTY::DEVICE_LOCAL | eva::MEMORY_PROPERTY::HOST_VISIBLE |
              eva::MEMORY_PROPERTY::HOST_COHERENT,
      }))
    {
        *(uint32_t*)counter.map() = 0;
        setKvCacheCounter(counter);
    }
    ~PyShortConv() { counter.destroy(); }

    uint32_t count() { return *(const uint32_t*)counter.map(); }

    void writeCount(uint32_t count)
    {
        // The GPU may still be reading the count. A node only holds its net const.
        const_cast<vai::NeuralNet*>(ownedNet_)->sync();
        *(uint32_t*)counter.map() = count;
    }
};

}   // namespace


static void bindShortConv(nb::module_& m)
{
    using C = PyShortConv::Config;
    bindNode<PyShortConv>(
        m,
        "ShortConvNode",
        "LFM2 gated depthwise causal short convolution. in0 [T, 3C] holds the columns "
        "[B | C | x]; out0 [T, C] = C * conv(B * x), conv a depthwise causal convolution "
        "of conv_len taps over the stream. Slot weight [C, conv_len], oldest tap first. "
        "The last conv_len - 1 B * x rows carry over to the next forward when "
        "kv_cache_count is past 0; at 0, where it starts, every forward starts a sequence.",
        required("channels", &C::channels).check(atLeast(1u), "must be >= 1"),
        field("conv_len", &C::convLen)
            .check([](uint32_t v) { return v >= 2u && v <= PyShortConv::maxConvLen; }, "must be in [2, 9]"),
        field("o_dtype", &C::oDtype))
        .def_prop_rw(
            "kv_cache_count",
            [](PyShortConv& self) { return self.count(); },
            [](PyShortConv& self, uint32_t count) { self.writeCount(count); },
            "The tokens of the stream ahead of the next forward, set before it: past 0 the "
            "forward continues from the carried state, at 0 it starts a sequence.");
}
PYVAI_MODEL_NODE_BINDING(lfm2vl, bindShortConv);

}   // namespace pyvai
