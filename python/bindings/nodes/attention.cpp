#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/cache-manager.h"
#include "vai/groups/transformer.h"   // createCausalMask, writeCausalMask
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace pyvai {

namespace {

// An attention reads its causal mask from a buffer its owner holds: a C++ model
// keeps one per stack, a node built from Python its own, held here to rewrite.
struct PyAttention : vai::node::Attention
{
    eva::Buffer mask;

    explicit PyAttention(Config config, uint32_t bits)
    : vai::node::Attention(config)
    , mask(vai::createCausalMask(device(), bits))
    {
        setCausalMask(mask);
    }

    void writeMask(uint32_t bits, const vai::CausalBlockEnd& blockEnd)
    {
        // The GPU may still be reading the mask. A node only holds its net const.
        const_cast<vai::NeuralNet*>(ownedNet_)->sync();
        vai::writeCausalMask(mask, bits, blockEnd);
    }
};

}   // namespace


static void bindAttention(nb::module_& m)
{
    nb::class_<PyAttention, vai::Node>(m, "AttentionNode")
        .def(
            "__init__",
            [](PyAttention* self,
               uint32_t num_q_heads,
               uint32_t head_dim,
               uint32_t num_kv_heads,
               bool ring_keys,
               bool causal) {
                requireCurrentNet("AttentionNode");
                // The core's own check divides by the head count.
                if (num_q_heads == 0 || head_dim == 0)
                    throw nb::value_error("AttentionNode: num_q_heads and head_dim must be >= 1");
                if (num_kv_heads > 0 &&
                    (num_kv_heads > num_q_heads || num_q_heads % num_kv_heads != 0))
                    throw nb::value_error(
                        "AttentionNode: num_kv_heads must divide num_q_heads");
                new (self) PyAttention(
                    vai::node::Attention::Config{
                        .headDim = head_dim,
                        .numQHeads = num_q_heads,
                        .numKVHeads = num_kv_heads,
                        .ringKeys = ring_keys,
                    },
                    causal ? 1u : 0u);
            },
            nb::arg("num_q_heads"),
            nb::arg("head_dim"),
            nb::arg("num_kv_heads") = 0u,
            nb::arg("ring_keys") = false,
            nb::arg("causal") = true,
            "Attention over Q [..., Hq, Tq, head_dim] and K / V [..., Hkv, Tk, "
            "head_dim], leading axes a batch, each at whatever dtype arrives; out0 is "
            "token-major [..., Tq, Hq, head_dim]. Every row of K / V is a key, or with "
            "set_key_count() the first count rows (K / V a whole cache, one sequence). "
            "Queries align with the keys at their ends. causal=False lets a query see "
            "the newer tokens of its own forward. ring_keys: the rows keep the last "
            "positions, p at row p % rows (a sliding window's cache); needs a key count.")
        .def(
            "update_causality",
            [](PyAttention& self, uint32_t bits, const std::vector<uint32_t>& block_end) {
                // The core asserts the order; the list is a fixed-size array there.
                constexpr size_t maxEnds = std::tuple_size_v<vai::CausalBlockEnd>;
                // clang-format off
                if (block_end.size() > maxEnds)
                    throw nb::value_error(("AttentionNode.update_causality: at most "
                        + std::to_string(maxEnds) + " segment ends").c_str());
                // clang-format on
                vai::CausalBlockEnd ends = {};
                for (size_t i = 0; i < block_end.size(); ++i)
                {
                    if (block_end[i] == 0 || (i > 0 && block_end[i] <= block_end[i - 1]))
                        throw nb::value_error(
                            "AttentionNode.update_causality: block_end must be positive and "
                            "increasing");
                    ends[i] = block_end[i];
                }
                nb::gil_scoped_release rel;   // waits for a forward still reading it
                self.writeMask(bits, ends);
            },
            nb::arg("bits") = 1u,
            nb::arg("block_end") = std::vector<uint32_t>{},
            "Split each forward's new tokens into segments and mark which are "
            "causal. block_end lists the increasing token index where each segment "
            "ends; the last one runs to the end. A token sees the cache, every "
            "earlier segment, and its own segment up to itself if causal, whole if "
            "not. Segment k of n is bit n-1-k of `bits`: bits=1 with no block_end is "
            "plain causal attention, 0 bidirectional. A change needs no "
            "re-recording; it waits for a forward still in flight.")
        .def(
            "set_key_count",
            [](PyAttention& self, vai::node::CacheManager& cache) { self.setKeyCount(cache.counter()); },
            nb::arg("cache"),
            // The cache owns the count's buffer — pin it to the node.
            nb::keep_alive<1, 2>(),
            "Read the count `cache` advances: K / V are its Kc / Vc, the keys its first "
            "count rows. Required with ring_keys.");
}
PYVAI_NODE_BINDING(bindAttention);

}   // namespace pyvai
