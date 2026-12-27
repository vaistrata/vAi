#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/cache-manager.h"
#include "vai/groups/transformer.h"   // createCausalMask, writeCausalMask
#include <nanobind/stl/optional.h>
#include <cstdint>
#include <optional>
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
               bool kv_head_first,
               bool ring_keys,
               bool causal,
               std::optional<vai::RopeConfig>
                   rope,
               uint32_t k_head_offset,
               uint32_t v_head_offset,
               std::optional<vai::Dtype>
                   o_dtype) {
                requireCurrentNet("AttentionNode");
                // The core's own check divides by the head count.
                if (num_q_heads == 0 || head_dim == 0)
                    throw nb::value_error("AttentionNode: num_q_heads and head_dim must be >= 1");
                if (num_kv_heads > 0 &&
                    (num_kv_heads > num_q_heads || num_q_heads % num_kv_heads != 0))
                    throw nb::value_error("AttentionNode: num_kv_heads must divide num_q_heads");
                if (rope)
                {
                    if (head_dim % 2 != 0)
                        throw nb::value_error("AttentionNode: head_dim must be even with rope");
                    checkRopeConfig(*rope, "AttentionNode", "rope");
                }
                if (kv_head_first && (k_head_offset || v_head_offset))
                    throw nb::value_error("AttentionNode: head offsets need token-major K / V (kv_head_first=False)");
                if (o_dtype)
                    requireFloatDtype(*o_dtype, "AttentionNode: o_dtype");
                new (self) PyAttention(
                    vai::node::Attention::Config{
                        .headDim = head_dim,
                        .numQHeads = num_q_heads,
                        .numKVHeads = num_kv_heads ? num_kv_heads : num_q_heads,
                        .kvHeadFirst = kv_head_first,
                        .ringKeys = ring_keys,
                        .ropeCfg = rope,
                        .kHeadOffset = k_head_offset,
                        .vHeadOffset = v_head_offset,
                        .oDtype = o_dtype.value_or(vai::Dtype::None),
                    },
                    causal ? 1u : 0u);
            },
            nb::arg("num_q_heads"),
            nb::arg("head_dim"),
            nb::arg("num_kv_heads") = 0u,
            nb::arg("kv_head_first") = true,
            nb::arg("ring_keys") = false,
            nb::arg("causal") = true,
            nb::arg("rope") = nb::none(),
            nb::arg("k_head_offset") = 0u,
            nb::arg("v_head_offset") = 0u,
            nb::arg("o_dtype") = nb::none(),
            "Attention over token-major Q [..., Tq, H, head_dim] (H = Hq, or more: Q's heads "
            "lead each row) and K / V [..., Hkv, Tk, head_dim] (kv_head_first, as a "
            "CacheManagerNode lays them out), else token-major [..., Tk, H, head_dim] with K's "
            "and V's heads k_head_offset / v_head_offset into each row; leading axes a batch, "
            "each at whatever dtype arrives. out0 is "
            "token-major [..., Tq, Hq, head_dim]. Every row of K / V is a key, or with "
            "set_key_count() the first count rows (K / V a whole cache, one sequence). "
            "Queries align with the keys at their ends. causal=False lets a query see "
            "the newer tokens of its own forward. ring_keys: the rows keep the last "
            "positions, p at row p % rows (a sliding window's cache); needs a key count. "
            "rope turns Q at the positions its keys sit at (query t at keys - Tq + t), "
            "unless None.")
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
            [](PyAttention& self, vai::node::CacheManager& cache) { self.setKeyCount(cache.endPos()); },
            nb::arg("cache"),
            // The cache owns the end_pos buffer — pin it to the node.
            nb::keep_alive<1, 2>(),
            "Read the end_pos `cache` writes: K / V are its outK / outV, the keys its first "
            "count rows. Required with ring_keys.")
        .def(
            "set_grid_width",
            [](PyAttention& self, uint32_t width) {
                if (width == 0)
                    throw nb::value_error("AttentionNode: width must be positive");
                self.setGridWidth(width);
            },
            nb::arg("width"),
            "Set GRID2D's tokens per grid row. Required before its first forward; a new "
            "width re-records.");
}
PYVAI_NODE_BINDING(bindAttention);

}   // namespace pyvai
