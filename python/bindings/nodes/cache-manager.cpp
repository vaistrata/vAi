#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/cache-manager.h"
#include <nanobind/stl/optional.h>
#include <cstdint>
#include <optional>

namespace pyvai {

static void bindCacheManager(nb::module_& m)
{
    nb::class_<vai::node::CacheManager, vai::Node>(m, "CacheManagerNode")
        .def(
            "__init__",
            [](vai::node::CacheManager* self,
               uint32_t head_dim,
               uint32_t num_kv_heads,
               uint32_t kv_cache_size,
               vai::Dtype kv_cache_dtype,
               bool kv_cache_ring,
               std::optional<vai::RopeConfig>
                   rope) {
                requireCurrentNet("CacheManagerNode");
                if (head_dim < 2 || head_dim % 2 != 0)
                    throw nb::value_error("CacheManagerNode: head_dim must be even and >= 2");
                if (num_kv_heads == 0)
                    throw nb::value_error("CacheManagerNode: num_kv_heads must be >= 1");
                if (kv_cache_size == 0 && !rope)
                    throw nb::value_error("CacheManagerNode: kv_cache_size 0 (no cache) needs rope");
                if (kv_cache_size == 0 && kv_cache_ring)
                    throw nb::value_error("CacheManagerNode: kv_cache_ring needs a cache");
                if (kv_cache_size > 0 && kv_cache_dtype == vai::Dtype::None)
                    throw nb::value_error("CacheManagerNode: kv_cache_dtype is required");
                if (rope)
                    checkRopeConfig(*rope, "CacheManagerNode", "rope");
                new (self) vai::node::CacheManager({
                    .headDim = head_dim,
                    .numKVHeads = num_kv_heads,
                    .kvCacheSize = kv_cache_size,
                    .kvCacheDtype = kv_cache_dtype,
                    .kvCacheRing = kv_cache_ring,
                    .ropeCfg = rope,
                });
            },
            nb::arg("head_dim"),
            nb::arg("num_kv_heads"),
            nb::arg("kv_cache_size"),
            nb::arg("kv_cache_dtype") = vai::Dtype::Fp16,
            nb::arg("kv_cache_ring") = false,
            nb::arg("rope") = nb::none(),
            "A KV cache of kv_cache_size rows. Each forward writes K / V [Hkv, Tkv, head_dim] "
            "(K turned by rope at its position, unless rope is None) from the start "
            "position, which is the last end_pos unless set_start_pos(), then sets "
            "end_pos to start + Tkv. outK / outV are the whole cache, an AttentionNode's "
            "K / V (AttentionNode.set_key_count(this)). K / V may stay out of a forward. "
            "kv_cache_ring keeps the last positions, the rows rounded up to a multiple of "
            "256. kv_cache_size 0: no cache, K turned by rope into outK, V passed to outV, "
            "any leading axes more sequences.")
        .def(
            "set_grid_width",
            [](vai::node::CacheManager& self, uint32_t width) {
                if (width == 0)
                    throw nb::value_error("CacheManagerNode: width must be positive");
                self.setGridWidth(width);
            },
            nb::arg("width"),
            "Set GRID2D's tokens per grid row. Required before its first forward; a new "
            "width re-records.")
        .def(
            "set_grid_height",
            [](vai::node::CacheManager& self, uint32_t height) { self.setGridHeight(height); },
            nb::arg("height"),
            "Set GRID2D's rows per grid: the tokens are then grids one after another. 0, the "
            "default: one grid. A new height re-records.")
        .def(
            "set_start_pos",
            [](vai::node::CacheManager& self, vai::node::CacheManager& other) { self.setStartPos(other.endPos()); },
            nb::arg("other"),
            // `other` owns the buffer — pin it to the node.
            nb::keep_alive<1, 2>(),
            "Start at `other`'s end_pos and leave it be: this node's end_pos becomes "
            "other's + Tkv each forward (pi0.5's action expert over the prefix).")
        .def_prop_rw(
            "end_pos",
            [](vai::node::CacheManager& self) { return *(const uint32_t*)self.endPos().map(); },
            [](vai::node::CacheManager& self, uint32_t pos) { *(uint32_t*)self.endPos().map() = pos; },
            "The keys the cache holds, where the next forward starts. Not synchronized: "
            "call net.sync() first if a forward may still be running.");
}
PYVAI_NODE_BINDING(bindCacheManager);

}   // namespace pyvai
