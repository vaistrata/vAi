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
                if (num_kv_heads == 0 || kv_cache_size == 0)
                    throw nb::value_error("CacheManagerNode: num_kv_heads and kv_cache_size must be >= 1");
                if (kv_cache_dtype == vai::Dtype::None)
                    throw nb::value_error("CacheManagerNode: kv_cache_dtype is required");
                if (rope)
                {
                    checkRopeConfig(*rope, "CacheManagerNode", "rope");
                    if (rope->posType == vai::RopePosType::Grid2D)
                        throw nb::value_error("CacheManagerNode: rope cannot be GRID2D");
                }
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
            "(K turned by rope at its position, unless rope is None) at the count, then "
            "advances the count by Tkv. Q passes through to outQ; Kc / Vc are the whole "
            "cache, an AttentionNode's K / V (AttentionNode.set_key_count(this)). K / V may "
            "stay out of a forward. kv_cache_ring keeps the last positions, the rows "
            "rounded up to a multiple of 256.")
        .def(
            "set_base_counter",
            [](vai::node::CacheManager& self, vai::node::CacheManager& other) { self.setBaseCounter(other.counter()); },
            nb::arg("other"),
            // `other` owns the buffer — pin it to the node.
            nb::keep_alive<1, 2>(),
            "Write at `other`'s count and leave it be: this node's count becomes "
            "other's + Tkv each forward (pi0.5's action expert over the prefix).")
        .def_prop_rw(
            "count",
            [](vai::node::CacheManager& self) { return *(const uint32_t*)self.counter().map(); },
            [](vai::node::CacheManager& self, uint32_t count) { *(uint32_t*)self.counter().map() = count; },
            "The keys the cache holds. Not synchronized: call net.sync() first if a "
            "forward may still be running.");
}
PYVAI_NODE_BINDING(bindCacheManager);

}   // namespace pyvai
