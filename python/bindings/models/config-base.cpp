#include "python/bindings/models/models.h"
#include "python/bindings/models/config-base.h"
#include <cstdint>
#include <optional>
#include <string>


namespace pyvai {

// The part of every family's config: a transformer stack (vai/groups/transformer.h).
void bindModelConfigs(nb::module_& m)
{
    nb::class_<vai::TransformerConfig>(
        m,
        "TransformerConfig",
        "A transformer stack as a checkpoint states it. Run-time choices (K/V "
        "dtype, cache depth, a batch axis) are the model's, set from its arguments.")
        .def(
            "__init__",
            [](vai::TransformerConfig* self,
               uint32_t n_blocks,
               uint32_t embed_dim,
               uint32_t head_dim,
               std::optional<uint32_t>
                   num_q_heads,
               std::optional<uint32_t>
                   num_kv_heads,
               uint32_t ffn_hidden_dim,
               vai::ActType ffn_act_type,
               float norm_eps,
               bool final_norm,
               bool with_qk_norm,
               std::optional<vai::RopeConfig>
                   rope_cfg) {
                if (head_dim == 0)
                    throw nb::value_error("TransformerConfig: head_dim must be >= 1");
                const uint32_t q = num_q_heads.value_or(embed_dim / head_dim);
                new (self) vai::TransformerConfig{
                    .nBlocks = n_blocks,
                    .embedDim = embed_dim,
                    .headDim = head_dim,
                    .numQHeads = q,
                    .numKVHeads = num_kv_heads.value_or(q),
                    .ffnHiddenDim = ffn_hidden_dim,
                    .ffnActType = ffn_act_type,
                    .normEps = norm_eps,
                    .finalNorm = final_norm,
                    .withQkNorm = with_qk_norm,
                    .ropeCfg = rope_cfg,
                };
            },
            nb::kw_only(),
            nb::arg("n_blocks"),
            nb::arg("embed_dim"),
            nb::arg("head_dim"),
            nb::arg("num_q_heads") = nb::none(),
            nb::arg("num_kv_heads") = nb::none(),
            nb::arg("ffn_hidden_dim"),
            nb::arg("ffn_act_type"),
            nb::arg("norm_eps") = 1e-5f,
            nb::arg("final_norm") = true,
            nb::arg("with_qk_norm") = false,
            nb::arg("rope_cfg") = nb::none(),
            "Keyword-only, the defaults the C++ struct has: num_q_heads None is "
            "embed_dim / head_dim, num_kv_heads None is num_q_heads.")
        .def_rw("n_blocks", &vai::TransformerConfig::nBlocks)
        .def_rw("embed_dim", &vai::TransformerConfig::embedDim)
        .def_rw("head_dim", &vai::TransformerConfig::headDim)
        .def_rw("num_q_heads", &vai::TransformerConfig::numQHeads)
        .def_rw(
            "num_kv_heads", &vai::TransformerConfig::numKVHeads, "Fewer than num_q_heads for GQA; it must divide them.")
        .def_rw("ffn_hidden_dim", &vai::TransformerConfig::ffnHiddenDim)
        .def_rw("ffn_act_type",
                &vai::TransformerConfig::ffnActType,
                "The FFN's activation (its GLU variant when the FFN is gated).")
        .def_rw(
            "norm_eps", &vai::TransformerConfig::normEps, "Epsilon of every norm in the stack, the QK norm included.")
        .def_rw("final_norm", &vai::TransformerConfig::finalNorm, "A norm closes the stack.")
        .def_rw("with_qk_norm", &vai::TransformerConfig::withQkNorm, "Per-head RMS norm on Q and K, before RoPE.")
        .def_rw(
            "rope_cfg",
            &vai::TransformerConfig::ropeCfg,
            "RoPE frequencies (RopeConfig), or None for no position encoding. "
            "Edits through the property land in place.");
}

}   // namespace pyvai
