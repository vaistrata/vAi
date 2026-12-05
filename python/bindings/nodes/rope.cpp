#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/cache-manager.h"
#include "vai/nodes/rope.h"
#include <nanobind/stl/array.h>
#include <array>
#include <cstdint>
#include <optional>

namespace pyvai {

namespace {

// The core struct defaults everything but the base, so it is spelled here.
const vai::RopeConfig plainRope = {
    .base = 10000.0f,
};


// Bound before RopeNode, whose signature refers to them.
void bindRopeConfig(nb::module_& m)
{
    nb::enum_<vai::RopePosType>(
        m,
        "RopePosType",
        "Where each rotated pair gets its position: SEQUENTIAL, a start position plus the "
        "token's index; GRID2D, a ViT's raster grid, half the pairs turning by the row and "
        "half by the column; MROPE, (t, h, w) per token, the pairs alternating t, h, w.")
        .value("SEQUENTIAL", vai::RopePosType::Sequential)
        .value("GRID2D", vai::RopePosType::Grid2D)
        .value("MROPE", vai::RopePosType::MRoPE);

    auto cls =
        nb::class_<vai::RopeConfig>(m, "RopeConfig")
            .def(
                "__init__",
                [](vai::RopeConfig* self,
                   vai::RopePosType pos_type,
                   float base,
                   float factor,
                   uint32_t original_max_pos,
                   float low_freq_factor,
                   float high_freq_factor,
                   std::array<uint32_t, 3>
                       mrope_section,
                   uint32_t tile_size,
                   uint32_t prefix_tokens,
                   bool shared_grid_pos) {
                    new (self) vai::RopeConfig{
                        .posType = pos_type,
                        .base = base,
                        .factor = factor,
                        .originalMaxPos = original_max_pos,
                        .lowFreqFactor = low_freq_factor,
                        .highFreqFactor = high_freq_factor,
                        .mropeSection = mrope_section,
                        .tileSize = tile_size,
                        .prefixTokens = prefix_tokens,
                        .sharedGridPos = shared_grid_pos,
                    };
                },
                nb::arg("pos_type") = plainRope.posType,
                nb::arg("base") = plainRope.base,
                nb::arg("factor") = plainRope.factor,
                nb::arg("original_max_pos") = plainRope.originalMaxPos,
                nb::arg("low_freq_factor") = plainRope.lowFreqFactor,
                nb::arg("high_freq_factor") = plainRope.highFreqFactor,
                nb::arg("mrope_section") = plainRope.mropeSection,
                nb::arg("tile_size") = plainRope.tileSize,
                nb::arg("prefix_tokens") = plainRope.prefixTokens,
                nb::arg("shared_grid_pos") = plainRope.sharedGridPos,
                "RoPE parameters of a model, HF's rope_parameters. factor 1 leaves the "
                "frequencies alone, any other divides them; a nonzero original_max_pos makes "
                "it Llama 3's band, read with the two frequency bounds. mrope_section gives "
                "MROPE's pairs on (t, h, w). tile_size is GRID2D's token order: tokens in "
                "tile_size x tile_size tiles, 1 for raster. prefix_tokens tokens ahead of "
                "GRID2D's grid sit at (0, 0), and the grid then starts at (1, 1); "
                "shared_grid_pos puts every grid token at (1, 1). Consumers require base > 0, "
                "factor > 0, low_freq_factor != high_freq_factor when original_max_pos is "
                "set, and prefix_tokens >= 1 with shared_grid_pos.")
            .def_rw("pos_type", &vai::RopeConfig::posType)
            .def_rw("base", &vai::RopeConfig::base)
            .def_rw("factor", &vai::RopeConfig::factor)
            .def_rw("original_max_pos", &vai::RopeConfig::originalMaxPos)
            .def_rw("low_freq_factor", &vai::RopeConfig::lowFreqFactor)
            .def_rw("high_freq_factor", &vai::RopeConfig::highFreqFactor)
            .def_rw("mrope_section", &vai::RopeConfig::mropeSection)
            .def_rw("tile_size", &vai::RopeConfig::tileSize)
            .def_rw("prefix_tokens", &vai::RopeConfig::prefixTokens)
            .def_rw("shared_grid_pos", &vai::RopeConfig::sharedGridPos)
            .def(
                "__eq__",
                [](const vai::RopeConfig& self, const vai::RopeConfig& other) {
                    return self.posType == other.posType && self.base == other.base && self.factor == other.factor &&
                           self.originalMaxPos == other.originalMaxPos && self.lowFreqFactor == other.lowFreqFactor &&
                           self.highFreqFactor == other.highFreqFactor && self.mropeSection == other.mropeSection &&
                           self.tileSize == other.tileSize && self.prefixTokens == other.prefixTokens &&
                           self.sharedGridPos == other.sharedGridPos;
                },
                nb::arg("other"),
                nb::is_operator())
            .def("__repr__", [](const vai::RopeConfig& c) {
                return nb::str("RopeConfig(pos_type={}, base={}, factor={}, original_max_pos={}, "
                               "low_freq_factor={}, high_freq_factor={}, mrope_section=[{}, {}, {}], "
                               "tile_size={}, prefix_tokens={}, shared_grid_pos={})")
                    .format(
                        c.posType,
                        c.base,
                        c.factor,
                        c.originalMaxPos,
                        c.lowFreqFactor,
                        c.highFreqFactor,
                        c.mropeSection[0],
                        c.mropeSection[1],
                        c.mropeSection[2],
                        c.tileSize,
                        c.prefixTokens,
                        c.sharedGridPos);
            });
    // A mutable value type with __eq__ is unhashable, as Python's rule has it.
    cls.attr("__hash__") = nb::none();
}

}   // namespace


static void bindRope(nb::module_& m)
{
    bindRopeConfig(m);

    using C = vai::node::Rope::Config;
    bindNode<vai::node::Rope>(
        m,
        "RopeNode",
        "Rotary position embedding of Q or K [..., H, Tq, head_dim], head_dim "
        "even and >= 2. out0 has in0's shape.",
        required("head_dim", &C::headDim)
            .check([](uint32_t d) { return d >= 2 && d % 2 == 0; }, "must be even and >= 2"),
        // checkRopeConfig raises its own error, naming the field it rejects.
        field("rope", &C::cfg, plainRope)
            .check(
                [](const vai::RopeConfig& rope) {
                    checkRopeConfig(rope, "RopeNode", "rope");
                    return true;
                },
                ""))
        .def(
            "set_start_pos",
            [](vai::node::Rope& self, vai::node::CacheManager& cache) { self.setStartPos(cache.startPos()); },
            nb::arg("cache"),
            // The cache owns the start position's buffer — pin it to the node.
            nb::keep_alive<1, 2>(),
            "SEQUENTIAL reads the start position `cache` writes at, the first input "
            "token's position. Required before its first forward.")
        .def(
            "set_grid_width",
            [](vai::node::Rope& self, uint32_t width) {
                if (width == 0)
                    throw nb::value_error("RopeNode: width must be positive");
                self.setGridWidth(width);
            },
            nb::arg("width"),
            "Set GRID2D's tokens per grid row. Required before its first forward; a new "
            "width re-records.")
        .def(
            "set_grid_height",
            [](vai::node::Rope& self, uint32_t height) { self.setGridHeight(height); },
            nb::arg("height"),
            "Set GRID2D's rows per grid: the tokens are then grids one after another. 0, the "
            "default: one grid. A new height re-records.");
}
PYVAI_NODE_BINDING(bindRope);

}   // namespace pyvai
