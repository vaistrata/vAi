#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/rope-2d.h"
#include <cstdint>

namespace pyvai {

using model::experimental::da3::node::Rope2D;


static void bindRope2D(nb::module_& m)
{
    using C = Rope2D::Config;
    bindNode<Rope2D>(
        m,
        "Rope2DNode",
        "Depth Anything 3's 2D RoPE on Q or K [..., H, Tq, head_dim], or [..., Tq, H, "
        "head_dim] with token_major; head_dim a multiple of 4, out0 in0's shape. It is "
        "RopeNode's GRID2D with the original's RotaryPositionEmbedding2D in two places: a "
        "head's first half turns by the row and its second by the column, element j of a "
        "half pairing with j + head_dim / 4; and the tokens are views one after another, "
        "each prefix_tokens tokens at (0, 0) and then the grid, from (1, 1) behind a prefix, "
        "or every grid token at that first position with shared_grid_pos.",
        required("head_dim", &C::headDim)
            .check([](uint32_t d) { return d >= 4 && d % 4 == 0; }, "must be a positive multiple of 4"),
        // checkRopeConfig raises its own error, naming the field it rejects.
        required("rope", &C::cfg)
            .check(
                [](const vai::RopeConfig& rope) {
                    checkRopeConfig(rope, "Rope2DNode", "rope");
                    return rope.posType == vai::RopePosType::Grid2D && rope.tileSize == 1;
                },
                "must be GRID2D with tile_size 1"),
        field("prefix_tokens", &C::prefixTokens),
        field("shared_grid_pos", &C::sharedGridPos),
        field("token_major", &C::tokenMajor),
        field("o_dtype", &C::oDtype))
        .def(
            "set_grid_width",
            [](Rope2D& self, uint32_t width) {
                if (width == 0)
                    throw nb::value_error("Rope2DNode: width must be positive");
                self.setGridWidth(width);
            },
            nb::arg("width"),
            "Set a view's grid columns. Required before its first forward; a new width re-records.")
        .def(
            "set_grid_height",
            [](Rope2D& self, uint32_t height) {
                if (height == 0)
                    throw nb::value_error("Rope2DNode: height must be positive");
                self.setGridHeight(height);
            },
            nb::arg("height"),
            "Set a view's grid rows. Required before its first forward; a new height re-records.");
}
PYVAI_MODEL_NODE_BINDING(da3, bindRope2D);

}   // namespace pyvai
