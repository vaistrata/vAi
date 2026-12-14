#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/uv-pos-embed.h"

namespace pyvai {

static void bindUvPosEmbed(nb::module_& m)
{
    using C = model::experimental::da3::node::UvPosEmbed::Config;
    bindNode<model::experimental::da3::node::UvPosEmbed>(
        m,
        "UvPosEmbedNode",
        "Depth Anything 3's DualDPT UV position embedding added in place (the original's "
        "_add_pos_embed). in0 [..., C, H, W]; each pixel's (u, v) on a grid spanning the "
        "image's aspect ratio, normalized by its diagonal, gives channel quarters "
        "0.1 * sin(u f), cos(u f), sin(v f), cos(v f) over f = 1 / 100^(k / (C / 4)). "
        "out0 aliases in0.",
        required("channels", &C::channels)
            .check([](uint32_t c) { return c >= 4 && c % 4 == 0; }, "must be a positive multiple of 4"),
        required("image_height", &C::imageHeight).check(atLeast(1u), "must be >= 1"),
        required("image_width", &C::imageWidth).check(atLeast(1u), "must be >= 1"));
}
PYVAI_MODEL_NODE_BINDING(da3, bindUvPosEmbed);

}   // namespace pyvai
