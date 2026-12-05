#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/interp-pos-embed.h"
#include <cstdint>

namespace pyvai {

using model::experimental::da3::node::InterpPosEmbed;


static void bindInterpPosEmbed(nb::module_& m)
{
    nb::class_<InterpPosEmbed, vai::Node>(m, "InterpPosEmbedNode")
        .def(
            "__init__",
            [](InterpPosEmbed* self, uint32_t grid_width, uint32_t prefix_tokens) {
                requireCurrentNet("InterpPosEmbedNode");
                if (grid_width == 0)
                    throw nb::value_error("InterpPosEmbedNode: grid_width must be positive");
                new (self) InterpPosEmbed({ .prefixTokens = prefix_tokens });
                self->setGridWidth(grid_width);
            },
            nb::arg("grid_width"),
            nb::arg("prefix_tokens") = 0u,
            "Depth Anything 3's (DINOv2's) position table added in place. in0 [..., T, D] holds "
            "prefix_tokens tokens, then the patches of a grid grid_width wide in raster order; "
            "the parameter table [prefix_tokens + S * S, D] gives each prefix token its own row "
            "and an S x S grid resampled bicubically to the patch grid at the scale factors "
            "(grid + 0.1) / S (DINOv2's interpolate_pos_encoding). out0 aliases in0.");
}
PYVAI_MODEL_NODE_BINDING(da3, bindInterpPosEmbed);

}   // namespace pyvai
