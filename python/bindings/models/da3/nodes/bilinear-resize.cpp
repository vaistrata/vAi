#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/bilinear-resize.h"

namespace pyvai {

static void bindBilinearResize(nb::module_& m)
{
    using C = model::experimental::da3::node::BilinearResize::Config;
    bindNode<model::experimental::da3::node::BilinearResize>(
        m,
        "BilinearResizeNode",
        "Depth Anything 3 bilinear resize of the two trailing axes with the corner pixels "
        "aligned (torch interpolate, mode=\"bilinear\", align_corners=True). in0 "
        "[..., H, W]; out0 [..., out_height, out_width]. Every axis ahead of the two "
        "trailing ones is one more plane.",
        required("out_height", &C::outHeight).check(atLeast(1u), "must be >= 1"),
        required("out_width", &C::outWidth).check(atLeast(1u), "must be >= 1"),
        field("o_dtype", &C::oDtype));
}
PYVAI_MODEL_NODE_BINDING(da3, bindBilinearResize);

}   // namespace pyvai
