#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/conv-transpose.h"

namespace pyvai {

static void bindConvTranspose(nb::module_& m)
{
    using C = model::experimental::da3::node::ConvTranspose::Config;
    bindNode<model::experimental::da3::node::ConvTranspose>(
        m,
        "ConvTransposeNode",
        "Depth Anything 3 transposed 2D convolution whose stride is its kernel size "
        "(torch conv_transpose2d, stride=kernel_size, padding=0). in0 [..., Ci, H, W]; "
        "weight [Ci, Co, k, k] and an optional bias [Co]; out0 [..., Co, H * k, W * k]. "
        "Every axis ahead of the channels is one more plane.",
        required("in_channels", &C::inChannels).check(atLeast(1u), "must be >= 1"),
        required("out_channels", &C::outChannels).check(atLeast(1u), "must be >= 1"),
        required("kernel_size", &C::kernelSize).check(atLeast(1u), "must be >= 1"),
        field("o_dtype", &C::oDtype));
}
PYVAI_MODEL_NODE_BINDING(da3, bindConvTranspose);

}   // namespace pyvai
