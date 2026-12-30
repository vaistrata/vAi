#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/convolution.h"
#include <cstdint>

namespace pyvai {

static void bindConvolution(nb::module_& m)
{
    using C = vai::node::Convolution::Config;
    bindNode<vai::node::Convolution>(
        m,
        "ConvolutionNode",
        "out0 = activation(scale * conv(in0) + bias) over [..., in_channels, H, W], "
        "with same-padding: each spatial output size is ceil(input / stride). "
        "`scale` and `bias` [out_channels] each apply when set; a batch norm folds "
        "into them. The `residual` input [..., out_channels, Ho, Wo] applies when "
        "wired, added after the activation or before it per residual_order. "
        "The first inference fixes the batch size, H and W. Set dynamic_in_shape=True "
        "to allow them to vary. The channel count stays fixed.",
        required("in_channels", &C::inChannels).check(atLeast(1u), "must be >= 1"),
        required("out_channels", &C::outChannels).check(atLeast(1u), "must be >= 1"),
        required("kernel_size", &C::kernelSize).check([](uint32_t k) { return k % 2 == 1; }, "must be odd"),
        required("stride", &C::stride).check(atLeast(1u), "must be >= 1"),
        field("residual_order", &C::residualOrder),
        field("act_type", &C::actType),
        field("o_dtype", &C::oDtype),
        field("dynamic_in_shape", &C::dynamicInShape));
}
PYVAI_NODE_BINDING(bindConvolution);

}   // namespace pyvai
