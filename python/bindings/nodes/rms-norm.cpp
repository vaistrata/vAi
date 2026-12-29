#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/rms-norm.h"

namespace pyvai {

static void bindRmsNorm(nb::module_& m)
{
    using C = vai::node::RmsNorm::Config;
    bindNode<vai::node::RmsNorm>(
        m,
        "RmsNormNode",
        "RMS normalization of [..., feature] over the feature axis: x * "
        "rsqrt(mean(x^2) + eps) * scale + shift. `scale` and `shift` are [feature] "
        "parameters, or inputs once wired from upstream; each applies when it is "
        "set or wired. `shift` may also have out0's shape (e.g. a residual stream "
        "added back). Row statistics accumulate in fp32 whatever the I/O "
        "dtypes. in_place makes out0 the input itself. row_count > 0 reads the "
        "input as [..., rows, feature] and normalizes only rows [row_offset, "
        "row_offset + row_count) of each (out0 [..., row_count, feature], or the "
        "input with the rest untouched in place); scale / shift may then hold "
        "one per row.",
        field("eps", &C::eps),
        field("in_place", &C::inPlace),
        field("row_offset", &C::rowOffset),
        field("row_count", &C::rowCount),
        field("o_dtype", &C::oDtype).check(unsetInPlace, "must be None with in_place"));
}
PYVAI_NODE_BINDING(bindRmsNorm);

}   // namespace pyvai
