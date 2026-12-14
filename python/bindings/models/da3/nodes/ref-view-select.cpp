#include "python/bindings/nodes/bind-node.h"
#include "models/experimental/da3/nodes/ref-view-select.h"

namespace pyvai {

static void bindRefViewSelect(nb::module_& m)
{
    using model::experimental::da3::RefViewStrategy;

    // Bound before RefViewSelectNode, whose signature refers to it.
    nb::enum_<RefViewStrategy>(
        m,
        "RefViewStrategy",
        "How the reference view is picked among several: FIRST and MIDDLE by position; "
        "SADDLE_BALANCED, the view nearest the middle of the views on three statistics of "
        "its class token; SADDLE_SIM_RANGE, the view whose similarity to the others spans "
        "the widest range.")
        .value("FIRST", RefViewStrategy::First)
        .value("MIDDLE", RefViewStrategy::Middle)
        .value("SADDLE_BALANCED", RefViewStrategy::SaddleBalanced)
        .value("SADDLE_SIM_RANGE", RefViewStrategy::SaddleSimRange);

    using C = model::experimental::da3::node::RefViewSelect::Config;
    bindNode<model::experimental::da3::node::RefViewSelect>(
        m,
        "RefViewSelectNode",
        "Depth Anything 3 reference view among the views of a scene, as its "
        "select_reference_view picks it. in0 [S, T, D] with each view's class token first "
        "(S <= 64, D >= 2); out0 [S, 1] is raw uint32, 0 at the chosen view and 1 at the "
        "others (ids a TokenEmbeddingNode reads). The statistics are the cosine "
        "similarities between the class tokens, their norms and their variances, computed "
        "in fp32; a tie goes to the lower index. Among fewer than min_views views the "
        "first one is it.",
        field("strategy", &C::strategy),
        field("min_views", &C::minViews));
}
PYVAI_MODEL_NODE_BINDING(da3, bindRefViewSelect);

}   // namespace pyvai
