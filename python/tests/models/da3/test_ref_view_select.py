import numpy as np
import pytest
import torch
from node_check import EXACT, check_node

from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


def _ref(strategy, min_views=3):
    """Depth Anything 3's select_reference_view on the views' class tokens, in0[:, 0],
    as out0 gives it: [S, 1], 0 at the chosen view and 1 at the others."""

    def chosen(in0):
        views = in0.shape[0]
        tokens = in0[:, 0]
        if strategy == "FIRST" or views < min_views:
            return 0
        if strategy == "MIDDLE":
            return views // 2

        unit = tokens / tokens.norm(dim=-1, keepdim=True)
        similarity = unit @ unit.T - torch.eye(views, dtype=unit.dtype)
        if strategy == "SADDLE_SIM_RANGE":
            spread = similarity.max(dim=-1).values - similarity.min(dim=-1).values
            return spread.argmax()

        def off_center(metric):
            scaled = (metric - metric.min()) / (metric.max() - metric.min() + 1e-8)
            return (scaled - 0.5).abs()

        score = (
            off_center(similarity.sum(dim=-1) / (views - 1))
            + off_center(tokens.norm(dim=-1))
            + off_center(unit.var(dim=-1))
        )
        return score.argmin()

    def ref(in0):
        roles = torch.ones(in0.shape[0], 1, dtype=torch.int64)
        roles[int(chosen(in0))] = 0
        return roles

    return ref


@pytest.mark.parametrize("strategy", ["FIRST", "MIDDLE", "SADDLE_BALANCED", "SADDLE_SIM_RANGE"])
def test_ref_view_select(strategy):
    check_node(
        lambda: da3.RefViewSelectNode(strategy=getattr(da3.RefViewStrategy, strategy)),
        {"in0": (5, 4, 32)},
        _ref(strategy),
        tol=EXACT,
        out="u32",
        alt_inputs={"in0": (8, 3, 48)},  # another number of views on the same net
    )


@pytest.mark.parametrize("strategy", ["FIRST", "MIDDLE", "SADDLE_BALANCED", "SADDLE_SIM_RANGE"])
def test_ref_view_select_max_views(strategy):
    """64 views, one kernel thread each."""
    check_node(
        lambda: da3.RefViewSelectNode(strategy=getattr(da3.RefViewStrategy, strategy)),
        {"in0": (64, 2, 32)},
        _ref(strategy),
        tol=EXACT,
        out="u32",
        seed=3,  # the four pick views 0, 32, 42 and 61
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ref_view_select_default(seed):
    check_node(
        da3.RefViewSelectNode,
        {"in0": (6, 2, 24)},
        _ref("SADDLE_BALANCED"),
        tol=EXACT,
        out="u32",
        seed=seed,
    )


def test_ref_view_select_common_offset():
    """Class tokens around a large shared value, 1 + noise / 200: the unit vector's variance
    has to come from its entries' distances to their mean, as torch's var takes it."""

    def tokens(_):
        rng = np.random.default_rng(106)  # SADDLE_BALANCED picks view 2, 0.1 ahead of the next
        scales = 1.0 + 0.3 * rng.random(5)
        x = rng.standard_normal((5, 2, 64)).astype(np.float32)
        x[:, 0] = 1.0 + x[:, 0] * (scales[:, None] / 200.0)
        return x

    check_node(
        da3.RefViewSelectNode,
        {"in0": tokens},
        _ref("SADDLE_BALANCED"),
        tol=EXACT,
        out="u32",
    )


@pytest.mark.parametrize("strategy", ["MIDDLE", "SADDLE_BALANCED", "SADDLE_SIM_RANGE"])
def test_ref_view_select_too_few_views(strategy):
    """Two views are under min_views; a rerun with four, on the same net, is chosen among."""
    check_node(
        lambda: da3.RefViewSelectNode(strategy=getattr(da3.RefViewStrategy, strategy)),
        {"in0": (2, 4, 32)},
        _ref(strategy),
        tol=EXACT,
        out="u32",
        alt_inputs={"in0": (4, 4, 32)},
    )


def test_ref_view_select_min_views():
    check_node(
        lambda: da3.RefViewSelectNode(strategy=da3.RefViewStrategy.MIDDLE, min_views=2),
        {"in0": (2, 4, 32)},
        _ref("MIDDLE", min_views=2),
        tol=EXACT,
        out="u32",
    )
