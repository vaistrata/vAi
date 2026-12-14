import pytest
from node_check import EXACT, check_node

from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


def _ref(sizes):
    """torch.Tensor.expand to the shape the node gives out0: the axes of like, or without
    it of in0, ahead of the last len(sizes), then sizes with -1 as in0's size there."""

    def ref(in0, like=None):
        leading = (in0 if like is None else like).shape[: -len(sizes)]
        trailing = [
            in0.shape[i - len(sizes)] if size == -1 else size for i, size in enumerate(sizes)
        ]
        return in0.expand(*leading, *trailing)

    return ref


# in0, sizes, like
SHAPES = [
    # one axis repeats: the last, the first, one in the middle
    pytest.param((1,), [5], None, id="vector"),
    pytest.param((16, 1), [-1, 7], None, id="last"),
    pytest.param((1, 16), [7, -1], None, id="first"),
    pytest.param((4, 1, 6), [-1, 5, -1], None, id="middle"),
    # several repeat
    pytest.param((1, 5, 1), [3, -1, 4], None, id="first_and_last"),
    pytest.param((4, 1, 1), [-1, 5, 6], None, id="last_two"),
    pytest.param((1, 1, 6), [3, 4, -1], None, id="first_two"),
    pytest.param((1, 5, 1, 6), [3, -1, 4, -1], None, id="alternating"),
    pytest.param((1, 1), [9, 11], None, id="every_axis"),
    # a size-1 axis that stays 1 joins the run beside it
    pytest.param((1, 16), [1, -1], None, id="stays_1"),
    pytest.param((3, 1, 16), [1, -1], None, id="stays_1_after_leading"),
    pytest.param((1, 1, 16), [5, 1, -1], None, id="stays_1_after_repeat"),
    pytest.param((4, 1, 1, 6), [-1, 1, 5, -1], None, id="stays_1_before_repeat"),
    # axes in0 lacks are new ones
    pytest.param((16,), [2, 3, -1], None, id="new_axes"),
    pytest.param((1,), [2, 3, 4], None, id="new_axes_one_element"),
    pytest.param((5, 1), [2, 3, -1, 4], None, id="new_axes_and_last"),
    # in0's own leading axes pass through
    pytest.param((3, 1, 16), [7, -1], None, id="leading_axis"),
    pytest.param((2, 3, 1, 8), [5, -1], None, id="leading_two"),
    pytest.param((2, 1, 3, 1, 8), [-1, 5, -1], None, id="leading_size_1"),
    # eight runs, the most the kernel takes
    pytest.param((1, 2, 1, 2, 1, 2, 1, 2), [3, -1, 3, -1, 3, -1, 3, -1], None, id="eight_runs"),
    # element counts around a workgroup of 64, and many workgroups
    pytest.param((1, 63), [1, -1], None, id="elements_63"),
    pytest.param((1, 1), [1, 64], None, id="elements_64"),
    pytest.param((1, 13), [5, -1], None, id="elements_65"),
    pytest.param((1, 127), [2, -1], None, id="elements_254"),
    pytest.param((1, 43), [3, -1], None, id="elements_129"),
    pytest.param((1, 257), [400, -1], None, id="elements_102800"),
]

# like gives the leading axes
LIKE_SHAPES = [
    pytest.param((1, 16), [1, -1], (3, 5, 16), id="like_one_leading"),
    pytest.param((1, 16), [4, -1], (2, 3, 9, 16), id="like_two_leading"),
    pytest.param((1, 1, 16), [1, -1], (6, 5, 16), id="like_repeats_leading"),
    pytest.param((16,), [-1], (4, 5, 16), id="like_vector"),
    pytest.param((1, 16), [3, -1], (7, 16), id="like_no_leading"),
    pytest.param((1, 16), [3, -1], (16,), id="like_shorter_than_sizes"),
    pytest.param((2, 1, 1), [-1, 4, 5], (3, 2, 9, 9), id="like_three_sizes"),
]


@pytest.mark.parametrize("in0, sizes, like", SHAPES + LIKE_SHAPES)
def test_expand_shapes(in0, sizes, like):
    inputs = {"in0": in0} if like is None else {"in0": in0, "like": like}
    check_node(lambda: da3.ExpandNode(sizes=sizes), inputs, _ref(sizes), tol=EXACT)


@pytest.mark.parametrize("in0, sizes, like", LIKE_SHAPES)
def test_expand_shapes_of_a_parameter(in0, sizes, like):
    """in0 as a parameter: like alone is wired."""
    check_node(
        lambda: da3.ExpandNode(sizes=sizes, constant_input=True),
        {"like": like},
        _ref(sizes),
        params={"in0": in0},
        tol=EXACT,
    )


def test_expand_class_token():
    """Depth Anything 3's class token: one learned row for every view of the patch tokens.
    The rerun has another number of views, and one more leading axis."""
    check_node(
        lambda: da3.ExpandNode(sizes=[1, -1], constant_input=True),
        {"like": (3, 5, 16)},
        _ref([1, -1]),
        params={"in0": (1, 16)},
        tol=EXACT,
        alt_inputs={"like": (2, 4, 9, 16)},
    )


def test_expand_rerun_with_another_rank():
    """The rerun merges into another number of runs on the same net."""
    check_node(
        lambda: da3.ExpandNode(sizes=[-1, 5, 6]),
        {"in0": (4, 1, 1)},
        _ref([-1, 5, 6]),
        tol=EXACT,
        alt_inputs={"in0": (2, 1, 4, 1, 1)},
    )


def test_expand_rerun_no_repeat():
    """The rerun's in0 already has every size: out0 is in0."""
    check_node(
        lambda: da3.ExpandNode(sizes=[7, -1]),
        {"in0": (3, 1, 16)},
        _ref([7, -1]),
        tol=EXACT,
        alt_inputs={"in0": (3, 7, 16)},
    )
