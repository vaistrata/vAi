import pytest
import torch.nn.functional as F
from node_check import FP32, check_node

from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


def _ref(height, width):
    """align_corners=True bilinear over the two trailing axes, the rest as planes."""

    def ref(in0):
        planes = in0.reshape(-1, 1, *in0.shape[-2:])
        out = F.interpolate(planes, size=(height, width), mode="bilinear", align_corners=True)
        return out.reshape(*in0.shape[:-2], height, width)

    return ref


@pytest.mark.parametrize(
    "height, width",
    [
        pytest.param(10, 14, id="twice"),
        pytest.param(27, 36, id="between_pixels"),  # up by a ratio that lands between pixels
        pytest.param(504, 378, id="head_output"),  # the head's output size, far above the input's
        pytest.param(3, 4, id="down"),
        pytest.param(5, 7, id="same_size"),
        pytest.param(1, 1, id="one_pixel"),  # reads the first input pixel
    ],
)
def test_bilinear_resize(height, width):
    check_node(
        lambda: da3.BilinearResizeNode(out_height=height, out_width=width),
        {"in0": (3, 5, 7)},
        _ref(height, width),
        tol=FP32,
        alt_inputs={"in0": (2, 3, 14, 27)},  # a batch axis ahead of the channels
    )


def test_bilinear_resize_single_row():
    """One input row or column has no neighbor to blend with."""
    check_node(
        lambda: da3.BilinearResizeNode(out_height=4, out_width=9),
        {"in0": (2, 1, 5)},
        _ref(4, 9),
        tol=FP32,
        alt_inputs={"in0": (2, 6, 1)},
    )
