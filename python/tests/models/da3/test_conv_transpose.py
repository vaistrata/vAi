import numpy as np
import pytest
import torch.nn.functional as F
from node_check import FP32, check_node, normal

from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


def _ref(k):
    """conv_transpose2d with the stride its kernel size, every axis ahead of the channels a plane."""

    def ref(in0, weight, bias=None):
        planes = in0.reshape(-1, *in0.shape[-3:])
        out = F.conv_transpose2d(planes, weight, bias, stride=k)
        return out.reshape(*in0.shape[:-3], *out.shape[-3:])

    return ref


@pytest.mark.parametrize(
    "ci, co, k",
    [
        pytest.param(96, 96, 4, id="head_stage0"),  # Base's first pyramid stage
        pytest.param(192, 192, 2, id="head_stage1"),
        pytest.param(5, 7, 3, id="odd_sizes"),  # tails in the channels and the columns
        pytest.param(20, 3, 1, id="kernel_1"),
    ],
)
def test_conv_transpose(ci, co, k):
    check_node(
        lambda: da3.ConvTransposeNode(in_channels=ci, out_channels=co, kernel_size=k),
        {"in0": (2, ci, 9, 13)},  # more pixels than one tile
        _ref(k),
        params={"weight": normal((ci, co, k, k), 1.0 / np.sqrt(ci)), "bias": (co,)},
        tol=FP32,
        alt_inputs={"in0": (3, 2, ci, 9, 4)},  # a batch axis ahead of the views
    )


def test_conv_transpose_without_bias():
    check_node(
        lambda: da3.ConvTransposeNode(in_channels=8, out_channels=6, kernel_size=2),
        {"in0": (3, 8, 11, 13)},  # more pixels than one tile
        _ref(2),
        params={"weight": normal((8, 6, 2, 2), 1.0 / np.sqrt(8))},
        tol=FP32,
    )
