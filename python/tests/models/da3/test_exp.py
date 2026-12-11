import pytest
import torch
from node_check import TRANS, check_node, uniform

from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_exp(offset):
    check_node(
        lambda: da3.ExpNode(offset=offset),
        {"in0": uniform((2, 9, 17), -6.0, 6.0)},
        lambda in0: torch.exp(in0) + offset,
        tol=TRANS,
        alt_inputs={"in0": uniform((300,), -6.0, 6.0)},
    )


@pytest.mark.parametrize("count", [1, 256, 257])
def test_exp_workgroup_edges(count):
    """One element, one full workgroup and one element past it."""
    check_node(
        da3.ExpNode,
        {"in0": uniform((count,), -4.0, 4.0)},
        lambda in0: torch.exp(in0),
        tol=TRANS,
    )
