import numpy as np
import torch
from node_check import EXACT, check_node

import pyvai
from pyvai import nodes


def _index(count, high):
    """uint32 entries as the raw bits of fp32 slots, as token ids ride.
    Some reach past the rows (high > N) and repeat."""
    return lambda rng: rng.integers(0, high, count).astype(np.uint32).view(np.float32)


def _ref(in0, index):
    rows = index.to(torch.float32).view(torch.int32).long()
    valid = rows < in0.shape[0]
    out = in0[rows.clamp(max=in0.shape[0] - 1)]
    out[~valid] = 0
    return out


def test_index_select():
    check_node(
        lambda: nodes.IndexSelectNode(index_slot=True),
        {"in0": (10, 3, 5), "index": _index(23, 12)},
        _ref,
        tol=EXACT,
        alt_inputs={"in0": (4, 7), "index": _index(9, 6)},
    )


def test_index_select_constant_input():
    """in0 is a parameter (e.g. a lookup table), the index the only input."""
    check_node(
        lambda: nodes.IndexSelectNode(constant_input=True, index_slot=True),
        {"index": _index(30, 40)},
        _ref,
        params={"in0": (37, 4)},
        tol=EXACT,
    )


def test_index_select_set_index():
    """Without index_slot the index comes from set_index; a new length re-records."""
    T = pyvai.Tensor.from_numpy

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__()
            self.s = nodes.IndexSelectNode()
            self.input("in0") - "in0" / self.s - self.output("out0")

    in0 = np.arange(5 * 3, dtype=np.float32).reshape(5, 3) + 1
    net = Net()
    for index in ([3, 0], [1, 4, 4], [9, 2]):
        net.s.set_index(index)
        want = np.zeros((len(index), 3), dtype=np.float32)
        for k, row in enumerate(index):
            if row < len(in0):
                want[k] = in0[row]
        np.testing.assert_array_equal(net(in0=T(in0)).to_numpy(), want)
