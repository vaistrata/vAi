"""Builtin nodes: the re-export list, a node's weights set from Python, and
IndexCopy's binding-owned index buffer.

The kernels themselves are the core's to test.
"""

import numpy as np

import pyvai
from pyvai import nodes


def test_nodes_reexports_every_bound_node():
    """pyvai.nodes lists its names by hand, so a node bound in C++ but never
    re-exported is caught here."""
    bound = {
        name
        for name, cls in vars(pyvai._pyvai).items()
        if isinstance(cls, type)
        and issubclass(cls, pyvai.Node)
        and cls not in (pyvai.Node, pyvai.InputNode, pyvai.OutputNode)
    }
    assert set(nodes.__all__) == bound
    for name in nodes.__all__:
        assert getattr(nodes, name) is getattr(pyvai._pyvai, name)


def test_linear_with_bias():
    """Identity weight + bias: out = x + b."""

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=pyvai.Dtype.F32)
            self.l = nodes.LinearNode(in_dim=4, out_dim=4)
            self.input("in0") - self.l - self.output("out0")

    net = Net()
    net.l["weight"] = pyvai.Tensor.from_numpy(np.eye(4, dtype=np.float32))
    net.l["bias"] = pyvai.Tensor.from_numpy(np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32))
    out = net(pyvai.Tensor.from_numpy(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)))
    np.testing.assert_allclose(out.to_numpy(), [11.0, 22.0, 33.0, 44.0])


def test_index_copy_rewrites_and_grows_its_index():
    """set_index rewrites the node's own index in place, or grows it, which
    re-records the net; a forward without src passes in0 through."""
    T = pyvai.Tensor.from_numpy

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__()
            self.c = nodes.IndexCopyNode()
            self.input("dst") - "in0" / self.c - self.output("out0")
            self.input("src") - "src" / self.c

    dst = np.zeros((5, 2), dtype=np.float32)
    net = Net()
    for index in ([3, 0], [1, 4], [4, 2, 0]):
        src = np.arange(2 * len(index), dtype=np.float32).reshape(-1, 2) + 1
        net.c.set_index(index)
        want = dst.copy()
        want[index] = src
        np.testing.assert_array_equal(net(dst=T(dst), src=T(src)).to_numpy(), want)
    np.testing.assert_array_equal(net(dst=T(dst + 7)).to_numpy(), dst + 7)


def test_index_copy_index_slot():
    """With index_slot the index is an input, raw uint32 in fp32 slots."""
    T = pyvai.Tensor.from_numpy

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__()
            self.c = nodes.IndexCopyNode(index_slot=True)
            self.input("dst") - "in0" / self.c - self.output("out0")
            self.input("src") - "src" / self.c
            self.input("index") - "index" / self.c

    dst = np.zeros((5, 2), dtype=np.float32)
    net = Net()
    for index in ([3, 0], [1, 4, 2]):
        src = np.arange(2 * len(index), dtype=np.float32).reshape(-1, 2) + 1
        want = dst.copy()
        want[index] = src
        idx = T(np.array(index, dtype=np.uint32).view(np.float32))
        np.testing.assert_array_equal(net(dst=T(dst), src=T(src), index=idx).to_numpy(), want)
