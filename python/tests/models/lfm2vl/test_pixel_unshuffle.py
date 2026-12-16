import numpy as np
import torch
from node_check import EXACT, check_node

import pyvai
from pyvai._pyvai import model_nodes

lfm2vl = model_nodes.lfm2vl


def _ref(gh, gw, f):
    """[gh * gw, C] -> [(gh / f) * (gw / f), f * f * C], as HF's LFM2-VL projector folds it."""

    def ref(in0):
        c = in0.shape[-1]
        x = in0.reshape(gh // f, f, gw // f, f, c).permute(0, 2, 1, 3, 4)
        return x.reshape((gh // f) * (gw // f), f * f * c)

    return ref


def test_pixel_unshuffle():
    check_node(
        lambda: lfm2vl.PixelUnshuffleNode(grid_h=6, grid_w=4, channels=5),
        {"in0": (6 * 4, 5)},
        _ref(6, 4, 2),
        tol=EXACT,
    )


def test_pixel_unshuffle_factor3():
    check_node(
        lambda: lfm2vl.PixelUnshuffleNode(grid_h=3, grid_w=9, channels=7, factor=3),
        {"in0": (3 * 9, 7)},
        _ref(3, 9, 3),
        tol=EXACT,
    )


def test_pixel_unshuffle_many_workgroups():
    # 16 * 24 * 33 = 12672 elements: 50 workgroups of 256 threads, the last one partial.
    check_node(
        lambda: lfm2vl.PixelUnshuffleNode(grid_h=16, grid_w=24, channels=33),
        {"in0": (16 * 24, 33)},
        _ref(16, 24, 2),
        tol=EXACT,
    )


def test_pixel_unshuffle_f16():
    # fp16 in and out, the dtypes of the model's vision path: a gather moves the bits as they are.
    gh, gw, c = 6, 8, 5

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=pyvai.Dtype.F16, o_default_dtype=pyvai.Dtype.F16)
            self.node = lfm2vl.PixelUnshuffleNode(grid_h=gh, grid_w=gw, channels=c)
            self.input("in0") - "in0" / self.node - self.output("out0", self.o_default_dtype)

    x = np.random.default_rng(0).standard_normal((gh * gw, c)).astype(np.float16)
    got = Net()(in0=pyvai.Tensor.from_numpy(x)).to_numpy()

    want = _ref(gh, gw, 2)(torch.from_numpy(x)).numpy()
    assert got.dtype == np.float16
    np.testing.assert_array_equal(got, want)
