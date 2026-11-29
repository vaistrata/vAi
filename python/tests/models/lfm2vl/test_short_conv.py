import numpy as np
import torch
import torch.nn.functional as F
from node_check import FP16, FP32, check_node

import pyvai
from pyvai._pyvai import model_nodes

lfm2vl = model_nodes.lfm2vl


def _ref(in0, weight):
    """in0 [T, 3C] = [B | C | x], weight [C, L]: C * causal depthwise conv(B * x), zero history."""
    c = weight.shape[0]
    b, gate, x = in0[:, :c], in0[:, c : 2 * c], in0[:, 2 * c :]
    bx = (b * x).t().unsqueeze(0)  # [1, C, T]
    conv = F.conv1d(F.pad(bx, (weight.shape[1] - 1, 0)), weight.unsqueeze(1), groups=c)
    return gate * conv.squeeze(0).t()


def test_short_conv():
    # No KV-cache counter: every forward starts a sequence, so the carried state reads zero.
    check_node(
        lambda: lfm2vl.ShortConvNode(channels=70),
        {"in0": (37, 3 * 70)},
        _ref,
        params={"weight": (70, 3)},
        tol=FP32,
        alt_inputs={"in0": (1, 3 * 70)},  # a single row, shorter than the history
    )


def test_short_conv_len5():
    check_node(
        lambda: lfm2vl.ShortConvNode(channels=16, conv_len=5),
        {"in0": (20, 3 * 16)},
        _ref,
        params={"weight": (16, 5)},
        tol=FP32,
    )


def test_reference_is_causal():
    # The reference reads no future rows: a change at row t moves rows >= t only.
    torch.manual_seed(0)
    in0, weight = torch.randn(8, 12), torch.randn(4, 3)
    moved = in0.clone()
    moved[5] += 1.0
    assert torch.equal(_ref(in0, weight)[:5], _ref(moved, weight)[:5])


def _net(channels, conv_len, weight, dtype=pyvai.Dtype.F32, counter=None):
    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=dtype, o_default_dtype=dtype)
            self.node = lfm2vl.ShortConvNode(channels=channels, conv_len=conv_len)
            if counter is not None:
                self.node.set_kv_cache_counter(counter)
            self.input("in0") - "in0" / self.node - self.output("out0")

    net = Net()
    net.node["weight"] = pyvai.Tensor.from_numpy(weight)
    return net


def _expected(in0, weight):
    return _ref(
        torch.from_numpy(in0.astype(np.float64)), torch.from_numpy(weight.astype(np.float64))
    ).numpy()


def test_short_conv_f16():
    # fp16 in, weight and out, as the decoder runs it; the kernel accumulates in fp32.
    rng = np.random.default_rng(0)
    c, taps = 70, 3
    in0 = rng.standard_normal((37, 3 * c)).astype(np.float16)
    weight = rng.standard_normal((c, taps)).astype(np.float16)

    got = _net(c, taps, weight, pyvai.Dtype.F16)(in0=pyvai.Tensor.from_numpy(in0)).to_numpy()

    assert got.dtype == np.float16
    np.testing.assert_allclose(
        got.astype(np.float32), _expected(in0, weight), rtol=FP16[0], atol=FP16[1]
    )


def test_short_conv_carries_state():
    # With a counter past 0 a forward continues the stream: a prefill of 37 rows and then
    # chunks of 5, 1 and 1 give the rows one forward over the whole stream would. The 1-row
    # chunks are shorter than the L - 1 = 2 carried rows, so each reads the state the last
    # forward left.
    rng = np.random.default_rng(1)
    c, taps = 70, 3
    chunks = [rng.standard_normal((t, 3 * c)).astype(np.float32) for t in (37, 5, 1, 1)]
    weight = rng.standard_normal((c, taps)).astype(np.float32)
    counter = pyvai.KVCacheCounter()
    net = _net(c, taps, weight, counter=counter)

    got, pos = [], 0
    for chunk in chunks:
        counter.update(pos)
        got.append(net(in0=pyvai.Tensor.from_numpy(chunk)).to_numpy())
        pos += chunk.shape[0]

    whole = np.concatenate(chunks)
    np.testing.assert_allclose(
        np.concatenate(got), _expected(whole, weight), rtol=FP32[0], atol=FP32[1]
    )

    # A count of 0 starts a new sequence: the state the last forward left reads as zero.
    counter.reset()
    again = net(in0=pyvai.Tensor.from_numpy(chunks[1])).to_numpy()
    np.testing.assert_allclose(again, _expected(chunks[1], weight), rtol=FP32[0], atol=FP32[1])
