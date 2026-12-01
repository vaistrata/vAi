import numpy as np
import pytest
import torch.nn.functional as F
from node_check import ACTIVATIONS, FP16, FP32, QUANT, check_node, normal, quantized

import pyvai
from pyvai import nodes


# M <= 8 takes the slab kernel, larger M the tile kernel (linear.h).
@pytest.mark.parametrize(
    "m, k, n, has_bias, activation, split_size, tol, alt_m",
    [
        pytest.param(1, 64, 32, True, "NONE", 0, FP32, 33, id="slab_m1"),  # rerun: slab -> tile
        pytest.param(8, 96, 40, False, "NONE", 0, FP32, None, id="slab_m8"),
        pytest.param(33, 96, 48, True, "RELU", 0, FP16, None, id="tile_relu"),
        pytest.param(64, 128, 100, False, "GELU_TANH", 0, FP16, None, id="tile_odd_n"),
        pytest.param(16, 256, 64, True, "NONE", 64, FP16, None, id="tile_split_k"),
        # K off the k-block: a masked tail, at 8-, 4- or 2-wide loads by K and
        # the split span, scalar loads for an odd K; alone and in a split.
        pytest.param(33, 1000, 100, True, "NONE", 0, FP16, None, id="tile_k_tail_8wide"),
        pytest.param(33, 100, 48, False, "NONE", 0, FP16, None, id="tile_k_tail_4wide"),
        pytest.param(33, 102, 48, False, "NONE", 0, FP16, None, id="tile_k_tail_2wide"),
        pytest.param(33, 101, 48, False, "NONE", 0, FP16, None, id="tile_k_odd"),
        pytest.param(16, 2050, 64, True, "NONE", 0, FP16, None, id="tile_k_tail_split"),
        pytest.param(33, 1000, 48, False, "NONE", 100, FP16, None, id="tile_k_tail_split_size"),
    ],
)
def test_linear(m, k, n, has_bias, activation, split_size, tol, alt_m):
    params = {"weight": normal((n, k), 1.0 / np.sqrt(k))}
    if has_bias:
        params["bias"] = (n,)

    def ref(in0, weight, bias=None):
        return ACTIVATIONS[activation](F.linear(in0, weight, bias))

    check_node(
        lambda: nodes.LinearNode(
            in_dim=k,
            out_dim=n,
            act_type=getattr(pyvai.ActType, activation),
            split_size=split_size,
        ),
        {"in0": (m, k)},
        ref,
        params=params,
        tol=tol,
        alt_inputs={"in0": (alt_m, k)} if alt_m else None,
        alt_tol=FP16 if alt_m and alt_m > 8 else None,
    )


# The residual joins after the activation (a following add) or before it.
@pytest.mark.parametrize(
    "m, order, tol",
    [
        pytest.param(4, "AFTER_ACTIVATION", FP32, id="slab_after"),
        pytest.param(4, "BEFORE_ACTIVATION", FP32, id="slab_before"),
        pytest.param(33, "AFTER_ACTIVATION", FP16, id="tile_after"),
        pytest.param(33, "BEFORE_ACTIVATION", FP16, id="tile_before"),
    ],
)
def test_linear_residual(m, order, tol):
    k, n = 64, 48

    def ref(in0, residual, weight, bias):
        out = F.linear(in0, weight, bias)
        if order == "BEFORE_ACTIVATION":
            return F.relu(out + residual)
        return F.relu(out) + residual

    check_node(
        lambda: nodes.LinearNode(
            in_dim=k,
            out_dim=n,
            accept_residual=True,
            residual_order=getattr(pyvai.ResidualOrder, order),
            act_type=pyvai.ActType.RELU,
        ),
        {"in0": (m, k), "residual": (m, n)},
        ref,
        params={"weight": normal((n, k), 1.0 / np.sqrt(k)), "bias": (n,)},
        tol=tol,
    )


# A quantized weight. The float kernels dequantize it as they load; a device with
# the packed integer dot product takes the integer kernels by M and K (linear.h).
# A split size is rounded up to whole blocks of 32.
@pytest.mark.parametrize("dtype", [pyvai.Dtype.Q8, pyvai.Dtype.Q4], ids=["q8", "q4"])
@pytest.mark.parametrize(
    "m, k, n, has_bias, activation, split_size, alt_m",
    [
        pytest.param(1, 64, 32, True, "NONE", 0, 33, id="slab_m1"),  # rerun: slab -> tile
        pytest.param(8, 96, 40, False, "NONE", 0, None, id="slab_m8"),
        pytest.param(1, 8192, 8, False, "NONE", 0, None, id="slab_deep_k"),
        pytest.param(33, 96, 48, True, "RELU", 0, None, id="tile_relu"),
        pytest.param(64, 128, 100, False, "GELU_TANH", 0, None, id="tile_odd_n"),
        pytest.param(16, 4096, 64, True, "NONE", 0, None, id="tile_deep_k"),
        pytest.param(33, 2048, 48, False, "NONE", 100, None, id="tile_split_size"),
    ],
)
def test_linear_quantized(dtype, m, k, n, has_bias, activation, split_size, alt_m):
    params = {"weight": quantized((n, k), dtype, 1.0 / np.sqrt(k))}
    if has_bias:
        params["bias"] = (n,)

    def ref(in0, weight, bias=None):
        return ACTIVATIONS[activation](F.linear(in0, weight, bias))

    check_node(
        lambda: nodes.LinearNode(
            in_dim=k,
            out_dim=n,
            act_type=getattr(pyvai.ActType, activation),
            split_size=split_size,
        ),
        {"in0": (m, k)},
        ref,
        params=params,
        param_dtypes={"weight": dtype},
        tol=QUANT,
        alt_inputs={"in0": (alt_m, k)} if alt_m else None,
    )
