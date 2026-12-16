import torch.nn.functional as F
from node_check import check_node

from pyvai import nodes


def test_rms_norm():
    check_node(
        lambda: nodes.RmsNormNode(eps=1e-5),
        {"in0": (4, 64)},
        lambda in0, scale: F.rms_norm(in0, (64,), scale, 1e-5),
        params={"scale": (64,)},
        alt_inputs={"in0": (9, 64)},
    )


def test_rms_norm_scale_shift():
    check_node(
        lambda: nodes.RmsNormNode(eps=1e-5),
        {"in0": (5, 64)},
        lambda in0, scale, shift: F.rms_norm(in0, (64,), scale, 1e-5) + shift,
        params={"scale": (64,), "shift": (64,)},
    )


# A shift of out0's shape: a residual stream added after the norm.
def test_rms_norm_full_shift():
    check_node(
        lambda: nodes.RmsNormNode(eps=1e-5),
        {"in0": (5, 64), "shift": (5, 64)},
        lambda in0, shift, scale: F.rms_norm(in0, (64,), scale, 1e-5) + shift,
        params={"scale": (64,)},
    )


def test_rms_norm_wired_coeffs():
    check_node(
        lambda: nodes.RmsNormNode(eps=1e-5),
        {"in0": (5, 64), "scale": (64,)},
        lambda in0, scale: F.rms_norm(in0, (64,), scale, 1e-5),
    )
