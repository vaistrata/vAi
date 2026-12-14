import pytest
import torch
from node_check import TRANS, check_node

from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


def _ref(image_h, image_w):
    """The original's _add_pos_embed: create_uv_grid, position_grid_to_embed, times 0.1."""

    def ref(in0):
        C, H, W = in0.shape[-3:]
        aspect = image_w / image_h
        diagonal = (aspect**2 + 1.0) ** 0.5
        span_u, span_v = aspect / diagonal, 1.0 / diagonal
        u = torch.linspace(-span_u * (W - 1) / W, span_u * (W - 1) / W, W, dtype=in0.dtype)
        v = torch.linspace(-span_v * (H - 1) / H, span_v * (H - 1) / H, H, dtype=in0.dtype)
        uu, vv = torch.meshgrid(u, v, indexing="xy")  # [H, W]

        q = C // 4
        freqs = 1.0 / 100.0 ** (torch.arange(q, dtype=in0.dtype) / q)
        au, av = uu[..., None] * freqs, vv[..., None] * freqs
        embed = torch.cat([au.sin(), au.cos(), av.sin(), av.cos()], dim=-1) * 0.1  # [H, W, C]
        return in0 + embed.permute(2, 0, 1)

    return ref


@pytest.mark.parametrize(
    "C, H, W, image_h, image_w",
    [
        pytest.param(16, 9, 12, 378, 504, id="landscape"),  # the map's own size is not the image's
        pytest.param(8, 18, 17, 504, 504, id="square"),  # more pixels than one workgroup takes
        pytest.param(4, 1, 3, 504, 378, id="one_row"),  # linspace of one step
    ],
)
def test_uv_pos_embed(C, H, W, image_h, image_w):
    check_node(
        lambda: da3.UvPosEmbedNode(channels=C, image_height=image_h, image_width=image_w),
        {"in0": (2, C, H, W)},
        _ref(image_h, image_w),
        tol=TRANS,
        alt_inputs={"in0": (3, 2, C, H, W)},  # a batch axis ahead of the views
    )
