import pytest
import torch
import torch.nn.functional as F
from node_check import check_node

from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


def _ref(grid_h, grid_w, prefix):
    """DINOv2's interpolate_pos_encoding: the grid rows resampled bicubically at the scale
    factors (grid + 0.1) / side, unless the grid is the table's own; added to in0."""

    def ref(in0, table):
        side = round((table.shape[0] - prefix) ** 0.5)
        grid = table[prefix:].reshape(side, side, -1).permute(2, 0, 1)[None]
        if (grid_h, grid_w) != (side, side):
            scale = ((grid_h + 0.1) / side, (grid_w + 0.1) / side)
            grid = F.interpolate(grid, scale_factor=scale, mode="bicubic", antialias=False)
        assert grid.shape[-2:] == (grid_h, grid_w)
        return in0 + torch.cat([table[:prefix], grid[0].flatten(1).T])

    return ref


@pytest.mark.parametrize(
    "side, grid_h, grid_w, prefix",
    [
        pytest.param(6, 5, 4, 1, id="shrink"),  # as 37 -> 36 at 504 x 504, not square
        pytest.param(4, 6, 7, 1, id="grow"),
        pytest.param(5, 5, 5, 1, id="same"),  # the table as it is
        pytest.param(3, 4, 2, 0, id="no_prefix"),
    ],
)
def test_interp_pos_embed(side, grid_h, grid_w, prefix):
    T = prefix + grid_h * grid_w
    check_node(
        lambda: da3.InterpPosEmbedNode(grid_width=grid_w, prefix_tokens=prefix),
        {"in0": (2, T, 72)},  # more elements than one workgroup takes
        _ref(grid_h, grid_w, prefix),
        params={"table": (prefix + side * side, 72)},
        alt_inputs={"in0": (3, 2, T, 72)},  # a batch axis ahead of the views
    )
