import pytest
import torch
from node_check import TRANS, check_node

import pyvai
from pyvai._pyvai import model_nodes

da3 = model_nodes.da3


def _positions(width, height, prefix, shared):
    """A view's (row, column) per token, as the original's _prepare_rope: prefix tokens
    at (0, 0), then the grid from (1, 1) behind a prefix, or all of it there when shared."""
    rows, cols = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    grid = torch.stack([rows.flatten(), cols.flatten()], dim=-1).double()
    first = 1.0 if prefix else 0.0
    grid = torch.full_like(grid, first) if shared else grid + first
    return torch.cat([torch.zeros(prefix, 2, dtype=torch.float64), grid])


def _ref(base, width, height, prefix, shared, token_major):
    """RotaryPositionEmbedding2D on in0 [..., H, T, Dh] ([..., T, H, Dh] token-major), its T
    tokens views one after another."""

    def ref(in0):
        x = in0.transpose(-3, -2) if token_major else in0
        tokens, head_dim = x.shape[-2:]
        view = _positions(width, height, prefix, shared)
        pos = view.repeat(tokens // view.shape[0], 1)
        dim = head_dim // 2
        inv_freq = 1.0 / base ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim)

        def turn(x, p):
            angles = p[:, None] * inv_freq
            angles = torch.cat([angles, angles], dim=-1)
            x1, x2 = x[..., : dim // 2], x[..., dim // 2 :]
            return x * angles.cos() + torch.cat([-x2, x1], dim=-1) * angles.sin()

        vertical, horizontal = x.chunk(2, dim=-1)
        out = torch.cat([turn(vertical, pos[:, 0]), turn(horizontal, pos[:, 1])], dim=-1)
        return out.transpose(-3, -2) if token_major else out

    return ref


def _make(head_dim, width, height, prefix, shared, token_major):
    node = da3.Rope2DNode(
        head_dim=head_dim,
        rope=pyvai.RopeConfig(pos_type=pyvai.RopePosType.GRID2D, base=100.0),
        prefix_tokens=prefix,
        shared_grid_pos=shared,
        token_major=token_major,
    )
    node.set_grid_width(width)
    node.set_grid_height(height)
    return node


@pytest.mark.parametrize(
    "views, prefix, shared",
    [
        pytest.param(1, 1, False, id="one_view"),  # a local block: the camera token, then the grid
        pytest.param(3, 1, False, id="views"),  # views one after another, each behind its token
        pytest.param(3, 1, True, id="shared"),  # a global block: every patch at (1, 1)
        pytest.param(2, 0, False, id="no_prefix"),
    ],
)
@pytest.mark.parametrize("head_dim", [16, 64])
@pytest.mark.parametrize("token_major", [False, True], ids=["head_major", "token_major"])
def test_rope_2d(views, prefix, shared, head_dim, token_major):
    width, height = 4, 3
    T = views * (prefix + width * height)
    shape = (T, 2, head_dim) if token_major else (2, T, head_dim)
    check_node(
        lambda: _make(head_dim, width, height, prefix, shared, token_major),
        {"in0": shape},
        _ref(100.0, width, height, prefix, shared, token_major),
        tol=TRANS,
        # the axes ahead of the heads (the tokens) are more sequences
        alt_inputs={"in0": (3, *shape)},
    )
