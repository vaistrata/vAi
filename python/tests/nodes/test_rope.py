import pytest
import pyvai
import torch
from node_check import TRANS, check_node
from pyvai import nodes


def _rotate(in0, angles):
    """in0 [..., T, Dh] turned by angles [T, Dh / 2]: pair d is elements d and d + Dh / 2."""
    half = in0.shape[-1] // 2
    x1, x2 = in0[..., :half], in0[..., half:]
    cos, sin = angles.cos(), angles.sin()
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _freqs(base, count):
    return base ** (-torch.arange(count, dtype=torch.float64) / count)


def _sequential(base, start):
    def ref(in0):
        tokens, head_dim = in0.shape[-2:]
        position = start + torch.arange(tokens, dtype=torch.float64)
        return _rotate(in0, position[:, None] * _freqs(base, head_dim // 2))

    return ref


def _grid(base, rows_cols):
    """Half the pairs turn by the row and half by the column of rows_cols(tokens)."""

    def ref(in0):
        tokens, head_dim = in0.shape[-2:]
        row, col = rows_cols(tokens)
        freqs = _freqs(base, head_dim // 4)
        return _rotate(in0, torch.cat([row[:, None] * freqs, col[:, None] * freqs], dim=-1))

    return ref


def _raster(width, tile=1):
    """A grid `width` wide, its tokens in tile x tile tiles."""

    def rows_cols(tokens):
        token = torch.arange(tokens)
        block, in_block = token // (tile * tile), token % (tile * tile)
        row = (block // (width // tile)) * tile + in_block // tile
        col = (block % (width // tile)) * tile + in_block % tile
        return row.double(), col.double()

    return rows_cols


def _prefixed(prefix, width):
    """`prefix` tokens at (0, 0), then a grid `width` wide from (1, 1)."""

    def rows_cols(tokens):
        row, col = _raster(width)(tokens - prefix)
        ahead = torch.zeros(prefix, dtype=torch.float64)
        return torch.cat([ahead, row + 1]), torch.cat([ahead, col + 1])

    return rows_cols


def _shared(prefix):
    """`prefix` tokens at (0, 0), then every grid token at (1, 1)."""

    def rows_cols(tokens):
        position = (torch.arange(tokens) >= prefix).double()
        return position, position

    return rows_cols


def _repeated(each, rows_cols):
    """Grids one after another, `each` tokens a grid and its prefix, laid out by rows_cols."""

    def repeat(tokens):
        row, col = rows_cols(each)
        return row.repeat(tokens // each), col.repeat(tokens // each)

    return repeat


def _node(head_dim, rope, start=None, grid_width=None, grid_height=None):
    def make():
        node = nodes.RopeNode(head_dim=head_dim, rope=rope)
        if start is not None:
            # SEQUENTIAL reads a cache manager's start, its end_pos until it runs.
            cache = nodes.CacheManagerNode(head_dim=head_dim, num_kv_heads=1, kv_cache_size=1)
            cache.end_pos = start
            node.set_start_pos(cache)
        if grid_width is not None:
            node.set_grid_width(grid_width)
        if grid_height is not None:
            node.set_grid_height(grid_height)
        return node

    return make


def _grid_rope(base=10000.0, tile=1, prefix=0, shared=False):
    return pyvai.RopeConfig(
        pos_type=pyvai.RopePosType.GRID2D,
        base=base,
        tile_size=tile,
        prefix_tokens=prefix,
        shared_grid_pos=shared,
    )


@pytest.mark.parametrize("start", [0, 7])
def test_rope_sequential(start):
    check_node(
        _node(8, pyvai.RopeConfig(base=10000.0), start=start),
        {"in0": (2, 5, 8)},
        _sequential(10000.0, start),
        tol=TRANS,
        alt_inputs={"in0": (3, 2, 9, 8)},  # the axes ahead of the heads fold into them
    )


def test_rope_grid2d_raster():
    check_node(
        _node(8, _grid_rope(), grid_width=4),
        {"in0": (2, 12, 8)},
        _grid(10000.0, _raster(4)),
        tol=TRANS,
        alt_inputs={"in0": (3, 2, 20, 8)},  # five rows of the same width
    )


def test_rope_grid2d_tiles():
    """Tokens in 2 x 2 tiles, the order a patch merger leaves them in."""
    check_node(
        _node(16, _grid_rope(tile=2), grid_width=6),
        {"in0": (2, 24, 16)},
        _grid(10000.0, _raster(6, tile=2)),
        tol=TRANS,
    )


@pytest.mark.parametrize("prefix", [1, 5])
def test_rope_grid2d_prefix(prefix):
    """A class token, or a camera token and registers, ahead of a 3 x 4 grid."""
    check_node(
        _node(8, _grid_rope(base=100.0, prefix=prefix), grid_width=4),
        {"in0": (2, prefix + 12, 8)},
        _grid(100.0, _prefixed(prefix, 4)),
        tol=TRANS,
        alt_inputs={"in0": (3, 2, prefix + 20, 8)},
    )


@pytest.mark.parametrize("grids", [1, 3])
def test_rope_grid2d_shared_pos(grids):
    """A prefix token and a 2 x 3 grid at one position, alone or grid after grid."""
    rope = _grid_rope(base=100.0, prefix=1, shared=True)
    check_node(
        _node(16, rope, grid_width=3, grid_height=2 if grids > 1 else None),
        {"in0": (1, 3, grids * 7, 16)},
        _grid(100.0, _repeated(7, _shared(1))),
        tol=TRANS,
    )


@pytest.mark.parametrize("prefix", [0, 5])
def test_rope_grid2d_repeated(prefix):
    """Three 3 x 4 grids in a row, each behind `prefix` tokens."""
    each = prefix + 12
    one = _prefixed(prefix, 4) if prefix else _raster(4)
    check_node(
        _node(8, _grid_rope(base=100.0, prefix=prefix), grid_width=4, grid_height=3),
        {"in0": (2, 3 * each, 8)},
        _grid(100.0, _repeated(each, one)),
        tol=TRANS,
        alt_inputs={"in0": (3, 2, 2 * each, 8)},
    )
