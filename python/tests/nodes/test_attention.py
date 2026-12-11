"""AttentionNode: a query row's softmax reference that jumps far between key tiles.

Flash attention sweeps the keys a tile at a time and keeps each row's O relative
to a reference, the row's largest logit so far. One key far above every earlier
one moves the reference so far (past 126 in log2 units) that the correction
exp2(old - new) underflows to 0, and the O the row held must go. NVIDIA's
coopmat kernel keeps O in its accumulators across tiles (persistentOAcc) and
once took that 0 for a row's first tile, keeping the stale O.

Every query lies along the first axis, and so does one key: its scaled logit is
about `logit` in every row, far above the small logits of the keys before it.
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from node_check import FP16, check_node

from pyvai import nodes


def _ref(causal):
    def ref(Q, K, V):
        """Token-major [B, T, H, Dh]; queries align with the keys at their ends."""
        q, k, v = (x.transpose(1, 2) for x in (Q, K, V))
        tq, tk = q.shape[2], k.shape[2]
        mask = torch.ones(tq, tk, dtype=torch.bool).tril(tk - tq) if causal else None
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)

    return ref


def _check(logit, tq, tk, heads, dh, key, causal=False):
    def queries(rng):
        q = rng.standard_normal((1, tq, heads, dh)) * 0.1
        q[..., 0] += 8.0
        return q

    def keys(rng):
        k = rng.standard_normal((1, tk, heads, dh)) * 0.1
        k[:, key] = 0.0
        k[:, key, :, 0] = logit * np.sqrt(dh) / 8.0
        return k

    check_node(
        lambda: nodes.AttentionNode(
            num_q_heads=heads, head_dim=dh, kv_head_first=False, causal=causal
        ),
        {
            "Q": queries,
            "K": keys,
            "V": lambda rng: rng.standard_normal((1, tk, heads, dh)) * 0.1,
        },
        _ref(causal),
        tol=FP16,
    )


# 40: the reference moves and O is rescaled as usual; 90 and 200 underflow the correction.
@pytest.mark.parametrize("logit", [40.0, 90.0, 200.0])
def test_attention_reference_jump(logit):
    _check(logit, tq=1037, tk=1037, heads=24, dh=64, key=500)


# The same jump through the other sweeps: KV parts of a wider head, causal rows,
# and split-K, whose split takes the jump past its first tile.
@pytest.mark.parametrize(
    "tq, tk, dh, key, causal",
    [
        (1037, 1037, 256, 500, False),
        (1037, 1037, 64, 500, True),
        (16, 4096, 64, 1500, False),
    ],
    ids=["dh256", "causal", "split_k"],
)
def test_attention_reference_jump_sweeps(tq, tk, dh, key, causal):
    _check(200.0, tq=tq, tk=tk, heads=4, dh=dh, key=key, causal=causal)
