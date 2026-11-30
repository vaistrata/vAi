"""CacheManagerNode: K / V written at the count, K turned by RoPE, the count advanced.

A cache is state across forwards, so these run a net by hand instead of check_node().
The whole cache leaves through a PermuteNode copy, as the cache buffer itself is a
parameter the host does not read back.
"""

import numpy as np
from node_check import TRANS

import pyvai
from pyvai import nodes

HKV, DH, ROWS = 2, 8, 16


class _Net(pyvai.NeuralNet):
    def __init__(self, **cache_args):
        super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
        self.cache = nodes.CacheManagerNode(
            head_dim=DH,
            num_kv_heads=HKV,
            kv_cache_size=ROWS,
            kv_cache_dtype=pyvai.Dtype.F32,
            **cache_args,
        )
        self.input("q") - "Q" / self.cache / "outQ" - self.output("q")
        (
            self.input("k")
            - "K" / self.cache / "Kc"
            - nodes.PermuteNode(perms=[1, 0, 2])
            - self.output("kc")
        )
        (
            self.input("v")
            - "V" / self.cache / "Vc"
            - nodes.PermuteNode(perms=[1, 0, 2])
            - self.output("vc")
        )


def _tensor(array):
    return pyvai.Tensor.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def _forward(net, q, k, v):
    out = net(q=_tensor(q), k=_tensor(k), v=_tensor(v))
    return {name: t.to_numpy() for name, t in out.items()}


def _rope(k, start, base=10000.0):
    """Half-split RoPE of k [Hkv, T, Dh] at positions start, start + 1, ..."""
    half = DH // 2
    freq = base ** (-np.arange(half) / half)
    angle = (start + np.arange(k.shape[1]))[:, None] * freq[None, :]
    cos, sin = np.cos(angle), np.sin(angle)
    x1, x2 = k[..., :half], k[..., half:]
    return np.concatenate([cos * x1 - sin * x2, sin * x1 + cos * x2], axis=-1)


def test_cache_manager_appends_and_advances():
    rng = np.random.default_rng(0)
    net = _Net()
    q = rng.standard_normal((4, 3, DH))
    k1, v1 = rng.standard_normal((HKV, 3, DH)), rng.standard_normal((HKV, 3, DH))
    k2, v2 = rng.standard_normal((HKV, 2, DH)), rng.standard_normal((HKV, 2, DH))

    first = _forward(net, q, k1, v1)
    np.testing.assert_array_equal(first["q"], q.astype(np.float32))
    assert net.cache.count == 3

    out = _forward(net, q, k2, v2)
    assert net.cache.count == 5
    kc, vc = out["kc"].transpose(1, 0, 2), out["vc"].transpose(1, 0, 2)
    np.testing.assert_array_equal(kc[:, :3], k1.astype(np.float32))
    np.testing.assert_array_equal(kc[:, 3:5], k2.astype(np.float32))
    np.testing.assert_array_equal(vc[:, :3], v1.astype(np.float32))
    np.testing.assert_array_equal(vc[:, 3:5], v2.astype(np.float32))
    # V past the keys is zeroed up to the next 64 rows.
    np.testing.assert_array_equal(vc[:, 5:], 0.0)


def test_cache_manager_rope():
    rng = np.random.default_rng(1)
    net = _Net(rope=pyvai.RopeConfig(base=10000.0))
    q = rng.standard_normal((4, 3, DH))
    k1, v1 = rng.standard_normal((HKV, 3, DH)), rng.standard_normal((HKV, 3, DH))
    k2, v2 = rng.standard_normal((HKV, 2, DH)), rng.standard_normal((HKV, 2, DH))

    _forward(net, q, k1, v1)
    out = _forward(net, q, k2, v2)
    kc = out["kc"].transpose(1, 0, 2)
    # sin / cos in fp32: the TRANS tier.
    np.testing.assert_allclose(kc[:, :3], _rope(k1, 0), rtol=TRANS[0], atol=TRANS[1])
    np.testing.assert_allclose(kc[:, 3:5], _rope(k2, 3), rtol=TRANS[0], atol=TRANS[1])


def test_cache_manager_base_counter():
    """A borrowed base: written at the other cache's count, which stays."""
    rng = np.random.default_rng(2)
    prefix = _Net()
    q = rng.standard_normal((4, 3, DH))
    _forward(prefix, q, rng.standard_normal((HKV, 3, DH)), rng.standard_normal((HKV, 3, DH)))
    assert prefix.cache.count == 3

    expert = _Net()
    expert.cache.set_base_counter(prefix.cache)
    k, v = rng.standard_normal((HKV, 2, DH)), rng.standard_normal((HKV, 2, DH))
    for _ in range(2):  # every step at the same rows
        out = _forward(expert, q, k, v)
        assert expert.cache.count == 5 and prefix.cache.count == 3
    np.testing.assert_array_equal(out["kc"].transpose(1, 0, 2)[:, 3:5], k.astype(np.float32))
