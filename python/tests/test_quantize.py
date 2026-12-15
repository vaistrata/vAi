"""Quantized weights from Python: the Q8 / Q4 tensor, loading one from a weight file,
the dtype arguments that refuse it, a table lookup, and a model whose weights a
quantized dtype cannot hold. Linear over a quantized weight is in nodes/test_linear.py."""

import json
import struct

import numpy as np
import pytest
from node_check import quantized

import pyvai
from pyvai import nodes
from pyvai.models import Llama3Config, Llama3Model


def _write_safetensors(path, tensors):
    """A minimal safetensors file of float32 tensors."""
    metadata, blobs, offset = {}, [], 0
    for name, array in tensors.items():
        metadata[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + array.nbytes],
        }
        blobs.append(array.tobytes())
        offset += array.nbytes
    header = json.dumps(metadata).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for blob in blobs:
            f.write(blob)


@pytest.mark.parametrize(
    "dtype, block_bytes", [(pyvai.Dtype.Q8, 34), (pyvai.Dtype.Q4, 18)], ids=["q8", "q4"]
)
def test_quantized_tensor(rng, dtype, block_bytes):
    """A Q8 / Q4 tensor is [N, K] quants with a 2-byte scale per 32 elements; it takes
    floats in, reshapes on whole blocks and refuses what reads or reorders its elements."""
    values = rng.standard_normal((4, 64)).astype(np.float32)
    t = pyvai.Tensor.from_numpy(values, dtype=dtype)
    assert t.dtype is dtype and t.shape == (4, 64)
    assert t.num_bytes == values.size // 32 * block_bytes
    assert t.set(values.astype(np.float64)) is t

    for refused in (t.to_numpy, lambda: np.asarray(t), t.to_u32):
        with pytest.raises(ValueError):
            refused()
    with pytest.raises(ValueError, match="permute"):
        t.permute(1, 0)

    # A reshape keeps [N, K] with K whole blocks.
    view = t.reshape([8, 32])
    assert view.dtype is dtype and view.shape == (8, 32) and view.num_bytes == t.num_bytes
    for shape in ([16, 16], [2, 2, 64], [256]):
        with pytest.raises(ValueError, match="multiple of 32"):
            t.reshape(shape)

    # [N, K] with K whole blocks, and finite values.
    for shape in ((64,), (4, 60), (2, 2, 32)):
        with pytest.raises(ValueError, match="multiple of 32"):
            pyvai.Tensor(list(shape), dtype)
        with pytest.raises(ValueError, match="multiple of 32"):
            pyvai.Tensor.from_numpy(np.zeros(shape, dtype=np.float32), dtype=dtype)
    with pytest.raises(ValueError, match="NaN"):
        pyvai.Tensor.from_numpy(np.full((1, 32), np.nan, dtype=np.float32), dtype=dtype)


def test_quantized_dtype_is_for_weights(rng):
    """Every dtype argument that is not a weight's refuses Q8 / Q4."""
    q8 = pyvai.Dtype.Q8
    with pytest.raises(ValueError, match="w_default_dtype"):
        pyvai.NeuralNet(w_default_dtype=q8)
    with pytest.raises(ValueError, match="o_default_dtype"):
        pyvai.NeuralNet(o_default_dtype=q8)

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__()
            with pytest.raises(ValueError, match="o_dtype"):
                nodes.TypeCastNode(o_dtype=q8)
            with pytest.raises(ValueError, match="kv_cache_dtype"):
                nodes.CacheManagerNode(
                    head_dim=4, num_kv_heads=1, kv_cache_size=8, kv_cache_dtype=q8
                )
            with pytest.raises(ValueError, match="dtype"):
                self.output("out0", q8)
            self.input("in0") - nodes.IdentityNode() - self.output("out0")

    weight = pyvai.Tensor.from_numpy(rng.standard_normal((2, 32)).astype(np.float32), dtype=q8)
    with pytest.raises(ValueError, match="in0"):
        Net()(in0=weight)


def test_weights_quantized_load(tmp_path, rng):
    """Weights.get() quantizes a [N, K] tensor as it reads it."""
    w = rng.standard_normal((3, 64)).astype(np.float32)
    path = tmp_path / "w.safetensors"
    _write_safetensors(str(path), {"w": w, "narrow": w[:, :40], "vector": w[0]})

    weights = pyvai.Weights(path)
    for dtype, block_bytes in ((pyvai.Dtype.Q8, 34), (pyvai.Dtype.Q4, 18)):
        t = weights.get("w", dtype=dtype)
        assert t.dtype is dtype and t.shape == (3, 64) and t.num_bytes == 6 * block_bytes
        for key in ("narrow", "vector"):
            with pytest.raises(ValueError, match="multiple of 32"):
                weights.get(key, dtype=dtype)


@pytest.mark.parametrize("dtype", [pyvai.Dtype.Q8, pyvai.Dtype.Q4], ids=["q8", "q4"])
def test_quantized_table_lookup(rng, dtype):
    """TokenEmbeddingNode gathers the rows of a quantized table: each quant times its
    block's scale. A table reshaped from [2V, D / 2] holds the same blocks."""
    vocab, dim = 50, 64
    table = quantized((vocab, dim), dtype)(rng).astype(np.float32)

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(o_default_dtype=pyvai.Dtype.F32)
            self.embed = nodes.TokenEmbeddingNode(vocab_size=vocab, embed_dim=dim)
            self.input("ids") - self.embed - self.output("out0")

    halves = pyvai.Tensor.from_numpy(table.reshape(2 * vocab, dim // 2), dtype=dtype)
    ids = rng.integers(0, vocab, (2, 7)).astype(np.uint32)
    for weight in (pyvai.Tensor.from_numpy(table, dtype=dtype), halves.reshape([vocab, dim])):
        net = Net()
        net.embed["weight"] = weight
        got = net(ids=pyvai.Tensor.from_u32(ids)).to_numpy()
        np.testing.assert_allclose(got, table[ids], rtol=1e-6, atol=0)


def test_unquantizable_weights_load_as_f16(tmp_path, rng):
    """A Llama 3 whose widths are off the blocks of 32: a quantized dtype holds none of
    its weights, so with lang_linear_quant_type set each loads as F16 and the model
    is the F16 model."""
    cfg = Llama3Config.preset("3.2-1B")
    cfg.vocab_size = 96
    trf = cfg.trf
    trf.embed_dim, trf.ffn_hidden_dim, trf.n_blocks = 48, 80, 2
    trf.head_dim, trf.num_q_heads, trf.num_kv_heads = 16, 3, 1
    cfg.trf = trf
    d, f, q, kv = 48, 80, 3 * 16, 1 * 16

    def w(*shape):
        return (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)

    tensors = {"model.embed_tokens.weight": w(96, d), "model.norm.weight": np.ones(d, np.float32)}
    for i in range(2):
        p = f"model.layers.{i}."
        tensors[p + "input_layernorm.weight"] = np.ones(d, np.float32)
        tensors[p + "post_attention_layernorm.weight"] = np.ones(d, np.float32)
        tensors[p + "self_attn.q_proj.weight"] = w(q, d)
        tensors[p + "self_attn.k_proj.weight"] = w(kv, d)
        tensors[p + "self_attn.v_proj.weight"] = w(kv, d)
        tensors[p + "self_attn.o_proj.weight"] = w(d, q)
        tensors[p + "mlp.gate_proj.weight"] = w(f, d)
        tensors[p + "mlp.up_proj.weight"] = w(f, d)
        tensors[p + "mlp.down_proj.weight"] = w(d, f)
    _write_safetensors(str(tmp_path / "model.safetensors"), tensors)

    def tokens(quant_type):
        model = Llama3Model(cfg, max_runtime_context=32, lang_linear_quant_type=quant_type)
        model.load_weights(str(tmp_path))
        token = model.prefill(pyvai.Tensor.from_u32([1, 5, 9, 2, 7]))
        ids = [int(token.to_u32()[0])]
        for _ in range(6):
            token = model.decode(token)
            ids.append(int(token.to_u32()[0]))
        return ids

    f16 = tokens(None)
    assert tokens(pyvai.Dtype.Q8) == f16
    assert tokens(pyvai.Dtype.Q4) == f16
