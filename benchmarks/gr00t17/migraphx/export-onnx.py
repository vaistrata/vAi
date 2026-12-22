#!/usr/bin/env python3
"""Export GR00T N1.7 XDOF prefill and one reusable denoising step for MIGraphX.

Writes the FP16 bundle the bench reads next to reference.py's files, in
data/benchmarks/gr00t17/3B: prefill.fp16.onnx and step.fp16.onnx, each with its
.weights.bin and the .weights.txt index of the rows in it.

The graphs are built for the prompt scripts/reference.py writes: run it first.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from safetensors import safe_open

DATA = Path(__file__).resolve().parents[3] / "data"
CHECKPOINT = DATA / "ckpts/gr00t17/nvidia/3B"
INPUT = DATA / "benchmarks/gr00t17" / CHECKPOINT.name
GRAPHS = ("prefill", "step")
BUNDLE = [
    f"{name}.fp16{kind}" for kind in (".weights.bin", ".weights.txt", ".onnx") for name in GRAPHS
]
IMAGE_TOKEN = 151655
FP16 = TensorProto.FLOAT16
FP32 = TensorProto.FLOAT


class Graph:
    def __init__(self, name, checkpoint, ids, binary, index):
        self.embodiment = 27
        self.frames, self.grid_w = 6, 22
        self.name = name
        self.checkpoint = checkpoint
        self.ids = ids
        self.image_rows = np.flatnonzero(ids == IMAGE_TOKEN)
        self.text_rows = np.flatnonzero(ids != IMAGE_TOKEN)
        self.binary = binary
        self.index = index
        self.inputs = []
        self.nodes = []
        self.constants = []

    def read(self, key, embodiment=None):
        shard = self.checkpoint[key]
        if embodiment is None:
            tensor = shard.get_tensor(key)
        else:
            tensor = shard.get_slice(key)[embodiment]
        return tensor.float().numpy()

    def input(self, name, shape, dtype=FP16):
        self.inputs.append(helper.make_tensor_value_info(name, dtype, list(shape)))
        return name

    def constant(self, value, dtype=np.float16):
        name = f"c{len(self.constants)}"
        self.constants.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name))
        return name

    def weight(self, matrix):
        name = f"{self.name}w{len(self.inputs)}"
        packed = np.ascontiguousarray(matrix, dtype="<f2")
        if not np.isfinite(packed).all():
            raise ValueError(f"non-finite FP16 weight in {name}")
        print(name, *packed.shape, file=self.index)
        packed.tofile(self.binary)
        return self.input(name, packed.shape)

    def op(self, kind, *inputs, **attrs):
        name = f"a{len(self.nodes)}"
        self.nodes.append(helper.make_node(kind, list(inputs), [name], **attrs))
        return name

    def save(self, outputs, path):
        specs = [helper.make_tensor_value_info(k, d, s) for k, d, s in outputs]
        graph = helper.make_graph(self.nodes, self.name, self.inputs, specs, self.constants)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, path)

    def reshape(self, x, *shape):
        return self.op("Reshape", x, self.constant(shape, "i8"))

    def permute(self, x, *axes):
        return self.op("Transpose", x, perm=axes)

    def slice(self, x, start, end, axis=-1):
        return self.op(
            "Slice",
            x,
            self.constant([start], "i8"),
            self.constant([end], "i8"),
            self.constant([axis], "i8"),
        )

    def concat(self, *xs, axis=-1):
        return self.op("Concat", *xs, axis=axis)

    def gather(self, x, indices, axis=0):
        return self.op("Gather", x, self.constant(indices, "i4"), axis=axis)

    def cast(self, x, dtype=FP32):
        return self.op("Cast", x, to=dtype)

    def add(self, x, y):
        return self.op("Add", x, y)

    def mul(self, x, y):
        return self.op("Mul", x, y)

    def matmul(self, x, y):
        return self.op("MatMul", x, y)

    def silu(self, x):
        return self.mul(x, self.op("Sigmoid", x))

    def gelu(self, x, exact=False):
        if exact:
            value = self.op("Erf", self.mul(x, self.constant(2**-0.5)))
        else:
            scale = self.add(self.constant(1.0), self.mul(self.mul(x, x), self.constant(0.044715)))
            value = self.op("Tanh", self.mul(self.mul(x, self.constant(0.79788456)), scale))
        return self.mul(self.mul(x, self.constant(0.5)), self.add(self.constant(1.0), value))

    def linear(self, x, key):
        keys = [key] if isinstance(key, str) else key
        parts = [self.read(k + ".weight") for k in keys]
        weight = parts[0] if len(parts) == 1 else np.concatenate(parts)
        y = self.matmul(x, self.weight(weight.T))
        if keys[0] + ".bias" in self.checkpoint:
            y = self.add(y, self.constant(np.concatenate([self.read(k + ".bias") for k in keys])))
        return y

    def embodiment_linear(self, x, key):
        prefix = "action_head." + key
        w = self.weight(self.read(prefix + ".W", self.embodiment))
        return self.add(self.matmul(x, w), self.constant(self.read(prefix + ".b", self.embodiment)))

    def layer_norm(self, x, key=None, eps=1e-5):
        scale, bias = (
            (self.read(key + ".weight"), self.read(key + ".bias"))
            if key
            else (np.ones(1536), np.zeros(1536))
        )
        return self.cast(
            self.op(
                "LayerNormalization",
                self.cast(x),
                self.constant(scale, "f4"),
                self.constant(bias, "f4"),
                axis=-1,
                epsilon=eps,
            ),
            FP16,
        )

    def rms_norm(self, x, key):
        x = self.cast(x)
        variance = self.op("ReduceMean", self.mul(x, x), axes=[-1], keepdims=1)
        den = self.op("Sqrt", self.add(variance, self.constant(1e-6, "f4")))
        return self.cast(
            self.mul(self.op("Div", x, den), self.constant(self.read(key + ".weight"), "f4")), FP16
        )

    def rotary(self, x, theta):
        d = theta.shape[-1]
        u, v = self.slice(x, 0, d), self.slice(x, d, d * 2)
        cos = self.constant(np.tile(np.cos(theta), 2))
        sin = self.constant(np.tile(np.sin(theta), 2))
        return self.add(self.mul(x, cos), self.mul(self.concat(self.op("Neg", v), u), sin))

    def attention(self, q, k, v, rows, heads, width, batch=1, causal=False):
        def head(a):
            return self.permute(self.reshape(a, batch, -1, heads, width), 0, 2, 1, 3)

        scores = self.matmul(
            self.mul(head(q), self.constant(width**-0.5)), self.permute(head(k), 0, 1, 3, 2)
        )
        if causal:
            scores = self.add(scores, self.constant(np.triu(np.full((rows, rows), -30000.0), 1)))
        probs = self.cast(self.op("Softmax", self.cast(scores), axis=-1), FP16)
        return self.reshape(
            self.permute(self.matmul(probs, head(v)), 0, 2, 1, 3), batch * rows, heads * width
        )

    def split_qkv(self, qkv, d):
        return [self.slice(qkv, j * d, (j + 1) * d) for j in range(3)]

    def vision(self, images):
        prefix = "backbone.model.model.visual."
        n, w = self.frames, self.grid_w
        rows = 16 * w
        patches_total = n * rows
        tokens = patches_total // 4
        pixels = self.reshape(images, n, 3, 8, 2, 16, w // 2, 2, 16)
        patches = self.reshape(self.permute(pixels, 0, 2, 5, 3, 6, 1, 4, 7), patches_total, 768)
        kernel = self.read(prefix + "patch_embed.proj.weight").sum(2).reshape(1024, 768)
        x = self.add(
            self.matmul(self.cast(patches, FP16), self.weight(kernel.T)),
            self.constant(self.read(prefix + "patch_embed.proj.bias")),
        )
        row, col = (
            np.indices((16, w))
            .reshape(2, 8, 2, w // 2, 2)
            .transpose(0, 1, 3, 2, 4)
            .reshape(2, rows)
        )
        table = self.read(prefix + "pos_embed.weight").reshape(48, 48, 1024)

        def taps(index, size):
            u = index * 47 / (size - 1)
            return [(u.astype(int), 1 - u % 1), (np.ceil(u).astype(int), u % 1)]

        pos = sum(table[i, j] * (a * b)[:, None] for i, a in taps(row, 16) for j, b in taps(col, w))
        x = self.add(x, self.constant(np.tile(pos, (n, 1))))
        theta = np.stack([row, col], 1)[:, :, None] * 10000.0 ** (-np.arange(16) / 16)
        theta = np.tile(theta.reshape(rows, 1, 32), (n, 1, 1))

        def rotate(z):
            return self.rotary(self.reshape(z, patches_total, 16, 64), theta)

        def merge(z, key, deep):
            if deep:
                z = self.layer_norm(self.reshape(z, tokens, 4096), key + "norm", 1e-6)
            else:
                z = self.reshape(self.layer_norm(z, key + "norm", 1e-6), tokens, 4096)
            return self.linear(
                self.gelu(self.linear(z, key + "linear_fc1"), exact=True), key + "linear_fc2"
            )

        deep = []
        for i in range(24):
            key = prefix + f"blocks.{i}."
            qkv = self.linear(self.layer_norm(x, key + "norm1", 1e-6), key + "attn.qkv")
            q, k, v = self.split_qkv(qkv, 1024)
            att = self.attention(rotate(q), rotate(k), v, rows, 16, 64, batch=n)
            x = self.add(x, self.linear(att, key + "attn.proj"))
            y = self.linear(self.layer_norm(x, key + "norm2", 1e-6), key + "mlp.linear_fc1")
            x = self.add(x, self.linear(self.gelu(y), key + "mlp.linear_fc2"))
            if i in (5, 11, 17):
                deep.append(merge(x, prefix + f"deepstack_merger_list.{len(deep)}.", True))
        return merge(x, prefix + "merger.", False), deep

    def language_angles(self):
        positions = []
        t = 0
        while len(positions) < len(self.ids):
            if self.ids[len(positions)] == IMAGE_TOKEN:
                width = self.grid_w // 2
                positions.extend((t, t + j // width, t + j % width) for j in range(8 * width))
                t += max(8, width)
            else:
                positions.append((t, t, t))
                t += 1
        pairs = np.arange(64)
        axes = np.where(pairs < 60, pairs % 3, 0)
        return (np.asarray(positions)[:, axes] * 5000000.0 ** (-pairs / 64))[:, None, :]

    def language(self, tokens, image_features, deep):
        prefix = "backbone.model.model.language_model."
        count = len(self.ids)
        embedding = self.weight(self.read(prefix + "embed_tokens.weight"))
        x = self.op("Gather", embedding, tokens, axis=0)
        order = np.argsort(np.r_[self.image_rows, self.text_rows])

        def merge(images, text):
            return self.gather(self.concat(images, text, axis=0), order)

        def repeat_heads(z):
            return self.gather(z, np.repeat(np.arange(8), 2), 1)

        x = merge(image_features, self.gather(x, self.text_rows))
        theta = self.language_angles()
        for i in range(16):
            key = prefix + f"layers.{i}."
            att = key + "self_attn."
            y = self.rms_norm(x, key + "input_layernorm")
            qkv = self.linear(y, [att + c + "_proj" for c in "qkv"])
            q = self.rotary(
                self.rms_norm(
                    self.reshape(self.slice(qkv, 0, 2048), count, 16, 128), att + "q_norm"
                ),
                theta,
            )
            k = self.rotary(
                self.rms_norm(
                    self.reshape(self.slice(qkv, 2048, 3072), count, 8, 128), att + "k_norm"
                ),
                theta,
            )
            v = self.reshape(self.slice(qkv, 3072, 4096), count, 8, 128)
            context = self.attention(
                q, repeat_heads(k), repeat_heads(v), count, 16, 128, causal=True
            )
            x = self.add(x, self.linear(context, att + "o_proj"))
            y = self.rms_norm(x, key + "post_attention_layernorm")
            gate_up = self.linear(y, [key + "mlp.gate_proj", key + "mlp.up_proj"])
            y = self.mul(self.silu(self.slice(gate_up, 0, 6144)), self.slice(gate_up, 6144, 12288))
            x = self.add(x, self.linear(y, key + "mlp.down_proj"))
            if i < len(deep):
                x = self.add(
                    x, merge(deep[i], self.constant(np.zeros((len(self.text_rows), 2048))))
                )
        x = self.layer_norm(x, "action_head.vlln")
        for i in range(4):
            key = f"action_head.vl_self_attention.transformer_blocks.{i}."
            qkv = self.linear(
                self.layer_norm(x, key + "norm1"), [key + "attn1.to_" + c for c in "qkv"]
            )
            context = self.attention(*self.split_qkv(qkv, 2048), count, 32, 64)
            x = self.add(x, self.linear(context, key + "attn1.to_out.0"))
            y = self.linear(self.layer_norm(x, key + "norm3"), key + "ff.net.0.proj")
            x = self.add(x, self.linear(self.gelu(y), key + "ff.net.2"))
        return x

    def prefill(self):
        images = self.input("images", [self.frames, 3, 256, 16 * self.grid_w], FP32)
        tokens = self.input("tokens", [len(self.ids)], TensorProto.INT32)
        state = self.input("state", [1, 132], FP32)
        context = self.language(tokens, *self.vision(images))
        outputs = []
        for j, indices in enumerate([self.text_rows, self.image_rows]):
            rows = self.gather(context, indices)
            keys = [
                f"action_head.model.transformer_blocks.{i}.attn1.to_{c}"
                for i in range(2 * j, 32, 4)
                for c in "kv"
            ]
            outputs.append((self.linear(rows, keys), FP16, [len(indices), 24576]))
        features = self.embodiment_linear(self.cast(state, FP16), "state_encoder.layer1")
        features = self.embodiment_linear(self.op("Relu", features), "state_encoder.layer2")
        return outputs + [(features, FP16, [1, 1536])]

    def step(self):
        x = self.input("noise", [40, 132], FP32)
        caches = [
            self.input("text", [len(self.text_rows), 24576]),
            self.input("image", [len(self.image_rows), 24576]),
        ]
        state = self.input("encoded", [1, 1536])
        step = self.input("t", [1], TensorProto.INT32)
        times = np.arange(4)[:, None] * 250.0
        omega = times * 10000.0 ** (-np.arange(128) / 127)
        condition = np.c_[np.cos(omega), np.sin(omega)].astype("f4")

        def project(key, value):
            prefix = "action_head.model." + key
            return value @ self.read(prefix + ".weight").T + self.read(prefix + ".bias")

        for i in (1, 2):
            y = project(f"timestep_encoder.timestep_embedder.linear_{i}", condition)
            condition = y / (1 + np.exp(-y))

        def lookup(table):
            return self.op("Gather", self.constant(table), step, axis=0)

        def modulate(z, key, final=False):
            scale, shift = np.split(project(key, condition), 2, axis=1)
            if final:
                scale, shift = shift, scale
            normalized = self.layer_norm(z, eps=1e-6 if final else 1e-5)
            return self.add(self.mul(normalized, lookup(1 + scale)), lookup(shift))

        omega = times * 10000.0 ** (-np.arange(768) / 768)
        tau = lookup(np.c_[np.sin(omega), np.cos(omega)])
        z = self.embodiment_linear(self.cast(x, FP16), "action_encoder.W1")
        z = self.concat(z, self.op("Expand", tau, self.constant([40, 1536], "i8")))
        z = self.embodiment_linear(
            self.silu(self.embodiment_linear(z, "action_encoder.W2")), "action_encoder.W3"
        )
        position = self.constant(self.read("action_head.position_embedding.weight")[:40])
        z = self.concat(state, self.add(z, position), axis=0)
        for i in range(32):
            block = f"transformer_blocks.{i}."
            y = modulate(z, block + "norm1.linear")
            key = "action_head.model." + block
            if i % 2 == 0:
                q = self.linear(y, key + "attn1.to_q")
                kv = caches[(i // 2) % 2]
                start = (i // 4) * 3072
                k = self.slice(kv, start, start + 1536)
                v = self.slice(kv, start + 1536, start + 3072)
            else:
                qkv = self.linear(y, [key + "attn1.to_" + c for c in "qkv"])
                q, k, v = self.split_qkv(qkv, 1536)
            z = self.add(
                z, self.linear(self.attention(q, k, v, 41, 32, 48), key + "attn1.to_out.0")
            )
            y = self.linear(self.layer_norm(z), key + "ff.net.0.proj")
            z = self.add(z, self.linear(self.gelu(y), key + "ff.net.2"))
        actions = self.slice(modulate(z, "proj_out_1", final=True), 1, 41, 0)
        y = self.linear(actions, "action_head.model.proj_out_2")
        y = self.op("Relu", self.embodiment_linear(y, "action_decoder.layer1"))
        velocity = self.embodiment_linear(y, "action_decoder.layer2")
        return [
            (self.add(x, self.mul(self.cast(velocity), self.constant(0.25, "f4"))), FP32, [40, 132])
        ]


def export(checkpoint, tokens_file, output):
    for name in BUNDLE:
        if (output / name).exists():
            raise FileExistsError(
                f"a bundle already exists in {output} ({name}): remove its files to export again"
            )
    tag, idx = "xdof_relative_eef_relative_joint", 27
    if json.loads((checkpoint / "embodiment_id.json").read_text())[tag] != idx:
        raise ValueError(f"expected {tag} embodiment {idx}")
    config = json.loads((checkpoint / "config.json").read_text())
    settings = dict(
        action_horizon=40,
        max_action_dim=132,
        max_state_dim=132,
        num_inference_timesteps=4,
        num_timestep_buckets=1000,
        select_layer=16,
        use_percentiles=True,
    )
    for key, expected in settings.items():
        if config.get(key) != expected:
            raise ValueError(f"expected {key}={expected} in {checkpoint}/config.json")
    if not tokens_file.is_file():
        raise FileNotFoundError(f"missing {tokens_file}, run gr00t17/scripts/reference.py")
    ids = np.fromfile(tokens_file, dtype="<i4")
    frames, per_image = 6, 88
    positions = np.arange(frames)[:, None] * (per_image + 2) + np.arange(per_image) + 4
    if len(ids) != 561 or not np.array_equal(np.flatnonzero(ids == IMAGE_TOKEN), positions.ravel()):
        raise ValueError("prompt length or image positions do not match the requested graph")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".onnx-", dir=output) as work, ExitStack() as stack:
        root = Path(work)
        tensors = {}
        for file in sorted(checkpoint.glob("model*.safetensors")):
            shard = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            for key in shard.keys():
                if key in tensors:
                    raise ValueError(f"duplicate weight {key}")
                tensors[key] = shard
        if not tensors:
            raise FileNotFoundError(f"no model safetensors in {checkpoint}")
        for name, build in zip(GRAPHS, (Graph.prefill, Graph.step)):
            with (
                (root / f"{name}.fp16.weights.bin").open("wb") as binary,
                (root / f"{name}.fp16.weights.txt").open("w") as index,
            ):
                graph = Graph(name, tensors, ids, binary, index)
                graph.save(build(graph), root / f"{name}.fp16.onnx")
                print(f"{name}: {len(graph.nodes)} nodes, {binary.tell()} weight bytes", flush=True)
        for name in BUNDLE:
            (root / name).rename(output / name)
    print(f"Exported the graphs for {len(ids)} tokens to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=INPUT, help="bundle directory")
    args = parser.parse_args()
    export(args.checkpoint, INPUT / "tokens_6_40_4.bin", args.output)


if __name__ == "__main__":
    main()
