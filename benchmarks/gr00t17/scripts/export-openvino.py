#!/usr/bin/env python3
"""Export the OpenVINO bench's GR00T N1.7 models: a prefill and one denoise step, as FP16 IR.

The bench runs the prefill once per prediction and the step once per denoise step, as vAi runs
its two nets:

    prefill  images [frames, 3, H, W] (CHW in [-1, 1]), input_ids [1, T] (int32), state [1, 132]
             -> cross_keys, cross_values (the DiT's cross-attention K/V of the backbone's tokens),
                state_features
    step     actions [1, chunk, 132], step [1] (int64, 0 .. steps - 1), input_ids, state_features,
             cross_keys, cross_values -> next_actions, after one Euler step

The frames, their height and width, the prompt length T and the chunk are dynamic: one bundle takes
any of them, the frames of one prediction all the same size. The batch is 1.

Both are built from Isaac-GR00T's own model and its TensorRT export's ONNX-friendly pieces
(scripts/deployment/trt/export_onnx_n1d7.py): the cross-K/V DiT and the per-step AdaLN tables of
its optimized profile. The ViT runs the frames as a batch, which keeps each frame's attention
within it. The glue the TensorRT pipeline leaves to PyTorch (token embedding, image
scatter, MRoPE positions, VLLN) is in the prefill graph, so a prediction moves no tensor through
the host between graphs. The prompt's layout (its MRoPE positions, image rows and DiT masks) is
worked out in the graphs from its image tokens and the frames' size; what FP16 would round, the
rotary cos and sin and the ViT's position interpolation, is looked up in tables computed here in FP32.

Checked before anything is written, all in FP32: the PyTorch modules against Gr00tPolicy's own
get_action on the same inputs, then the converted models, on OpenVINO's CPU device, against the
modules, at the bench's shapes and at others. The IR is then saved with FP16 weights; the GPU device runs it in FP16.

Written to data/benchmarks/gr00t17/3B/openvino/: prefill.xml/.bin, step.xml/.bin, metadata.json
(the configuration, the input shapes, the check's errors) and config.txt, what the bench
reads of it, written last so a bundle cut short never looks ready:

    <version> <embodiment> <frames> <height> <width> <chunk> <steps> <actionDim> <stateDim> <T> <T token ids>

with 0 for a dimension the graphs take any size of, and no token ids then. Run from the repository root, in Isaac-GR00T's environment with OpenVINO added (see the README):

    python benchmarks/gr00t17/scripts/export-openvino.py --isaac <Isaac-GR00T checkout>
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isaac_policy as isaac  # noqa: E402

OPENVINO_VERSION = "2026.5"  # the release the bench is measured with; benchmarks/gr00t17/CMakeLists.txt pins it too
ARTIFACTS = ["prefill.xml", "prefill.bin", "step.xml", "step.bin", "metadata.json", "config.txt"]
CONFIG_VERSION = 1  # config.txt's layout, as openvino/bench.cpp reads it
# The checks' bounds, FP32 against FP32. The actions are normalized, so absolute; the features
# carry the language model's outlier activations, so relative to their largest value.
ACTIONS_ATOL = 1e-3
FEATURES_RTOL = 5e-4
# The graphs take any number of frames, pixels, prompt tokens and actions, up to the length of the
# tables they look positions up in.
MAX_POSITIONS = 4096  # the language model's MRoPE positions
MAX_PATCHES = 64  # a frame's height and width in patches: 1024 pixels
DYNAMIC = -1  # an input dimension the graphs leave open; config.txt writes it as 0


def vision_tower(visual):
    """Qwen3-VL's ViT for frames of one size, any size and number of them.

    The position embedding's interpolation and the rotary angles are looked up by the patch's row
    and column in tables computed here in FP32, as the ViT computes them itself for a grid it is given."""
    import torch
    from torch import nn
    import torch.nn.functional as F
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

    merge = visual.spatial_merge_size
    side = visual.num_grid_per_side

    class Vision(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = visual
            # Row g: where g patches along one side fall on the embedding's grid, and how far past it.
            low = torch.zeros(MAX_PATCHES + 1, MAX_PATCHES, dtype=torch.long)
            fraction = torch.zeros(MAX_PATCHES + 1, MAX_PATCHES)
            for patches in range(1, MAX_PATCHES + 1):
                at = torch.linspace(0, side - 1, patches)
                low[patches, :patches] = at.int()
                fraction[patches, :patches] = at - at.int()
            with torch.no_grad():
                angles = visual.rotary_pos_emb(MAX_PATCHES)
            self.register_buffer("low", low)
            self.register_buffer("high", (low + 1).clip(max=side - 1))
            self.register_buffer("fraction", fraction)
            self.register_buffer("cos", angles.cos().clone())
            self.register_buffer("sin", angles.sin().clone())

        @staticmethod
        def patch_order(index, height, width):
            """[height, width] in the order patchify() lays the patches out, merge x merge groups."""
            grouped = index.reshape(height // merge, merge, width // merge, merge)
            return grouped.permute(0, 2, 1, 3).reshape(-1)

        def attention(self, attn, hidden, cos, sin):
            frames, patches, width = hidden.shape
            qkv = attn.qkv(hidden).reshape(frames, patches, 3, attn.num_heads, width // attn.num_heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # [frames, heads, patches, head_dim]
            q, k = apply_rotary_pos_emb(q, k, cos, sin)  # the text model's, which OpenVINO fuses
            out = F.scaled_dot_product_attention(q, k, v)
            return attn.proj(out.transpose(1, 2).reshape(frames, patches, width))

        def forward(self, pixel_values, frames, height, width):
            """pixel_values: patchify()'s; height and width in patches."""
            row = self.patch_order(torch.arange(height)[:, None].expand(height, width), height, width)
            column = self.patch_order(torch.arange(width)[None].expand(height, width), height, width)

            top, bottom, down = (table[height][row] for table in (self.low, self.high, self.fraction))
            left, right, across = (table[width][column] for table in (self.low, self.high, self.fraction))
            down, across = down[:, None], across[:, None]
            embedding = visual.pos_embed
            positions = (
                embedding(top * side + left) * ((1 - down) * (1 - across))
                + embedding(top * side + right) * ((1 - down) * across)
                + embedding(bottom * side + left) * (down * (1 - across))
                + embedding(bottom * side + right) * (down * across)
            )
            cos = torch.cat((self.cos[row], self.cos[column]), dim=-1).repeat(1, 2)[None]
            sin = torch.cat((self.sin[row], self.sin[column]), dim=-1).repeat(1, 2)[None]

            hidden = visual.patch_embed(pixel_values)
            hidden = hidden.reshape(frames, -1, hidden.shape[-1]) + positions
            taps = []
            for index, block in enumerate(visual.blocks):
                hidden = hidden + self.attention(block.attn, block.norm1(hidden), cos, sin)
                hidden = hidden + block.mlp(block.norm2(hidden))
                if index in visual.deepstack_visual_indexes:
                    tap = visual.deepstack_visual_indexes.index(index)
                    taps.append(visual.deepstack_merger_list[tap](hidden))
            return visual.merger(hidden), taps

    return Vision().eval()


def build(policy, run):
    """The prefill and step modules, and what the checks and the metadata need."""
    import torch
    from torch import nn

    from scripts.deployment.trt.export_onnx_n1d7 import (
        CachedCrossKVDiT,
        DiTCrossKV,
        save_action_head_constants,
    )

    model = run.model
    head = model.action_head
    qwen = model.backbone.model  # Qwen3VLForConditionalGeneration
    inner = qwen.model  # Qwen3VLModel
    text = inner.language_model
    vision_config = qwen.config.vision_config

    def const(t):  # captured under inference_mode: a plain tensor the trace can hold
        return t.detach().clone()

    input_ids = const(run.backbone_inputs["input_ids"])
    attention_mask = const(run.backbone_inputs["attention_mask"])
    grid = const(run.backbone_inputs["image_grid_thw"])
    embodiment_id = const(run.action_inputs["embodiment_id"])
    if not bool(attention_mask.all()):
        sys.exit("error: the prompt has padding; the graphs take one unpadded prompt")
    if not head.config.use_alternate_vl_dit:
        sys.exit("error: the checkpoint's DiT is not the alternate VL DiT the cross-K/V step is built for")
    image_token = qwen.config.image_token_id
    vision = vision_tower(inner.visual)

    # The language model's cos and sin of every position, in FP32, and which of a token's three
    # positions (time, row, column) each of their channels turns by.
    with torch.no_grad():
        every = torch.arange(MAX_POSITIONS).view(1, 1, -1)
        cos, sin = text.rotary_emb(torch.zeros(1), every.expand(3, 1, -1))
        axis = torch.zeros(cos.shape[-1], dtype=torch.long)
        for a in range(1, 3):
            moved = torch.zeros(3, 1, MAX_POSITIONS, dtype=torch.long)
            moved[a] = every[0]
            axis[(text.rotary_emb(torch.zeros(1), moved)[0] != 1).any(dim=1)[0]] = a

    # The text blocks on SDPA with an explicit causal mask, for a prompt of any length: OpenVINO's GPU
    # plugin splits SDPA's own is_causal into slower matrix products. The mask's -65504 survives FP16.
    masked = torch.finfo(torch.float16).min
    text.config._attn_implementation = "sdpa"

    class Prefill(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = vision
            self.embed_tokens = text.embed_tokens
            self.layers = text.layers
            self.norm = text.norm
            self.vlln = head.vlln
            self.vl_self_attention = head.vl_self_attention
            self.state_encoder = head.state_encoder
            self.cross_kv = DiTCrossKV(head.model)
            self.final_norm = False  # set by check_modules
            self.register_buffer("cos", cos[0].clone())
            self.register_buffer("sin", sin[0].clone())
            self.register_buffer("axis", torch.stack([(axis == a).float() for a in range(3)]))
            self.register_buffer("embodiment_id", embodiment_id.clone())
            p, m, t = vision_config.patch_size, vision_config.spatial_merge_size, vision_config.temporal_patch_size
            self.patch, self.merge, self.temporal = p, m, t

        def positions(self, image, frames, height, width):
            """get_rope_index for one prompt without padding: [3, T], for height x width tokens a frame."""
            before = torch.cumsum(image.long(), 0) - image.long()  # image tokens before each token
            # Of the image token with that many before it: its frame, row and column. One frame more,
            # for the text after the last.
            shape = (frames + 1, height, width)
            frame = torch.arange(frames + 1)[:, None, None].expand(shape).reshape(-1)[before]
            rows = torch.arange(height)[None, :, None].expand(shape).reshape(-1)
            columns = torch.arange(width)[None, None].expand(shape).reshape(-1)
            row, column = rows[before], columns[before]
            # A text token moves every axis by one, a frame by its longer side.
            longer = torch.maximum(rows[-1], columns[-1]) + 1
            start = torch.arange(image.shape[0]) - before + frame * longer
            return torch.stack((start, start + row * image, start + column * image))

        def backbone(self, images, input_ids):
            frames = images.shape[0]
            height, width = images.shape[2] // self.patch, images.shape[3] // self.patch
            pixel_values = isaac.patchify(images, self.patch, self.merge, self.temporal)
            image_embeds, deepstack = self.vision(pixel_values, frames, height, width)

            image = input_ids[0] == image_token
            image_rows = (torch.cumsum(image.long(), 0) - 1).clamp(min=0)
            image_mask = image[None, :, None]
            positions = self.positions(image, frames, height // self.merge, width // self.merge)
            cos = sum(self.cos[positions[a]] * self.axis[a] for a in range(3))[None]
            sin = sum(self.sin[positions[a]] * self.axis[a] for a in range(3))[None]

            token = torch.arange(input_ids.shape[1])
            causal_mask = torch.where(token[None] > token[:, None], masked, 0.0)[None, None]

            hidden = self.embed_tokens(input_ids.long())
            hidden = torch.where(image_mask, image_embeds[image_rows][None], hidden)
            for index, layer in enumerate(self.layers):
                out = layer(
                    hidden,
                    attention_mask=causal_mask,
                    position_ids=None,
                    past_key_values=None,
                    position_embeddings=(cos, sin),
                )
                hidden = out[0] if isinstance(out, tuple) else out
                if index < len(deepstack):  # deepstack: the ViT's taps added to the image rows
                    hidden = hidden + torch.where(image_mask, deepstack[index][image_rows][None], 0.0)
            return self.norm(hidden) if self.final_norm else hidden

        def forward(self, images, input_ids, state):
            features = self.vlln(self.backbone(images, input_ids))
            if head.mask_vl_padding:
                features = self.vl_self_attention(features, attention_mask=torch.ones_like(input_ids, dtype=torch.bool))
            else:
                features = self.vl_self_attention(features)
            cross_keys, cross_values = self.cross_kv(features)
            state_features = self.state_encoder(state.view(1, 1, -1), self.embodiment_id)
            return cross_keys, cross_values, state_features

    # The step: the optimized profile's per-step tables, the Euler update in the graph.
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        constants = save_action_head_constants(policy, head.model, tmp, batch_size=1)
        positions = (
            head.position_embedding.weight[None].clone()
            if head.config.add_pos_embed
            else torch.zeros(1, head.config.max_seq_len, 1)
        )
    encoder = head.action_encoder

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.dit = CachedCrossKVDiT(head.model)
            self.encoder = encoder
            self.decoder = head.action_decoder
            self.register_buffer("time_embeddings", constants["action_time_embeddings"][:, :, :1].float().clone())
            self.register_buffer("adaln_modulations", constants["adaln_modulations"].float().clone())
            self.register_buffer("output_modulations", constants["output_modulations"].float().clone())
            self.register_buffer("positions", positions)
            self.register_buffer("embodiment_id", embodiment_id.clone())
            self.dt = 1.0 / isaac.STEPS

        def forward(self, actions, step, input_ids, state_features, cross_keys, cross_values):
            chunk = actions.shape[1]
            time_embedding = self.time_embeddings[step][0].expand(1, chunk, -1)  # the same for every action
            features = self.encoder.W1(actions, self.embodiment_id)
            features = torch.cat([features, time_embedding], dim=-1)
            features = self.encoder.W2(features, self.embodiment_id)
            features = features * torch.sigmoid(features)
            features = self.encoder.W3(features, self.embodiment_id) + self.positions[:, :chunk]
            output = self.dit(
                torch.cat((state_features, features), dim=1),
                cross_keys,
                cross_values,
                self.adaln_modulations[step][0],
                self.output_modulations[step][0],
                input_ids == image_token,
                torch.ones_like(input_ids, dtype=torch.bool),
            )
            velocity = self.decoder(output, self.embodiment_id)[:, 1:]  # past the state's token
            return actions + self.dt * velocity

    images = const(isaac.pixels_chw(run))
    state = const(torch.tensor(isaac.STATE, dtype=torch.float32)[None])
    inputs = {"images": images, "input_ids": input_ids.int(), "state": state}
    return Prefill().eval(), Step().eval(), inputs, constants["timesteps"].tolist()


def other_inputs(inputs, noise, image_token, pixels_per_token):
    """An observation of other shapes: the first two frames cut to squares, the prompt without the
    others and its last text tokens, and half the actions."""
    import torch

    images, tokens = inputs["images"], inputs["input_ids"][0].tolist()
    frames, side = 2, min(images.shape[2:]) // pixels_per_token * pixels_per_token
    images = images[:frames, :, :side, :side].clone()
    text, texts = [], []  # the text before each frame, and after the last
    for at, token in enumerate(tokens):
        if token != image_token:
            text.append(token)
        elif tokens[at - 1] != image_token:
            texts.append(text)
            text = []
    placeholders = [image_token] * (side // pixels_per_token) ** 2
    prompt = [t for before in texts[:frames] for t in before + placeholders] + text[: len(text) // 2]
    ids = torch.tensor([prompt], dtype=inputs["input_ids"].dtype)
    return {"images": images, "input_ids": ids, "state": inputs["state"]}, noise[:, : noise.shape[1] // 2].clone()


def max_abs(a, b) -> float:
    return float((a.float() - b.float()).abs().max())


def gate(errors: dict, references: dict, what: str) -> None:
    """Exits when an error is past its bound: absolute for the actions, relative elsewhere."""
    failed = []
    for name, error in errors.items():
        if name == "actions":
            bound, ok = f"{ACTIONS_ATOL}", error <= ACTIONS_ATOL
        else:
            scale = float(abs(references[name]).max())
            bound, ok = f"{FEATURES_RTOL} x {scale:.3g}", error <= FEATURES_RTOL * scale
        print(f"  {what}, {name}: max abs error {error:.3g} (bound {bound})")
        if not ok:
            failed.append(name)
    if failed:
        sys.exit(f"error: {what} differ past the bounds in {failed}")


def denoise(step, noise, input_ids, state_features, cross_keys, cross_values):
    import torch

    actions = noise
    for i in range(isaac.STEPS):
        actions = step(actions, torch.tensor([i]), input_ids, state_features, cross_keys, cross_values)
    return actions


def check_modules(prefill, step, inputs, run, head):
    """The modules against Gr00tPolicy's own prediction: the backbone, its K/V, the actions."""
    import torch

    from scripts.deployment.trt.export_onnx_n1d7 import DiTCrossKV

    with torch.no_grad():
        # Qwen3Backbone's features are the last hidden state: with or without the text model's
        # final norm, depending on transformers; take the one the policy saw.
        hidden = prefill.backbone(inputs["images"], inputs["input_ids"])
        without, with_norm = max_abs(hidden, run.backbone_features), max_abs(prefill.norm(hidden), run.backbone_features)
        prefill.final_norm = with_norm < without
        backbone_error = min(without, with_norm)
        print(f"backbone features: max abs error {backbone_error:.3g} ({'with' if prefill.final_norm else 'without'} the final norm)")

        cross_keys, cross_values, state_features = prefill(**inputs)
        ref_keys, ref_values = DiTCrossKV(head.model)(run.vl_embs)
        errors = {
            "backbone_features": backbone_error,
            "cross_keys": max_abs(cross_keys, ref_keys),
            "cross_values": max_abs(cross_values, ref_values),
            "state_features": max_abs(state_features, run.state_features),
        }
        actions = denoise(step, run.noise, inputs["input_ids"], state_features, cross_keys, cross_values)
        errors["actions"] = max_abs(actions, run.actions)

    references = {
        "backbone_features": run.backbone_features,
        "cross_keys": ref_keys,
        "cross_values": ref_values,
        "state_features": run.state_features,
    }
    gate(errors, references, "the modules vs Gr00tPolicy")
    return errors, (cross_keys, cross_values, state_features), actions


def convert(module, example: dict, shapes: dict, outputs: list[str]):
    """The traced module as an OpenVINO model taking the shapes given, its inputs and outputs named."""
    import openvino as ov
    import torch

    with torch.no_grad():
        converted = ov.convert_model(module, example_input=tuple(example.values()))
    converted.reshape({i: ov.PartialShape(shapes[name]) for i, name in enumerate(example)})
    for port, name in zip(converted.inputs, example):
        port.get_tensor().set_names({name})
    if len(converted.outputs) != len(outputs):
        sys.exit(f"error: the converted model has {len(converted.outputs)} outputs, expected {outputs}")
    for port, name in zip(converted.outputs, outputs):
        port.get_tensor().set_names({name})
    return converted


def check_other(prefill, step, other, noise, backbone):
    """The modules at other shapes against the policy's own backbone; what they give for check_openvino."""
    import torch

    grid = [1, other["images"].shape[2] // prefill.patch, other["images"].shape[3] // prefill.patch]
    with torch.no_grad():
        want = backbone(
            {
                "input_ids": other["input_ids"].long(),
                "attention_mask": torch.ones_like(other["input_ids"], dtype=torch.long),
                "pixel_values": isaac.patchify(other["images"], prefill.patch, prefill.merge, prefill.temporal),
                "image_grid_thw": torch.tensor([grid] * other["images"].shape[0]),
            }
        )["backbone_features"]
        got = prefill.backbone(other["images"], other["input_ids"])
        errors = {"backbone_features": max_abs(got, want)}
        gate(errors, {"backbone_features": want}, "the modules vs the policy's backbone, other shapes")
        outputs = prefill(**other)
        actions = denoise(step, noise, other["input_ids"], outputs[2], outputs[0], outputs[1])
    return errors, outputs, actions


def check_openvino(prefill_ov, step_ov, cases):
    """The converted models on OpenVINO's CPU device in FP32 against the modules, at each case's shapes."""
    import numpy as np
    import openvino as ov

    core = ov.Core()
    fp32 = {"INFERENCE_PRECISION_HINT": "f32"}
    names = ("cross_keys", "cross_values", "state_features")
    prefill_c = core.compile_model(prefill_ov, "CPU", fp32)
    results = []
    for inputs, *_ in cases.values():
        out = prefill_c({k: v.numpy() for k, v in inputs.items()})
        results.append({name: out[prefill_c.output(name)].copy() for name in names})
    del prefill_c

    step_c = core.compile_model(step_ov, "CPU", fp32)
    errors = {}
    for (case, (inputs, noise, outputs, actions_ref)), result in zip(cases.items(), results):
        actions = noise.numpy()
        for i in range(isaac.STEPS):
            feed = {"actions": actions, "step": np.array([i], dtype=np.int64), "input_ids": inputs["input_ids"].numpy()}
            actions = step_c(feed | result)[step_c.output("next_actions")]
        references = {name: want.numpy() for name, want in zip(names, outputs)}
        errors[case] = {name: float(np.abs(result[name] - references[name]).max()) for name in names}
        errors[case]["actions"] = float(np.abs(actions - actions_ref.numpy()).max())
        gate(errors[case], references, f"the OpenVINO CPU models vs the modules, {case}")
    return errors


def git_commit(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--isaac", type=Path, required=True, help="Isaac-GR00T checkout")
    parser.add_argument("--out", type=Path, default=isaac.OUT_DIR / "openvino", help="where the bundle goes")
    parser.add_argument("--force", action="store_true", help="overwrite a bundle already there")
    parser.add_argument(
        "--skip-openvino-check",
        action="store_true",
        help="save without running the converted models on the CPU, which compiles them a second time",
    )
    args = parser.parse_args()

    import openvino as ov
    import torch

    if not ov.get_version().startswith(OPENVINO_VERSION):
        print(f"warning: OpenVINO {ov.get_version()}, the bench is measured with {OPENVINO_VERSION}")
    existing = [name for name in ARTIFACTS if (args.out / name).exists()]
    if existing and not args.force:
        sys.exit(f"error: {args.out} already holds {existing}; pass --force to overwrite")

    isaac.add_isaac_to_path(args.isaac)
    policy = isaac.load_policy("cpu")
    run = isaac.run(policy, "cpu")
    head = run.model.action_head

    prefill, step, inputs, timesteps = build(policy, run)
    print("[1/3] the modules against Gr00tPolicy")
    module_errors, prefill_out, actions = check_modules(prefill, step, inputs, run, head)
    noise = run.noise.detach().clone()
    image_token = run.model.backbone.model.config.image_token_id
    other, other_noise = other_inputs(inputs, noise, image_token, prefill.patch * prefill.merge)
    other_errors, other_out, other_actions = check_other(prefill, step, other, other_noise, run.model.backbone)

    print("[2/3] converting")
    keys_shape = list(prefill_out[0].shape)  # [layers, 1, heads, T, head_dim]
    keys_shape[3] = DYNAMIC
    shapes = {
        "images": [DYNAMIC, 3, DYNAMIC, DYNAMIC],
        "input_ids": [1, DYNAMIC],
        "state": [1, isaac.STATE_WIDTH],
        "actions": [1, DYNAMIC, int(run.noise.shape[2])],
        "step": [1],
        "state_features": list(prefill_out[2].shape),
        "cross_keys": keys_shape,
        "cross_values": keys_shape,
    }
    prefill_ov = convert(prefill, inputs, shapes, ["cross_keys", "cross_values", "state_features"])
    step_example = {
        "actions": noise,
        "step": torch.tensor([0]),
        "input_ids": inputs["input_ids"],
        "state_features": prefill_out[2],
        "cross_keys": prefill_out[0],
        "cross_values": prefill_out[1],
    }
    step_ov = convert(step, step_example, shapes, ["next_actions"])

    openvino_errors = {}
    if not args.skip_openvino_check:
        print("[3/3] the converted models on the CPU, FP32")
        openvino_errors = check_openvino(
            prefill_ov,
            step_ov,
            {
                "the bench's shapes": (inputs, noise, prefill_out, actions),
                "other shapes": (other, other_noise, other_out, other_actions),
            },
        )
    else:
        print("[3/3] skipped: the converted models are not checked")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.txt").unlink(missing_ok=True)  # a bundle being rewritten is not ready
    ov.save_model(prefill_ov, args.out / "prefill.xml", compress_to_fp16=True)
    ov.save_model(step_ov, args.out / "step.xml", compress_to_fp16=True)

    metadata = {
        "model": "GR00T N1.7 3B",
        "embodiment": isaac.EMBODIMENT,
        "input_shapes": shapes,
        "max_positions": MAX_POSITIONS,
        "max_patches": MAX_PATCHES,
        "denoise_steps": isaac.STEPS,
        "action_dim": int(run.noise.shape[2]),
        "state_dim": isaac.STATE_WIDTH,
        "timesteps": [int(t) for t in timesteps],
        "final_norm": bool(prefill.final_norm),
        "check": {
            "shapes": [{name: list(t.shape) for name, t in case.items()} for case in (inputs, other)],
            "modules_vs_policy_max_abs": module_errors,
            "modules_vs_policy_other_shapes_max_abs": other_errors,
            "openvino_cpu_vs_modules_max_abs": openvino_errors,
        },
        "isaac_gr00t_commit": git_commit(args.isaac),
        "openvino": ov.get_version(),
        "torch": torch.__version__,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # 0 for what the graphs take any of: the frames and their size, the actions, the prompt's tokens.
    config = [CONFIG_VERSION, isaac.EMBODIMENT, 0, 0, 0, 0, isaac.STEPS, metadata["action_dim"], isaac.STATE_WIDTH, 0]
    (args.out / "config.txt").write_text(" ".join(map(str, config)) + "\n")
    print(f"{args.out}: {', '.join(ARTIFACTS)}")


if __name__ == "__main__":
    main()
