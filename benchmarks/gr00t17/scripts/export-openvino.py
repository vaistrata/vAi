#!/usr/bin/env python3
"""Export the OpenVINO bench's GR00T N1.7 models: a static prefill and one denoise step, as FP16 IR.

The bench runs the prefill once per prediction and the step once per denoise step, as vAi runs
its two nets:

    prefill  images [frames, 3, H, W] (CHW in [-1, 1]), input_ids [1, T] (int32), state [1, 132]
             -> cross_keys, cross_values (the DiT's cross-attention K/V of the backbone's tokens),
                state_features
    step     actions [1, 40, 132], step [1] (int64, 0 .. steps - 1), state_features,
             cross_keys, cross_values -> next_actions, after one Euler step

Both are built from Isaac-GR00T's own model and its TensorRT export's ONNX-friendly pieces
(scripts/deployment/trt/export_onnx_n1d7.py): the ViT wrapper with its baked position and
rotary tables and its per-image attention, the cross-K/V DiT and the per-step AdaLN tables of
its optimized profile. The glue the TensorRT pipeline leaves to PyTorch (token embedding, image
scatter, MRoPE positions, VLLN) is in the prefill graph, so a prediction moves no tensor through
the host between graphs. The prompt layout is the bench's (isaac_policy.py): its MRoPE positions,
image rows and DiT masks are constants of the graphs.

Checked before anything is written, all in FP32: the PyTorch modules against Gr00tPolicy's own
get_action on the same inputs, then the converted models, on OpenVINO's CPU device, against the
modules. The IR is then saved with FP16 weights; the GPU device runs it in FP16.

Written to data/benchmarks/gr00t17/3B/openvino/: prefill.xml/.bin, step.xml/.bin, metadata.json
(the configuration, the prompt's token ids, the check's errors) and config.txt, what the bench
reads of it, written last so a bundle cut short never looks ready:

    <version> <embodiment> <frames> <height> <width> <chunk> <steps> <actionDim> <stateDim> <T> <T token ids> Run from the
repository root, in Isaac-GR00T's environment with OpenVINO added (see the README):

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
FEATURES_RTOL = 1e-4


def build(policy, run):
    """The prefill and step modules, and what the checks and the metadata need."""
    import torch
    from torch import nn

    from scripts.deployment.trt.export_onnx_n1d7 import (
        CachedCrossKVDiT,
        DiTCrossKV,
        Qwen3VisionForExport,
        _patch_vision_attention_for_export,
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
    T = input_ids.shape[1]
    image_token = qwen.config.image_token_id

    # The prompt layout, constant: image rows, MRoPE positions, rotary tables.
    image = input_ids[0] == image_token
    image_rows = (torch.cumsum(image.long(), 0) - 1).clamp(min=0)
    with torch.no_grad():
        position_ids, _ = inner.get_rope_index(
            input_ids, grid, video_grid_thw=None, attention_mask=attention_mask
        )
        cos, sin = text.rotary_emb(torch.zeros(1, T, 1), position_ids)

    # The ViT as the TensorRT export runs it: attention within each image, tables baked.
    chunk_sizes = torch.repeat_interleave(grid[:, 1] * grid[:, 2], grid[:, 0]).tolist()
    _patch_vision_attention_for_export(inner.visual, chunk_sizes=chunk_sizes)
    vision = Qwen3VisionForExport(inner.visual, grid).eval()

    # The text blocks on eager attention with an explicit causal mask, as the TensorRT export
    # runs them; OpenVINO fuses it back into its SDPA. The mask's -65504 survives FP16.
    text.config._attn_implementation = "eager"
    causal_mask = torch.triu(torch.full((T, T), torch.finfo(torch.float16).min), diagonal=1)[None, None]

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
            self.register_buffer("image_mask", image[None, :, None].clone())
            self.register_buffer("image_rows", image_rows.clone())
            self.register_buffer("text_positions", position_ids[0].clone())
            self.register_buffer("cache_position", torch.arange(T))
            self.register_buffer("causal_mask", causal_mask.clone())
            self.register_buffer("cos", cos.clone())
            self.register_buffer("sin", sin.clone())
            self.register_buffer("embodiment_id", embodiment_id.clone())
            self.register_buffer("vl_mask", torch.ones(1, T, dtype=torch.bool))
            p, m, t = vision_config.patch_size, vision_config.spatial_merge_size, vision_config.temporal_patch_size
            self.patch, self.merge, self.temporal = p, m, t

        def backbone(self, images, input_ids):
            pixel_values = isaac.patchify(images, self.patch, self.merge, self.temporal)
            image_embeds, deepstack = self.vision(pixel_values)
            hidden = self.embed_tokens(input_ids.long())
            hidden = torch.where(self.image_mask, image_embeds[self.image_rows][None], hidden)
            for index, layer in enumerate(self.layers):
                out = layer(
                    hidden,
                    attention_mask=self.causal_mask,
                    position_ids=self.text_positions,
                    past_key_values=None,
                    cache_position=self.cache_position,
                    position_embeddings=(self.cos, self.sin),
                )
                hidden = out[0] if isinstance(out, tuple) else out
                if index < deepstack.shape[0]:  # deepstack: the ViT's taps added to the image rows
                    hidden = hidden + torch.where(self.image_mask, deepstack[index][self.image_rows][None], 0.0)
            return self.norm(hidden) if self.final_norm else hidden

        def forward(self, images, input_ids, state):
            features = self.vlln(self.backbone(images, input_ids))
            if head.mask_vl_padding:
                features = self.vl_self_attention(features, attention_mask=self.vl_mask)
            else:
                features = self.vl_self_attention(features)
            cross_keys, cross_values = self.cross_kv(features)
            state_features = self.state_encoder(state.view(1, 1, -1), self.embodiment_id)
            return cross_keys, cross_values, state_features

    # The step: the optimized profile's per-step tables, the Euler update in the graph.
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        constants = save_action_head_constants(policy, head.model, tmp, batch_size=1)
        positions = (
            head.position_embedding(torch.arange(isaac.CHUNK))[None].clone()
            if head.config.add_pos_embed
            else torch.zeros(1, isaac.CHUNK, 1)
        )
    encoder = head.action_encoder

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.dit = CachedCrossKVDiT(head.model)
            self.encoder = encoder
            self.decoder = head.action_decoder
            self.register_buffer("time_embeddings", constants["action_time_embeddings"].float().clone())
            self.register_buffer("adaln_modulations", constants["adaln_modulations"].float().clone())
            self.register_buffer("output_modulations", constants["output_modulations"].float().clone())
            self.register_buffer("positions", positions)
            self.register_buffer("image_mask", image[None].clone())
            self.register_buffer("backbone_mask", torch.ones(1, T, dtype=torch.bool))
            self.register_buffer("embodiment_id", embodiment_id.clone())
            self.dt = 1.0 / isaac.STEPS

        def forward(self, actions, step, state_features, cross_keys, cross_values):
            time_embedding = self.time_embeddings[step][0]
            features = self.encoder.W1(actions, self.embodiment_id)
            features = torch.cat([features, time_embedding], dim=-1)
            features = self.encoder.W2(features, self.embodiment_id)
            features = features * torch.sigmoid(features)
            features = self.encoder.W3(features, self.embodiment_id) + self.positions
            output = self.dit(
                torch.cat((state_features, features), dim=1),
                cross_keys,
                cross_values,
                self.adaln_modulations[step][0],
                self.output_modulations[step][0],
                self.image_mask,
                self.backbone_mask,
            )
            velocity = self.decoder(output, self.embodiment_id)[:, -isaac.CHUNK :]
            return actions + self.dt * velocity

    images = const(isaac.pixels_chw(run))
    state = const(torch.tensor(isaac.STATE, dtype=torch.float32)[None])
    inputs = {"images": images, "input_ids": input_ids.int(), "state": state}
    return Prefill().eval(), Step().eval(), inputs, constants["timesteps"].tolist()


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


def denoise(step, noise, state_features, cross_keys, cross_values):
    import torch

    actions = noise
    for i in range(isaac.STEPS):
        actions = step(actions, torch.tensor([i]), state_features, cross_keys, cross_values)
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
        actions = denoise(step, run.noise, state_features, cross_keys, cross_values)
        errors["actions"] = max_abs(actions, run.actions)

    references = {
        "backbone_features": run.backbone_features,
        "cross_keys": ref_keys,
        "cross_values": ref_values,
        "state_features": run.state_features,
    }
    gate(errors, references, "the modules vs Gr00tPolicy")
    return errors, (cross_keys, cross_values, state_features), actions


def convert(module, example: dict, outputs: list[str]):
    """The traced module as a static OpenVINO model, its inputs and outputs named."""
    import openvino as ov
    import torch

    with torch.no_grad():
        converted = ov.convert_model(module, example_input=tuple(example.values()))
    converted.reshape({i: ov.PartialShape(list(t.shape)) for i, t in enumerate(example.values())})
    for port, name in zip(converted.inputs, example):
        port.get_tensor().set_names({name})
    if len(converted.outputs) != len(outputs):
        sys.exit(f"error: the converted model has {len(converted.outputs)} outputs, expected {outputs}")
    for port, name in zip(converted.outputs, outputs):
        port.get_tensor().set_names({name})
    return converted


def check_openvino(prefill_ov, step_ov, inputs, prefill_out, actions_ref, noise):
    """The converted models on OpenVINO's CPU device in FP32 against the modules."""
    import numpy as np
    import openvino as ov

    core = ov.Core()
    fp32 = {"INFERENCE_PRECISION_HINT": "f32"}
    prefill_c = core.compile_model(prefill_ov, "CPU", fp32)
    out = prefill_c({k: v.numpy() for k, v in inputs.items()})
    keys, values, state_features = (out[prefill_c.output(n)] for n in ("cross_keys", "cross_values", "state_features"))
    errors = {
        name: float(np.abs(got - want.numpy()).max())
        for name, got, want in zip(("cross_keys", "cross_values", "state_features"), (keys, values, state_features), prefill_out)
    }
    del prefill_c

    step_c = core.compile_model(step_ov, "CPU", fp32)
    actions = noise.numpy()
    for i in range(isaac.STEPS):
        result = step_c(
            {
                "actions": actions,
                "step": np.array([i], dtype=np.int64),
                "state_features": state_features,
                "cross_keys": keys,
                "cross_values": values,
            }
        )
        actions = result[step_c.output("next_actions")]
    errors["actions"] = float(np.abs(actions - actions_ref.numpy()).max())

    references = dict(zip(("cross_keys", "cross_values", "state_features"), (t.numpy() for t in prefill_out)))
    gate(errors, references, "the OpenVINO CPU models vs the modules")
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

    print("[2/3] converting")
    prefill_ov = convert(prefill, inputs, ["cross_keys", "cross_values", "state_features"])
    step_example = {
        "actions": run.noise.detach().clone(),
        "step": torch.tensor([0]),
        "state_features": prefill_out[2],
        "cross_keys": prefill_out[0],
        "cross_values": prefill_out[1],
    }
    step_ov = convert(step, step_example, ["next_actions"])

    openvino_errors = {}
    if not args.skip_openvino_check:
        print("[3/3] the converted models on the CPU, FP32")
        openvino_errors = check_openvino(prefill_ov, step_ov, inputs, prefill_out, actions, run.noise.detach().clone())
    else:
        print("[3/3] skipped: the converted models are not checked")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.txt").unlink(missing_ok=True)  # a bundle being rewritten is not ready
    ov.save_model(prefill_ov, args.out / "prefill.xml", compress_to_fp16=True)
    ov.save_model(step_ov, args.out / "step.xml", compress_to_fp16=True)

    tokens = inputs["input_ids"][0]
    image_token = run.model.backbone.model.config.image_token_id
    images = inputs["images"]
    metadata = {
        "model": "GR00T N1.7 3B",
        "embodiment": isaac.EMBODIMENT,
        "action_chunk": isaac.CHUNK,
        "denoise_steps": isaac.STEPS,
        "action_dim": int(run.noise.shape[2]),
        "state_dim": isaac.STATE_WIDTH,
        "frames": int(images.shape[0]),
        "image_height": int(images.shape[2]),
        "image_width": int(images.shape[3]),
        "image_tokens": int((tokens == image_token).sum()),
        "tokens": [int(t) for t in tokens],
        "timesteps": [int(t) for t in timesteps],
        "final_norm": bool(prefill.final_norm),
        "check": {
            "modules_vs_policy_max_abs": module_errors,
            "openvino_cpu_vs_modules_max_abs": openvino_errors,
        },
        "isaac_gr00t_commit": git_commit(args.isaac),
        "openvino": ov.get_version(),
        "torch": torch.__version__,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    config = [
        CONFIG_VERSION,
        isaac.EMBODIMENT,
        metadata["frames"],
        metadata["image_height"],
        metadata["image_width"],
        isaac.CHUNK,
        isaac.STEPS,
        metadata["action_dim"],
        isaac.STATE_WIDTH,
        len(metadata["tokens"]),
        *metadata["tokens"],
    ]
    (args.out / "config.txt").write_text(" ".join(map(str, config)) + "\n")
    print(f"{args.out}: {', '.join(ARTIFACTS)}")


if __name__ == "__main__":
    main()
