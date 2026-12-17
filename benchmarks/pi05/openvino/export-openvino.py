#!/usr/bin/env python3
"""Export the OpenVINO bench's pi0.5 LIBERO models: the vision tower, the prefix and one denoise step, as FP16 IR.

The bench runs the vision and the prefix once per prediction and the step once per denoise step:

    vision   images [cameras, 3, 224, 224] (CHW in [-1, 1])
             -> image_features [1, cameras x 256, 2048]
    prefix   image_features, tokens [1, T] (int32)
             -> K0, V0 .. K17, V17: the language model's K/V cache, [1, 1, prefix, 256] each
    step     x_t [1, chunk, 32], step [1] (int64, 0 .. steps - 1), K0 .. V17
             -> x_next, after one Euler step

The number of cameras, the prompt length T, the prefix length and the chunk are dynamic: one bundle
takes any of them. The batch is 1. All are LeRobot's own PI05Pytorch, split as
migraphx/export-onnx.py splits it and the vision tower apart, with:

  - no masks: every camera and every prompt token is real, so no attention masks anything,
    and the positions follow from the inputs' shapes;
  - the rotary tables: cos and sin of every position up to MAX_POSITIONS, computed in FP32 at
    export, so no position x frequency product runs in FP16 on the device;
  - the timestep: the step takes its index, and the AdaRMS condition of each of the denoise
    steps (the sinusoidal embedding through the time MLP) is a table computed in FP32 at export,
    where the sinusoid's large arguments are exact.

Checked before anything is written, all in FP32: the modules against LeRobot's own
sample_actions on the same inputs, then the converted models, on OpenVINO's CPU device, against
the modules, at the bench's shapes and at others. The IR is then saved with FP16 weights, and FP16 image features and K/V cache
between the graphs; the GPU device runs it in FP16.

Written to data/benchmarks/pi05/3B/openvino/: vision.xml/.bin, prefix.xml/.bin, step.xml/.bin,
metadata.json and config.txt, what the bench reads of it, written last so a bundle cut short never looks ready:

    <version> <cameras> <chunk> <steps> <actionDim> <prompt tokens> <layers> <prefix length>

with 0 for a dimension the graphs take any size of.

Run from the repository root, in the environment scripts/export-openvino.sh makes:

    python benchmarks/pi05/openvino/export-openvino.py --cxx g++-14
"""

import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[3]

# The OpenVINO bench's configuration, vlaConfigs::lerobotLibero in common/vla-config.h: the LeRobot
# LIBERO checkpoint (lerobot/pi05_libero_base, in the 3B folder) with its own policy, two cameras,
# a 50-action chunk and 10 denoise steps. The graphs take any number of cameras, prompt tokens and
# actions, up to MAX_POSITIONS of them together; the checks run at these.
SIZE = "3B"
CAMERAS = 2
CHUNK = 50
STEPS = 10
ACTION_DIM = 32
MAX_POSITIONS = 2048  # the rotary tables' length: image tokens, prompt and actions together

OPENVINO_VERSION = "2026.5"  # the release the bench is measured with; benchmarks/pi05/CMakeLists.txt pins it too
PINNED = {"lerobot": "0.6.0", "transformers": "5.5.4", "torch": "2.8.0"}
ARTIFACTS = [
    "vision.xml",
    "vision.bin",
    "prefix.xml",
    "prefix.bin",
    "step.xml",
    "step.bin",
    "metadata.json",
    "config.txt",
]
CONFIG_VERSION = 2  # the bundle's graphs and config.txt's layout, as openvino/bench.cpp reads it
# The checks' bounds, FP32 against FP32. The actions are normalized, so absolute; the K/V carry
# the language model's outlier activations, so relative to their largest value.
ACTIONS_ATOL = 1e-3
CACHE_RTOL = 1e-4
# An input dimension the graphs leave open; config.txt writes it as 0.
DYNAMIC = -1


def load_onnx_export():
    """migraphx/export-onnx.py, for its input helper, strict checkpoint loading and mask helpers."""
    path = REPO_ROOT / "benchmarks/pi05/migraphx/export-onnx.py"
    spec = importlib.util.spec_from_file_location("pi05_export_onnx", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_inputs(onnx_export, compiler, data: Path, directory: Path):
    """The vAi bench's observation, through vAi's own image processor and tokenizer."""
    source, helper = directory / "inputs.cpp", directory / "inputs"
    source.write_text(onnx_export.FIXTURE_CPP)
    subprocess.run(
        [
            *compiler,
            "-std=c++23",
            "-O2",
            "-pthread",
            "-I",
            str(REPO_ROOT),
            "-I",
            str(REPO_ROOT / "vai/utils"),
            "-I",
            str(REPO_ROOT / "benchmarks/common"),
            str(source),
            str(REPO_ROOT / "vai/utils/image-processor.cpp"),
            str(REPO_ROOT / "vai/utils/tokenizer.cpp"),
            "-o",
            str(helper),
        ],
        check=True,
    )
    subprocess.run([str(helper), str(data), str(directory), str(CAMERAS), str(CHUNK)], check=True)
    images = np.fromfile(directory / "images.bin", dtype="<f4").reshape(CAMERAS, 3, 224, 224)
    tokens = np.fromfile(directory / "tokens.bin", dtype="<i8").reshape(1, -1)
    noise = np.fromfile(directory / "noise.bin", dtype="<f4").reshape(1, CHUNK, ACTION_DIM)
    return {
        "images": torch.from_numpy(images.copy()),
        "tokens": torch.from_numpy(tokens.astype(np.int32)),
        "noise": torch.from_numpy(noise.copy()),
        "prompt": (directory / "prompt.txt").read_text(),
    }


def load_model(checkpoint: str):
    """LeRobot's PI05Pytorch in FP32, the checkpoint loaded strictly, on eager attention."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.configuration_pi05 import PI05Config
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors.torch import load_file

    config = PreTrainedConfig.from_pretrained(checkpoint)
    if not isinstance(config, PI05Config):
        sys.exit(f"error: expected a pi05 checkpoint configuration; found {type(config).__name__}")
    if config.chunk_size != CHUNK or config.max_action_dim != ACTION_DIM or tuple(config.image_resolution) != (224, 224):
        sys.exit(f"error: expected a pi05 [{CHUNK}, {ACTION_DIM}], 224x224 configuration")
    if config.paligemma_variant != "gemma_2b" or config.action_expert_variant != "gemma_300m":
        sys.exit("error: expected the pi05 gemma_2b/gemma_300m architecture")
    if getattr(config, "rtc_config", None) is not None:
        sys.exit("error: RTC is outside this benchmark")
    config.device, config.dtype, config.num_inference_steps = "cpu", "float32", STEPS
    config.compile_model, config.gradient_checkpointing = False, False
    policy = PI05Policy(config)
    # Upstream from_pretrained catches loading failures; load strictly here.
    state = policy._fix_pytorch_state_dict_keys(load_file(str(Path(checkpoint) / "model.safetensors")), config)
    state = {(key if key.startswith("model.") else "model." + key): value for key, value in state.items()}
    policy.load_state_dict(state, strict=True)
    del state
    core = policy.float().eval().model
    for module in core.modules():
        settings = getattr(module, "config", None)
        if settings is not None and hasattr(settings, "_attn_implementation"):
            settings._attn_implementation = "eager"
    if any(parameter.dtype != torch.float32 for parameter in core.parameters()):
        sys.exit("error: expected FP32 model parameters")
    return core


def timesteps():
    """The timesteps sample_actions runs, in its own arithmetic."""
    dt = -1.0 / STEPS
    return [1.0 + step * dt for step in range(STEPS)]


def bake_rotary_tables(core, positions: int):
    """Each rotary embedding looks its cos and sin up in tables computed here in FP32."""
    rotaries = [module for name, module in core.named_modules() if name.endswith("rotary_emb")]
    if not rotaries:
        sys.exit("error: the model has no rotary embedding to bake")
    for rotary in rotaries:
        with torch.no_grad():
            cos, sin = rotary(torch.zeros(1, positions, 1), torch.arange(positions)[None])
        rotary.register_buffer("cos_table", cos[0].clone(), persistent=False)
        rotary.register_buffer("sin_table", sin[0].clone(), persistent=False)

        def lookup(self, x, position_ids):
            return self.cos_table[position_ids].to(x.dtype), self.sin_table[position_ids].to(x.dtype)

        rotary.forward = lookup.__get__(rotary)
    return len(rotaries)


def match_vai_weights(core, step):
    """Folds into the weights what vAi's loader folds (models/*/pi05/lerobot-weights.h), in FP32:

      - the language model's RMSNorm scales as 1 + w;
      - the action expert's AdaRMS: every norm's dense on every step's condition, the rows
        [1 + scale, shift, gate] looked up by the step, so the 37 dense projections leave the graph;
      - SigLIP's patch bias added into its position embedding.

    The IR then holds the values vAi uploads, each rounded to FP16 once."""
    from lerobot.policies.pi_gemma import PiGemmaRMSNorm

    norms = adaptive = 0
    for module in core.modules():
        if not isinstance(module, PiGemmaRMSNorm):
            continue
        if module.dense is None:
            module.register_buffer("folded_scale", (1.0 + module.weight.detach().float()).clone(), persistent=False)

            def plain(self, x, cond=None):
                return (self._norm(x) * self.folded_scale).type_as(x), None

            module.forward = plain.__get__(module)
            norms += 1
        else:
            with torch.no_grad():
                rows = module.dense(step.conditions.float())  # [steps, 1, 3 * dim]
                rows[..., : module.dim] += 1.0
            module.register_buffer("modulation", rows.clone(), persistent=False)
            current = step.current

            def conditioned(self, x, cond=None):
                scale, shift, gate = self.modulation[current["step"]][0].unsqueeze(1).chunk(3, dim=-1)
                return (self._norm(x) * scale + shift).to(x.dtype), gate.to(x.dtype)

            module.forward = conditioned.__get__(module)
            adaptive += 1

    embeddings = core.paligemma_with_expert.paligemma.model.vision_tower.vision_model.embeddings
    with torch.no_grad():
        embeddings.position_embedding.weight += embeddings.patch_embedding.bias[None]
    embeddings.patch_embedding.bias = None
    print(f"vAi's weights: {norms} RMSNorm scales folded, {adaptive} AdaRMS tables, SigLIP's patch bias folded", flush=True)
    return {"rms_scales": norms, "adarms_tables": adaptive, "patch_bias_folded": True}


def no_mask(allowed):
    """The additive mask of an attention that masks nothing, which fits any length.

    pi0.5's prefix and its actions attend to everything before them and to each other, so an
    unpadded observation leaves no pair masked, whatever its shapes."""
    if not bool(allowed.all()):
        sys.exit("error: the model masks attention between valid tokens; the graphs have no mask for it")
    return torch.zeros(1, 1, 1, 1)


class Vision(nn.Module):
    """The images to the prefix's image embeddings, the cameras in order."""

    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, images):
        features = self.core.paligemma_with_expert.embed_image(images)  # [cameras, 256, 2048]
        return features.reshape(1, -1, features.shape[-1])


class Prefix(nn.Module):
    """The image embeddings and the prompt to the language model's K/V cache."""

    def __init__(self, onnx_export, core, tokens: int):
        super().__init__()
        self.core = core
        image_masks = [torch.ones(1, dtype=torch.bool) for _ in range(CAMERAS)]
        token_masks = torch.ones(1, tokens, dtype=torch.bool)
        with torch.no_grad():
            # Only the masks matter here: what embed_prefix makes of them is the same for any input.
            dummy = [torch.zeros(1, 3, 224, 224)] * CAMERAS
            _, padding, attention = core.embed_prefix(dummy, image_masks, torch.zeros(1, tokens, dtype=torch.long), token_masks)
        self.register_buffer("mask", no_mask(onnx_export.attention_mask(padding, attention)))

    def forward(self, image_features, tokens):
        core = self.core
        # embed_prefix without its vision path: the image embeddings, then the prompt's.
        language = core.paligemma_with_expert.embed_language_tokens(tokens.long())
        embeddings = torch.cat((image_features, language), dim=1)
        _, cache = core.paligemma_with_expert.forward(
            attention_mask=self.mask,
            position_ids=torch.arange(embeddings.shape[1])[None],
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        return tuple(value for layer in cache.layers for value in (layer.keys, layer.values))


class Step(nn.Module):
    """One Euler step of the action expert, against the prefix's K/V cache."""

    def __init__(self, onnx_export, core):
        super().__init__()
        self.core = core
        self.cache_from_tensors = onnx_export.cache_from_tensors
        with torch.no_grad():
            conditions = []
            for time in timesteps():
                *_, condition = core.embed_suffix(torch.zeros(1, CHUNK, ACTION_DIM), torch.tensor([time], dtype=torch.float32))
                conditions.append(condition)
            _, padding, attention, _ = core.embed_suffix(torch.zeros(1, CHUNK, ACTION_DIM), torch.ones(1))
        self.register_buffer("conditions", torch.stack(conditions))  # [steps, 1, width]
        self.register_buffer("mask", no_mask(onnx_export.attention_mask(padding, attention)))
        self.dt = -1.0 / STEPS
        self.current = {}  # the step being traced, for the AdaRMS tables of --vai-weights

    def forward(self, x_t, step, *values):
        core = self.core
        self.current["step"] = step
        # embed_suffix without its time path: the condition is the step's, from the table.
        embeddings = core.action_in_proj(x_t)
        condition = self.conditions[step][0]
        prefix = values[0].shape[2]  # the actions' positions follow the prefix's
        outputs, _ = core.paligemma_with_expert.forward(
            attention_mask=self.mask,
            position_ids=torch.arange(prefix, prefix + x_t.shape[1])[None],
            past_key_values=self.cache_from_tensors(values),
            inputs_embeds=[None, embeddings],
            use_cache=False,
            adarms_cond=[None, condition],
        )
        velocity = core.action_out_proj(outputs[1].to(torch.float32))
        return x_t + self.dt * velocity


def max_abs(a, b) -> float:
    return float((torch.as_tensor(a).float() - torch.as_tensor(b).float()).abs().max())


def gate(errors: dict, scales: dict, what: str) -> None:
    """Exits when an error is past its bound: absolute for the actions, relative for the K/V."""
    failed = []
    for name, error in errors.items():
        if name == "actions":
            bound, ok = f"{ACTIONS_ATOL}", error <= ACTIONS_ATOL
        else:
            bound, ok = f"{CACHE_RTOL} x {scales[name]:.3g}", error <= CACHE_RTOL * scales[name]
        print(f"  {what}, {name}: max abs error {error:.3g} (bound {bound})", flush=True)
        if not ok:
            failed.append(name)
    if failed:
        sys.exit(f"error: {what} differ past the bounds in {failed}")


def cache_errors(got, want, names):
    """The largest error over the K/V tensors, and over the Ks and the Vs apart."""
    errors, scales = {"keys": 0.0, "values": 0.0}, {"keys": 0.0, "values": 0.0}
    for name, a, b in zip(names, got, want):
        kind = "keys" if name[0] == "K" else "values"
        errors[kind] = max(errors[kind], max_abs(a, b))
        scales[kind] = max(scales[kind], float(torch.as_tensor(b).abs().max()))
    return errors, scales


def denoise(step, noise, cache):
    actions = noise
    for i in range(STEPS):
        actions = step(actions, torch.tensor([i]), *cache)
    return actions


def convert(module, example: dict, shapes: dict, outputs: list[str]):
    """The traced module as an OpenVINO model taking the shapes given, its inputs and outputs named."""
    import openvino as ov

    with torch.no_grad():
        converted = ov.convert_model(module, example_input=tuple(example.values()))
    converted.reshape({i: ov.PartialShape(shapes[name]) for i, name in enumerate(example)})
    for port, name in zip(converted.inputs, example):
        port.get_tensor().set_names({name})
    if len(converted.outputs) != len(outputs):
        sys.exit(f"error: the converted model has {len(converted.outputs)} outputs, expected {len(outputs)}")
    for port, name in zip(converted.outputs, outputs):
        port.get_tensor().set_names({name})
    return converted


def check_openvino(models, cases: dict, cache_names: list[str]):
    """The converted models on OpenVINO's CPU device in FP32 against the modules, at each case's shapes."""
    import openvino as ov

    core = ov.Core()
    vision, prefix, step = models

    def compiled(model):
        return core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})

    run = compiled(vision)
    features = [run({"images": inputs["images"].numpy()})[0].copy() for inputs, *_ in cases.values()]
    del run  # before the next model takes its memory
    run = compiled(prefix)
    caches = []
    for (inputs, *_), image_features in zip(cases.values(), features):
        result = run({"image_features": image_features, "tokens": inputs["tokens"].numpy()})
        caches.append({name: result[run.output(name)].copy() for name in cache_names})
    del run
    run = compiled(step)
    all_errors = {}
    for (case, (inputs, want_cache, want_actions)), cache in zip(cases.items(), caches):
        x = inputs["noise"].numpy()
        for i in range(STEPS):
            x = run({"x_t": x, "step": np.array([i], dtype=np.int64)} | cache)[run.output("x_next")]
        errors, scales = cache_errors(cache.values(), want_cache, cache_names)
        errors["actions"] = max_abs(x, want_actions)
        gate(errors, scales, f"the OpenVINO CPU models vs the modules, {case}")
        all_errors[case] = errors
    return all_errors


def fp16_ports(model, inputs=(), outputs=()):
    """The model with the named inputs and outputs in FP16, so what passes between the graphs is too."""
    import openvino as ov
    from openvino.preprocess import PrePostProcessor

    ports = PrePostProcessor(model)
    for name in inputs:
        ports.input(name).tensor().set_element_type(ov.Type.f16)
    for name in outputs:
        ports.output(name).tensor().set_element_type(ov.Type.f16)
    return ports.build()


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, help=f"LeRobot checkpoint folder (default: ckpts/pi05/lerobot/{SIZE})")
    parser.add_argument("--out", type=Path, help=f"where the bundle goes (default: benchmarks/pi05/{SIZE}/openvino)")
    parser.add_argument("--force", action="store_true", help="overwrite a bundle already there")
    parser.add_argument(
        "--skip-openvino-check",
        action="store_true",
        help="save without running the converted models on the CPU, which compiles them a second time",
    )
    parser.add_argument(
        "--vai-weights",
        action="store_true",
        help="fold into the weights what vAi's loader folds: RMSNorm's 1 + w, the expert's AdaRMS tables, "
        "SigLIP's patch bias (default: LeRobot's weights as they are)",
    )
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"), help="C++23 compiler for the input helper")
    args = parser.parse_args()

    import openvino as ov

    data = args.data_root.resolve()
    checkpoint = (args.checkpoint or data / "ckpts/pi05/lerobot" / SIZE).resolve()
    out = (args.out or data / "benchmarks/pi05" / SIZE / "openvino").resolve()
    versions = {name: importlib.metadata.version(name) for name in (*PINNED, "openvino")}
    for name, expected in PINNED.items():
        if versions[name].split("+", 1)[0] != expected:
            sys.exit(f"error: {name} {expected} required; found {versions[name]}")
    if not versions["openvino"].startswith(OPENVINO_VERSION):
        print(f"warning: OpenVINO {versions['openvino']}, the bench is measured with {OPENVINO_VERSION}")
    existing = [name for name in ARTIFACTS if (out / name).exists()]
    if existing and not args.force:
        sys.exit(f"error: {out} already holds {existing}; pass --force to overwrite")
    for path in (checkpoint / "model.safetensors", checkpoint / "config.json", data / "tokenizers/paligemma/tokenizer.json"):
        if not path.is_file():
            sys.exit(f"error: missing {path} (see benchmarks/pi05/README.md)")

    onnx_export = load_onnx_export()
    compiler = onnx_export.check_cpp23_compiler(args.cxx)
    with tempfile.TemporaryDirectory(prefix="pi05-inputs-") as directory:
        inputs = prepare_inputs(onnx_export, compiler, data, Path(directory))
    images, tokens, noise = inputs["images"], inputs["tokens"], inputs["noise"]
    T = tokens.shape[1]
    print(f"observation: {CAMERAS} cameras, {T} prompt tokens", flush=True)

    core = load_model(str(checkpoint))
    print("[1/4] LeRobot's sample_actions, FP32", flush=True)
    with torch.no_grad():
        reference = core.sample_actions(
            [images[i : i + 1] for i in range(CAMERAS)],
            [torch.ones(1, dtype=torch.bool)] * CAMERAS,
            tokens.long(),
            torch.ones(1, T, dtype=torch.bool),
            noise=noise.clone(),
            num_steps=STEPS,
        )

    print("[2/4] the modules against it", flush=True)
    vision = Vision(core).eval()
    prefix = Prefix(onnx_export, core, T).eval()
    step = Step(onnx_export, core).eval()
    folded = match_vai_weights(core, step) if args.vai_weights else None
    rotaries = bake_rotary_tables(core, MAX_POSITIONS)
    with torch.no_grad():
        image_features = vision(images)
        cache = prefix(image_features, tokens)
        actions = denoise(step, noise.clone(), cache)
    layers = len(cache) // 2
    prefix_length = image_features.shape[1] + T
    if any(tuple(value.shape) != (1, 1, prefix_length, 256) for value in cache):
        sys.exit("error: unexpected pi05 K/V cache shape")
    cache_names = [kind + str(layer) for layer in range(layers) for kind in ("K", "V")]
    module_errors = {"actions": max_abs(actions, reference)}
    gate(module_errors, {}, "the modules vs sample_actions")

    print("[3/4] converting", flush=True)
    shapes = {
        "images": [DYNAMIC, 3, 224, 224],
        "image_features": [1, DYNAMIC, image_features.shape[2]],
        "tokens": [1, DYNAMIC],
        "x_t": [1, DYNAMIC, ACTION_DIM],
        "step": [1],
    } | {name: [1, 1, DYNAMIC, 256] for name in cache_names}
    vision_ov = convert(vision, {"images": images}, shapes, ["image_features"])
    prefix_ov = convert(prefix, {"image_features": image_features, "tokens": tokens}, shapes, cache_names)
    step_example = {"x_t": noise.clone(), "step": torch.tensor([0])} | dict(zip(cache_names, cache))
    step_ov = convert(step, step_example, shapes, ["x_next"])

    openvino_errors = {}
    if not args.skip_openvino_check:
        print("[4/4] the converted models on the CPU, FP32", flush=True)
        # At the bench's shapes, and at others: one camera, half the prompt, half the actions.
        other = {"images": images[:1], "tokens": tokens[:, : T // 2], "noise": noise[:, : CHUNK // 2]}
        with torch.no_grad():
            core.config.chunk_size = CHUNK // 2
            other_reference = core.sample_actions(
                [other["images"]],
                [torch.ones(1, dtype=torch.bool)],
                other["tokens"].long(),
                torch.ones(1, T // 2, dtype=torch.bool),
                noise=other["noise"].clone(),
                num_steps=STEPS,
            )
            core.config.chunk_size = CHUNK
            other_cache = prefix(vision(other["images"]), other["tokens"])
        cases = {
            "the bench's shapes": (inputs, cache, actions),
            "other shapes": (other, other_cache, other_reference),
        }
        openvino_errors = check_openvino((vision_ov, prefix_ov, step_ov), cases, cache_names)
    else:
        print("[4/4] skipped: the converted models are not checked", flush=True)

    # After the checks, which compare in FP32. images, x_t and x_next stay FP32, the host's side.
    vision_ov = fp16_ports(vision_ov, outputs=["image_features"])
    prefix_ov = fp16_ports(prefix_ov, inputs=["image_features"], outputs=cache_names)
    step_ov = fp16_ports(step_ov, inputs=cache_names)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.txt").unlink(missing_ok=True)  # a bundle being rewritten is not ready
    ov.save_model(vision_ov, out / "vision.xml", compress_to_fp16=True)
    ov.save_model(prefix_ov, out / "prefix.xml", compress_to_fp16=True)
    ov.save_model(step_ov, out / "step.xml", compress_to_fp16=True)

    metadata = {
        "model": "pi0.5 LIBERO",
        "checkpoint": str(checkpoint),
        "input_shapes": shapes,
        "max_positions": MAX_POSITIONS,
        "denoise_steps": STEPS,
        "action_dim": ACTION_DIM,
        "layers": layers,
        "timesteps": timesteps(),
        "rotary_tables": rotaries,
        "precision": "FP16 weights, image features and K/V cache; FP32 rotary and AdaRMS condition tables computed at export",
        "vai_weights": folded,
        "check": {
            "cameras": CAMERAS,
            "action_chunk": CHUNK,
            "prompt": inputs["prompt"],
            "prompt_tokens": int(T),
            "modules_vs_sample_actions_max_abs": module_errors,
            "openvino_cpu_vs_modules_max_abs": openvino_errors,
        },
        "versions": versions,
        "vai_commit": git_commit(),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # 0 for what the graphs take any of: the cameras, the actions, the prompt's and the prefix's length.
    config = [CONFIG_VERSION, 0, 0, STEPS, ACTION_DIM, 0, layers, 0]
    (out / "config.txt").write_text(" ".join(map(str, config)) + "\n")
    print(f"{out}: {', '.join(ARTIFACTS)}")


if __name__ == "__main__":
    main()
