#!/usr/bin/env python3
"""Prepare GR00T N1.7 XDOF inputs and optionally compute the CPU FP32 reference.

Pass --reference BENCH to read the exact images and initial noise from
bench-gr00t17-vai and write the normalized actions after four denoising steps.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[3] / "data"
CHECKPOINT = DATA / "ckpts/gr00t17/nvidia/3B"
TOKENIZER = DATA / "tokenizers/qwen3vl/tokenizer.json"
OUT_DIR = DATA / "benchmarks/gr00t17" / CHECKPOINT.name
IMAGE_TOKEN = 151655
XDOF_ID = 27


def prompt_tokens(task, tokenizer, frames, tokens_per_image):
    task = re.sub(r"[^\w\s]", "", task.lower())
    if not task.strip():
        raise ValueError("expected a nonempty task")
    view = "<|vision_start|>" + "<|image_pad|>" * tokens_per_image + "<|vision_end|>"
    prompt = f"<|im_start|>user\n{view * frames}{task}<|im_end|>\n"
    ids = Tokenizer.from_file(str(tokenizer)).encode(prompt, add_special_tokens=False).ids
    ids = np.asarray(ids, dtype="<i4")
    positions = (
        np.arange(frames)[:, None] * (tokens_per_image + 2) + np.arange(tokens_per_image) + 4
    )
    if len(ids) > 1024 or not np.array_equal(np.flatnonzero(ids == IMAGE_TOKEN), positions.ravel()):
        raise ValueError("invalid prompt length or image token positions")
    return ids


def prepare_xdof(checkpoint, tokenizer):
    tag = "xdof_relative_eef_relative_joint"
    if json.loads((checkpoint / "embodiment_id.json").read_text())[tag] != XDOF_ID:
        raise ValueError("expected XDOF projector 27")
    kwargs = json.loads((checkpoint / "processor_config.json").read_text())["processor_kwargs"]
    config = kwargs["modality_configs"][tag]
    keys = [
        "left_wrist_eef",
        "right_wrist_eef",
        "left_gripper_pos",
        "right_gripper_pos",
        "left_joint_pos",
        "right_joint_pos",
    ]
    if (
        config["state"]["modality_keys"] != keys
        or config["video"]["delta_indices"] != [-30, 0]
        or config["action"]["delta_indices"] != list(range(40))
        or not kwargs["use_percentiles"]
    ):
        raise ValueError("unexpected XDOF configuration")
    stats = json.loads((checkpoint / "statistics.json").read_text())[tag]["state"]
    state_bounds = []
    for key, width in zip(keys, (9, 9, 1, 1, 6, 6), strict=True):
        bounds = np.array([stats[key]["q01"], stats[key]["q99"]])
        if bounds.shape == (2, 0) and width == 9:
            bounds = np.zeros((2, width))
        if bounds.shape != (2, width):
            raise ValueError(f"wrong state width for {key}")
        state_bounds.append(bounds)
    low, high = np.concatenate(state_bounds, axis=1)
    if not np.isfinite([low, high]).all() or (low > high).any():
        raise ValueError("invalid XDOF state bounds")
    raw = ((low + high) / 2).astype("<f4")
    raw[:9] = [0.4, 0.2, 0.3, 1, 0, 0, 0, 1, 0]
    raw[9:18] = [0.4, -0.2, 0.3, 0, -1, 0, 1, 0, 0]
    unit = np.full_like(raw, 0.5)
    np.divide(raw - low, high - low, out=unit, where=~np.isclose(high, low))
    state = np.zeros(132, dtype="<f4")
    state[: len(unit)] = np.clip(2 * unit - 1, -1, 1)

    task = "Take the shoe with patterned bottom from the table and place it on the mat"
    ids = prompt_tokens(task, tokenizer, 6, 88)
    if len(ids) != 561:
        raise ValueError("expected 528 image and 33 other tokens")
    return ids, state


def denoise(weights, features, image_mask, state, actions):
    import torch
    import torch.nn.functional as F

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"], weights[name + ".bias"])

    def project(x, name):
        return x @ weights[name + ".W"][XDOF_ID] + weights[name + ".b"][XDOF_ID]

    def norm(x, name):
        return F.layer_norm(x, x.shape[-1:], weights[name + ".weight"], weights[name + ".bias"])

    def block(x, query, context, name):
        def heads(tensor, key):
            return (
                linear(tensor, name + ".attn1.to_" + key)
                .view(-1, 32, x.size(-1) // 32)
                .transpose(0, 1)
            )

        attention = F.scaled_dot_product_attention(
            heads(query, "q"), heads(context, "k"), heads(context, "v")
        )
        x = x + linear(attention.transpose(0, 1).reshape_as(x), name + ".attn1.to_out.0")
        y = (
            norm(x, name + ".norm3")
            if name + ".norm3.weight" in weights
            else F.layer_norm(x, x.shape[-1:])
        )
        y = F.gelu(linear(y, name + ".ff.net.0.proj"), approximate="tanh")
        return x + linear(y, name + ".ff.net.2")

    features = norm(features, "vlln")
    for i in range(4):
        name = f"vl_self_attention.transformer_blocks.{i}"
        query = norm(features, name + ".norm1")
        features = block(features, query, query, name)
    text, images = features[~image_mask], features[image_mask]
    state = project(F.relu(project(state, "state_encoder.layer1")), "state_encoder.layer2")

    log_base = torch.log(torch.tensor(10000.0))
    for t in range(0, 1000, 250):
        phase = t * torch.exp(-log_base * torch.arange(128) / 127)
        condition = torch.cat((phase.cos(), phase.sin()))
        for i in (1, 2):
            condition = F.silu(
                linear(condition, f"model.timestep_encoder.timestep_embedder.linear_{i}")
            )

        phase = t * torch.exp(-torch.arange(768) * (log_base / 768))
        time = torch.cat((phase.sin(), phase.cos())).expand(40, -1)
        x = torch.cat((project(actions, "action_encoder.W1"), time), dim=-1)
        x = project(F.silu(project(x, "action_encoder.W2")), "action_encoder.W3")
        x = torch.cat((state, x + weights["position_embedding.weight"][:40]))
        for i in range(32):
            name = f"model.transformer_blocks.{i}"
            scale, shift = linear(condition, name + ".norm1.linear").chunk(2)
            query = F.layer_norm(x, x.shape[-1:]) * (1 + scale) + shift
            context = (text, query, images, query)[i % 4]
            x = block(x, query, context, name)
        shift, scale = linear(condition, "model.proj_out_1").chunk(2)
        x = F.layer_norm(x[1:], x.shape[-1:], eps=1e-6) * (1 + scale) + shift
        x = linear(x, "model.proj_out_2")
        x = project(F.relu(project(x, "action_decoder.layer1")), "action_decoder.layer2")
        actions = actions + x / 4
    return actions


def reference(args, ids, state):
    import torch
    from safetensors.torch import load_file
    from transformers import Qwen3VLConfig, Qwen3VLModel
    from transformers.modeling_utils import no_init_weights

    model = json.loads((args.checkpoint / "config.json").read_text())
    if (
        model["action_horizon"],
        model["max_action_dim"],
        model["num_inference_timesteps"],
        model["select_layer"],
    ) != (40, 132, 4, 16):
        raise ValueError(
            "expected a GR00T N1.7 checkpoint with 40 actions, 4 steps and 16 decoder layers"
        )
    with TemporaryDirectory() as directory:
        subprocess.run([args.reference, "--referenceInputs", directory], check=True)
        images = np.fromfile(Path(directory) / "images.bin", dtype="<f4").reshape(6, 3, 256, 352)
        noise = np.fromfile(Path(directory) / "noise.bin", dtype="<f4").reshape(40, 132)

    torch.set_num_threads(6)
    config = Qwen3VLConfig.from_pretrained(args.tokenizer.parent, local_files_only=True)
    config.text_config.num_hidden_layers = model["select_layer"]
    config.text_config.dtype = torch.float32
    with no_init_weights():
        backbone = Qwen3VLModel(config).float().eval()
    index = json.loads((args.checkpoint / "model.safetensors.index.json").read_text())
    encoder, head = {}, {}
    for shard in set(index["weight_map"].values()):
        for name, tensor in load_file(args.checkpoint / shard).items():
            if name.startswith("backbone.model.model."):
                encoder[name.removeprefix("backbone.model.model.")] = tensor
            elif name.startswith("action_head."):
                head[name.removeprefix("action_head.")] = tensor.float()
    backbone.load_state_dict(encoder, strict=True)
    backbone.language_model.norm = torch.nn.Identity()

    patches = torch.from_numpy(images).reshape(6, 3, 8, 2, 16, 11, 2, 16)
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(-1, 3, 1, 16, 16)
    tokens = torch.from_numpy(ids).long()
    with torch.inference_mode():
        features = backbone(
            input_ids=tokens[None],
            # Without this mask, Transformers treats repeated image positions as separate sequences.
            attention_mask=torch.ones_like(tokens[None]),
            pixel_values=patches.expand(-1, -1, 2, -1, -1).reshape(-1, 1536),
            image_grid_thw=torch.tensor([[1, 16, 22]] * 6),
            use_cache=False,
        ).last_hidden_state[0]
        actions = denoise(
            head,
            features,
            tokens == IMAGE_TOKEN,
            torch.from_numpy(state[None]),
            torch.from_numpy(noise),
        )
    if (
        actions.shape != (40, 132)
        or actions.dtype != torch.float32
        or not torch.isfinite(actions).all()
    ):
        raise ValueError("expected 40 finite FP32 actions of 132 values each")
    return actions.numpy().astype("<f4", copy=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument(
        "--reference",
        type=Path,
        metavar="BENCH",
        help="compute FP32 actions with inputs from bench-gr00t17-vai",
    )
    args = parser.parse_args()
    ids, state = prepare_xdof(args.checkpoint, args.tokenizer)
    actions = reference(args, ids, state) if args.reference else None
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    ids.tofile(OUT_DIR / "tokens_6_40_4.bin")
    state.tofile(OUT_DIR / "state_6_40_4.bin")
    print(f"XDOF demo with synthetic state and 561 tokens prepared in {OUT_DIR}")
    if actions is not None:
        path = OUT_DIR / "reference_6_40_4.bin"
        actions.tofile(path)
        print(f"Saved normalized FP32 actions to {path}")


if __name__ == "__main__":
    main()
