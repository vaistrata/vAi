"""The bench's observation through Isaac-GR00T's own GR00T N1.7 policy, in FP32.

Shared by reference.py and export-openvino.py, so the reference and the OpenVINO graphs
see the same inputs. The values mirror common/vla-config.h and common/bench-inputs.h:

    embodiment  xdof_relative_eef_relative_joint: three cameras at two moments
    chunk       40 actions (the checkpoint's action horizon), 4 denoise steps
    cameras     data/images/cam_high.jpg, cam_left_wrist.jpg, cam_right_wrist.jpg, camera c of
                every moment being the c-th, each first padded to the dataset's 320x240
    task        the bench's, through the policy's own processor
    state       already normalized: 0.1 .. 0.6, zero-padded to 132, given to the model as it
                is, past the processor's normalization, as the vAi bench gives it
    noise       torch.randn with seed 0, [1, 40, 132]

The policy is Isaac-GR00T's (https://github.com/NVIDIA/Isaac-GR00T, run from its checkout:
--isaac). Gr00tPolicy loads its model in bfloat16; run() reloads it in FP32 and keeps the
processor's outputs in FP32, so nothing on the way is rounded to bfloat16.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA = REPO_ROOT / "data"
CKPT = DATA / "ckpts/gr00t17/nvidia/3B"  # nvidia/GR00T-N1.7-3B, as models/production/gr00t17/nvidia-weights.h
OUT_DIR = DATA / "benchmarks/gr00t17/3B"

# vlaConfigs::xdof in common/vla-config.h.
EMBODIMENT = "xdof_relative_eef_relative_joint"
CHUNK = 40
STEPS = 4
FRAME_SIZE = (320, 240)  # Embodiment::frameSize in models/production/gr00t17/config.h: width, height
# Embodiment::state in config.h: the raw state keys the processor takes, and their widths.
STATE_KEYS = {
    "left_wrist_eef": 9,
    "right_wrist_eef": 9,
    "left_gripper_pos": 1,
    "right_gripper_pos": 1,
    "left_joint_pos": 6,
    "right_joint_pos": 6,
}
EEF_IDENTITY = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # position 0, rotation 6D identity

# common/bench-inputs.h.
CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
TASK = "Take the shoe with patterned bottom from the table and place it on the mat"
STATE_WIDTH = 132
STATE = [0.1 * (i + 1) for i in range(6)] + [0.0] * (STATE_WIDTH - 6)
SEED = 0


def suffix() -> str:
    """<embodiment>_<chunk>_<steps>.bin, as VlaConfig::suffix() names the files."""
    return f"{EMBODIMENT}_{CHUNK}_{STEPS}.bin"


def add_isaac_to_path(isaac: Path) -> None:
    """Isaac-GR00T's checkout: its gr00t package, and its scripts/ and examples/ by path."""
    isaac = isaac.resolve()
    if not (isaac / "gr00t/model/gr00t_n1d7").is_dir():
        sys.exit(f"error: {isaac} is not an Isaac-GR00T checkout with GR00T N1.7 (gr00t/model/gr00t_n1d7)")
    sys.path.insert(0, str(isaac))


@dataclass
class Run:
    """One prediction of the policy, and what it was given."""

    model: object  # Gr00tN1d7, FP32, eval
    backbone_inputs: dict  # input_ids, attention_mask, pixel_values, image_grid_thw
    action_inputs: dict  # state (the bench's), embodiment_id
    backbone_features: object  # [1, T, 2048], the backbone's output before the action head's VLLN
    vl_embs: object  # [1, T, 2048], after VLLN and the VL self-attention
    state_features: object  # [1, 1, 1536]
    noise: object  # [1, CHUNK, 132]
    actions: object  # [1, CHUNK, 132], normalized


def load_policy(device: str):
    """Gr00tPolicy for the bench's embodiment, its model reloaded in FP32."""
    import torch
    from transformers import AutoModel

    import gr00t.model  # noqa: F401  registers Gr00tN1d7 with AutoModel
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    if not CKPT.is_dir():
        sys.exit(f"error: no checkpoint in {CKPT}; see benchmarks/gr00t17/README.md")

    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.resolve(EMBODIMENT), model_path=str(CKPT), device="cpu")
    # Gr00tPolicy casts the model to bfloat16, which also rounds the non-persistent RoPE
    # frequencies: load it again in FP32 instead of casting back.
    del policy.model
    gc.collect()
    policy.model = AutoModel.from_pretrained(CKPT).eval().to(device=device, dtype=torch.float32)

    config = policy.model.action_head.config
    if config.action_horizon != CHUNK:
        sys.exit(f"error: the checkpoint's action horizon is {config.action_horizon}, the bench's chunk {CHUNK}")
    if config.max_state_dim * config.state_history_length != STATE_WIDTH:
        sys.exit(f"error: the checkpoint's state is {config.max_state_dim} x {config.state_history_length} wide")
    if config.strict_action_padding_mask:
        sys.exit("error: the checkpoint asks for strict action padding masks, which the benches do not apply")
    policy.model.action_head.num_inference_timesteps = STEPS
    return policy


def load_frame(name: str) -> np.ndarray:
    """A bench camera as the embodiment's dataset stored it: fit in FRAME_SIZE, padded black."""
    from PIL import Image

    from examples.DROID.utils import resize_with_pad  # the resize vAi's loadFrames reproduces

    pixels = np.asarray(Image.open(DATA / f"images/{name}.jpg").convert("RGB"))
    width, height = FRAME_SIZE
    return resize_with_pad(pixels, height, width)


def observation(policy) -> dict:
    """The bench's observation in Gr00tPolicy's batched format (B = 1)."""
    modality = policy.get_modality_config()
    video_keys = modality["video"].modality_keys
    if len(video_keys) > len(CAMERAS):
        sys.exit(f"error: {EMBODIMENT} takes {len(video_keys)} cameras, the bench has {len(CAMERAS)}")
    moments = len(modality["video"].delta_indices)

    # Camera c at every moment is the bench's c-th image, as framePaths() in vla-config.h.
    video = {
        key: np.stack([load_frame(CAMERAS[c])] * moments)[None]  # [1, T, H, W, 3] uint8
        for c, key in enumerate(video_keys)
    }
    # Raw state for the processor, which the model never sees: run() gives it the bench's
    # normalized state. The wrist poses are the identity, so the processor's pose math stays finite.
    state_keys = list(modality["state"].modality_keys)
    if state_keys != list(STATE_KEYS):
        sys.exit(f"error: {EMBODIMENT}'s state keys are {state_keys}, config.h has {list(STATE_KEYS)}")
    state_horizon = len(modality["state"].delta_indices)
    state = {}
    for key, width in STATE_KEYS.items():
        value = EEF_IDENTITY if width == len(EEF_IDENTITY) and key.endswith("eef") else [0.0] * width
        state[key] = np.tile(np.asarray(value, dtype=np.float32), (1, state_horizon, 1))
    language = {policy.language_key: [[TASK]]}
    return {"video": video, "state": state, "language": language}


@contextmanager
def _patched(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def run(policy, device: str) -> Run:
    """One prediction through Gr00tPolicy.get_action on the bench's observation, with the
    bench's normalized state and the seeded noise; every input and output kept."""
    import torch

    import gr00t.policy.gr00t_policy as gr00t_policy

    model = policy.model
    head = model.action_head
    captured = {}

    torch.manual_seed(SEED)
    noise = torch.randn((1, CHUNK, head.action_dim), dtype=torch.float32, device=device)
    state = torch.tensor(STATE, dtype=torch.float32, device=device).view(1, 1, STATE_WIDTH)

    original_prepare = model.prepare_input

    def prepare_input(inputs):
        backbone_inputs, action_inputs = original_prepare(inputs)
        action_inputs["state"] = state  # the bench's, already normalized
        captured["backbone_inputs"] = dict(backbone_inputs)
        captured["action_inputs"] = dict(action_inputs)
        return backbone_inputs, action_inputs

    original_process = head.process_backbone_output

    def process_backbone_output(backbone_output):
        captured["backbone_features"] = backbone_output["backbone_features"].clone()
        out = original_process(backbone_output)
        captured["vl_embs"] = out["backbone_features"].clone()
        return out

    original_encode = head._encode_features

    def encode_features(backbone_output, action_input):
        out = original_encode(backbone_output, action_input)
        captured["state_features"] = out["state_features"].clone()
        return out

    original_randn = torch.randn

    def randn(*args, **kwargs):  # the action head's initial noise, and nothing else
        size = kwargs.get("size", args[0] if args else None)
        if size is not None and tuple(size) == tuple(noise.shape):
            return noise.clone().to(dtype=kwargs.get("dtype", noise.dtype))
        return original_randn(*args, **kwargs)

    original_get_action = model.get_action

    def get_action(*args, **kwargs):
        out = original_get_action(*args, **kwargs)
        captured["actions"] = out["action_pred"].float().clone()
        return out

    # Gr00tPolicy rounds the processor's outputs to bfloat16 before the model: keep FP32.
    def to_fp32(value, dtype):
        return value if dtype != torch.bfloat16 else _rec_to_dtype(value, dtype=torch.float32)

    _rec_to_dtype = gr00t_policy._rec_to_dtype

    with (
        _patched(model, "prepare_input", prepare_input),
        _patched(head, "process_backbone_output", process_backbone_output),
        _patched(head, "_encode_features", encode_features),
        _patched(model, "get_action", get_action),
        _patched(gr00t_policy, "_rec_to_dtype", lambda value, dtype: to_fp32(value, dtype)),
        _patched(torch, "randn", randn),
        # The decoding to robot units comes after everything kept here, and fails on the checkpoint's
        # empty absolute statistics of the relative wrist keys.
        _patched(policy.processor, "decode_action", lambda action, embodiment_tag, state=None: {}),
        _patched(policy, "check_action", lambda action: None),
        torch.inference_mode(),
    ):
        policy.get_action(observation(policy))

    missing = {"backbone_inputs", "backbone_features", "vl_embs", "state_features", "actions"} - captured.keys()
    if missing:
        sys.exit(f"error: the policy ran without reaching {sorted(missing)}; is this Isaac-GR00T's N1.7?")

    return Run(
        model=model,
        backbone_inputs=captured["backbone_inputs"],
        action_inputs=captured["action_inputs"],
        backbone_features=captured["backbone_features"],
        vl_embs=captured["vl_embs"],
        state_features=captured["state_features"],
        noise=noise,
        actions=captured["actions"],
    )


def pixels_chw(run: Run):
    """The pixels the model saw, [frames, 3, H, W], from Qwen3-VL's flattened patches.

    The processor stacks each frame twice in time (temporal patch 2) and lays its
    patch_size x patch_size patches out in merge_size x merge_size groups; this undoes it, and
    patchify() redoes it, checked against the processor's pixel_values.
    """
    import torch

    pixel_values = run.backbone_inputs["pixel_values"].float()
    grid = run.backbone_inputs["image_grid_thw"]
    vision = run.model.backbone.model.config.vision_config
    patch, merge, temporal = vision.patch_size, vision.spatial_merge_size, vision.temporal_patch_size
    if not bool((grid[:, 0] == 1).all()):
        sys.exit("error: an image with more than one temporal patch")
    if len(set(map(tuple, grid.tolist()))) != 1:
        sys.exit("error: the frames are not all the same size")
    frames = grid.shape[0]
    gh, gw = int(grid[0, 1]), int(grid[0, 2])
    channels = pixel_values.shape[1] // (temporal * patch * patch)

    x = pixel_values.view(frames, gh // merge, gw // merge, merge, merge, channels, temporal, patch, patch)
    x = x[:, :, :, :, :, :, 0]  # the frame, not its temporal copy
    # [frames, gh/m, gw/m, m_h, m_w, C, p_h, p_w] -> [frames, C, gh/m, m_h, p_h, gw/m, m_w, p_w]
    chw = x.permute(0, 5, 1, 3, 6, 2, 4, 7).reshape(frames, channels, gh * patch, gw * patch)

    if not torch.equal(patchify(chw, patch, merge, temporal), pixel_values):
        sys.exit("error: the pixels do not round-trip through Qwen3-VL's patch layout")
    return chw


def patchify(chw, patch: int, merge: int, temporal: int):
    """[frames, C, H, W] in Qwen3-VL's flattened patches, as its image processor lays them out."""
    # Two splits of three axes rather than one of five: OpenVINO's GPU plugin takes at most 8 axes.
    frames, channels, height, width = chw.shape
    block = merge * patch
    bh, bw = height // block, width // block
    x = chw.reshape(frames, channels, bh, block, bw, block).permute(0, 2, 4, 1, 3, 5)
    x = x.reshape(-1, channels, merge, patch, merge, patch).permute(0, 2, 4, 1, 3, 5)
    x = x.reshape(-1, channels, 1, patch * patch).expand(-1, channels, temporal, patch * patch)
    return x.reshape(-1, channels * temporal * patch * patch)
