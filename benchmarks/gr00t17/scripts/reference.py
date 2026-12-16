#!/usr/bin/env python3
"""The GR00T N1.7 LIBERO benches' inputs for their observation (data/benchmarks/gr00t17/libero_10).

The observation - two camera views, the task, the state - is preprocessed here with cv2,
tokenizers and the checkpoint's state bounds, as the model's eval transform, Qwen3-VL prompt
and state normalization do it. Written as little-endian values, each named
<kind>_<views>_<chunk>_<steps>.bin:

    images   the FP32 [views, 3, 256, 256] pixels, CHW in [-1, 1]
    tokens   the INT32 prompt, 64 image tokens for each view
    state    the FP32 [132] state, normalized and zero-padded

The MIGraphX bench takes all three. The TensorRT bench takes the images and the state, and
stops when Edge-LLM's own tokens differ from these.

This script does not run the model. The benches compare their actions with
reference_2_40_4.bin when it is in the folder: the FP32 [40, 132] output of Isaac-GR00T's
Gr00tPolicy.get_action in PyTorch FP32. Only noise_2_40_4.bin, the torch seed 42 noise it
started from, can match it.
"""

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from tokenizers import Tokenizer

DATA = Path(__file__).resolve().parents[3] / "data"
CHECKPOINT = DATA / "ckpts/gr00t17/nvidia/libero_10"
TOKENIZER = DATA / "tokenizers/qwen3vl/tokenizer.json"  # Qwen/Qwen3-VL-2B-Instruct's
OUT_DIR = DATA / "benchmarks/gr00t17/libero_10"
SUFFIX = "2_40_4.bin"
IMAGE_TOKEN = 151655


def observation(path, checkpoint, tokenizer):
    request = json.loads(path.read_text())
    task = re.sub(r"[^\w\s]", "", request["task"].lower())
    if not task.strip():
        raise ValueError("LIBERO requires a nonempty task")
    view = "<|vision_start|>" + "<|image_pad|>" * 64 + "<|vision_end|>"
    prompt = f"<|im_start|>user\n{view}{view}{task}<|im_end|>\n"
    ids = Tokenizer.from_file(str(tokenizer)).encode(prompt, add_special_tokens=False).ids
    ids = np.asarray(ids, dtype="<i4")
    if len(ids) > 1024 or not np.array_equal(
        np.flatnonzero(ids == IMAGE_TOKEN), np.r_[4:68, 70:134]
    ):
        raise ValueError("expected two 64-token images and at most 1024 total tokens")

    frames = []
    for name in ("image", "wrist_image"):
        file = path.parent / request["cameras"][name]
        image = cv2.imread(str(file), cv2.IMREAD_COLOR)
        if image is None or image.shape != (256, 256, 3):
            raise ValueError(f"expected a 256x256 RGB frame in {file}")
        crop = image[6:249, 6:249, ::-1]
        frames.append(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA))
    images = (np.asarray(frames, dtype="<f4") - 127.5) / 127.5

    stats = json.loads((checkpoint / "statistics.json").read_text())["libero_sim"]["state"]
    keys = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
    low, high = (np.concatenate([stats[k][q] for k in keys]) for q in ("q01", "q99"))
    values = np.asarray(request["state"], dtype="<f4")
    if values.shape != (8,) or not np.isfinite(values).all() or not np.all(high > low):
        raise ValueError("invalid LIBERO state or normalization bounds")
    state = np.zeros(132, dtype="<f4")
    state[:8] = (values - low) / (high - low)
    state[:8] = np.clip(2 * state[:8] - 1, -1, 1)
    return images.transpose(0, 3, 1, 2), ids, state


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    args = parser.parse_args()

    images, ids, state = observation(OUT_DIR / "observation.json", args.checkpoint, args.tokenizer)
    for kind, values in (("images", images), ("tokens", ids), ("state", state)):
        file = OUT_DIR / f"{kind}_{SUFFIX}"
        values.tofile(file)
        print(f"saved {file}  {values.dtype} {list(values.shape)}")


if __name__ == "__main__":
    main()
