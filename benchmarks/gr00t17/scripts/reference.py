#!/usr/bin/env python3
"""Isaac-GR00T GR00T N1.7 FP32 reference for the GR00T benches' observation (isaac_policy.py).

The observation goes through Isaac-GR00T's own Gr00tPolicy: its processor for the frames and
the prompt, the bench's normalized state past it, and torch's seeded noise. Written as
little-endian FP32 to data/benchmarks/gr00t17/3B/, each named <kind>_<embodiment>_<chunk>_<steps>.bin:

    reference   the action head's normalized [chunk, 132] actions
    noise       the [chunk, 132] noise they start from
    images      the [frames, 3, H, W] pixels the model saw, CHW in [-1, 1]

The benches take all three, so they compare the model alone, not the image preprocessing.
Run from the repository root, in Isaac-GR00T's environment (see benchmarks/gr00t17/README.md):

    python benchmarks/gr00t17/scripts/reference.py --isaac <Isaac-GR00T checkout>
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isaac_policy as isaac  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--isaac", type=Path, required=True, help="Isaac-GR00T checkout")
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device of the FP32 model (default cpu: the 3B model takes about 13 GB in FP32)",
    )
    args = parser.parse_args()

    isaac.add_isaac_to_path(args.isaac)
    policy = isaac.load_policy(args.device)
    run = isaac.run(policy, args.device)

    actions = run.actions[0]
    noise = run.noise[0]
    pixels = isaac.pixels_chw(run)
    lo, hi = float(pixels.min()), float(pixels.max())
    if lo < -1.0 - 1e-5 or hi > 1.0 + 1e-5:
        sys.exit(f"error: the pixels span [{lo:.4f}, {hi:.4f}], not SigLIP's [-1, 1]")

    isaac.OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = isaac.suffix()
    reference = isaac.OUT_DIR / f"reference_{suffix}"
    actions.cpu().numpy().astype("<f4").tofile(reference)
    # The benches start from this noise: sampleNoise does not reproduce torch's RNG.
    noise.float().cpu().numpy().astype("<f4").tofile(isaac.OUT_DIR / f"noise_{suffix}")
    # And from these pixels: the processor's resizes are not exactly vAi's.
    pixels.float().cpu().numpy().astype("<f4").tofile(isaac.OUT_DIR / f"images_{suffix}")

    tokens = run.backbone_inputs["input_ids"][0]
    image_tokens = int((tokens == policy.model.backbone.model.config.image_token_id).sum())
    print(
        f"{reference}: {tuple(actions.shape)}, {pixels.shape[0]} frames of "
        f"{pixels.shape[3]}x{pixels.shape[2]}, {image_tokens} + {tokens.numel() - image_tokens} prompt tokens"
    )


if __name__ == "__main__":
    main()
