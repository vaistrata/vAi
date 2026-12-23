# GR00T N1.7 Benchmarks

## Summary

Runs GR00T N1.7 under vAi and OpenVINO on the same Intel GPU and compares the latency of one action prediction: the camera frames, the prompt and the robot state through the backbone and the action head, then an action chunk in 4 denoise steps.

- Checkpoint: the same for both, the base checkpoint `nvidia/GR00T-N1.7-3B`
- Workload: the `xdof_relative_eef_relative_joint` embodiment, as the model's demos run it: three cameras at two moments (six frames of 352 x 256), a 40-action chunk, 4 denoise steps.
- Conditions: [benchmarks/README.md](../README.md#vla-benchmarks).
- vAi: the two-net version in [`models/experimental/gr00t17`](../../models/experimental/gr00t17/net.h), whose prefill and decode each keep their recording.
- OpenVINO: Isaac-GR00T's own model exported as two graphs, a prefill and one denoise step, by [`scripts/export-openvino.py`](scripts/export-openvino.py).

> [!IMPORTANT]
> Every bench checks one prediction against a PyTorch FP32 reference before it times any, when the reference files are in place. It prints the latency with the error either way; a row outside the tolerances is marked FAIL and the bench exits with status 1. Without the files it runs unverified.

## Model preparation

Begin once the checkpoint (`data/ckpts/gr00t17/nvidia/3B/`, as listed in [nvidia-weights.h](../../models/production/gr00t17/nvidia-weights.h)) and the Qwen3-VL tokenizer (`data/tokenizers/qwen3vl/tokenizer.json`) are in place. Download the checkpoint in full: the reference and the export load it through Isaac-GR00T, which reads its processor and statistics files too.

```bash
hf download nvidia/GR00T-N1.7-3B --local-dir data/ckpts/gr00t17/nvidia/3B
hf download Qwen/Qwen3-VL-2B-Instruct tokenizer.json --local-dir data/tokenizers/qwen3vl
```

The benches also read the camera images `data/images/cam_high.jpg`, `cam_left_wrist.jpg` and `cam_right_wrist.jpg`: camera `c` of the embodiment, at every moment, is the `c`-th of them. The vAi bench needs only these files, and the reference below to check its accuracy.

### Isaac-GR00T environment

The reference and the OpenVINO export run NVIDIA's [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) model code, in its own environment (Python 3.12, torch 2.9.0, transformers 4.57.3, as its `pyproject.toml` pins them), with OpenVINO added for the export. Both run on the CPU in FP32: the 3B model alone takes about 13 GB of RAM.

```bash
git clone https://github.com/NVIDIA/Isaac-GR00T ~/Isaac-GR00T
git -C ~/Isaac-GR00T checkout 83485ee431d67abd90f3d7032e917df368bef05f   # the commit the scripts were written against
(cd ~/Isaac-GR00T && uv sync && uv pip install openvino==2026.5.1)
```

### Reference

Every bench checks its prediction against the files [reference.py](scripts/reference.py) writes in `data/benchmarks/gr00t17/3B/`, each little-endian FP32 and named `<kind>_<embodiment>_<chunk>_<steps>.bin`:

| Kind | Shape | Holds |
|---|---|---|
| `reference` | `[chunk, 132]` | The action head's normalized output, before any un-normalization or relative-to-absolute step |
| `noise` | `[chunk, 132]` | The noise the denoising starts from (torch's, seed 0) |
| `images` | `[frames, 3, H, W]` | The pixels the model saw, CHW in `[-1, 1]`; `H x W` is the embodiment's vision input size (256 x 352 for xdof) |

The observation goes through Isaac-GR00T's own `Gr00tPolicy`: its processor for the frames and the prompt, with the bench's state, already normalized, given to the model past the processor's normalization, as the vAi bench gives it. Only the first columns, as many as the embodiment's action keys are wide (32 for xdof), are compared: the rest are padding. Without `noise` a bench samples its own (seed `0`), which no reference can match; without `images` it preprocesses the frames itself, as the demos do.

```bash
(cd ~/Isaac-GR00T && uv run python $OLDPWD/benchmarks/gr00t17/scripts/reference.py --isaac ~/Isaac-GR00T)
```

### OpenVINO bundle

[export-openvino.py](scripts/export-openvino.py) writes the bundle the OpenVINO bench reads to `data/benchmarks/gr00t17/3B/openvino/`: `prefill.xml`/`.bin` and `step.xml`/`.bin` (FP16 weights), `metadata.json` and `config.txt`.

```bash
(cd ~/Isaac-GR00T && uv run python $OLDPWD/benchmarks/gr00t17/scripts/export-openvino.py --isaac ~/Isaac-GR00T)
```

- **The graphs.** Both are built from Isaac-GR00T's model and from the ONNX-friendly pieces of its TensorRT export (`scripts/deployment/trt/export_onnx_n1d7.py`): the cross-K/V DiT with the per-step AdaLN tables of its optimized profile. The ViT runs the frames as a batch. The glue the TensorRT pipeline leaves to PyTorch is in the prefill graph, so a prediction moves no tensor through the host between graphs. That glue is the token embedding, the image scatter, the MRoPE positions and the VLLN.
- **The checks.** Before anything is written, everything is compared in FP32. First the PyTorch modules against `Gr00tPolicy`'s own prediction on the same inputs. Then the converted models, on OpenVINO's CPU device, against the modules. The errors are recorded in `metadata.json`. `--skip-openvino-check` skips the second check, which compiles the FP32 models a second time.
- **The shapes.** The number of frames, their height and width, the prompt length and the action chunk are dynamic, so one bundle takes any of them: up to 1024 pixels a side, 4096 positions and 1024 actions, with a batch of 1. The graphs work the prompt's layout out from its image tokens. A bundle exported with static shapes still runs: its `config.txt` holds its shapes, where a dynamic one has 0.

## Building and running

Build with `-DVAI_BUILD_BENCH=ON`, as in [benchmarks/README.md](../README.md#building-and-running). The OpenVINO bench is built when CMake finds OpenVINO 2026.5. The `openvino` pip package ships its C++ runtime, so the one installed above will do: `-DOpenVINO_DIR=<site-packages>/openvino/cmake`. OpenVINO loads its device plugins from its own library folder: run the bench with that folder (`<site-packages>/openvino/libs` on Windows, the one CMake prints) on `PATH` / `LD_LIBRARY_PATH`.

```bash
build/bin/bench-gr00t17-vai --comparison openvino
build/bin/bench-gr00t17-openvino
```

Run both on the same GPU. OpenVINO's `GPU` device is the first Intel GPU (`GPU.0`). A machine with another GPU too lists it as `GPU.1`, through OpenCL, but OpenVINO's GPU plugin supports Intel GPUs only. vAi asks which GPU to run on when there is more than one: pick the same Intel GPU there.

Each comparison runs one `VlaConfig` from [`common/vla-config.h`](common/vla-config.h), the same on both sides. The comparison bench runs its own; the vAi bench takes it from `--comparison`:

| Comparison | Framework | `VlaConfig` | Embodiment | Frames | Action chunk | Denoise steps |
|---|---|---|---|---:|---:|---:|
| `openvino` | OpenVINO | `xdof` | `xdof_relative_eef_relative_joint` | 3 cameras x 2 | 40 | 4 |

Options:

- `--comparison <name>` (vAi bench): the framework compared with, and so the configuration: `openvino` (default).
- `--device <name>` (OpenVINO bench): another OpenVINO device, such as `GPU.1` or `CPU` (default `GPU`).
- `--bundle <dir>` (OpenVINO bench): another bundle.
- `--inferenceOnly`: time the prediction alone. The inputs are uploaded before it and the actions read back after it, both untimed.
- `--showActions`: print the first five actions after the table.
- `--atol N`, `--rtol N`: the accuracy tolerances (defaults `0.002` and `0.001`).

The first OpenVINO run compiles the graphs for the device and caches them in the bundle's `cache/` folder; later runs load them from there. The table's `image + text` column counts the prompt's image placeholders apart from the rest of the chat template: 528 + the task's tokens for xdof.

### Where the frameworks differ

| | vAi | OpenVINO |
|---|---|---|
| GPU API | Vulkan | OpenCL (OpenVINO GPU plugin) |
| Model | vAi's own implementation, from the checkpoint | Isaac-GR00T's PyTorch model, traced and converted |
| Precision | FP16 weights, the action decoder's output FP32 | FP16 weights; FP16 inference precision, as OpenVINO's GPU plugin picks its kernels |
| Between prefill and denoise | The cross-attention K/V and state features, in VRAM | The same, in device tensors both compiled models share |

## Results

Not measured yet.
