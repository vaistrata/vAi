# GR00T N1.7 LIBERO benchmarks

The vAi and TensorRT Edge-LLM benches predict one normalized action chunk from the same two camera views, task, robot state and initial noise. Run the commands from the repository root. The vAi bench can run without CUDA or TensorRT.

## Prepare local files

Obtain the following files from their publishers under their respective terms. The scripts do not download model weights or tokenizers.

| Source | Local directory | Files |
|---|---|---|
| [GR00T-N1.7-LIBERO, libero_10](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO/tree/658540327860f93dd2cb9c1ed3e3b10fb792a0eb/libero_10) | `data/ckpts/gr00t17/nvidia/libero_10/` | Both `model-*.safetensors` shards, `model.safetensors.index.json`, `config.json`, `processor_config.json`, `embodiment_id.json`, `statistics.json` |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) | `data/ckpts/gr00t17/nvidia/libero_10/tokenizer/` | `tokenizer.json`, `tokenizer_config.json`, `chat_template.json`, `preprocessor_config.json`, `merges.txt`, `vocab.json` |

Use a Python environment with NumPy, OpenCV and `tokenizers`. To extract the demo observation, also provide PyArrow, PyTorch (CPU is sufficient) and FFmpeg with an AV1 decoder. The following commands fetch only episode 0 of [Isaac-GR00T's LIBERO demo](https://github.com/NVIDIA/Isaac-GR00T/tree/83485ee431d67abd90f3d7032e917df368bef05f/demo_data/libero_demo) and the task list. If you already have the demo, set `demo` to its local directory and skip the curl commands.

```bash
demo=data/benchmarks/gr00t17/libero_demo
rev=83485ee431d67abd90f3d7032e917df368bef05f
src=NVIDIA/Isaac-GR00T/$rev/demo_data/libero_demo
for file in data/chunk-000/episode_000000.parquet videos/chunk-000/observation.images.{image,wrist_image}/episode_000000.mp4; do
    curl --create-dirs -fsSL "https://media.githubusercontent.com/media/$src/$file" -o "$demo/$file"
done
curl --create-dirs -fsSL "https://raw.githubusercontent.com/$src/meta/tasks.jsonl" -o "$demo/meta/tasks.jsonl"
python3 benchmarks/gr00t17/scripts/reference.py --libero-demo "$demo"
```

This extracts the first frame of each view, reads the matching task and state, and draws FP32 noise with PyTorch CPU seed 42. It writes prepared inputs under `data/benchmarks/gr00t17/libero_10/`. To reuse an existing `observation.json` and its two PNGs, omit `--libero-demo`. The input script also accepts `--tokenizer PATH` and falls back to `data/tokenizers/qwen3vl/tokenizer.json` when the checkpoint has no tokenizer.

## Build and run

Install the [build prerequisites](../SETUP.md) and initialize nested submodules. On Linux with NVIDIA, install the [TensorRT SDK and Edge-LLM prerequisites](../SETUP.md#tensorrt-edge-llm). The Python interpreter for the exporter needs TensorRT bindings matching the SDK. Set `PYTHON` to select it. For vAi alone, skip the Edge-LLM setup, export and TRT commands.

```bash
git submodule update --init --recursive
bash benchmarks/scripts/setup-trt-edge-llm.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVAI_BUILD_BENCH=ON -DVAI_BUILD_MODEL_DEMO=OFF
cmake --build build --target bench-gr00t17-vai
build/bin/bench-gr00t17-vai

cmake --build build --target bench-gr00t17-trt
bash benchmarks/gr00t17/scripts/export-trt.sh
build/bin/bench-gr00t17-trt
```

Rerun setup even for a cached v0.12.1 install. It [patches the direct builder](scripts/trt-vl-backbone.patch) to pass decoder block 16 directly to the action head's LayerNorm. The block RMSNorms stay in place. The decoder shares one explicit causal mask so TensorRT 10.16 applies the attention scale once. Existing serialized engines keep the old graph. To retain them, pass `--engine-dir DIR` to the exporter with a new directory and `--engineDir DIR` to the TRT bench.

## Measurement and accuracy

The timer starts with prepared host inputs and ends after all 40 × 132 FP32 action values return to the CPU. vAi runs the [two-net model](../../models/experimental/gr00t17/net.h) with precomputed token IDs. Edge-LLM tokenizes the task inside the timed call and checks its IDs against the prepared prompt before timing. Both use 128 image tokens, 28 other tokens and four denoising steps for this observation.

By default the benches warm up three times and time 20 predictions. Use `--warmup`, `--reps` and `--showActions` to change the run or inspect the output. Without a local reference, the table reports `unverified`. Input preparation does not run a reference model.

For accuracy, place the normalized Isaac-GR00T PyTorch FP32 output for the same observation and noise in `reference_2_40_4.bin` next to `noise_2_40_4.bin`. Both files hold 40 × 132 little-endian floats in row-major order. The benches compare the first 16 rows and 7 columns before timing. An error above `0.002 + 0.001 × abs(reference)` gives a `FAIL` row and exit status 1. The tolerance flags are `--atol` and `--rtol`.

### RTX 5070 Ti

Release build with GCC 14, driver 620.85.02, CUDA 12.8, TensorRT 10.16.1.11 and Edge-LLM v0.12.1. Each cell shows the mean ± sample SD in ms for 20 predictions. Each run used a fresh process. The two TRT rows share the visual and action engines.

| Framework | Run 1 | Run 2 | Run 3 | Maximum absolute error | Outside tolerance |
|---|---:|---:|---:|---:|---:|
| vAi FP16 | 25.74 ± 0.67 | 25.85 ± 2.20 | 26.02 ± 1.92 | 0.0113 | 27/112 |
| Edge-LLM FP16, original | 28.07 ± 0.31 | 28.67 ± 0.62 | 29.03 ± 0.45 | 0.787 | 112/112 |
| Edge-LLM FP16, patched | 29.87 ± 1.59 | 28.94 ± 0.64 | 28.33 ± 0.58 | 0.0141 | 33/112 |

All three rows failed the FP32 tolerance check. The results cover one observation and do not measure task success.

## Sources and terms

Built on NVIDIA Cosmos. See the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) for GR00T and the [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) for its tokenizer. The builder patch modifies NVIDIA's [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM/tree/v0.12.1) under [Apache 2.0](../../LICENSE). The [LIBERO authors](https://github.com/Lifelong-Robot-Learning/LIBERO#license) license the dataset under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local preprocessing crops and resizes the two frames and normalizes the pixels and state.
