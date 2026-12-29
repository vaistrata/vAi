# vAi Benchmarks

Measures vAi against other inference frameworks under the same conditions.
Every comparison framework is optional (CMake leaves out a bench whose framework it cannot find at the pinned release, see `<model>/CMakeLists.txt`; the vAi bench is always built).

<table>
  <thead>
    <tr><th>Bench</th><th>Model</th><th>Measured</th><th>Compared against</th></tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><a href="#llm-benchmarks">LLM</a></td>
      <td><a href="gpt2/README.md">GPT-2</a></td>
      <td>124M</td>
      <td rowspan="3"><a href="SETUP.md#llamacpp">llama.cpp</a></td>
    </tr>
    <tr>
      <td><a href="llama3/README.md">Llama 3</a></td>
      <td>3.2-1B, 3.2-3B</td>
    </tr>
    <tr>
      <td><a href="gemma3/README.md">Gemma 3</a></td>
      <td>270M, 1B, 4B as text</td>
    </tr>
    <tr>
      <td><a href="#vla-benchmarks">VLA</a></td>
      <td><a href="pi05/README.md">pi0.5</a></td>
      <td>LIBERO</td>
      <td><a href="SETUP.md#vlacpp">vla.cpp</a> and <a href="SETUP.md#tensorrt-edge-llm">TensorRT Edge-LLM</a> on NVIDIA, <a href="SETUP.md#migraphx">MIGraphX</a> on AMD</td>
    </tr>
  </tbody>
</table>

Where a bench's `--size` takes more than the ones measured, the model's README lists them.

## Building and running

Each bench lives in `<model>/`, with its own README and `CMakeLists.txt` and one folder per framework (`vai/`, `llama.cpp/`, ...).

Everything a bench reads sits under the repository's `data/`, the path the build compiles in: checkpoints in `data/ckpts/`, tokenizers in `data/tokenizers/`, and files converted for the comparison frameworks in `data/benchmarks/<model>/`; the model's README lists the exact files. Getting a checkpoint in place is covered by the weights header under `models/production/<model>/` and, where there is one, the model's documentation page, not here.

Install the comparison frameworks first, as in [SETUP.md](SETUP.md): CMake looks for them when it configures, and leaves out a bench whose framework it does not find at the pinned release. After installing one later, configure again.

```bash
# Default compiler older than GCC 14 / Clang 18: add -DCMAKE_CXX_COMPILER=g++-14 (see SETUP.md)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DVAI_BUILD_BENCH=ON
cmake --build build --config Release
```

The benches land in `build/bin/` (`build/bin/Release/` with a multi-config generator); running one, and its results: see the model's README, linked from the table above.

With more than one GPU, run every framework on the same one; each bench prints the device it uses.

## LLM benchmarks

- Benches, with their results and how to run them: [GPT-2](gpt2/README.md) · [Llama 3](llama3/README.md) · [Gemma 3](gemma3/README.md), the LLMs under [`models/production/`](../models/production/)
- Comparison framework: [llama.cpp](https://github.com/ggml-org/llama.cpp)

### Requirements

| | Reads | From | Found by (CMake) |
|---|---|---|---|
| vAi | `tokenizer.json` + `.safetensors` | `data/tokenizers/<model>/` and `data/ckpts/<model>/<source>/<size>/`, where the demos read them | always built |
| llama.cpp | `.gguf`, converted from the checkpoint | `data/benchmarks/<model>/<size>/` | `llama_DIR` |

Installing llama.cpp and converting the models: see [SETUP.md](SETUP.md#llm-benchmarks).

### Shared conditions

#### Measurement

Every LLM bench runs the same protocol, once per prompt length N.

| Phase | Runs | Timed |
|---|---|---|
| Warm-up | 1 prefill, 8 decode steps, 1 prefill | Nothing |
| Prefill | 5 times: 1 decode step, then 1 prefill | The prefill |
| Decode | 5 times: 1 prefill, then 128 decode steps | The 128 steps |

- **Before the first length**: one more warm-up at the longest length, 1 prefill and 8 decode steps.
- **Prompt**: the first N tokens of the paragraph in `common/bench-inputs.h`; a BOS token counts toward N (Llama 3, Gemma 3).
- **Model size**: `--size <name>`, the `<size>` folder above; the model's README gives the names and the default.
- **Timed span**: a prefill starts from a cleared cache and uploads its prompt; it ends, as each decode step does, with the sampled token copied to host memory.
- **Reported**: tokens per second (N over the prefill's time, 128 over the decode's), **mean ± SD** of the five runs.

> [!WARNING]
> A result with a large SD is hard to trust. The bench prints a warning under its row.

#### Matched settings

Where llama.cpp's defaults differ from vAi, the bench sets llama.cpp to match. Where vAi's own default differs too, its column says so.

| | vAi | llama.cpp default | llama.cpp in the bench |
|---|---|---|---|
| Context | 4096 tokens, with `maxRuntimeContext`; its default is the trained context. GPT-2: 1024, its trained context | 512 tokens | The same as vAi, with `n_ctx` |
| Prefill | The whole prompt in one forward. Gemma 3's default is 512-token chunks, so its bench sets `prefillChunk` | 512-token chunks | One forward, with `n_ubatch = n_ctx` |
| Token embedding | On the GPU | On the CPU | On the GPU, with `tensor_buft_overrides` |
| Sampling | Top-k 40, then a draw at T = 1, on the GPU | On the CPU | On the GPU, with a sampler chain: top-k 40, then a T = 1 draw |
| Precision | FP16 weight matrices and KV cache, FP32 norm coefficients. FP32 activations, with `oDefaultDtype`; its default is FP16 | The same, with F32 activations | The default |

### Where the frameworks differ

What the benches leave to each framework, to keep in mind when reading the results.

| | vAi | llama.cpp |
|---|---|---|
| Cooperative matrices | `KHR_cooperative_matrix` | `NV_cooperative_matrix2` where the driver exposes it, otherwise `KHR_cooperative_matrix` on the GPUs it allows |
| Command submission | One command buffer per forward, recorded when the input shape changes and then submitted whole; later calls only resubmit it | Recorded on every call and submitted in chunks as it is recorded, so recording overlaps GPU work |
| Sums inside a kernel | Attention in FP32; Linear in FP16 at prefill, FP32 at decode. Some AMD and Intel kernels differ | Attention scores in F32, output in F16; Linear in F16 at prefill, F32 at decode |

## VLA benchmarks

- Benches, with their results and how to run them: [pi0.5](pi05/README.md)
- Comparison frameworks: [vla.cpp](https://github.com/VinRobotics/vla.cpp) and [TensorRT Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) on NVIDIA, [MIGraphX](https://github.com/ROCm/AMDMIGraphX) on AMD

### Requirements

vAi reads the checkpoint where the demos do, the tokenizer from `data/tokenizers/paligemma/` and the weights from `data/ckpts/<model>/lerobot/<size>/`. The comparison frameworks read files converted from it, in `data/benchmarks/<model>/<size>/`. The model's README lists the exact files. Installing the comparison frameworks, which run on Linux only, and making their model files: see [SETUP.md](SETUP.md#vla-benchmarks).

| | Format | Found by (CMake) |
|---|---|---|
| vAi | `tokenizer.json` + `.safetensors` | always built |
| vla.cpp | `.gguf` | `vla_ROOT` |
| TensorRT Edge-LLM | TensorRT engines | `TensorRTEdgeLLM_ROOT` |
| MIGraphX | FP16 ONNX bundle | `migraphx_DIR` |

### Shared conditions

#### Measurement

Whatever the framework, the VLA benches share one code skeleton (`runVLABench` in `common/bench-utils.h`) and one measurement protocol.

| | Shared condition |
|---|---|
| Input | `common/bench-inputs.h`: the camera images, the task and the robot state; the noise and the preprocessed images come from the model's reference script when it has written them |
| Warmup | 3 predictions |
| Measurement | 20 predictions, each timed from uploading its host inputs to the complete action chunk in host memory |
| Reported | Milliseconds per prediction, **mean ± SD**, and the fastest; the maximum absolute error against the reference |

#### Matched settings

vAi and the framework it is compared with run the same configuration, a `VlaConfig` in `<model>/common/vla-config.h`: the checkpoint size, the policy, the cameras, the action chunk and the denoise steps. The comparison bench always runs its own; the vAi bench picks it with `--comparison <framework>`.

| | Matched how |
|---|---|
| Policy | The checkpoint's own LeRobot policy, which puts the discretized robot state in the prompt |
| Action chunk, denoise steps | The framework's: vAi runs whichever the configuration names |
| Noise, images | The reference's, read by every bench, so the comparison covers the model, not the image preprocessing |

### Where the frameworks differ

What the benches leave to each framework, to keep in mind when reading the results.

| | vAi | vla.cpp | TensorRT Edge-LLM | MIGraphX |
|---|---|---|---|---|
| GPU API | Vulkan | CUDA (ggml) | CUDA (TensorRT) | HIP (ROCm 10.1) |
| Precision | FP16 weights, K/V cache and block branches; FP32 vision accumulation and vision / language residuals; FP16 action expert residual | Framework-specific | Framework-specific | As exported, then as MIGraphX compiles it |
| Action output | Normalized | Un-normalized | Normalized | Normalized |
