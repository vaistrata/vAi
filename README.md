<p align="center">
  <a href="https://vaistrata.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/vai-logo-dark.svg">
      <img src="docs/assets/logo/vai-logo-light.svg" alt="vAi" width="268">
    </picture>
  </a>
</p>

<p align="center">
  <strong>A cross-platform AI inference engine on Vulkan</strong>
</p>

<p align="center">
  <a href="https://github.com/vaistrata/vAi/actions/workflows/ci.yml"><img src="https://github.com/vaistrata/vAi/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://docs.vaistrata.com"><img src="https://img.shields.io/github/actions/workflow/status/vaistrata/vAi/docs.yml?branch=master&label=wiki" alt="Documentation"></a>
  <img src="https://img.shields.io/badge/release-coming_soon-lightgrey" alt="Release: coming soon">
  <a href="docker/README.md"><img src="https://img.shields.io/badge/Docker-coming_soon-lightgrey?logo=docker&logoColor=white" alt="Docker image: coming soon"></a>
  <a href="python/README.md"><img src="https://img.shields.io/badge/Python-experimental-orange?logo=python&logoColor=white" alt="Python: experimental"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache_2.0-blue" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://docs.vaistrata.com">Documentation</a> |
  <a href="https://docs.vaistrata.com/02-quickstart/">Quick Start</a> |
  <a href="https://docs.vaistrata.com/04-models/">Models</a> |
  <a href="python/README.md">Python</a> |
  <a href="benchmarks/README.md">Benchmarks</a> |
  <a href="https://vaistrata.com">Website</a>
</p>

# vAi

**A cross-platform AI inference engine on Vulkan.** It runs a range of models, including vision, language and multimodal models, in one C++ runtime. Model structure and weight mappings are defined in code, with support for adding operators and GPU kernels.

The graph below defines an MNIST model. The `ConvSequence` definition and weight loading code are in the [full example](examples/mnist/main.cpp).

```cpp
struct Net : public vai::NeuralNet
{
    ConvSequence convX2;
    vai::node::Flatten flatten;
    vai::node::Linear linear;

    Net(const vai::NeuralNetConfig& netCfg)
    : NeuralNet(netCfg)
    , convX2({ 1, 32, 64 }, 3)
    , linear({ .inDim = 7 * 7 * 64, .outDim = 10, .oDtype = vai::Dtype::Fp32 })
    {
        input("in0") - convX2 - flatten - linear - output("out0");
    }
};
```

```cpp
vai::Tensor output;
net({ { "in0", input } }, { { "out0", &output } });
```

## Features

- Portability: Vulkan provides a common execution layer, so supported GPUs use the same model code and API.
- Execution efficiency: GPU commands are reused while execution conditions remain unchanged, reducing repeated CPU work. Kernels are selected for the input shape and device.
- Flexibility: Nodes manage state that changes during inference, such as the KV cache, so one runtime can handle vision models, LLMs, VLMs and VLAs.
- Intuitiveness: Operators are declared as C++ members and connected with `-`, expressing model structure and data flow in code.
- Extensibility: Node subclasses can add [operators and GPU kernels](docs/en/05-build/nodes.md) without modifying the engine core.

## Supported models

Size presets and weight loaders are covered in the [model list](docs/en/04-models/README.md#model-list).

| Model | Task | Example |
|---|---|---|
| MNIST | Image classification | [Quick Start](docs/en/02-quickstart.md) |
| YOLOX | Object detection | [demo.cpp](models/experimental/yolox/demo.cpp) |
| GPT-2 | Text generation | [demo.cpp](models/production/gpt2/demo.cpp) |
| Llama 3.2 | Text generation / multi-turn chat | [demo.cpp](models/production/llama3/demo.cpp), [chat.cpp](examples/chat-llama3/main.cpp) |
| Gemma 3 | Text generation / multi-turn chat (text and image input) | [demo.cpp](models/production/gemma3/demo.cpp), [chat.cpp](examples/chat-gemma3/main.cpp) |
| PaliGemma | Text generation from image and text input | [demo.cpp](models/production/paligemma/demo.cpp) |
| LFM2.5-VL | Text generation from image and text input (experimental) | [demo.cpp](models/experimental/lfm2vl/demo.cpp) |
| π0 | Action chunks from images, instructions and state | [demo.cpp](models/production/pi0/demo.cpp) |
| π0.5 | Action chunks from images, instructions and state | [demo.cpp](models/production/pi05/demo.cpp) |
| ACT | Action chunks from images and state | [demo.cpp](models/production/act/demo.cpp) |
| Whisper | Speech recognition (transcription) | [demo.cpp](models/experimental/whisper/demo.cpp) |

## Build

Requires the Vulkan development libraries and `glslc` (Vulkan SDK), CMake 3.20+ and a C++23 compiler (GCC 14+ on Linux), with Make or Ninja. The default build produces the library and each model's demo (`demo-<model>`). On Linux, prefix the configure command with `CC=gcc-14 CXX=g++-14` to select GCC 14.

```bash
git clone --recursive https://github.com/vaistrata/vAi.git
cd vAi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

`VAI_BUILD_MODEL_DEMO` defaults to `ON`. `VAI_BUILD_EXAMPLES`, `VAI_BUILD_BENCH` and `VAI_BUILD_PYTHON` default to `OFF`.

## Documentation

| Section | Contents |
|---|---|
| [Overview](docs/en/index.md) | Features, project structure and which section to read |
| [Quick Start](docs/en/02-quickstart.md) | Build requirements and limitations, MNIST example |
| [How vAi works](docs/en/03-usage/README.md) | Node, NodeGroup, NeuralNet, Tensor and running a model |
| [Supported models](docs/en/04-models/README.md) | Implemented presets, examples and weight loaders |
| [Built-in nodes](docs/en/06-nodes.md) | Node reference |
| [Profiling](docs/en/03-usage/profiling.md) | GPU time per node |
| [Building with vAi](docs/en/05-build/README.md) | Writing your own models, groups, nodes and kernels |
| [Contributing](docs/en/contributing/README.md) | Workflow, automated checks and rules for contributed models, groups and nodes |
| [Engine internals](docs/en/07-engine/README.md) | Execution flow, graph and tensor storage |
| [Vulkan basic concepts](docs/en/09-vulkan-objects.md) | The Vulkan objects vAi uses |

## Performance

See the [benchmark documentation](docs/en/04-models/README.md#combined-benchmarks) for each model's
measurement environment and results. Comparisons require matching GPUs, precision,
input sizes and timing boundaries.

## License

The engine code is licensed under [Apache 2.0](LICENSE). Model weights and external dependencies retain their respective licenses.
