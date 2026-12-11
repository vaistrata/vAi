# Overview

vAi is a **Vulkan inference engine built on a graph DSL**. It assembles model graphs using a C++ DSL (a dedicated syntax for connecting operator nodes) and executes them using Vulkan Compute Shaders.

## 1. Features

### 1.1 Portability

A single codebase can run and be tested directly on multiple GPUs. Because vAi uses only Vulkan, the industry-standard GPU API, there is no need to rewrite code for vendor-specific SDKs from NVIDIA, AMD, Intel, Qualcomm, and others.

### 1.2 Lightweight

When deploying an LLM with vAi, the runtime binary is just over 2 MB. The dependency chain is designed for on-device environments. Selective builds include only the model code and operator kernels actually used, without additional configuration.

### 1.3 High performance

Repeated inference uses almost no CPU. When conditions such as input shapes and buffers stay the same, the GPU commands recorded the first time are reused as is. GPU kernel tuning selects different kernels for different devices, so portability does not have to come at the cost of performance.

### 1.4 Intuitiveness

The graph DSL exposes the model structure directly in code. Thanks to the dedicated graph syntax and object-oriented design, the desired model can be built easily by connecting `Node` and `NodeGroup` objects like LEGO bricks.

```cpp
template<TransformerType layout, QkvLayout qkv>
struct TransformerBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    typename BranchNorm<layout>::Type norm1;
    MultiHeadAttention<qkv> mhAttn;
    std::optional<vai::node::Slice> lastRow;
    std::optional<vai::node::Gate> gate;
    typename BranchNorm<layout>::Type norm2;
    typename BranchFfn<layout>::Type ffn;

    TransformerBlock(...)
    {
        input - norm1 -    mhAttn - lastRow - gate/"then" - norm2 -    ffn;
        input - "residual"/mhAttn - lastRow - gate/"then" - "residual"/ffn;
    }
};
```

The member list is the block's structure, and the connections are its data flow. The first line in the constructor draws the main path, and the second draws the residual path, like a design diagram. Because the code is the model's structural diagram, it is easy to read and modify.

### 1.5 Extensibility

New operators or layers with custom optimizations can be added directly. Inherit from the `Node` class and write only the kernel you need, without modifying a single line of core code. Newly created kernels can be shared with anyone who needs them without waiting for a merge into the upstream project. There is no need to maintain a fork or conform to a plugin specification.

## 2. Project structure

```
vai/                        Core engine (vAi library)
  engine/
    neural-net.h
    neural-net.cpp           Graph sorting, buffer preparation, command recording
    graph-flow.h             Connection DSL and NodeGroup
    graph-controller.h       Execution paths based on inputs and conditional branches
    tensor.h
    safetensors-parser.h
    weights.h
    buffer-pool.h
    pipeline-pool.h
    error.h
  nodes/                    Built-in nodes
  groups/                   Built-in groups
  shaders/                  Built-in kernels (.comp)
  utils/

data/                       Model checkpoints, input data, etc.

models/                     Supported models
  <impl>/<model-name>/
    net.h                     Model definition
    <distribution-name>-weights.h         Checkpoint loader
    demo.cpp                  demo-<model-name>

examples/                   Programs beyond one model's demo (e.g., mnist/, chat-llama3/)
python/                     Python bindings (pyvai)
benchmarks/
external/eva/               Vulkan wrapper (submodule)
docs/
```

## 3. Documentation by purpose

| Purpose | Documentation |
|---|---|
| Run and use the supported models | [Quickstart](02-quickstart.md), [How vAi works](03-usage/README.md), [Supported models](04-models/README.md), [Built-in nodes](06-nodes.md), [Profiling](03-usage/profiling.md) |
| Build and use custom nodes, groups, and models | [Building with vAi](05-build/README.md), [Vulkan basic concepts](09-vulkan-objects.md) |
| Send a PR to the vAi repository | [Contributing](contributing/README.md) |
| Understand and modify how the engine works | [Engine internals](07-engine/README.md) |

The documents in each row assume that the documents in the rows above it have been read.
