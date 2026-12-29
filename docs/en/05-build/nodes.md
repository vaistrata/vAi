# Writing custom nodes and kernels

A new GPU operation is written as a C++ node together with a GLSL kernel. The node prepares tensors and execution resources and records GPU commands, and the kernel reads values from buffers and writes the computed results. GPU objects are described in [Vulkan basic concepts](../09-vulkan-objects.md).

First, check the [built-in nodes](../06-nodes.md). If the operation can be expressed by combining existing nodes, create a [group](groups.md). This document follows the actual implementation of [Activation](../../../vai/nodes/activation.h) and [activation.comp](../../../vai/shaders/activation.comp) to complete the ReLU path that writes to a separate output. In-place operation and additional state are covered in the extension section.

<a id="1-define-the-operations-inputs-and-outputs"></a>

## 1. Define the operation and its inputs and outputs

First, define the values to compute and the supported input conditions. These conditions apply to input validation in the `Node`, kernel implementation, and result verification.

| Item | What to define | `Activation` example |
|---|---|---|
| Computation | How to compute the output from the input | ReLU: apply `max(x, 0)` to each element |
| Slot names | Inputs and outputs to connect in the graph | Input `in0`, output `out0` |
| Shape | Meaning of each axis and supported sizes | Input and output have the same shape |
| dtype | Supported input and output storage formats | FP32 and FP16 |
| Configuration | Values to set when creating the `Node` | Activation function `actType`, in-place operation `inPlace`, output dtype `oDtype` |

Document any restrictions on rank, dimension sizes, or alignment. For example, an operation that normalizes only the last dimension should specify that axis and the size of its weights.

Configuration is set when the `Node` is created. The actual input shape and `dtype` are read in `prepare()`. A weight's `dtype` is not configured: it is read from the `Tensor` in the slot.

The output `dtype` depends on the kind of `Node`.

| `Node` | Output `dtype` |
|---|---|
| A `Node` that computes values | `oDtype` in the configuration. When it is not set, `oDefaultDtype()`, the model's default output `dtype` |
| A `Node` that only moves values, an in-place operation | The input's `dtype`. `Permute` can change it with `oDtype` in the configuration |

For a `Node` that computes values, the model can also set the output `dtype` in its `tuneDtypes<Name>()` with `tune(node.oDtype(), dtype)`, which takes precedence over the configuration. The `Node` reads the resulting value as `oDtype_`.

The following example declares a `Node` configured for ReLU as a model member. It leaves `inPlace` at its default value of `false`.
```cpp
vai::node::Activation activation{{.actType = vai::ActType::Relu}};
```

<a id="2-prepare-tensors-in-the-node"></a>

<a id="21-register-slots-and-store-configuration-in-the-constructor"></a>

## 2. Write the node class and slots

A node inherits from `vai::Node` and implements `prepare()` and `run()`. The following is the class and constructor in the `vai::node` namespace, with `vai/nodes/common.h` included. `PipeParams`, which stores the pipeline selection conditions, is declared along with them.

```cpp
class Activation : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        vai::ActType actType = vai::ActType::None;
        bool inPlace = false;
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    Activation(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams;
};


inline Activation::Activation(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
}
```

The constructor stores the configuration and registers slots by name. The role of each slot is described in [Node: Slots and tensors](../03-usage/node.md#1-slots-and-tensors). The default ReLU path needs `in0` and `out0`.

<a id="3-compute-values-in-the-kernel"></a>

## 3. Write the kernel computation and interface

A kernel is written in a `.comp` file. First, decide the unit that one GPU thread processes, then declare the buffers, specialization constants, and push constants. The following is the computation code in `activation.comp`. The included common headers provide the dtype IDs and `applyActivation()`.

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_16bit_storage : require
#include "common/activation.h"
#include "common/spec_constants.h"

layout(local_size_x = 256) in;

layout(constant_id = 0) const uint inPlace = 0;   // 0: separate out, 1: in-place
layout(constant_id = SPEC_ID_DTYPE_O) const uint dtypeO = 0;  // O (output) dtype
layout(constant_id = SPEC_ID_DTYPE_I) const uint dtypeI = 0;  // I (input) dtype

layout(set = 0, binding = 0) buffer O_BUF_F32 { float bO_f32[]; };
layout(set = 0, binding = 0) buffer O_BUF_F16 { float16_t bO_f16[]; };
layout(set = 0, binding = 1) buffer I_BUF_F32 { float bI_f32[]; };
layout(set = 0, binding = 1) buffer I_BUF_F16 { float16_t bI_f16[]; };

layout(push_constant) uniform PushConstants { uint N; };

float readI(uint i) { return (dtypeI == DTYPE_F32) ? bI_f32[i] : float(bI_f16[i]); }
float readO(uint i) { return (dtypeO == DTYPE_F32) ? bO_f32[i] : float(bO_f16[i]); }
void writeO(uint i, float v) { if (dtypeO == DTYPE_F32) bO_f32[i] = v; else bO_f16[i] = float16_t(v); }

void main()
{
    uint i = gl_GlobalInvocationID.x;
    if (i >= N) return;

    float x = (inPlace != 0u) ? readO(i) : readI(i);
    writeO(i, applyActivation(x));
}
```

The default path, with `inPlace = 0`, reads the input buffer and writes to the output buffer. With ReLU selected, `applyActivation(x)` computes `max(x, 0.0)`. `readI()` and `writeO()` use the storage format for the dtype.

Each thread handles one element. `local_size_x = 256` is the number of threads in one workgroup, and `gl_GlobalInvocationID.x` is the index of the element to process. The last workgroup can contain threads outside the range, so a thread exits when `i >= N`. Threads write different elements, so this kernel does not combine results across threads.

<a id="4-match-the-node-and-kernel-interfaces"></a>

## 4. Prepare tensors and pipelines for the input conditions

<a id="22-validate-inputs-and-configure-outputs-in-prepare"></a>

<a id="41-request-a-pipeline-for-the-input-conditions"></a>

<a id="prepare"></a>

### 4.1 Validate inputs and prepare resources

`prepare()` reads the shape and dtype of the actual input and checks the conditions. Based on those conditions, it selects a pipeline and prepares the output tensor. The following is the full `Activation::prepare()`.

```cpp
inline void Activation::prepare()
{
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape());

    const Dtype iDtype = inTen.dtype();
    VAI_ASSERT(!config_.inPlace || oDtype_ == Dtype::None);   // out0 is in0, at its dtype
    const Dtype oDtype = config_.inPlace ? iDtype : (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;

    const PipeParams p = { .iDtype = iDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        pipe = pipelinePool().request("activation", {
            eva::constant_id<0>(config_.inPlace ? 1u : 0u),      // inPlace
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype),           // dtypeI
            eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t) config_.actType)   // actType
        });
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    if (config_.inPlace)
        (*this)["out0"] = inTen;
    else
        (*this)["out0"] = Tensor(inTen.shape(), oDtype);
}
```

`(*this)["in0"]` reads the input, and `out0` is given the output shape and dtype. The engine calls `prepare()` on every node first, then assigns GPU buffers and calls `run()` node by node, so input and output buffers are used in `run()`.

`prepare()` assigns a tensor to a slot.

| Tensor assigned | When to use it |
|---|---|
| `Tensor(shape, dtype)` | New outputs and workspaces. The engine assigns the buffer |
| An existing tensor | Passing it on, as is or with a different shape or offset |

An input slot connected to a preceding node is not changed. Connected slots share one tensor, so the inputs of other nodes reading the same value would change too.

A slot that was empty when recording started is cleared after the last node that uses its value is recorded. A slot that held a value keeps it, so a weight is also replaced with a rearranged one by assigning, as in `(*this)["weight"] = packed`.

A pipeline is a GPU execution object that combines a kernel with its specialization settings. Pass the kernel name and specialization constants to `pipelinePool().request()`. The pool reuses pipelines for identical requests. The kernel name is the file name without the extension. For example, request `activation.comp` as `"activation"`. This form looks up kernels included in vAi. For a kernel you wrote yourself, also pass the folder containing the compiled `.spv` file as the first argument (`pipelinePool().request(folder, "kernel name", {...})`).

`PipeParams` is a struct defined inside this `Node`. It stores the input dtype used to select the pipeline. When that condition changes, the pipeline is requested again. A new `Node` must also compare every shape or dtype condition used in pipeline selection.

`descSet` is a descriptor set containing the list of buffers to bind to the kernel. Obtain it from the shared pool `gVaiDestSetPool`, as existing `Node`s do. This example reuses the list because it uses the same kernel buffer layout. When switching to a different kernel, obtain a new set for that layout if the buffer types, counts, or binding numbers differ.

### 4.2 Match C++ and GLSL buffers and constants

To compute results, the kernel needs to know which buffers to use, their data formats, and the size of the computation. These are passed as follows.

| Information | How it is passed | What must match between the `Node` and kernel |
|---|---|---|
| Input, output, and weight buffers | Descriptors: assign buffers to kernel binding numbers | `set`, `binding`, buffer role |
| Values set when creating a pipeline | Specialization constants | Constant ID, value type, and meaning |
| Small values recorded in a command | Push constants | Field order, size, and byte offset |

Push constants hold shapes, offsets, small scalar values, and similar data. Specialization constants hold values that configure the kernel, such as dtypes or algorithm selections. Choose the mechanism according to when the value is set.

Values passed by the `Node` map to the following locations. Check both the numbers and types.

| Value specified in C++ | Location in the kernel |
|---|---|
| First buffer in `descSet.write({outBuf, inBuf})` | `set = 0, binding = 0`: output |
| Second buffer in the same list | `set = 0, binding = 1`: input |
| `constant_id<0>(...)` | `constant_id = 0`: whether to operate in place |
| `constant_id<SPEC_ID_DTYPE_O>(...)` | `constant_id = SPEC_ID_DTYPE_O`: output dtype |
| `constant_id<SPEC_ID_DTYPE_I>(...)` | `constant_id = SPEC_ID_DTYPE_I`: input dtype |
| `constant_id<SPEC_ID_ACT_TYPE>(...)` | `actType` in `common/activation.h`: activation function |
| Push constant `uint32_t N` | `uint N` in `PushConstants` |

The dtype constants use the shared IDs and values in [common/spec_constants.h](../../../vai/shaders/common/spec_constants.h). `activation.comp` declares FP32 and FP16 buffers at the same binding numbers, then uses the dtype constants to select which to use. So C++ binds the buffers in the same order regardless of dtype. The constant that selects the activation function is declared in `common/activation.h`. Do not redeclare the same ID in the kernel.

When passing multiple fields as push constants, the byte layout of the C++ struct and GLSL block must also match. Arrays and vectors in particular can have different offsets due to alignment, even if they are declared in the same order.

<a id="5-record-execution-commands"></a>

## 5. Record execution commands and check results

`run()` records GPU commands using the prepared buffers and pipeline. GPU computation takes place after the engine submits these commands.

The following code is taken from `Activation::run()`.

```cpp
inline void Activation::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf  = config_.inPlace ? eva::Buffer() : (*this)["in0"].buffer();

    descSet.write({ outBuf, inBuf });

    uint32_t N = (*this)["out0"].numElements();
    struct {
        uint32_t N;
    } constants = { N };

    cmdBuff
        .bindPipeline(pipe)
        .bindDescSets({descSet})
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(N)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}
```

Here, `.buffer()` returns the GPU buffer range used by a `Tensor`. Pass this range directly to descriptors and barriers. This addresses the correct location even when the `Tensor` refers to part of a larger buffer.

The arguments to `setPushConstants()` are the byte offset, data size, and data address, in that order. The example records the element count `N` at offset 0.

### 5.1 Work units and dispatch ranges

Pass the number of threads in each dimension to `dispatch2(x, y, z)`. This function computes the workgroup count by dividing by the pipeline's workgroup size and rounding up. Pass workgroup counts directly to `dispatch(x, y, z)`.

The example uses `dispatch2(N)` because it needs one thread per element. For a kernel that computes by row or tile, set the dispatch range to match that unit.

<a id="52-synchronize-buffers-between-kernels"></a>

### 5.2 Synchronize the output buffer

The `Activation` kernel writes its results to `outBuf`. Before the next kernel reads them, record a barrier (`.barrier`) so that the writes are complete and their results are available for reading.

```cpp
.barrier(
    eva::SYNC_SCOPE::COMPUTE_WRITE /  // The preceding kernel writes values.
    outBuf /                         // Buffer range to synchronize.
    eva::SYNC_SCOPE::COMPUTE_READ);   // The next kernel reads values.
```

### 5.3 Check the default ReLU result

Add the node as a model member and connect it to the input and output. The following is a model for verification that uses the built-in `Activation`. If you wrote the implementation above under a different name, replace it with that node type. This assumes an environment where vAi and the compiled kernels are available.

```cpp
#include "vai/nodes/activation.h"
#include "vai/engine/neural-net.h"

struct ReluNet : vai::NeuralNet
{
    vai::node::Activation relu{{.actType = vai::ActType::Relu}};

    ReluNet() : NeuralNet({.oDefaultDtype = vai::Dtype::Fp32})
    {
        input("x") - relu - output("y");
    }
};

// Execution code
ReluNet net;
float values[] = {-1.0f, 0.0f, 2.0f};
vai::Tensor x({3}, vai::Dtype::Fp32);
x.setData(values);
vai::Tensor y;
net({{"x", x}}, {{"y", &y}});
const float* result = y.getData<float>();
// Compare result[0..2] with {0.0f, 0.0f, 2.0f}.
```

`getData()` waits for the GPU to finish if needed and downloads the result. After checking the basic computation with this example, extend verification to the range of configurations and shapes to be supported.

## 6. Add slots and extend execution methods

### 6.1 Weights, caches, and conditional slots

The shape and dtype of a `Tensor` kept between recordings (weights, caches) are set in the constructor or weight loader. Before the first `prepare()`, the engine assigns GPU buffers and uploads values from the CPU. A cache that requires initial values is filled with them before use. A value `prepare()` puts in an empty slot is cleared after that node is recorded, so a cache that must be created in `prepare()` is held in a node member and put in the slot on every `prepare()`.

Only the slots needed for a configuration can be registered. The following code is taken from the constructor of `CacheManager`. It registers the cache slots only when a cache is used (`kvCacheSize > 0`), and creates those `Tensor` objects directly in the constructor.

```cpp
// CacheManager
if (caching)
{
    const uint32_t Hkv = config_.numKVHeads, rows = config_.kvCacheSize;
    const auto shape =
        config_.headFirst
            ? std::vector<uint32_t>{ Hkv, rows, config_.headDim }
            : std::vector<uint32_t>{ rows, Hkv, config_.headDim };
    addSlot("K_cache");
    addSlot("V_cache");
    (*this)["K_cache"] = Tensor(shape, config_.kvCacheDtype);
    (*this)["V_cache"] = Tensor(shape, config_.kvCacheDtype);
}
```

An input that is used only when connected is registered unconditionally, and its shape tells whether it is connected. A parameter that is either filled from weights or received from a preceding node is registered and checked the same way. The following is an excerpt from `Linear`.

```cpp
addSlot("bias");
addSlot("scale");
addSlot("shift");

bool hasShift() const { return (*this)["shift"].validShape(); }
```

### 6.2 In-place operation

For in-place operation, set `inPlace` in `Config` to `true` when creating the `Node` in the model. This path uses the same `Tensor` for input and output and writes each result to the location read by `readO()`. The second buffer is left empty because the input is also read from the output buffer. The output dtype is the input's, so `oDtype` is not set along with it. Also check whether another `Node` uses the original input values.

### 6.3 Combining results from multiple threads

If multiple threads write to the same output location, they can overwrite one another's results. `Activation` has no such conflict because each thread computes a different output element, but in the `Argmax` kernel, multiple threads compute a single output value together. Such an operation combines the intermediate results from each thread and has one thread write the final value. When intermediate results are shared within a workgroup, synchronize inside the kernel so that values are read only after they are all ready. `Argmax` combines its intermediate results and then lets only thread 0 in the workgroup write the row's result to `outIdx[row]`.

Each thread in `Argmax` stores its maximum value and index in shared memory. After `barrier()` ensures that all required values are ready, they are compared. Once the comparisons are complete, only thread 0 writes the final result to the output.

```glsl
sMax[tid] = bestVal;
sIdx[tid] = bestIdx;
barrier();

// ... compare intermediate results. Call barrier() at each comparison step as well.

if (tid == 0u) outIdx[row] = sIdx[0];
```
GLSL's `barrier()` synchronizes threads within the same workgroup. The `.barrier(...)` in the [output barrier](#52-synchronize-the-output-buffer) section synchronizes buffer access between GPU commands. Here, `barrier()` coordinates when intermediate results can be read, and the final `if` statement selects a single thread to write the result.

### 6.4 Recording commands for multiple kernels

When a single `Node` runs multiple kernels, also record the required barriers between a kernel's writes and the next kernel's reads of those results. If the next operation is a copy rather than computation, select a synchronization scope for copy reads instead of `COMPUTE_READ`.

### 6.5 Passing changing values to a kernel

The engine reuses recorded GPU commands, so `prepare()` and `run()` are called only when commands are recorded or re-recorded. Push constants written in `run()` also keep their values until the next re-record. So a value that changes between calls is passed to the kernel in one of the following three ways.

| | Input tensor | Push constant | CPU-written buffer |
|---|---|---|---|
| How to pass | Give the node an input slot and connect it to a [model input](../03-usage/neural-net.md#1-model-inputs-and-outputs) | Store it with a method that receives the value, and record it with `setPushConstants()` in `run()` | Pass a `HOST_VISIBLE` buffer through a method that binds it to the kernel; the CPU writes its contents with `map()` |
| What the node needs | An input slot | A method that receives the value and requests a re-record | A method that receives the buffer to bind |
| To change the value | Put the new value into the same `Tensor` | The method requests a re-record with `invalidateCommandBuffer()` | Wait for the previous inference to complete with `sync()`, then write |
| Cost | Upload through a staging buffer | Re-record | Wait for completion |
| What it can hold | Tensors | Small values | Structs, masks, index tables |
| Suited for | Values that change on every call | Values that rarely change | Values that rarely change, loops that wait for completion at every step |
| Example | `inTokenIds` in GPT-2 | `Rope::setGridWidth()` | `decoder.setCausalMask()` in Gemma3 |

An **input tensor** is part of the graph, so the engine handles the upload and the reuse of recorded commands. If the shape and buffer stay the same, changing only the values does not trigger a re-record.

A **push constant** value is stored inside the command, so changing it requires re-recording the command. The method that receives the value requests a re-record only when the value actually changes.

```cpp
inline void Rope::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}
```

A method that changes a setting passed as a specialization constant works the same way. On re-record, `prepare()` is called again and selects the pipeline anew.

A **CPU-written buffer** keeps the same binding, so changing its contents does not trigger a re-record. The method that receives the buffer is called before the first call. The GPU may still be reading that buffer, so before writing, wait for the previous inference to complete with the model's `sync()`. During this wait the CPU and GPU cannot work at the same time, so this method is not suited to values that change often. When the code waits anyway to read the result at every step, as in an LLM decode loop, there is almost no extra cost.

```cpp
sync();   // The GPU may still be reading the masks.
vai::writeCausalMask(causalMask, causalBits, blockEnd);
vai::writeCausalMask(localMask, causalBits, blockEnd, modelCfg.slidingWindow);
```

## 7. Verify supported conditions and repeated runs

After building, check the following.

- Run the supported combinations of shapes and dtypes.
- Check the minimum size and inputs that are not multiples of the workgroup size. For the example kernel, element counts of 1, 256, and 257 cover these boundaries.
- Check boundary values for the selected computation. For ReLU, compare results for negative values, zero, and positive values.
- Run the same graph repeatedly and compare results after changing the input shape as well.
- If there are paths for shared outputs, in-place operation, or temporary `Tensor` objects, check those paths too.
