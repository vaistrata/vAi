# NeuralNet

A model is a class derived from `NeuralNet`. It defines external inputs and outputs for a graph of connected nodes and groups, and submits GPU commands when called. The model also manages graph finalization and the reuse of recorded commands.

This document uses Llama 3.2 1B as its example.

## 1. Model inputs and outputs

A model input is the point where a tensor is passed in by name from outside the model, and a model output is the point where a result is received by name. They are created with `input(name)` and `output(name)` and enter the graph internally as nodes that perform no operation. Calling either again with the same name returns the same object.

The following are the connections of the [Llama model](../../../models/production/llama3/net.h).

```cpp
input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");
```

| Model input/output name | Value received or returned |
|---|---|
| `inTokenIds` | Tensor holding the input token IDs. Shape `[T]` |
| `nextTokenId` | Tensor holding a single next token ID. Shape `[1]` |

Each model input and output has a name used in calls, separate from its slot names inside the graph. Calls use `inTokenIds`, but the slot through which the model input sends data into the graph is named `out0`. `embedding` receives it in its own `in0`. A model output receives the result of an internal node in `in0`.

Slots exposed by a group are used for connections inside the graph. Points where values are passed in or received by name from outside the model are registered with `input()` and `output()`.

A model output's dtype is the second argument of `output(name, dtype)`, `Dtype::Fp32` by default. The node connected to the output writes at this dtype, and other nodes reading that node's result receive the same dtype. Calling it again with the same name applies the dtype of the last call.

## 2. Finalizing the graph before the first call

On the first call, the model collects the nodes reachable from the registered model inputs and determines their execution order.

- If the graph has a cycle, an exception is thrown.
- If two or more outputs are connected to one input slot and it is not a merge of Gate paths, an exception is thrown.
- There can be up to 64 Gates and up to 64 model inputs.

**Finish creating nodes, registering model inputs and outputs, and connecting slots before the first call.** Once the execution order is determined, connection changes are not detected. `invalidateCommandBuffer()` only requests re-recording of GPU commands, so to change the graph structure, create a new model instance.

To keep the addresses of connected objects stable, follow [NodeGroup](node-group.md#4-preserving-node-and-group-addresses-in-containers).

## 3. Calling the model and waiting for completion

### 3.1 Passing inputs and outputs by name

The model's common call API takes a map of input tensors and a map of tensor pointers that receive the results.

```cpp
using TensorDict = std::map<std::string, Tensor>;
using TensorRefDict = std::map<std::string, Tensor*>;

void operator()(TensorDict inputs, TensorRefDict outputs, bool syncPrev = true);
```

The following prepares the Llama model and calls it once. `ids` is a non-empty `std::vector<uint32_t>` produced by the tokenizer, and the checkpoint is placed at the path given in the [Llama documentation](../04-models/llama3.md#checkpoints).

```cpp
#include "models/production/llama3/meta-weights.h"

namespace llama3 = model::production::llama3;
const auto modelCfg = llama3::ModelConfig::_3_2_1B();
llama3::Net net({}, modelCfg, { .maxRuntimeContext = 4096 });
loadWeights<"meta">(net);

vai::Tensor tokenIds({static_cast<uint32_t>(ids.size())});
tokenIds.setData(ids.data());
vai::Tensor nextTokenId;

net({{"inTokenIds", tokenIds}}, {{"nextTokenId", &nextTokenId}});
```

- The input map must not be empty.
- Input and output keys must match the registered model input and output names.
- Output pointers must not be null.
- If no execution path reaches a requested output, the caller receives an empty `Tensor`.
- Slot values of intermediate nodes that the recording filled are cleared after recording. Results are received through model outputs.

The output of this example is the next token ID that `TopKSampling` produces from the scores over the vocabulary computed by `lmHead`.

### 3.2 Models with multiple inputs

This is a separate example for comparison with Llama's single input.

For a model with multiple inputs, all inputs go into the map. The following model joins two inputs with `Concat`. `"in1"/concat` selects the `in1` input slot of `concat`.

```cpp
#include "vai/nodes/concat.h"

struct ConcatModel : vai::NeuralNet {
    vai::node::Concat concat;

    explicit ConcatModel(const vai::NeuralNetConfig& cfg = {})
        : NeuralNet(cfg)
        , concat({.axis = 0, .inputCount = 2})
    {
        input("a") - concat;            // a -> concat.in0
        input("b") - "in1"/concat;      // b -> concat.in1
        concat - output("joined");
    }
};

ConcatModel model;
vai::Tensor a({1, 2});
a.setFloats({1.f, 2.f});
vai::Tensor b({1, 2});
b.setFloats({3.f, 4.f});
vai::Tensor joined;

model({{"a", a}, {"b", b}}, {{"joined", &joined}});
// Shape of joined: [2, 2] (concatenated along axis = 0)
const float* values = joined.getData<float>();   // Download the GPU result to the CPU
// values[0..3]: 1, 2, 3, 4
```

The two inputs must have the same dtype and number of dimensions, and the same dimension sizes except along the concatenation axis (`axis = 0`).

### 3.3 Waiting for completion

A call submits commands to the GPU and can return before the computation finishes. `net.sync()` waits for the GPU work submitted to this model to complete. To read result data on the CPU, use [the tensor's `getData<T>()`](tensor.md#5-reading-results-and-lifetime).

The default argument `syncPrev = true` waits for the previous execution to finish before preparing the current one. `syncPrev = false` skips that default wait, but separate waits can still occur during command re-recording or temporary upload buffer reuse.

When the CPU modifies shared state that the GPU reads outside a call, wait with `sync()` before making the change. Changing only buffer contents and changing values recorded directly in commands have different re-recording requirements.

## 4. Execution paths based on inputs and Gates

### 4.1 Active inputs

The active inputs are the set of input names actually passed in the current call. A subset of the registered inputs can be passed, and nodes that need an input that was not passed are left out of the current command recording.

An ordinary node runs only when each connected input slot receives a value. If a slot has multiple producers, receiving a value from one of them is enough. An input slot with no connected producer is excluded from this check, and whether that slot can be used differs from node to node.

A node with the `partialInputs` flag (for example, `Concat`) runs when it receives a value from at least one of its connected inputs. The node decides which inputs to read.

<a id="52-gate"></a>

### 4.2 Gate

A Gate puts only the selected path, either the `then` or the `else` output, into the commands. A node where the two paths merge again runs whichever side is selected, as long as it receives a value.

```cpp
net.sync();
gate.setOpen(false);   // Select the else path
gate.isOpen();         // false
```

`gate` is a Gate node belonging to `net`. When the state changes, `setOpen()` requests command re-recording by itself. Change the state after the GPU work of the previous call has finished.

When `prefillChunk` is specified, Llama uses a Gate in the last Transformer block. For intermediate chunks that output no token, the FFN after the attention and the path after it are skipped.

## 5. Repeated calls and command re-recording

Command recording and GPU computation happen at different times. When the recording conditions are the same, the existing command buffer is submitted without calling `Node::prepare()` and `Node::run()` again. GPU computation happens on every submission.

Llama's `prefill()` and `decode()` are model-specific convenience functions that use the common call API internally. The following example starts generation with `net`, whose weights have been loaded, and the input token tensor `tokenIds`.

```cpp
net.resetCache();
net.prefill(tokenIds, &nextTokenId);
net.decode(&nextTokenId);
net.decode(&nextTokenId);
```

Prefill processes the span of input tokens, and decode uses the previous result token as input to produce the next token. Prefill and decode do not map directly onto the first call and repeated calls. When the switch from prefill to decode changes the input shape, buffers, or other conditions, the commands are re-recorded. After that as well, the recording is reused only while the conditions below stay the same.

### 5.1 Conditions for re-recording

| What changes | Handling |
|---|---|
| Values of the same input tensor | Changed values are uploaded without re-recording |
| Combination of inputs passed | The call re-records |
| Combination of outputs requested | The call re-records |
| Input shape, GPU buffer, or offset | The call re-records |
| Storage or offset of the output tensor | The call re-records |
| Gate selection | `setOpen()` requests re-recording |
| Profile tags | `enableProfile()` and `disableProfile()` request re-recording |
| Calling `invalidateCommandBuffer()` | Re-recorded. The execution order stays the same |
| Creating model inputs and outputs, connecting slots | Changes after the first call are not applied |
| Adding, moving, or removing nodes | Connections can become invalid. Create a new model instance |

An input with a different shape is passed as a new `Tensor`, and a new GPU buffer is also allocated for that input. Passing a new empty output tensor on every call also causes re-recording every time, so keep passing the same output tensor. How results overwrite the same storage and how to keep earlier results are covered in [Tensor](tensor.md#52-overwriting-results).

## 6. Model configuration

`NeuralNetConfig` sets the GPU the model uses, the default dtypes, and other settings.

| Field | Default | Meaning |
|---|---|---|
| `device` | Process-wide shared GPU | GPU on which buffers, pipelines, and command buffers are created |
| `uploadChunkSizeMiB` | `256` | Chunk size (MiB) for uploading weights |
| `bufferPool` | Pool dedicated to the model | Buffer pool. Multiple models can share it |
| `bufferPoolLogLevel` | `0` | Buffer pool logging. `0` off, `1` basic, `2` verbose |
| `pipelinePool` | Pool dedicated to the model | Pipeline cache. Multiple models can share it |
| `wDefaultDtype` | `Dtype::Fp16` | Default dtype for weights. A node can set its own |
| `oDefaultDtype` | `Dtype::Fp16` | Default dtype for node outputs. A node can set its own |

`Dtype::None` cannot be used for either dtype.
