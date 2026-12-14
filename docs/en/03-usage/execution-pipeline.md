# Running a model

This document describes how to prepare inputs, call a model, and then read the output or use it in the next call. It uses the Llama 3.2 1B model provided by vAi as an example.

## 1. Preparing the model and inputs

Create the model and prepare the weights and input tensors. The Llama model connects its graph in the constructor. For a model where you connect the nodes yourself, finish the connections before the first call.

`ids` below is a token ID array (`std::vector<int>`) produced by the tokenizer. This example configures the cache to hold 4096 tokens. To leave room for the next input token, the array length is assumed to be 1 to 4095. Place the weight files at the path given in [Llama checkpoints](../04-models/llama3.md#checkpoints).

```cpp
#include "models/production/llama3/meta-weights.h"

namespace llama3 = model::production::llama3;
llama3::Net net({}, llama3::ModelConfig::_3_2_1B(), {
    .maxRuntimeContext = 4096,
    .prefillChunk = 0,
});
loadWeights<"meta">(net);

vai::Tensor promptTokenIds({static_cast<uint32_t>(ids.size())});
promptTokenIds.setData(ids.data());
vai::Tensor nextTokenId;
```

`setData()` copies the input values into CPU-side storage. The weights are also on the CPU right after loading. This data is uploaded to the GPU when the model is called. When `nextTokenId`, which receives the result, is passed as an empty tensor, its output shape and storage are set during the call.

## 2. Calling the model

```cpp
net.prefill(promptTokenIds, &nextTokenId);
```

`prefill()` processes the prompt tokens and outputs one next token ID. Here `prefillChunk = 0`, so the entire prompt is processed at once. Internally, this function uses the [common call API](neural-net.md#31-passing-inputs-and-outputs-by-name) of `NeuralNet`.

On the first call of a new model, the inputs are uploaded to the GPU, the execution order of the graph is determined, and then the weights are uploaded. Next, the buffers needed for computation are prepared and GPU commands are recorded. What gets recorded is the buffers each operation uses and the work to execute. When the recorded commands are submitted to a GPU queue, the GPU computes in that order.

When the call returns, `nextTokenId` points to the output storage, but GPU computation may still be in progress. The next step depends on where the result will be used.

## 3. Reading the result and passing it as the next input

To read the token ID value on the CPU, use `getData<uint32_t>()`. This function waits for GPU computation to finish, downloads the result to the CPU, and returns a pointer.

```cpp
uint32_t token = nextTokenId.getData<uint32_t>()[0];
```

The code above copies the value read into the integer `token`. This value remains even if the next call overwrites the output tensor. To wait only for GPU computation to finish without reading data, use `net.sync()`.

To use the result in the next GPU computation, pass the tensor as an input without downloading it to the CPU. Llama's `decode()` reads the GPU data in `nextTokenId`, computes the next token, and writes the result to the same tensor.

```cpp
net.decode(&nextTokenId);
```

Even though the value was read to the CPU above, the GPU data remains, so there is no need to set it again with `setData()`. If the value is not needed on the CPU, the `getData()` call can be skipped and execution can continue directly with `decode()`.

Keep the model that produced the result alive while the output tensor is being read or used as the next input.

## 4. What changes in repeated calls

The next call also takes inputs and hands the computation to the GPU. The execution order and the uploaded weights are reused as they are. If the recording conditions, such as input shapes and buffers, are also the same, the existing GPU commands are submitted again. Even when commands are reused, the GPU computation runs on every call.

The following table compares a first call with inputs and weights prepared on the CPU against a repeated call with the same recording conditions.

| Task | First call | Repeated call |
|---|:---:|:---:|
| Input upload | O | O* |
| Fixing the execution order and uploading weights | O | X |
| Recording GPU commands | O | X |
| Submitting GPU commands and computing | O | O |

O* applies when the input data was rewritten on the CPU. When a result already on the GPU is used directly as the input, as with `decode()` above, the input upload is also skipped. When a tensor already on the GPU is passed, no upload is needed even on the first call.

Commands are sometimes re-recorded even in repeated calls. For example, moving from `prefill()` to `decode()` can change the input shape or buffers, so the commands can be re-recorded. After that, creating a new empty output tensor on every call would also require a re-record, so keep passing the same `nextTokenId` as in the example. The full set of conditions is in [Conditions for re-recording](neural-net.md#51-conditions-for-re-recording).
