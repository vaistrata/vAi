# Execution flow

This document describes the internal process by which a `NeuralNet` call prepares inputs, records or reuses GPU commands, and then passes output handles so that the results can be used.

A single model call includes data transfer, graph analysis, and command recording and submission. The first call completes the preparation needed for execution, and later calls perform the needed work again according to the changed inputs and recording conditions.

## 1. Overall execution flow

Before the call, the model's graph and weights are configured and data is put into the input tensors. When `model(inputs, outputs)` is called, the engine prepares execution, submits commands to the GPU, and assigns the result tensor handles to the output pointers passed by the caller.

![Overall execution flow of a model call: input preparation, recording condition check, command recording or reuse, GPU submission, output handle assignment and result use](../../assets/execution-flow-en.svg)

\* Waiting for the previous run assumes the default `syncPrev = true`.

Inside the call, processing follows this order. The step numbers match [Step-by-step behavior of a single call](#2-step-by-step-behavior-of-a-single-call).

```text
model(inputs, outputs)
  ① Wait for the previous run           sync() (default)
  ② Validate and assign inputs          prepareInputs()
  ③ Upload and compare inputs           prepareInputs()
  ④ Analyze the graph                   sortNodes() (first call)
  ⑤ Prepare weights                     uploadModelParams() (first call)
  ⑥ Compare and prepare outputs         prepareOutputs()
  ⑦ Record GPU commands                 recordCommands() (when needed)
  ⑧ Submit commands to the GPU queue
  ⑨ Assign output tensor handles and return
```

The first call analyzes the graph, prepares weights, and records GPU commands. After that, if the recording conditions are the same, the existing commands are submitted again, and the GPU performs the computation on every submission.

Command recording, submission, GPU execution, and waiting for completion each happen at different times. `Node::run(cmd)` records GPU commands on the CPU. Once the recording is submitted, the GPU can execute it, and the model call can return before the current GPU computation finishes. The roles of command buffers and queues are described in [Vulkan basic concepts](../09-vulkan-objects.md#2-command-recording-and-submission).

Input transfer and compute command buffers are also managed separately. Even if changed input values cause new transfer commands to be recorded, the compute commands can be reused as long as the buffers they reference and the other recording conditions are the same. The re-recording conditions in this document refer to the compute command buffer.

## 2. Step-by-step behavior of a single call

The following is the processing order of `NeuralNet::operator()`. Inputs are passed as a map of model input names to `Tensor`, and outputs as a map of `Tensor*` that receive the results. The function's return type is `void`, and the results are assigned to the output pointers.

### 2.1 Waiting for the previous run

GPU work from the previous call may still be running, so with the default `syncPrev = true`, `sync()` waits for the previous submission to finish. `sync()` uses the timeline semaphore's submission number, and if `syncedCount_ == submitCount_`, the submission has already been synchronized, so it returns immediately.

`syncPrev = false` skips only the wait at this step. When commands are re-recorded, `recordCommands()` calls `sync()`, and waits can also occur when input upload command buffers are reused in rotation. The relationship between timeline values and waiting for completion is covered in [Timeline Semaphore](../09-vulkan-objects.md#32-timeline-semaphore).

### 2.2 Input validation and assignment

`prepareInputs()` checks that each input name is registered in the model and fills the `in0` slot of every registered `InputNode`. An input passed in this call gets its tensor, and an omitted input gets an empty tensor. This assignment passes a shared reference to the storage, so CPU data and GPU buffer contents are not copied.

Previous values of omitted inputs are not automatically reused, and the nodes that can run with the current inputs are selected in the command recording step.

### 2.3 Input upload and comparison

`prepareInputs()` then prepares the active inputs for use on the GPU. It obtains a GPU buffer if there is none, and uploads any data newly written on the CPU. If a result already on the GPU was passed as input and there is no new CPU data, the transfer is skipped.

To transfer an input, the CPU data is copied into a staging buffer, and a command that moves it to the input GPU buffer is recorded and submitted. The staging buffer is kept until the transfer finishes. Upload state, barriers, and the staging buffer's lifetime are described in [Input upload implementation](tensor.md#41-inputs).

After the upload, each input's shape, GPU buffer, and offset are compared with the values from the previous recording, and re-recording is marked if they differ. This comparison also catches inputs that were added or omitted. Input data values themselves are not compared, so if only new values were uploaded to the same buffer, the compute commands can be reused.

### 2.4 Graph analysis

If `needToRebuildGraph_` is set, `sortNodes()` sorts the nodes and builds the information needed to determine execution paths. The execution order places nodes that produce data before the nodes that use that data. When the analysis is done, this flag is cleared and `needToUploadParams_` is set, which leads into weight preparation.

This analysis runs on the first call. There is no path that detects later connection changes and reanalyzes automatically, so finish creating and connecting nodes before the first call. Traversal and sorting, connection error checks, and Gate dependency computation are described in [Graph sorting](graph.md#4-graph-sorting) and [Execution path selection](graph.md#5-execution-path-selection).

### 2.5 Weight preparation

If `needToUploadParams_` is set, `uploadModelParams()` prepares buffers for the tensors in the sorted nodes' slots that have a valid shape and no GPU buffer, and transfers any CPU data. Values a recording fills are cleared after it, and graph inputs are bound first by `prepareInputs()`, so what meets this condition is the values the loader or a setter put in from outside. Weights on branches not selected by the current Gate are also processed.

Weights are transferred in chunks, and the transfer is complete when the function returns. CPU copies of weights prepared for transfer are removed. When preparation is done, `needToUploadParams_` is cleared and command re-recording is marked. Ordinary command re-recording does not prepare weights again. Chunk handling and buffer attachment are covered in [Weight upload implementation](tensor.md#42-weights).

### 2.6 Output comparison and preparation

`prepareOutputs()` checks the requested output pointers for null, compares the requested output list with the previous call, and compares the output tensor's storage with the cached output storage. If they differ, re-recording is marked.

If re-recording is marked, the output slots of the nodes that produce final outputs are given the buffers the caller provided. Without a provided buffer, the slot is cleared. The full list of compared values and explicit invalidation paths is in [Conditions for re-recording commands](#32-conditions-for-re-recording-commands).

### 2.7 GPU command recording

If re-recording is marked, `recordCommands()` is called. It first confirms with `sync()` that the previous submission has finished, then applies the current inputs and Gate states with `GraphController::beginRecord()`.

It traverses the sorted nodes and performs the following for each node needed on the current path.

1. Validate inputs and prepare output and temporary tensors with `prepare()`.
2. Obtain the GPU buffers needed for outputs and valid temporary tensors.
3. Pass the tensor handles `prepare()` put in slots to the input slots of the connected next nodes.
4. Record GPU compute commands with `run(cmd)`.

This process connects tensor handles and records commands. Actual GPU computation happens after the recording is submitted. Buffer allocation and passing for intermediate tensors are described in [Intermediate results](tensor.md#63-intermediate-results). The conditions for sharing a user-provided output buffer are in [Final outputs](tensor.md#64-final-outputs).

A slot keeps one tensor (`value_`) and a flag for whether this recording filled it (`transient_`). The flag is set for what `reserve()` and `forward()` put in and for what a preceding node passed on. After each node's turn, the slots with the flag set and the connected output slots are cleared. This also applies to nodes excluded from the execution path. Final outputs remain as separate references in `OutputNode::cachedOutput_`. Reuse of intermediate buffers returned when slot references are cleared is covered in [Return and reuse](tensor.md#7-return-and-reuse).

### 2.8 Submitting commands to the GPU queue

The prepared compute command buffer is submitted to the GPU queue. Each submission increments `submitCount_` and has the timeline semaphore signal that value to track the completion point.

If no re-recording was needed, the existing command buffer is submitted as is. In that case `Node::prepare()` and `Node::run()` are not called again, but the GPU computation runs again. After submission, the call proceeds to output handle assignment without waiting for the current GPU computation to finish. However, waiting for the previous run, weight transfer, command re-recording, and input upload buffer reuse can cause waits within the call itself.

### 2.9 Assigning output tensor handles

`lastSubmission_ = {this, submitCount_}` is recorded in the `cachedOutput_` of each output boundary reached in the current recording. That handle is assigned to the output pointer requested by the caller, and an empty `Tensor` is assigned to outputs that were not reached.

The returned handles share the result storage.

## 3. Repeated calls and command reuse

### 3.1 Differences between the first call and repeated calls

The following table compares the two calls for the case where recording conditions such as active inputs, input shapes and buffers, output storage, and Gate stay the same.

| Operation | First call | Repeated call with the same recording conditions |
|---|---|---|
| Waiting for the previous run | No previous submission | Completion is checked if `syncPrev = true` |
| Input validation and slot assignment | O | O |
| Uploading new CPU inputs | If needed | If needed |
| Checking command re-recording conditions | O | O |
| Graph analysis | O | X |
| Weight preparation | O | X |
| GPU command recording | O | X |
| GPU command submission and execution | O | O |
| Output handle assignment | O | O |

Weight preparation includes obtaining the needed buffers and transferring data. The actual transfer can be skipped for slots that already have a GPU buffer or have no CPU data. Inputs are also not uploaded if they are on the GPU and have no new CPU data.

Repeated calls skip graph analysis, weight preparation, and compute command recording. If input values changed, input transfer commands can still be recorded and submitted, and GPU computation runs every time.

### 3.2 Conditions for re-recording commands

Putting only new values into the same input buffer allows the recording to be reused, but if the buffers referenced by the commands or the execution path change, the commands must be re-recorded. The engine marks re-recording by comparing the following values or by receiving an invalidation request.

| What changes | Compared value or invalidation path |
|---|---|
| Adding or omitting an input | `InputNode::recordedShape_` (empty for an omitted input) |
| Requested output list | Previous `requestedOutputs_` |
| Input shape | `InputNode::recordedShape_` |
| Input GPU buffer | `InputNode::recordedInputBuffer_` |
| Input offset | `InputNode::recordedInputBaseOffset_` |
| Output storage | `data_` of the requested output `Tensor` and `cachedOutput_.data_` |
| Profile tags | Invalidated directly by `enableProfile()` and `disableProfile()` |
| Gate selection | `Gate::setOpen()` calls `invalidateCommandBuffer()` when the state changes |
| Explicit request | `invalidateCommandBuffer()` |
| Weight preparation | Right after `uploadModelParams()` |

`prepareInputs()` stores the new shape, buffer, and offset in `recorded*_` when a compared value differs.

Command re-recording uses the already analyzed graph, even when requested through `invalidateCommandBuffer()`.

## 4. Return and use of results

The output handles give access to the result storage. Before using the results, whether the GPU computation has finished and whether the data can be read on the CPU must be checked separately.

| Where the result is used | Handling |
|---|---|
| CPU | Download the result with `getData<T>()` or `downloadToHost()` and wait for the copy to finish. |
| Next GPU operation | Pass the same GPU buffer as input. Maintain the execution order of the work that produces the data and the work that uses it, along with the buffer lifetime. |

`NeuralNet::sync()` waits for GPU work to finish and does not copy data to the CPU. Downloads are handled by a separate readback copy command. When sharing data across different queues or with external GPU work, the synchronization conditions must be checked separately.

If the next call uses the same output buffer, the previous result can be overwritten. A copied handle also shares the same storage, so to keep a previous result, read the values before the update and copy them into separate memory.
