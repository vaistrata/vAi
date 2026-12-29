# Node

A node represents one operation and receives and sends tensors through named slots. `Node` is the unit in which a model's commands are prepared and recorded.

The end of the [Llama model](../../../models/production/llama3/net.h) is `decoder - lmHead - topkSampling`. `lmHead` is a `Linear` node that turns the Transformer's result into scores over the vocabulary, and `topkSampling` is a node that picks the next token from those scores.

The following is an excerpt of the `Linear` configuration and connection used inside the model. `modelCfg` is the Llama model configuration.

```cpp
vai::node::Linear lmHead({
    .inDim = modelCfg.trf.embedDim,
    .outDim = modelCfg.vocabSize,
});

lmHead - topkSampling;
```

A node can also record multiple GPU kernels. Some nodes, such as `Identity` and `Flatten`, share data storage and record no compute commands.

<a id="1-slots"></a>

## 1. Slots and tensors

A slot is where a node holds tensors and exchanges them with other nodes. Slots have no type: their role follows from their connections and from who prepares the value.

| Role | Who prepares the value | Purpose |
|---|---|---|
| Input | Preceding node or model input | Value fed into the operation |
| Output | Node | Result of the operation |
| Weights and state | User or node | Weights, and state kept between executions |
| Workspace | Node | Workspace inside the operation |
| Weight or input | User or preceding node | Parameter filled with weights or received through a connection |

### 1.1 Input

Receives the output of a preceding node through a connection. At the start of the graph, it receives the tensor passed as a model input. Llama's `lmHead` receives the output of `decoder` in `in0`.

### 1.2 Output

In `prepare()`, the node determines the shape and dtype of the result and prepares the tensor. `run()` records the GPU commands that fill that buffer. The `out0` of `lmHead` holds the scores over the vocabulary and connects to `in0` of the next node, `topkSampling`.

### 1.3 Weights and state

Holds fixed values such as weights, or state that changes during execution such as a KV cache.

- The user prepares the weights an operation needs, such as `Linear`'s `weight`. If a required weight is missing, the node fails when it validates shapes.
- The node prepares its own state. Examples are `CacheManager`'s `K_cache` and `V_cache`, and `Rope`'s `freqs`. A KV cache is state that holds the keys and values of previous tokens, and `CacheManager` creates the cache tensors at construction when `kvCacheSize` is greater than 0.

Values set from outside remain after recording. Values the recording fills (outputs, workspaces, inputs received from preceding nodes) are cleared after recording, so inference results are received through [model outputs](neural-net.md#1-model-inputs-and-outputs). A connected slot cannot be given a tensor in advance.

### 1.4 Workspace

Workspace used inside an operation, such as `Linear`'s `partial`. It may be allocated only on the execution paths that need it and is not used for graph connections.

### 1.5 Weight or input

A parameter that the weight loader fills or that receives a preceding node's output through a connection. When not connected it uses the value the loader filled, and when connected it uses the preceding node's value. `Linear`'s `bias` and a normalization node's `scale` and `shift` work this way. If the loader does not fill it and it is not connected, it is not applied.

<a id="21-slot-names"></a>

### 1.6 Slot names and configuration

Slot names are set when the node is constructed. Accessing a nonexistent name throws an exception.

```cpp
lmHead.slot("weight");   // Slot present in Linear
lmHead.slot("scale");    // Slot not present in Linear: exception
```

Slots can also depend on the node configuration. `CacheManager`'s `K_cache` and `V_cache` exist only when `kvCacheSize` is greater than 0. `Linear`'s `bias`, `scale` and `shift` slots always exist: each applies only when it has a value or is connected. Llama's `lmHead` uses no bias.

The slot tables in [Built-in nodes](../06-nodes.md) show the slot configuration of each built-in node.

<a id="3-connections"></a>

## 2. Connecting node slots

The connection operator `-` connects an output slot of the node on the left to an input slot of the node on the right. Connected slots share one tensor.

```cpp
lmHead/"out0" - "in0"/topkSampling;
```

<a id="31-selecting-slots"></a>

### 2.1 Selecting slots

The slot selection operator `/` selects an input slot when placed on the left of a node and an output slot when placed on its right. When it is omitted, `in0` and `out0` are used respectively.

| Notation | Input slot | Output slot |
|---|---|---|
| `node` | `in0` | `out0` |
| `"X"/node` | `X` | `out0` |
| `node/"Y"` | `in0` | `Y` |
| `"X"/node/"Y"` | `X` | `Y` |

So the connection above can be shortened to `lmHead - topkSampling`. The engine does not check slot roles, so select an input slot on the input side and an output slot on the output side.

<a id="32-nodes-with-multiple-slots"></a>

### 2.2 Multiple inputs and output branches

`Attention` receives `Q`, `K`, and `V` inputs, so each slot is selected explicitly. The following figure omits the intermediate transformations and the cache so that only the slot connections are shown.

![Graph connecting the outputs of three Linear nodes to Attention's Q, K, and V slots](../../assets/node-slots-en.svg)

In Llama's actual attention, values that have gone through the transformations and the cache enter each slot. The following is the end of the connections in [MultiHeadAttention](../../../vai/groups/multi-head-attention.h).

```cpp
splitQ - "Q"/attn;
cacheMgr/"outK" - "K"/attn;
cacheMgr/"outV" - "V"/attn;
```

One output can connect to multiple inputs. For example, the same value can be sent to an operation path and to a residual connection. The following example merges them with a separate `Add` node.

```cpp
input - norm1 - mhAttn - "in0"/add1;
input                  - "in1"/add1;
```

The two connections go to different inputs of `Add`, so `in0` and `in1` are distinguished. The Llama implementation uses the `shift` slot of the projection node instead of a separate `Add`.

### 2.3 Merging Gate paths

An input slot takes only one output slot. Connecting a second one throws an exception. Two paths that split at a Gate are joined by a `Concat` with `allowPartialInputs` on.

```cpp
gate/"then" - relu        - "in0"/merge;   // merge: Concat, allowPartialInputs = true
gate/"else" - passthrough - "in1"/merge;
```

Only the selected path is recorded in the commands, and its value becomes the output of `merge`.

<a id="2-working-with-slots"></a>

<a id="22-reading-values-and-accessing-slots"></a>

## 3. Reading and writing slot values

`[]` returns the tensor held in a slot, and `slot()` returns the slot used for connections.

```cpp
net.lmHead["weight"];       // Tensor&
net.lmHead.slot("out0");    // NodeSlot&
```

The following is an assignment in the [Llama weight loader](../../../models/production/llama3/meta-weights.h). `net` is the Llama model, and the loader performs this assignment after reading the embedding weights.

```cpp
net.lmHead["weight"] = net.embedding["weight"];
```

This assignment creates no graph connection. It makes the tensors in the two slots point to the same weight storage.

<a id="4-node-lifecycle"></a>

## 4. Preparation and recording at run time

When recording commands, the model calls `prepare()` and `run()` on each node to be executed.

| Function | What it does |
|---|---|
| `Node::prepare()` | Validates shapes and dtypes, and prepares output tensors, workspace, and pipelines. |
| `Node::run(cmdBuff)` | Records GPU commands in the command buffer. |

GPU computation happens after this recording is submitted to a queue. On repeated calls with the same recording conditions, the existing recording is submitted without calling the two functions again.

When commands are re-recorded because the input shape or another condition changed, the nodes are also prepared again. Nodes whose kernel depends on the shape choose their pipelines again at this point.
