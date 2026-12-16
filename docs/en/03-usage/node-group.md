# NodeGroup

A node group is a subgraph that treats connected nodes as one. In the Llama model, `decoder` is a group that bundles multiple Transformer blocks.

A group exposes slots of its internal nodes under external names. The model connects the group through these slots. The internal `Node` objects handle the actual preparation and command recording, and `NodeGroup` has no `prepare()` or `run()` of its own. The built-in groups are in [`vai/groups`](../../../vai/groups/).

## 1. Exposed slots and internal nodes

Each Transformer block in Llama has a [GatedFeedForward](../../../vai/groups/gated-feed-forward.h) group named `ffn`. The slots of this group point to the following internal slots.

| Group slot | Internal slot | Role |
|---|---|---|
| `in0` | `gateValue.in0` | Value fed into the FFN |
| `out0` | `out.out0` | Result of the FFN |
| `shift` | `out.shift` | Value added to the result. Applied only when connected |
| `scale` | `out.scale` | Value the result is multiplied by. Applied only when set or connected |

A connection to `in0` of `ffn` from outside actually connects to `in0` of the `gateValue` node.

Llama's default configuration fuses the GLU computation into the first `Linear`, so the main path of the FFN is as follows.

```cpp
gateValue - out;
```

With `fuseGlu = false`, a `gatedMul` node is connected in between.

```cpp
gateValue - gatedMul - out;
```

Even a node declared as a member may not be connected to the graph, depending on the configuration. Even with a different configuration, the exposed slots point to the same internal inputs and outputs.

<a id="1-connections"></a>

## 2. Connecting nodes and groups

In a model, groups and nodes appear in the same connection expression. The following is part of the [Llama model](../../../models/production/llama3/net.h).

```cpp
embedding - decoder - lmHead;   // Node - group - node
```

Groups can also be connected to each other. `Transformer` connects its blocks in order.

```cpp
for (size_t i = 1; i < blocks.size(); ++i)
    blocks[i - 1] - blocks[i];
```

Only exposed names can be selected as slots of a group. The rules for `-`, `/`, and choosing the default slot follow [Node: Connecting slots](node.md#2-connecting-node-slots).

## 3. Group nesting and input branching

<a id="2-nesting"></a>

### 3.1 Reading nested groups

Expanding Llama's `decoder` shows the following relationships. The tree below shows containment and lists only some of the nodes.

```text
Llama model (NeuralNet)
└─ decoder: Transformer (NodeGroup)
   ├─ blocks: collection of TransformerBlocks
   │  ├─ norm1, norm2: RmsNorm (Node)
   │  ├─ mhAttn: MultiHeadAttention (NodeGroup)
   │  │  └─ Nodes for projection, cache, Attention, and others
   │  └─ ffn: GatedFeedForward (NodeGroup)
   │     └─ gateValue, out, and other Nodes
   └─ finalNorm: RmsNorm (Node)
```

Even with nested groups, outer connection expressions use the exposed slots. The output of `TransformerBlock` leads to the output of its internal `ffn`, which in turn points to the output slot of the `out` node.

<a id="3-identity"></a>

### 3.2 Input branching

A Transformer block sends the same input to the main operation path and to the residual path. The following is an excerpt of the connections in [TransformerBlock](../../../vai/groups/transformer.h).

```cpp
input - norm1 - mhAttn - lastRow - gate/"then" - norm2 - ffn;
input - "shift"/mhAttn - lastRow - gate/"then" - "shift"/ffn;
```

Here, `input` is an `Identity` node that passes its data through unchanged. The first line is the main path through normalization, attention, and the FFN, and the second line is the path to the residual inputs. Llama adds the residual in the last projection node of each group.

`lastRow` and `gate` are optional nodes that exist depending on the configuration. An empty `optional` is skipped in a connection expression. Llama's last block uses `lastRow`, which picks the last row, and also uses `gate` when chunked prefill is enabled.

<a id="4-precautions-when-using-containers"></a>

## 4. Preserving node and group addresses in containers

Connections point to the addresses of nodes and slots, so objects used in connections must stay where they were constructed. The same applies when `Node` and `NodeGroup` objects are stored in containers.

The following shows how `Transformer` constructs its blocks, with the per-block configuration omitted.

```cpp
blocks.reserve(config.base.nBlocks);
for (uint32_t i = 0; i < config.base.nBlocks; ++i)
{
    // Prepare the per-block configuration in blockCfg
    blocks.emplace_back(blockCfg);
}

for (size_t i = 1; i < blocks.size(); ++i)
    blocks[i - 1] - blocks[i];
```

Reallocation in `std::vector` moves the existing elements. Inserting a temporary object, as in `push_back(Block(...))`, also causes a copy or move. If slots are left pointing to the original objects, the connections become invalid and execution may access the wrong objects.

| Method | How it keeps addresses |
|---|---|
| `reserve` and `emplace_back` | Reserves the needed space first and constructs elements directly in it. This prevents later reallocation. |
| `std::unique_ptr` | Keeps nodes in separate memory and stores pointers in the container. Moving the pointers does not move the nodes. |

```cpp
std::vector<std::unique_ptr<Block>> blocks;
blocks.push_back(std::make_unique<Block>(blockCfg));
```

vAi's built-in `Transformer` uses the first method. With other containers as well, check the lifetime and addresses of connected objects when moving or erasing elements.
