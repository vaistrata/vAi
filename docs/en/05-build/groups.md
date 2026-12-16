# Writing custom groups

A group combines existing nodes and their connections into a reusable component. This page follows Llama's `GatedFeedForward` to write its configuration, members, internal connections, and exposed slots, and then connects it to a parent graph.

For a GPU computation that existing nodes cannot express, write a [node and kernel](nodes.md) first.

<a id="1-define-the-group-boundary-and-inputs-and-outputs"></a>

## 1. Define the operations to combine and the exposed inputs and outputs

The `decoder` of the [Llama model](../../../models/production/llama3/net.h) contains Transformer blocks, and the `ffn` of each block is a [GatedFeedForward](../../../vai/groups/gated-feed-forward.h). It performs a SwiGLU computation on the normalized input and adds the residual input.

The default path in this page is the configuration Llama uses: built with `fuseGlu = true` and with `shift` connected. Distinguish the group's own default configuration values from the values the model passes.

| Exposed slot | Value and shape | Internal slot |
|---|---|---|
| `in0` | FFN input `[..., inDim]` | `gateValue.in0` |
| `shift` | Value to add. In the default example, `[..., outDim]`, the same as the output | `out.shift` |
| `scale` | Value to multiply by, `[outDim]`. Not used in the default example | `out.scale` |
| `out0` | Sum of the FFN result and the residual `[..., outDim]` | `out.out0` |

`...` denotes the leading axes that are preserved. Llama uses the embedding size for `inDim` and `outDim`. The shift input's dtype must match the output, and more general shape conditions follow the checks in [Linear](../../../vai/nodes/linear.h). The group's output dtype follows the output settings of its internal nodes.

<a id="2-distinguish-configuration-values-from-structural-differences"></a>

<a id="21-constructor-configuration-values"></a>

<a id="3-create-components-as-members"></a>

<a id="31-construct-node-members-and-pass-configuration"></a>

## 2. Write the configuration and node members

A group inherits from `vai::NodeGroup` and holds nodes or subgroups as members. Its constructor receives a `Config` and passes the required values to each member.

| Configuration | Where it goes |
|---|---|
| `inDim`, `hiddenDim`, `outDim` | Dimensions of the input projection and output projection |
| `actType` | Activation function used by SwiGLU and others |
| `fuseGlu` | Whether to include the gate computation in the input projection |

`gateValue` receives the gate and value weights together. Its configured `outDim` is `2 * hiddenDim`, and the output of the GLU-fused path has size `hiddenDim`. The following `out` takes this size as its input.

Declare and initialize derived values used by multiple members before those members. C++ initializes members in declaration order, not in the order of the initializer list. Construct the nodes and groups to be connected directly where they will be used, and keep their addresses stable.

<a id="4-connect-internal-paths"></a>

<a id="41-connect-default-inputs-and-outputs"></a>

<a id="5-expose-slots-for-external-use"></a>

<a id="51-expose-internal-slots"></a>

## 3. Complete the internal connections and exposed slots

The following is the class body of `GatedFeedForward`. The required headers are `vai/nodes/linear.h` and `vai/nodes/gated-mul.h`, and the code is inside the `vai::group` namespace.

```cpp
struct GatedFeedForward : public vai::NodeGroup
{
    vai::node::Linear gateValue;
    vai::node::GatedMul gatedMul;
    vai::node::Linear out;

    struct Config {
        uint32_t inDim;
        uint32_t hiddenDim;
        uint32_t outDim;
        vai::ActType actType = vai::ActType::Silu;
        bool fuseGlu = false;
    };

    GatedFeedForward(Config config)
    : gateValue(
          { .inDim = config.inDim,
            .outDim = 2 * config.hiddenDim,
            .actType = config.fuseGlu ? config.actType : vai::ActType::None,
            .glu = config.fuseGlu })
    , gatedMul({ config.actType })
    , out({ .inDim = config.hiddenDim, .outDim = config.outDim })
    {
        if (config.fuseGlu)
            gateValue - out;
        else
            gateValue - gatedMul - out;

        defineSlot("in0", gateValue.slot("in0"));
        defineSlot("shift", out.slot("shift"));
        defineSlot("scale", out.slot("scale"));
        defineSlot("out0", out.slot("out0"));
    }
};
```

On the default path, `gateValue - out` is connected. The `gatedMul` object is also constructed but is not connected on this path. With fusion turned off, the connection is `gateValue - gatedMul - out`.

`defineSlot()` takes an external name and the internal slot that name refers to. Register one internal slot per external name. Registering the same name again does not add a connection target. To send an input to multiple nodes, branch an output internally.

The connection syntax is the same as in [node slot connections](../03-usage/node.md#2-connecting-node-slots). The connection operator does not convert shapes or dtypes. Insert any required conversion as a node, and preserve the order of activation and residual addition. For example, `f(x) + r` and `f(x + r)` are different computations.

## 4. Connect to a parent model or group

The parent determines the group's configuration and input paths. The following is an excerpt of the connections into `ffn` in [TransformerBlock](../../../vai/groups/transformer.h). `norm2` and `gate` are members created by the parent.

```cpp
norm2 - ffn;
gate/"then" - "shift"/ffn;
defineSlot("out0", ffn.slot("out0"));
```

The normalized value goes into `in0`, and the value from the residual path goes into `shift`. The parent group's output refers to `ffn.out0`. If `shift` is not connected, `out` does not add a residual.

Before execution, fill the weights of the internal nodes. The Llama loader concatenates the gate and value weights in that order into `gateValue["weight"]` and puts the output projection weights into `out["weight"]`. The [model's weight loader](models.md#3-write-the-weight-loader) handles this mapping.

At this point, the group is complete and ready to use in a parent graph. No separate `prepare()` or `run()` is written for the group; the internal nodes handle execution.

## 5. Extend with nesting, repetition, and conditional configuration

<a id="53-expose-subgroup-slots"></a>

### 5.1 Nesting subgroups

The parent determines the configuration passed to a subgroup, and the subgroup handles creating and connecting its internal nodes. A subgroup is also created as a member and connected, just like a node. Slots to expose are taken as in `defineSlot("out0", ffn.slot("out0"))`. Groups meant to be interchangeable must have compatible slot names and roles, and compatible shape and dtype conditions.

<a id="34-construct-repeated-groups-and-preserve-addresses"></a>

<a id="42-connect-repeated-groups-in-sequence"></a>

### 5.2 Constructing and connecting repeated groups

Repeated blocks can be stored in a vector. `Transformer` has a `std::vector<Block> blocks` member, where `Block` is an alias for the selected `TransformerBlock` type. The following block construction code is from the `Transformer` constructor. Code that applies per-block settings is omitted.

```cpp
const uint32_t L = config.base.nBlocks;
VAI_ASSERT(L >= 1);

blocks.reserve(L);
for (uint32_t i = 0; i < L; ++i)
{
    const bool last = i == L - 1;
    blocks.emplace_back(typename Block::Config{
        .base = config.base,
        // ...
        .sliceLastRow = config.sliceLastRow && last,
    });
}
```

Connected groups must keep their addresses ([Preserving node and group addresses in containers](../03-usage/node-group.md#4-preserving-node-and-group-addresses-in-containers)).

The parent group determines the repetition count and per-child settings. For example, an option that applies only to the last block can be set by the parent before constructing that block.

After all blocks are created, connect them in order.

```cpp
for (size_t i = 1; i < blocks.size(); ++i)
    blocks[i - 1] - blocks[i];
```

A fresh `Block::Config` is built and passed to each block. Settings that differ per child, such as `sliceLastRow`, which applies only to the last block, are decided before construction so that changed values from one block do not carry into the next.

<a id="33-conditionally-construct-optional-members"></a>

### 5.3 Conditional members and slots

`Node` objects and subgroups that are added or omitted according to configuration can be `std::optional` members. Check the configuration in the group constructor and construct each member only when needed. The following excerpt from [`MultiHeadAttention`](../../../vai/groups/multi-head-attention.h) creates `Node` objects only when required. It includes the member declaration and code from the constructor body.

```cpp
std::optional<vai::node::RmsNorm> normQ, normK;

// ... Constructor body
if (config.qkNormEps > 0.0f)
{
    normQ.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps, .inPlace = true});
    normK.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps, .inPlace = true});
}
```

`emplace()` constructs a `Node` directly inside the `optional` with the supplied configuration. When the condition is not met, the `optional` remains empty, with no `Node`. When connecting the graph, the engine's `-` syntax skips an empty `optional` in the middle and directly connects the preceding and following `Node` objects or groups.

Slots reference their owning `Node` and store the addresses of connected slots. Therefore, construct `Node` objects and groups directly in their final storage locations, and do not move or copy them while in use. Do not clear a connected `optional` or reconstruct its `Node` while in use either.

Write construction and connection based on the same configuration. The following is an excerpt of the connections in the same attention group.

```cpp
splitQ - normQ - "Q"/attn;
```

If `normQ` holds a node, the path goes through it; if it is empty, the preceding and following slots are connected directly. This path is fixed when the group is constructed.

An input that applies only when connected is exposed unconditionally. The `shift` of `GatedFeedForward` is always exposed, and `out` adds it only when the parent connects it. Whether GLU is fused changes only the connection path.

### 5.4 Input branching

The following connections in `MultiHeadAttention` send the output of `input`, an `Identity` member, to three projections.

```cpp
input - projQ;
input - projK;
input - projV;
```

The exposed input refers to `input.in0`, and internally `input.out0` is sent along several paths. If a later path has optional normalization, put the `optional` member in the same connection expression.

<a id="23-specialize-groups-by-connection-structure"></a>

<a id="32-construct-subgroups-by-type"></a>

### 5.5 Type-specific implementations and configuration

The types of `Node` objects or subgroups can change while keeping the same connection structure. The `Classic` and `Default` configurations of `TransformerBlock` share a connection structure but use different normalization `Node` and `FeedForward` group types.

The following type selection code is in the `vai::group` namespace.

```cpp
template<TransformerType layout> struct BranchFfn;
template<> struct BranchFfn<TransformerType::Classic> { using Type = FeedForward; };
template<> struct BranchFfn<TransformerType::Default> { using Type = GatedFeedForward; };
```

`Type` is `FeedForward` for `Classic` and `GatedFeedForward` for `Default`.
`BranchNorm` selects normalization `Node` types in the same way: `LayerNorm` for `Classic` and `RmsNorm` for `Default`. `TransformerBlock` declares its members with the selected types, so there is no need to write separate constructors and connection code for each configuration.

A model or parent group specifies the block configuration to use as follows.

```cpp
using ClassicBlock = vai::group::TransformerBlock<
    vai::TransformerType::Classic, vai::QkvLayout::Separate>;
```

The type of a `Node` or subgroup is selected by a template argument and determined at compile time. Settings that differ only in value, such as dimensions or repetition counts, are passed through `Config` when constructing the group.

Declare the member with the selected type and pass a configuration that matches that type.

```cpp
typename BranchFfn<layout>::Type ffn;

static auto ffnConfig(const TransformerConfig& base)
{
    if constexpr (layout == TransformerType::Classic)
        return FeedForward::Config{/* ... */};
    else
        return GatedFeedForward::Config{/* ... */};
}
```

The code above is an excerpt with the configuration fields omitted. It is used in the constructor as `ffn(ffnConfig(config.base))`. The function that builds the configuration only decides values, and construction and connection stay in the group constructor. A choice with no definition in `BranchFfn` and `BranchNorm` does not compile.

A group template can be specialized when the number of required `Node` objects or the connection paths differ. Write separate members, constructors, and connection code for each specialization.

The following excerpt shows selected members from the two specializations of `MultiHeadAttention`.

```cpp
template<QkvLayout layout> struct MultiHeadAttention;

template<>
struct MultiHeadAttention<QkvLayout::Separate> : public vai::NodeGroup
{
    using Config = MultiHeadAttentionConfig;

    vai::node::Linear projQ, projK, projV;
    // ... Remaining members, constructor, and connections
};

template<>
struct MultiHeadAttention<QkvLayout::Fused> : public vai::NodeGroup
{
    using Config = MultiHeadAttentionConfig;

    vai::node::Linear projQKV;
    // ... Remaining members, constructor, and connections
};
```

A model or parent group selects the implementation through a template argument. The selected implementation's constructor creates and connects the `Node` objects for that configuration.

When multiple implementations accept settings with the same meaning, define the configuration struct outside the group and share it. Both specializations in this example use the same configuration type through `using Config = MultiHeadAttentionConfig;`. This allows a model or parent group to pass values to the constructor using the same configuration type even when the internal implementations differ. Settings not shared with other implementations can be defined inside the group, as in `FeedForward::Config`.

The engine does not require template specialization. When only values differ, such as dimensions and repetition counts, receive them through `Config`.

### 5.6 Passing external state

If the group contains a node that needs an external buffer or state, give the group a method that passes it along. The parent calls this method following [the model's state management](models.md#5-manage-repeated-calls-and-execution-state). When changing GPU-readable state on the CPU, wait for the previous execution to complete.

## 6. Verify inputs, outputs, and computation for each configuration

Put the group in a small test model and compare it with a reference computation using the same inputs and weights.

- Check that each exposed name refers to the intended internal slot. Check conditional slots such as `shift` for each configuration.
- Use supported shapes and dtypes, and check that the conditions of each pair of connected operations match.
- For GatedFeedForward, check the order of residual addition and activation, and the order of the gate and value weights. Compare the fused and unfused results within a tolerance suited to the dtype.
- Check with and without optional members, with one and with several repeated blocks, and with the separate settings of the last block.
- Check that member addresses do not change after connection and that results stay correct across repeated calls.
