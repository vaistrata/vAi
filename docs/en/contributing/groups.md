# Group contribution rules

These are the rules for submitting a node group to the official repository. Write the group header and its descriptive comment, then record verification results for the supported configurations in the PR. [Writing custom groups](../05-build/groups.md) covers how to implement a group.

## 1. File placement and header includes

| Purpose | File location |
|---|---|
| Group used by multiple models | `vai/groups/<name>.h` |
| Group used by a specific model | `models/<impl>/<model-name>/groups/<name>.h` |

A group consists of a header only. If the group only combines existing `Node` objects and groups, do not add kernels or build settings.

Include the headers of the nodes and subgroups that the group uses in the group header. Also include the group header in the C++ files that use the group.

## 2. Writing group declarations and comments

Value members, a constructor that takes a `Config`, and the following code style are repository conventions.

| Item | Writing rule |
|---|---|
| Declaration | Declare as `struct GroupName : public vai::NodeGroup`. |
| Namespace | Put a group used by multiple models in `vai::group`, and a group used by a specific model in `model::<impl>::<model-name>::group`. |
| Initialization | Initialize `Node` configuration with designated field names. Declare required derived values before the members that use them. |
| Shared configuration | When multiple implementations accept the same settings, define a shared type and use `using Config = ...;`. |
| Supported configurations | Make unsupported template choices fail at compile time. |
| Naming and code style | Follow the [code conventions](workflow.md#5-code-conventions). |
| Headers | Add header guards. Mark regular function definitions outside class definitions as `inline`. |
| Descriptive comments | Describe the computation, inputs and outputs, conditional slots, and supported conditions. |

The following example is an excerpt from the descriptive comment for `FeedForward`.

```cpp
/////////////////////////////////////////////////////////////////////////////////////////
// FeedForward - two-layer MLP, the activation fused into the first projection
// Input: in0 [..., inDim], optional shift [..., outDim], optional scale [outDim]
// Output: out0 [..., outDim] = scale * fc2(activation(fc1(in0))) + shift
//
// ... Optional settings and computation details
/////////////////////////////////////////////////////////////////////////////////////////
```

## 3. Verification results and PR contents

Verify the group as described in [Verifying inputs, outputs, and computation for each configuration](../05-build/groups.md#6-verify-inputs-outputs-and-computation-for-each-configuration), then record the following in the PR description.

| Item to record | Content |
|---|---|
| Inputs and configuration | Shapes and dtype used, template choices, and `Config` |
| Exposed slots | Inputs and outputs checked, and the settings under which conditional slots appear or disappear |
| Reference comparison | Reference computation and weights, tolerance, and comparison results |
| How to reproduce | Model or test used for verification, and how to build and run it |

Submit the group header together with the code used for verification or instructions to reproduce it. If new nodes or kernels were also added, provide the bindings, tests, and required generated documents as described in [Node contribution rules](nodes.md). Check the items common to all submissions in [Checks before opening a PR](workflow.md#63-checks-before-opening-a-pr).
