# Graph and execution paths

This document describes the internal implementation that stores node connection information and, from those connections, determines the execution order and the nodes to run.

Graph analysis and GPU command recording require two decisions. First, the order in which nodes must precede one another is determined, and when commands are recorded, the nodes that can run with the given inputs and Gate states are selected.

## 1. Main objects and responsibilities

A model call starts in `NeuralNet`, but storing connection information and choosing execution paths are split among the objects below.

| Object | Responsibility |
|---|---|
| `NeuralNet` | Manage named input and output boundaries, sort nodes, select active inputs, prepare resources, and record, submit, and synchronize GPU commands |
| `Node` | Define and look up named slots, prepare operations with `prepare()`, and record GPU commands with `run(cmd)` |
| `NodeSlot` | Store the parent node and the `Wire` that connected slots share (current `Tensor` value and connection information) |
| `InputNode` | Pass external input to a graph output slot |
| `OutputNode` | Keep a reached graph output as a separate handle in `cachedOutput_` |
| `NodeFlow`, `NodeGroup` | Describe connections with `-` and `/`; groups expose internal slots under external names |
| `GraphController` | Determine which nodes to include in command recording based on active inputs and Gate branches |

## 2. NodeSlot

A `NodeSlot` is a connection point in the graph, and a `Tensor` is the data handle currently held in that slot. `Node::slot(name)` returns a `NodeSlot&`, and `Node::operator[]` takes the same name argument and returns the slot's `Tensor&`.

### 2.1 Structure

```cpp
class NodeSlot {
    struct Wire {
        Tensor tensor;                    // Tensor handle the connected slots all see
        NodeSlot* from = nullptr;         // Slot that gives the value
        std::vector<NodeSlot*> to;        // Slots that take the value
        const Node* lastUser = nullptr;   // tensor is cleared after this node is recorded; nullptr: it stays
    };

    Node& parent_;                        // Parent node
    std::shared_ptr<Wire> wire_;          // Connected slots point to the same Wire
};
```

An unconnected slot has a `Wire` of its own.

Slots are added with `addSlot(name)` in a `Node` subclass constructor. Adding a slot with the same name again does not create a duplicate because it uses `try_emplace`. `slot()` and `operator[]` throw a `std::map::at()` exception if the name does not exist.

`fromSlot()` returns the slot that gives this slot its value, or `nullptr` if there is none. `toSlots()` returns the slots this slot gives its value to. Sorting and execution path selection work from this direction.

### 2.2 Common rules

- **Connection checks**: `NodeSlot::connect(a, b)` does not check slot roles. The value flows from `a` to `b`. Connecting two or more outputs to one input slot throws an exception.
- **Slot values**: Connected slots share one `Tensor` handle. A tensor a node prepares in its output slot is visible right away in the connected input slots.

## 3. Connections

### 3.1 Input and output boundaries

`NeuralNet::input(name)` returns a named `InputNode`, and `NeuralNet::output(name)` returns a named `OutputNode`. Both use `std::map::try_emplace()` internally: the first call creates a boundary, and subsequent calls with the same name return the existing one.

`InputNode` has `in0` and `out0` slots, and `OutputNode` has only an `in0` slot.

External inputs are assigned to the corresponding `InputNode`'s `in0` and passed to `out0` in `InputNode::prepare()`. From there on, connected slots see the same `Tensor`. `OutputNode::prepare()` copies the handle in a reached `in0` to `cachedOutput_`, which keeps it until the next recording. For an output the recording does not reach, `cachedOutput_` is empty.

### 3.2 `NodeSlot::connect()` and disconnection

Inside a model, one node's output slot is connected to the next node's input slot. The function that stores the connection information in both slots is `NodeSlot::connect(a, b)`.

```cpp
NodeSlot::connect(producer.slot("out0"), consumer.slot("in0"));
NodeSlot::disconnect(producer.slot("out0"), consumer.slot("in0"));
```

`connect(a, b)` makes `b` point to the `Wire` of `a` and records the two slots in that `Wire`'s `from` and `to`. It does not add duplicate connections in the same direction. `disconnect(a, b)` removes `b` from `to` and gives `b` a new `Wire`. Neither function updates the graph reanalysis or command buffer re-recording flags.

### 3.3 The `-` and `/` operators

The connection operators used in model code also end up calling `NodeSlot::connect()`.

`NodeFlow` in `graph-flow.h` temporarily holds the nodes to connect and their default slot names. `-` connects the output slot on the left to the input slot on the right, with defaults of `out0` and `in0`. `/` selects a specified slot instead of the default.

`NodeGroup` exposes a **pointer** to a member slot with `defineSlot("groupName", member.slot("slotName"))`. Also, when a `std::optional<Node subclass>` or `std::optional<NodeGroup subclass>` is empty, the corresponding connection point is skipped.

### 3.4 Pointers and object lifetime

`sortedNodes_` and slots exposed by `NodeGroup` use non-owning pointers. If a node or slot changes address or is destroyed, this information may become invalid. A `Wire` is owned by its connected slots together, and when a slot is destroyed its destructor disconnects it.

The `Node` constructor stores a non-owning pointer to the current `NeuralNet` through `NeuralNet::current()`. The `NeuralNet` constructor sets the thread-local `currentNet_`, but the destructor does not reset it. Do not access this pointer after the model is destroyed.

## 4. Graph sorting

Connecting slots determines which nodes exchange tensors. When commands are recorded, a node that produces an input must be processed before the nodes that use that input. `sortNodes()` follows the connection information to determine this order.

`NeuralNet::sortNodes()` starts from **all input boundaries** and follows each slot's outgoing connections (`toSlots()`) with DFS. It computes incoming degrees for the reached nodes and edges, performs a topological sort with **Kahn's algorithm**, and stores the result in `sortedNodes_`. If the number of sorted nodes differs from the number visited, it raises a cycle error.

The sort includes all nodes reachable from input boundaries, regardless of whether they are used for an output. After the topological sort, `GraphController::build(sortedNodes_, totalInputs)` runs.

`sortNodes()` analyzes only the structure; weight preparation and command buffer recording are done separately in later steps.

### 4.1 When sorting happens

`needToRebuildGraph_` starts as `true` and becomes `false` after `sortNodes()` runs during the first execution. There is no path that detects connection changes and sets this flag back to `true`.

Although `sortNodes()` is public, calling it directly does not also invalidate resources and commands. `invalidateCommandBuffer()` leaves the sort as is and requests only command re-recording.

## 5. Execution path selection

The sorted list contains every node reachable from the model inputs. Which of these nodes are included in the current recording depends on the given inputs and Gate states. `GraphController` handles this selection.

`GraphController::build()` reads the sorted graph and computes the Gate branches that reach each node and the **minimal combinations of active inputs** needed to execute it. There can be up to 64 Gates and up to 64 input boundaries.

When recording a command buffer, `beginRecord()` incorporates each Gate's current `isOpen()` state and whether each input node's `in0` holds a tensor. `prepare()` and `run(cmd)` are called for a node only when `hasNeedsFed(nodeIdx)` is `true`.

If an input slot has no producer connection at all, that slot is excluded from `GraphController`'s input dependency combinations.

When graph analysis and path selection are used during a call is described in [Execution flow: step-by-step behavior](execution-pipeline.md#2-step-by-step-behavior-of-a-single-call), and the criteria for re-recording existing commands in [Re-recording conditions](execution-pipeline.md#32-conditions-for-re-recording-commands).
