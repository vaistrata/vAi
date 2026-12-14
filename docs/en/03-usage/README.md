# How vAi works

This document describes the components of vAi and how it runs a model. Using the Llama 3.2 1B model provided with vAi as an example, it examines the roles of nodes, node groups, models, and tensors and how they relate to each other.

## 1. How it works

vAi records GPU commands once, and on later calls it replays that recording when the recording conditions are the same.

The [Llama 3.2 1B model](../../../models/production/llama3/net.h) takes input token IDs and returns a single next token ID. The following is the top-level connection of the actual model.

```cpp
input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");
```

![Graph in which the input token ID tensor passes through the embedding node, the decoder node group, the lmHead node, and the topkSampling node inside the Llama model and becomes the next token ID tensor](../../assets/llama-top-graph-en.svg)

A `Node` is a unit of operation, and a `NodeGroup` is a bundle that treats connected nodes as one. The `decoder` group in the figure contains the Transformer blocks. A model built with `NeuralNet` defines the external inputs and outputs and manages the execution of this graph. A `Tensor` is a handle that holds inputs, weights, intermediate results, and outputs. Conversion between strings and token IDs happens outside the model.

To reuse this graph's commands, the following rules apply.

1. **The graph is finalized before the first call.** The execution order is determined on the first call. Connections changed after that are not applied, so finish creating and connecting nodes before the first call.
2. **Operations separate preparation from recording.** When commands are recorded, each node looks at its inputs, prepares the output shape and other details, and then writes its GPU commands. Repeated calls with the same recording conditions submit the written commands again. When a recording condition changes, such as the input shape, the combination of inputs passed, or the Gate selection, the nodes are prepared and recorded again.
3. **Data is handled through handles that share storage.** When a new value is put into the same input `Tensor`, it can be uploaded to the same GPU buffer. The recorded commands that point to that buffer can then be reused.

[Running a model](execution-pipeline.md#4-what-changes-in-repeated-calls) compares the work done on the first call and on repeated calls.

## 2. Documentation by component

| Question | Documentation |
|---|---|
| Which slots does an operation use to receive tensors, and how does connecting differ from assigning a value? | [Node](node.md) |
| What does a group's exposed slot point to inside the group, and how are groups nested? | [NodeGroup](node-group.md) |
| How is a model called, and when is the graph finalized or are commands re-recorded? | [NeuralNet](neural-net.md) |
| When is data shared or copied, and when is it uploaded and the result read? | [Tensor](tensor.md) |
