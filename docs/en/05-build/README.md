# Building with vAi

These pages cover how to write models, groups, and nodes with vAi. Each one defines the inputs and outputs of what is being built, completes a basic implementation, then extends it with the required features and verifies the results.

| What you need | What to write and when it is done | Prerequisites |
|---|---|---|
| Set up the overall inputs, outputs, and execution | [Writing custom models](models.md): connect the graph and the weight loader to get results from an input | [NeuralNet](../03-usage/neural-net.md), [Tensor](../03-usage/tensor.md) |
| Bundle existing operations into a reusable component | [Writing custom groups](groups.md): use a group with internal connections and exposed slots in a parent graph | [NodeGroup](../03-usage/node-group.md), [Slot connections](../03-usage/node.md#2-connecting-node-slots) |
| Implement a new GPU computation | [Writing custom nodes and kernels](nodes.md): connect tensor preparation, the kernel, and command recording, then check the computed result | [Node](../03-usage/node.md), [Vulkan basic concepts](../09-vulkan-objects.md) |

If a model can be expressed with built-in nodes and groups, start with writing the model. To reuse the same connections, bundle them into a group, and when a required GPU computation is missing, add a node and kernel.

The model example is the actual Llama 3.2 1B, and the group example is the GatedFeedForward inside it. Node writing uses ReLU, a simple operation, as a separate example. Each page shows a basic implementation all the way through, then extends it with nesting, conditional configuration, or repeated execution.
