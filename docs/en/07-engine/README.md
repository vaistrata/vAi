# Engine internals

This document describes the internal processes by which the vAi engine runs a graph and manages tensor data and GPU buffers.

GPU commands also record the buffers they use. So when modifying engine code, check both when commands must be re-recorded and when the buffers those commands reference are kept or reused.

| Document | Contents |
|---|---|
| [Execution flow](execution-pipeline.md) | Processing order of a single call, first and repeated calls, command re-recording and use of results |
| [Graph and execution paths](graph.md) | Slot connections, graph sorting, selection of nodes to run |
| [Tensor storage and buffers](tensor.md) | `TensorData`, upload and download, buffer return and reuse |
