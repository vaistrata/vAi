# Tensor storage and buffers

This document describes the internal implementation responsible for `Tensor` data storage and transfer, and for GPU buffer lifetime and reuse.

Input values written on the CPU are uploaded before GPU computation, and GPU outputs are downloaded when read on the CPU. In this process, several `Tensor` objects can share the same storage, and when the last reference to a storage is gone, its GPU buffer returns to the pool.

## 1. Tensor and TensorData

`Tensor` is a handle, and the actual storage is `TensorData`.

```cpp
class TensorData
{
    HostBuffer hostData_;             // Host data (std::vector<char>)
    bool hostUploaded_ = false;       // Whether Host data has been uploaded to Device
    const Dtype dtype_;               // Data type
    vai::PooledBuffer buffer_;        // Device buffer and responsibility for returning it

    std::pair<NeuralNet*, uint64_t> lastSubmission_{nullptr, 0}; // Submission info of the last GPU output
    std::pair<NeuralNet*, uint64_t> hostSyncedAt_{nullptr, 0};   // GPU output downloaded to Host
};

class Tensor
{
    std::shared_ptr<TensorData> data_; // Shared storage
    std::vector<uint32_t> shape_;      // Shape
    uint32_t baseOffset_ = 0;          // Starting position (in elements)
};
```

Shape and Offset are in `Tensor`; Host data, the Device buffer, Dtype, and transfer state are in `TensorData`. Copying, `reshape()`, and `view()` only increase the `shared_ptr` count and share the `TensorData`. `permute()`, `split()`, and `concat()` create a new `TensorData` and copy Host data.

Constructing with a Shape creates the storage through `std::make_shared<TensorData>(dtype)`; at this point, Host data is empty and there is no Device buffer. `resize()` gives a new Shape and Dtype. It keeps the Device buffer if the Dtype is the same and the result fits there, and creates a new `TensorData` otherwise. `byteOffset()` computes the byte position by multiplying the Offset by the element size.

## 2. PooledBuffer

`PooledBuffer` holds the GPU buffer inside `TensorData` and returns it to the pool.

`PooledBuffer` contains the GPU buffer handle `eva::Buffer` and a `std::shared_ptr` to the `BufferPool` that manages that buffer. To keep a buffer from being returned to the pool twice, copying is prohibited and only moving is allowed. So `TensorData` cannot be copied either. After a move, the source's buffer handle becomes empty.

![Two Tensors point to the same TensorData through shared_ptr, and TensorData manages Host data and the GPU buffer through HostBuffer and PooledBuffer](../../assets/tensor-storage-en.svg)

Because `PooledBuffer` holds a `shared_ptr` to the `BufferPool`, the pool also stays alive while the buffer is in use.

## 3. Setting values and state flags

Writing new values to a tensor on the CPU can make it differ from the contents of the existing GPU buffer. So that the engine can decide whether to upload on the next call, the functions that write values update the transfer state along with the data.

`setFloats()` and `setData<T>()` adjust the size with `hostData_.resize()` and then write the values. If the existing capacity is sufficient, no reallocation occurs. After writing, they reset the following state.

- `hostUploaded_ = false`: Marks the new Host data as not yet uploaded to Device
- `lastSubmission_ = {nullptr, 0}`: Clears the previous GPU output information

The attached Device buffer is left as is.

`setFloats(std::vector<float>&&)` moves the supplied vector into an internal temporary vector, then writes it to Host storage. It does not take over the input vector's memory as is, so copying or conversion occurs depending on the Dtype.

| Flag | Role | When it changes |
|---|---|---|
| `hostUploaded_` | Whether Host data has been uploaded | `false` in a setter, `true` when the input upload is recorded |
| `lastSubmission_` | Submission information of the last GPU output | Updated when a GPU output is submitted, reset in a setter |
| `hostSyncedAt_` | GPU output last downloaded to Host | Updated when `downloadToHost()` completes |

## 4. Upload

Data written on the CPU must be transferred to a GPU buffer to be used in GPU computation. Inputs can change on every call, while weights stay on the GPU after upload, so uploads in the two cases are handled by different functions.

### 4.1 Inputs

`NeuralNet::prepareInputs()` handles the following for each active input of the current call. If `hasHostData() && !hostUploaded() && !lastSubmission().second`, there is data to upload. If there is neither a Device buffer nor data to upload, an assert fails.

1. If there is no Device buffer, obtain one with `requestBuffer(STORAGE | TRANSFER_SRC | TRANSFER_DST, DEVICE_LOCAL, bytes, nextPow2(bytes))`.
2. Get a `HOST_VISIBLE | HOST_COHERENT` Staging buffer from the pool and `memcpy` the data into it.
3. Record a barrier and `copyBuffer()` in the upload command buffer.
4. Set `hostUploaded_` to `true` with `markHostUploaded()`. The Host copy remains.

A ring of `kInputUploadRing` (3) upload command buffers is used in rotation. Staging buffers are kept in `pendingStaging_` together with their submission number, and are returned to the pool once the timeline passes that number.

### 4.2 Weights

`NeuralNet::uploadModelParams()` processes each `Tensor` in the sorted nodes' slots that has a Shape and no Device buffer. What meets this condition is the values the loader or a setter put in from outside.

1. Obtain a buffer of the exact size with `requestBuffer(STORAGE | TRANSFER_DST, DEVICE_LOCAL, bytes, bytes)`.
2. If there is Host data, record the transfer with `TensorUploader::upload()`, then clear the Host data and release its capacity with `clearHostData(true)`.
3. Attach the buffer with `bindBuffer()`.

`TensorUploader` sends data in pieces through a Staging buffer of `uploadChunkSizeMiB` size, and flushes a full chunk with `flush()` before reusing the buffer. The destructor also calls `flush()`, so the transfer is complete when the function returns.

![Path by which Host data is copied into the Staging buffer by CPU memcpy and into the Device buffer by GPU copyBuffer, then used in GPU computation](../../assets/upload-path-en.svg)

## 5. Download

Reading a GPU result on the CPU requires a copy in the opposite direction. In this case, unnecessary transfers are skipped by checking whether the same result has already been downloaded.

`Tensor::downloadToHost()` is used only on a `Tensor` that has `lastSubmission_` (an output of a model run).

1. If `hostSyncedAt_ == lastSubmission_`, the result has already been downloaded, so return immediately.
2. Get a `HOST_CACHED | HOST_VISIBLE` Readback buffer with `requestBuffer(TRANSFER_DST, ..., bytes, nextPow2(bytes))`.
3. Record `copyBuffer()` in a download-only command buffer and wait for completion with `submit().wait()`.
4. After `map()`, make the Device writes visible to the CPU with `invalidate()` and copy the data into `hostData_`.
5. Update `hostSyncedAt_` to `lastSubmission_`.

This function waits only for the Readback copy command to finish. When sharing data across different queues or with external GPU work, check the queue ordering and synchronization contracts of `eva`.

`getData<T>()` calls `downloadToHost()` and then returns `hostData_` as `const T*`.

## 6. Flows by purpose

When values are set and transferred depends on what the tensor is used for.

### 6.1 Weights

```text
Create Host data from a checkpoint
  -> Host-only operations if needed
  -> Assign to a node slot
  -> Obtain a Device buffer and transfer in uploadModelParams() on the first run
  -> Remove Host data
  -> Keep the Device buffer
```

Values set from outside are not reset after command recording, so the Device buffer stays in use while references to the `TensorData` remain.

### 6.2 Inputs

```text
Create with a Shape and Dtype
  -> Set Host data with a setter
  -> Obtain a Device buffer and transfer in prepareInputs() on the first run
  -> Set new values with a setter
  -> Transfer to the same Device buffer on the next run
```

If the Shape, Device buffer, and Offset stay the same, the command buffer can be reused even when input values change.

### 6.3 Intermediate results

```text
Determine the output Shape in Node::prepare()
  -> Obtain a Device buffer from BufferPool in recordCommands()
  -> Record GPU commands
  -> Connected nodes read the same Tensor
  -> Reset the Tensor after the last node that uses it is recorded
  -> Return the buffer when the last reference is released
```

A tensor that `prepare()` gave a Shape but that has no buffer gets one with `requestBuffer(STORAGE | TRANSFER_SRC | TRANSFER_DST, DEVICE_LOCAL, bytes, bytes * 2.5)`. A tensor is cleared right after the `run(cmd)` of the last node that uses it is recorded, so a returned buffer can be handed again to a later node in the same recording.

### 6.4 Final outputs

Before recording, the Device buffer of the output `Tensor` passed by the user is put, without a Shape, in the `in0` of the `OutputNode`. The output slot connected to it sees the same `Tensor`, so if the result the node sets with `resize()` fits in that buffer, it is written there directly. If the Dtype differs, the Offset does not meet the device's alignment, or there is not enough space from that Offset, a new buffer comes from the pool. So passing the same output `Tensor` in repeated calls overwrites the result in the same buffer.

```text
OutputNode::prepare() keeps the result in cachedOutput_
  -> operator() assigns the handle to the user's output Tensor after submission
        ├─ Use on CPU: downloadToHost() / getData<T>()
        └─ Use on GPU: pass the same Device buffer as the next input
```

## 7. Return and reuse

How long a buffer is kept differs by purpose, but the process of returning it to the pool when the last reference to its storage disappears is the same. The pool keeps returned buffers and provides them again to later requests that meet the conditions.

### 7.1 Destruction

When a `Tensor` is destroyed, the number of references to its `TensorData` drops by one. When the last reference disappears, the `TensorData` destructor calls `PooledBuffer::release()`.

![Sequence on a Tensor reference release: if it is the last reference, the Device buffer is returned to BufferPool; if other references remain, the data is kept](../../assets/tensor-release-en.svg)

`release()` moves the buffer to the free list of `bufferPool_[usage]`, and the GPU memory stays in the pool as is.

### 7.2 BufferPool reuse conditions

Even if buffers remain in the pool, one can be reused only if it matches the size, usage, and memory properties of the new request.

`BufferPool::requestBuffer(usageFlags, reqMemProps, minSize, maxSize)` searches the free list for a buffer that satisfies all of the following.

1. It belongs to the same `usageFlags` group.
2. Its size is at least `minSize` and no greater than `maxSize`. The search starts from `lower_bound(minSize)`.
3. Its memory properties include all of `reqMemProps`.

If one is found, it is removed from the list and returned as a new `PooledBuffer`; if not, a buffer is created with `device_.createBuffer()`.

## 8. Cost

The costs of operations that copy only handles and operations that copy actual data, broken down into CPU copies, GPU transfers, and waiting for completion, are as follows.

| Operation | Host copy | GPU transfer | Main cost |
|---|---|---|---|
| `Tensor b = a` | None | None | Shape copy, reference count increase |
| `Tensor b = std::move(a)` | None | None | Handle move |
| `reshape()`, `view()` | None | None | Handle creation |
| `permute()`, `split()`, `concat()` | Yes | None | Host allocation and copy |
| `setFloats()` | Copy or conversion | None | Host write, reallocation if needed |
| Host-to-Device upload | Staging copy | Yes | Transfer, Device buffer allocation if needed |
| `downloadToHost()` | Copy after Readback | Yes | Transfer, wait for completion, Host copy |
| `PooledBuffer::release()` | None | None | Return to the pool |

The `NeuralNet*` in `lastSubmission_` is a non-owning pointer, so that model must stay alive while the output is being read.
