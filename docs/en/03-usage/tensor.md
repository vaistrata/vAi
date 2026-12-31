# Tensor

A tensor is a handle that holds inputs, weights, intermediate results, and outputs.

In Llama, the input token IDs `[T]`, the weights in node slots, and the next token ID `[1]` are handled as `Tensor` objects.

## 1. Shape and shared storage

`Tensor` provides a shape, a dtype, and an offset that marks the start position. Handles share the actual data storage.

```cpp
vai::Tensor tokenIds({4});
vai::Tensor shared = tokenIds;
vai::Tensor batched = tokenIds.reshape({1, 4});
```

Handles created by copying, `reshape()`, or `view()` point to the same storage. A data change through one handle is visible through the others. Each handle has its own shape and offset.

| Property | Meaning |
|---|---|
| Shape | The number of axes and the size of each axis. `numElements()` returns the total element count, and `numBytes()` returns the size in bytes. |
| dtype | `Dtype::Fp32` or `Dtype::Fp16`. [Quantized weights](#23-quantized-dtypes) use `Dtype::Qint8` and `Dtype::Qint4`. Set at creation and cannot be changed. A different dtype requires a new tensor. |
| Offset | The position in storage where reading starts. Measured in elements, not bytes. |

Llama's [weight loader](../../../models/production/llama3/meta-weights.h) shares weights between the output `Linear` and the token embedding. The following assignment does not copy the weight data.

```cpp
net.lmHead["weight"] = net.embedding["weight"];
```

Data can be in CPU memory, a GPU buffer, or both.

| State | Check |
|---|---|
| Empty handle with no storage | `Tensor()` or `dtype() == Dtype::None` |
| Shape and dtype are set. Data may not exist yet | `validShape()` |
| Has CPU data | `hasHostData()` |
| GPU buffer is bound | `gpuBufferBound()` |
| Storage received as the result of a model run | `lastSubmission().second != 0` |

## 2. Creating input and weight tensors

### 2.1 Specifying a shape

```cpp
vai::Tensor tokenIds({tokenCount});   // Default dtype: Fp32
vai::Tensor values({rows, cols}, vai::Dtype::Fp16);
vai::Tensor nextTokenId;              // Empty handle to receive the output
```

`tokenCount`, `rows`, and `cols` are axis sizes. CPU memory is allocated when values are set or read from a file, and a GPU buffer is allocated when the model prepares for execution.

### 2.2 Creating from a checkpoint

`vai::Checkpoint` opens every `.safetensors` file in a folder and looks up weights by key. The same code reads weights that are split across multiple files. The following example reads the embedding weights of Llama 3.2 1B.

```cpp
vai::Checkpoint ckpt(VAI_DATA_DIR "/ckpts/llama3/meta/3.2-1B");

vai::Tensor weight(ckpt["model.embed_tokens.weight"]);
vai::Tensor half(ckpt["model.embed_tokens.weight"], vai::Dtype::Fp16);
```

If the target dtype differs from the file, the data is converted while it is read.

| File format | When the target dtype is omitted | Conversion |
|---|---|---|
| F32 | `Dtype::Fp32` | Converted according to the target dtype |
| F16 | `Dtype::Fp16` | Converted according to the target dtype |
| BF16 | `Dtype::Fp32` | Converted to FP32, or to FP16 if specified |

BF16 is not used as a `Tensor` dtype. A node reads the dtype of the tensor in its slot. The Llama loader reads regular weights at the model's `wDefaultDtype` and normalization coefficients at FP32.

```cpp
const vai::Dtype wDt = net.config().wDefaultDtype;
net.embedding["weight"] = vai::Tensor(ckpt["model.embed_tokens.weight"], wDt);
```

A target dtype of `Dtype::Qint8` or `Dtype::Qint4` quantizes the data while it is read. An entry that does not have two or more axes with the last, `K`, a multiple of 32 is read as FP16. [2.3 Quantized dtypes](#23-quantized-dtypes) describes the layout and the limits of a quantized tensor.

```cpp
vai::Tensor quantized(ckpt["model.layers.0.mlp.down_proj.weight"], vai::Dtype::Qint8);
```

### 2.3 Quantized dtypes

`Dtype::Qint8` and `Dtype::Qint4` store values in quantized form. A quantized tensor has two or more axes, and the size of the last, `K`, is a multiple of 32 (`quantizeBlock`). A weight is `[N, K]`. One buffer holds the quant of every element, followed by one FP16 scale for each block of 32 elements along a row. An element's value is its quant multiplied by its block's scale.

| dtype | quant | Bytes per block of 32 elements |
|---|---|---|
| `Dtype::Qint8` | Signed 8-bit integer | 34 |
| `Dtype::Qint4` | 4-bit integer | 18 |

A quantized dtype has no fixed element size. `bytesPerElement()` returns 0 for it, and `numBytes()` computes the size through `tensorBytes()`, which includes the scales.

A quantized dtype whose scale covers another number of elements, or that keeps an offset beside each scale, is made with `qDtype()`. The result is a `Dtype` too, so it goes wherever a `Dtype` is taken.

```cpp
const vai::Dtype wide = vai::qDtype(vai::Dtype::Qint8, 128);              // One scale per 128 elements
const vai::Dtype withOffset = vai::qDtype(vai::Dtype::Qint4, 32, true);   // An FP16 offset beside each scale

vai::Tensor weight(ckpt["model.layers.0.mlp.down_proj.weight"], wide);
```

| Argument | Meaning |
|---|---|
| Name | `Dtype::Qint8` or `Dtype::Qint4`. Sets the number of bits of a quant. |
| `elemPerScale` | The number of elements of a row that one scale covers. A multiple of 8, and `K` must be a multiple of it. Equal to `K`, it gives one scale per row. |
| `offset` | `true` keeps one FP16 offset beside each scale, and an element's value is scale × quant + offset. The default is `false`. |

`Dtype::Qint8` and `Dtype::Qint4` have an `elemPerScale` of 32 and no offset.

A quantized tensor is created from float data and then used as it is.

- **Reading from a checkpoint**: `Tensor(SafetensorRef, Dtype)` and the `concat()` and `slice()` functions that take checkpoint entries (`SafetensorRef`) quantize a float tensor of the file as they read it. The tensor is read part by part, so the float data is never held in memory as a whole. An entry that a quantized dtype cannot hold, one with a single axis or with a last axis `K` that is not a multiple of `elemPerScale`, is read as FP16 instead.
- **Setting values**: `<<` and `setData()` quantize float values that are already in memory.
- **Converting a float tensor**: `convert(tensor, dtype)` returns a new tensor quantized from a float tensor that has CPU data. A shape the dtype cannot hold becomes FP16.
- **Non-finite values**: A NaN or an infinity cannot be quantized. Reading or setting one throws `std::runtime_error`.

**A quantized tensor takes the operations that leave its quants and scales as they are.** `split()` and the member `concat()` work along the first axis as they do for a float tensor, and `reshape()` takes a shape of two or more axes whose last is a multiple of `elemPerScale`. They move or share the quants and scales as they are, without quantizing again. `view()` takes the same shapes. It starts a multiple of twice `elemPerScale` elements into the tensor (64 for `Qint8` and `Qint4`), or a multiple of `elemPerScale` for a dtype with offsets. The tensor that `view()` returns reads the quants and scales of its rows in place, and a node that reads it takes both from it. `permute()` and `setRawData()` do not accept a quantized tensor, and a quantized tensor is not converted back to a float dtype (`Fp32`, `Fp16`).

The quantized dtypes are for weights and the KV cache. [`Linear`](../06-nodes.md#linear) and [`TokenEmbedding`](../06-nodes.md#tokenembedding) read a quantized tensor in their `weight` slot. [`CacheManager`](../06-nodes.md#cachemanager) quantizes the rows of its cache as it writes them when `kvCacheDtype` is a quantized dtype. A 4-bit cache loses more quality than an 8-bit one. A model's `wDefaultDtype` and `oDefaultDtype` must remain float dtypes.

## 3. Setting values and uploading to the GPU

### 3.1 Float conversion and byte copy

`setData()` works by the type of the values. `float` and FP16-bit (`uint16_t`) values are converted to the tensor's dtype, and integers (`int32_t`, `uint32_t`) keep their bytes in an `Fp32` tensor. `tensor << values` is `tensor.setData(values)`.

```cpp
vai::Tensor values({4}, vai::Dtype::Fp16);
values.setData({1.f, 2.f, 3.f, 4.f});   // Convert FP32 values to FP16
```

Llama's token IDs are set as integers. `ids` is a non-empty `std::vector<uint32_t>` returned by the tokenizer.

```cpp
vai::Tensor tokenIds({static_cast<uint32_t>(ids.size())});
tokenIds << ids;
```

This tensor has the default dtype `Fp32`, but the IDs are not converted to floats. The integer bytes are stored in 4-byte elements, and the node that processes tokens reads them as integers.

- The number of values must equal the tensor's element count.
- `setData(std::move(values))` takes the vector over without a copy when its values need no conversion.
- `setRawData(pointer)` keeps only the pointer, without copying the values. `sizeof(T)` must equal the tensor's element size, and the memory must stay alive until other values are set or the tensor is gone.
- The functions that set values are used only on tensors with an offset of 0.

### 3.2 Upload timing

Setting values or assigning a tensor to a slot does not by itself upload anything to the GPU. The required data is uploaded when the model is called.

| Data | Upload | CPU copy after upload |
|---|---|---|
| CPU data in slots the loader filled, such as weights | First call | Removed |
| Inputs | Only changed values, at each call | Kept |

Rearrange or concatenate weights on the CPU before the first call. New values set in the same input tensor are uploaded to the same GPU buffer.

## 4. Changing shapes and copying data

| Operation | Function | Data |
|---|---|---|
| `reshape()` | Change the shape while preserving the element count | Shared with the source |
| `view()` | Select a range with a shape and offset | Shared with the source |
| `permute()` | Rearrange data to match an axis order | New copy. Requires CPU data |
| `split()` | Split along the first axis | New copy for each piece. Requires CPU data |
| `concat()` | Concatenate along the first axis | New copy. Requires CPU data |

A [quantized tensor](#23-quantized-dtypes) takes `reshape()`, `split()`, `concat()` and a `view()` over rows in whole scales. `permute()` applies to tensors with a float dtype only.

The element count of a `view()` can differ from the source.

```cpp
vai::Tensor original({8});
vai::Tensor part = original.view({3}, 3);   // 3 elements starting at the fourth
```

If a GPU buffer is bound, `view()` checks that the specified range does not exceed the buffer. The range of CPU data is not checked.

Llama's FFN weight loader concatenates the `gate_proj` and `up_proj` weights along the first axis. The following example uses the weights of the first block.

```cpp
const std::string prefix = "model.layers.0.mlp.";
vai::Tensor gate(ckpt[prefix + "gate_proj.weight"], wDt);
vai::Tensor up(ckpt[prefix + "up_proj.weight"], wDt);
vai::Tensor gateUp = gate.concat(up);

// Checkpoint entries can also be concatenated directly, as the loader does
vai::Tensor same = vai::concat({
    ckpt[prefix + "gate_proj.weight"],
    ckpt[prefix + "up_proj.weight"],
}, wDt);
```

Concatenated tensors must have the same dtype and the same sizes on every axis except the first. The APIs that reorder axes or split again are used as follows. The conversions below are usage examples that do not appear in the Llama loader.

```cpp
vai::Tensor transposed = gate.permute(1, 0);
auto [gatePart, upPart] = gateUp.split(gate.shape()[0]);
```

When sharing part of the data is acceptable, using `view()` instead of `split()` avoids the copy. A data change in shared storage is visible through every handle.

## 5. Reading results and lifetime

### 5.1 Reading GPU results on the CPU

GPU computation may not be finished when a model call returns. `getData<T>()` waits for the computation and the download to complete, then returns the values copied into a `std::vector<T>`. `downloadToHost()` only performs the download and returns no values.

The following example calls a Llama model `net` whose weights are prepared and reads the result token.

```cpp
vai::Tensor nextTokenId;
net({{"inTokenIds", tokenIds}}, {{"nextTokenId", &nextTokenId}});

const std::vector<uint32_t> ids = nextTokenId.getData<uint32_t>();
uint32_t token = ids[0];
```

A `T` other than `float` must match the actual storage format of the result. Llama's `TopKSampling` stores token IDs as integers, so `getData<uint32_t>()` is used. A float result is read with the default `getData<float>()`, which converts an FP16 result to FP32.

- `getData()`, `getRawData()` and `downloadToHost()` are used on tensors received as outputs of a model run.
- Reading the same result again uses the CPU copy without downloading it again.
- `getRawData<T>()` returns a pointer to the tensor's CPU copy, without copying or converting the values. `sizeof(T)` must equal the element size, and the pointer cannot be used once that copy changes or is freed.

To pass a result to another GPU operation, the tensor can be passed as an input without downloading it.

### 5.2 Overwriting results

```cpp
vai::Tensor saved = nextTokenId;   // Points to the same storage
```

Copying a handle does not keep a separate copy of the previous result. When repeated calls use the same output storage, the next result can overwrite the previous one. If the previous result is needed, copy it into a CPU value before the next call.

```cpp
uint32_t savedToken = nextTokenId.getData<uint32_t>()[0];
net.decode(&nextTokenId);
```

The vector that `getData()` returns is a copy, so a result with multiple elements can be kept as it is.

### 5.3 Model and buffer lifetime

Keep the model that produced a result alive while its output is being read.

When all handles are gone, the GPU buffer returns to the buffer pool and is reused by later requests.
