# Llama 3

Llama 3 (Grattafiori et al., 2024) is a decoder-only transformer language model developed by Meta. It stacks pre-norm blocks with GQA self-attention and SwiGLU feed-forward layers. It uses RMSNorm for normalization and RoPE for positional information, with no bias. The model predicts the next token by computing a probability distribution over a vocabulary of 128,256 tokens.

**References**: [Paper](https://arxiv.org/abs/2407.21783), [Checkpoint (HuggingFace)](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), [Repository](https://github.com/meta-llama/llama-models)

## Configuration

```cpp
namespace llama3 = model::production::llama3;

auto modelCfg = llama3::ModelConfig::_3_2_1B();

llama3::Net net({
    .device        = device,
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, modelCfg, {
    .maxRuntimeContext = 4096,
});
```

### NeuralNetConfig

Llama 3 uses the defaults; the loader reads each `RmsNorm`'s scale at fp32.
For details, see [NeuralNet](../03-usage/neural-net.md).

### ModelConfig

| Factory | `variant` | `embedDim` | `ffnHiddenDim` | `numQHeads` | `numKVHeads` | `nBlocks` |
|---|---|---|---|---|---|---|
| `_3_2_1B()` | `"3.2-1B"` | 2048 | 8192 | 32 | 8 | 16 |
| `_3_2_3B()` | `"3.2-3B"` | 3072 | 8192 | 24 | 8 | 28 |

Both sizes use `vocabSize` 128,256 and `maxTrainedContext` 131,072. They also share the same `ropeCfg` value (`rope(32.0f)`). The `factor` of 32 is the RoPE frequency scaling factor for the Llama 3 family.

### RuntimeConfig

This determines the dtype and the amount of KV cache to allocate, the unit in which a prompt is fed, and whether the weights are quantized as they are loaded. If `maxRuntimeContext` is omitted, it uses `maxTrainedContext`; specifying a value allocates only that amount to save memory. Allocating the full trained context of 131,072 requires too much memory, so the demo and benchmarks reduce it to 4,096 (the same value as `n_ctx` in the llama.cpp benchmark).

| Field | Default |
|---|---|
| `kvCacheDtype` | `Dtype::Fp16` |
| `maxRuntimeContext` | `uint32_t(-1)`: up to `maxTrainedContext` |
| `prefillChunk` | `0`: the whole prompt in one pass |
| `languageLinearQuantType` | `QuantType::None`: weights are loaded at `wDefaultDtype` |

Setting `languageLinearQuantType` to `QuantType::Qint8` or `QuantType::Qint4` makes the loader quantize the Linear weights as it reads the checkpoint (see [Quantized Dtypes](../03-usage/tensor.md#13-quantized-dtypes)). The checkpoint is the same float file, so no separately quantized file is needed. The weight of `embedding`, which `lmHead` shares, is loaded as Qint8 with either value, and each `RmsNorm`'s scale remains Fp32.

```cpp
llama3::Net net({ .device = device }, modelCfg, {
    .maxRuntimeContext    = 4096,
    .languageLinearQuantType = QuantType::Qint4,
});
```

## vAi graph

In vAi, a model is a DAG built by connecting nodes with `-`. For details, see [Node](../03-usage/node.md) and [NodeGroup](../03-usage/node-group.md).

*`Tq`: number of input tokens, `D`: embedding dimension, `H`: number of query heads, `Hkv`: number of KV heads.*

### Model architecture

```cpp
input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");
```

`decoder` is the shared [`Transformer`](../../../vai/groups/transformer.h) group. It connects the blocks in order and ends with `finalNorm`.

```cpp
for (size_t i = 1; i < blocks.size(); ++i)
    blocks[i - 1] - blocks[i];
blocks.back() - finalNorm;
```

### NodeGroup

Llama 3 uses these [node groups](../03-usage/node-group.md). All of them are [shared groups](../../../vai/groups/).
`Transformer` stacks `TransformerBlock` groups, and each `TransformerBlock` contains nested `MultiHeadAttention` and `GatedFeedForward` groups.

#### TransformerBlock

```cpp
input - norm1 -    mhAttn - lastRow - gate/"then" - norm2 -    ffn;
input - "residual"/mhAttn - lastRow - gate/"then" - "residual"/ffn;
```

The final projection in each sublayer accepts the residual through `acceptResidual` and adds it within the kernel, without a separate `Add`.
`lastRow` and `gate` are `optional` members created by the configuration, and an absent one drops out of the connection. Llama 3 creates `lastRow` only in the last block, so only the last row, which determines the next token, reaches the FFN. `gate` is created in the last block when `prefillChunk` is set; it closes for a chunk that produces no token and skips the computation from the FFN on.

#### MultiHeadAttention

With GQA, K and V are projected into fewer heads than the queries (`H == 32`, `Hkv == 8`). RoPE applies only to Q and K; V passes through unchanged.

```cpp
input - projQ - splitQ - normQ - perQ                         - "Q"/attn;
input - projK - splitK - normK - perK - "K"/cacheMgr/"outK" - "K"/attn;
input - projV - splitV         - perV - "V"/cacheMgr/"outV" - "V"/attn - mergeOut - projOut;
```

`normQ` and `normK` are `optional` members created only for models with QK normalization, so Llama 3 does not create them.

With `acceptResidual = true`, `projOut` receives the block's residual through `residual` and adds it to the projection result.

The model supplies the position of the first input token through `Rope::setStartPos()`. RoPE adds the index of each token within the input to that starting position.

#### GatedFeedForward

Since `gate` and `value` read the same input and differ only in their weights, a single `Linear` computes both at twice the width. `GatedMul` applies SiLU to the first half and multiplies it by the second half.

```cpp
gateValue - gatedMul - out;   // 2048 -> 16384 -> 8192 -> 2048
```

`out` also sets `acceptResidual = true` and receives the block's residual through `residual`.

### Nodes used

[`TokenEmbedding`](../06-nodes.md#tokenembedding),
[`RmsNorm`](../06-nodes.md#rmsnorm),
[`Linear`](../06-nodes.md#linear),
[`Reshape`](../06-nodes.md#reshape),
[`Permute`](../06-nodes.md#permute),
[`Rope`](../06-nodes.md#rope),
[`Attention`](../06-nodes.md#attention),
[`GatedMul`](../06-nodes.md#gatedmul),
[`Identity`](../06-nodes.md#identity),
[`Slice`](../06-nodes.md#slice),
[`TopKSampling`](../06-nodes.md#topksampling)

## Checkpoints

Place checkpoints in size-specific folders (`ModelConfig::variant`) under `data/ckpts/llama3/meta/`, with the tokenizer in `data/tokenizers/llama3/`.
Both sizes share `tokenizer.json`.

```
data/
├── ckpts/llama3/meta/
│   ├── 3.2-1B/
│   │   └── model.safetensors
│   ├── 3.2-3B/
│   │   └── model.safetensors
│   └── ...
└── tokenizers/llama3/
    └── tokenizer.json
```

Download the files from the corresponding HuggingFace repository and use them without conversion. The weights are subject to the [Llama 3.2 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE).

```bash
mkdir -p data/ckpts/llama3/meta/3.2-1B data/tokenizers/llama3
curl -L -o data/tokenizers/llama3/tokenizer.json https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json
curl -L -o data/ckpts/llama3/meta/3.2-1B/model.safetensors \
  https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/model.safetensors
```

Download `model.safetensors` and `tokenizer.json` directly from the HuggingFace repository's **Files and versions** tab or use the commands above.

> The original `meta-llama/*` repositories are gated and require approval and a token. The commands above use an [unsloth mirror](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct) containing the same tensors. The same license applies to mirror downloads. **An Instruct checkpoint trained on chat tokens is required**.

### Loading weights

The code that maps checkpoint tensors to graph slots is in [`models/production/llama3/meta-weights.h`](../../../models/production/llama3/meta-weights.h).
Loading takes one line at the call site. The specialization constructs the path (`VAI_DATA_DIR "/ckpts/llama3/meta/" + modelCfg.variant`), so only the size needs to be selected. For distribution tags, see [`distribution-weights.h` in Writing custom models](../contributing/models.md#distribution-weightsh).

```cpp
loadWeights<"meta">(net);
```

## Running

### Directory structure

```
models/production/llama3/
├── net.h                         Model and NodeGroup definitions
├── meta-weights.h                Meta (HuggingFace `meta-llama/*`) checkpoint mapping
├── demo.cpp                      demo-llama3, complete one prompt and measure timing
└── CMakeLists.txt

examples/chat-llama3/
├── main.cpp                      chat-llama3: multi-turn conversation
└── CMakeLists.txt

data/
├── ckpts/llama3/meta/
│   └── <variant>/                    ModelConfig::variant (3.2-1B, 3.2-3B)
│       └── model.safetensors
└── tokenizers/llama3/
    └── tokenizer.json
```

### Build and run

```bash
cmake -B build -DVAI_BUILD_EXAMPLES=ON
cmake --build build --config RelWithDebInfo
```

### demo-llama3

```bash
./build/bin/demo-llama3
```

The demo generates text that continues the text in `prompt` in [`demo.cpp`](../../../models/production/llama3/demo.cpp). It measures `prefill` and `decode` times separately and prints them with the generated text.

### chat-llama3

```bash
./build/bin/chat-llama3
```

This runs a multi-turn conversation from [`main.cpp`](../../../examples/chat-llama3/main.cpp). Conversation history stays in the KV cache, and the session ends on an empty line or when the cache is full.
