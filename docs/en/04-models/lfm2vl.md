# LFM2.5-VL

LFM2.5-VL (Liquid AI) is a vision-language model. A SigLIP2 NaFlex vision tower reads an image at close to its own aspect ratio,
a pixel-unshuffle projector turns each 2 x 2 group of patches into one image token, and the LFM2 decoder generates text from the prompt with the image tokens in it.
The decoder is a hybrid: most blocks replace attention with a gated short convolution, and a few keep grouped-query attention.

The supported sizes are 450M, 1.6B and 3B. The implementation is experimental (`models/experimental/lfm2vl/`).

**References**: model cards and checkpoints:
[450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M),
[1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B),
[3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B)

## Configuration

```cpp
namespace lfm2vl = model::experimental::lfm2vl;

auto modelCfg = lfm2vl::ModelConfig::get("450M");

lfm2vl::Net net({
    .device        = device,
    .wDefaultDtype = Dtype::Fp16,
}, modelCfg, {
    .maxRuntimeContext = 4096,
});
```

### NeuralNetConfig

LFM2.5-VL uses the defaults: weights in `wDefaultDtype` (FP16), norm coefficients in FP32, activations in `oDefaultDtype` (FP16).
For details, see [Using vAi > NeuralNet](../03-usage/neural-net.md).

### ModelConfig

`ModelConfig::get(variant)` returns the configuration of one size. `variant` is also the checkpoint folder.

| `variant` | Vision tower | Decoder blocks (attention) | `embedDim` | `ffnHiddenDim` | Vocabulary | `imageTokenId` |
|---|---|---:|---:|---:|---:|---:|
| `450M` | SigLIP2 base/16 (12 blocks, 768) | 16 (6) | 1024 | 4608 | 65536 | 396 |
| `1.6B` | SigLIP2 So400m/16 (27 blocks, 1152) | 16 (6) | 2048 | 8192 | 65536 | 396 |
| `3B` | SigLIP2 So400m/16 (27 blocks, 1152) | 30 (8) | 2048 | 10752 | 128000 | 124907 |

`attentionBlocks` marks the attention blocks of the decoder (`layer_types` in the checkpoint's `config.json`); every other block is a short-convolution block.
`processorCfg` mirrors `processor_config.json` (the 3B resamples bicubic, the others bilinear).

### RuntimeConfig

| Field | Default | Description |
|---|---|---|
| `kvCacheDtype` | `Fp16` | KV cache dtype |
| `maxRuntimeContext` | `uint32_t(-1)` | Tokens the KV cache holds, capped at the trained context |
| `prefillChunk` | `0` | Text tokens per forward (0: unsplit). An image view's forward is never split |

## vAi graph

In vAi, a model is a DAG built by connecting nodes with `-`. For details, see [Using vAi > Node](../03-usage/node.md) and [NodeGroup](../03-usage/node-group.md).

*`N`: patches of one view, `T`: rows of one forward (a view's image tokens followed by text tokens).*

### Model architecture

```cpp
input("inPatches")  -            visionEncoder - "in0"/catTokens;   // [N, 768] -> [N / 4, D]
input("inPosition") - "position"/visionEncoder;                    // the grid's position rows
input("inTokenIds") -                embedding - "in1"/catTokens;   // [T_text] -> [T_text, D]
catTokens - decoder - lmHead - topkSampling - output("nextTokenId");
```

An image becomes one or more views ([`processing.h`](../../../models/experimental/lfm2vl/processing.h), a port of HF's `Lfm2VlImageProcessor` in transformers 5, which the checkpoints were saved with):
the whole image resized to a multiple of 32 pixels per side, or, past `maxImageTokens * maxPixelsTolerance`, 512 x 512 tiles followed by a thumbnail.
`prefill()` runs each view in its own forward, its image tokens ahead of the text that follows it in the prompt,
so a view attends only to its own patches, as HF's padding mask has it. `inPosition` holds the 16 x 16 position table resized (antialiased bilinear) to the view's grid.

### NodeGroup

#### VisionEncoder

The SigLIP2 tower and its connector, in [`groups/vision-encoder.h`](../../../models/experimental/lfm2vl/groups/vision-encoder.h).
`patchEmbed` is a `Linear` over the patch rows `processing.h` cuts, and takes the position rows as its residual (the `position` slot).

```cpp
patchEmbed - encoder - connector;   // [N, 768] -> [N, Dv] -> [N, Dv] -> [N / 4, D]
```

#### Connector

```cpp
unshuffle - linear1 - linear2;   // [gh * gw, C] -> [(gh / 2) * (gw / 2), 4C] -> exact GELU -> [.., D]
```

#### ShortConvBlock

The frame of `TransformerBlock<Default>`, with `ShortConvMixer` where the attention would be.
The mixer projects to three blocks `[B | C | x]`, and `node::ShortConv` computes `C * conv(B * x)` in one kernel.

```cpp
input - norm1 -    mixer - lastRow - norm2 -    ffn;
input - "residual"/mixer - lastRow - "residual"/ffn;
```

#### Decoder

The LFM2 stack: an attention block (`TransformerBlock<Default>` with QK norm and RoPE) where `attentionBlocks` has a bit, a `ShortConvBlock` elsewhere, then a gate and the final RMS norm.
A forward that yields no token (the text ahead of an image, a chunk of a split prefill) closes the gate, dropping the norm and the LM head.

### Model-specific nodes

These operations are needed for LFM2.5-VL. Their implementations are in [`models/experimental/lfm2vl/nodes/`](../../../models/experimental/lfm2vl/nodes/) and
[`shaders/`](../../../models/experimental/lfm2vl/shaders/).

| Node | Description | Kernel |
|---|---|---|
| `node::ShortConv` | LFM2 gated depthwise causal convolution; carries the last `L - 1` rows across forwards, reset by the KV-cache counter | `short-conv.comp` |
| `node::PixelUnshuffle` | Space-to-depth over the patch grid, the grid set per view | `pixel-unshuffle.comp` |

### Nodes used

[`Linear`](../06-nodes.md#linear),
[`TokenEmbedding`](../06-nodes.md#tokenembedding),
[`Concat`](../06-nodes.md#concat),
[`RmsNorm`](../06-nodes.md#rmsnorm),
[`LayerNorm`](../06-nodes.md#layernorm),
[`Attention`](../06-nodes.md#attention),
[`Gate`](../06-nodes.md#gate),
[`TopKSampling`](../06-nodes.md#topksampling)

## Checkpoints

Place checkpoints in size-specific folders (`ModelConfig::variant`) under `data/ckpts/lfm2vl/liquid/`, with each size's tokenizer in the folder of the same name under `data/tokenizers/lfm2vl/`.
`tokenizer.json` differs between sizes (the 3B has its own vocabulary), so each size has its own. The demo input image is in `data/images/`.

```
data/
├── ckpts/lfm2vl/liquid/
│   ├── 450M/
│   │   └── model.safetensors
│   ├── 1.6B/
│   │   └── model.safetensors
│   └── 3B/
│       └── model.safetensors
├── tokenizers/lfm2vl/
│   ├── 450M/
│   │   └── tokenizer.json
│   └── ...
└── images/
    └── dog.jpg                   Demo input
```

Download the files from each size's repository (`LiquidAI/LFM2.5-VL-<size>`) and use them without conversion (bf16). The weights are licensed under the [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-VL-450M/blob/main/LICENSE).

```bash
mkdir -p data/ckpts/lfm2vl/liquid/450M data/tokenizers/lfm2vl/450M
curl -L -o data/tokenizers/lfm2vl/450M/tokenizer.json https://huggingface.co/LiquidAI/LFM2.5-VL-450M/resolve/main/tokenizer.json
curl -L -o data/ckpts/lfm2vl/liquid/450M/model.safetensors \
  https://huggingface.co/LiquidAI/LFM2.5-VL-450M/resolve/main/model.safetensors
```

Download `model.safetensors` and `tokenizer.json` directly from the HuggingFace repository's **Files and versions** tab or use the commands above.

### Loading weights

```cpp
#include "net.h"
#include "liquid-weights.h"

loadWeights<"liquid">(net);   // data/ckpts/lfm2vl/liquid/<variant>/
```

## Running

### Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target demo-lfm2vl
./build/bin/demo-lfm2vl
# Windows (Visual Studio): build\bin\Release\demo-lfm2vl.exe
```

### demo-lfm2vl

Describes `data/images/dog.jpg` with the 450M and prints the prefill and decode times and the per-node GPU profile.
