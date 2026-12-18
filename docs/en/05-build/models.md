# Writing custom models

A model connects nodes and groups, and manages its external inputs and outputs and its execution state. This page follows the actual [Llama 3.2 1B implementation](../../../models/production/llama3/net.h) to write the graph and weight loader, run a first input, and then extend it to repeated calls.

<a id="41-input-and-output-requirements"></a>

## 1. Define the inputs, outputs, and implementation scope

Check the original model's operation order and its checkpoint. The number of layers, dimensions, activation functions, and normalization method must match. First, define the values the model takes and the values it returns.

| Item | Llama 3.2 1B example |
|---|---|
| Input | `inTokenIds`: token IDs `[T]` |
| Output | `nextTokenId`: sampled next token ID `[1]` |
| Storage format | Token IDs are written and read as `uint32_t` bytes |
| Handled outside the model | Tokenizing strings, deciding when generation ends, converting token IDs to strings |
| Default execution scope | `prefillChunk = 0`, which processes the prompt without splitting it into chunks |

The output is a sampled ID. A model that needs the scores over the vocabulary must expose those values as an output. No integer dtype is set on the `Tensor`, and token IDs are stored as described in [Tensor](../03-usage/tensor.md#31-float-conversion-and-byte-copy).

Split the implementation into the following responsibilities. The file names in the table are examples from the existing Llama implementation.

| Component | Role | Example |
|---|---|---|
| Model | Graph, model configuration, inputs and outputs, execution state | [net.h](../../../models/production/llama3/net.h) |
| Checkpoint loader | Looks up keys and assigns them to weight slots | [meta-weights.h](../../../models/production/llama3/meta-weights.h) |
| Execution code | Input preparation, execution, output interpretation | [demo.cpp](../../../models/production/llama3/demo.cpp) |

Look for the required operations in the [built-in nodes](../06-nodes.md) and [built-in groups](../../../vai/groups/). If one is missing, write a [node and kernel](nodes.md) or a [group](groups.md). If only the checkpoint's keys or storage format differ, change the loader instead of the model graph.

<a id="2-building-the-graph"></a>

## 2. Write the model class and graph

<a id="22-assembling-nodes-and-groups"></a>

### 2.1 Full graph and members

The model inherits from `vai::NeuralNet` and holds nodes and groups as members. The following is the skeleton of the Llama class. The bodies of the constructor and execution methods are omitted.

```cpp
namespace model::production::llama3 {

using Transformer = vai::group::Transformer<vai::TransformerType::Default, vai::QkvLayout::Fused>;

struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;
    vai::node::TokenEmbedding embedding;
    Transformer decoder;
    vai::node::Linear lmHead;
    vai::node::TopKSampling topkSampling;
    eva::Buffer causalMask;

    Net(const vai::NeuralNetConfig&, const ModelConfig&, const RuntimeConfig& = {});
    void prefill(const vai::Tensor&, vai::Tensor*);
    void decode(vai::Tensor*);
    void resetCache();
    // ... Internal execution methods
};

}
```

The code that connects the model input to the model output goes in the constructor. Residual paths and multiple inputs outside the main path are also connected by their slot names. Connected nodes and groups must [keep their addresses](../03-usage/node-group.md#4-preserving-node-and-group-addresses-in-containers).

<a id="21-separating-model-structure-from-runtime-settings"></a>

### 2.2 Passing configuration and preparing the first run

| Configuration | Determines |
|---|---|
| `ModelConfig` | Number of blocks, embedding size, vocabulary size, and other values fixed by the checkpoint |
| `RuntimeConfig` | Maximum runtime context length, KV cache dtype, prompt chunk size |
| `vai::NeuralNetConfig` | Device, default dtype, buffer pool and pipeline pool |

If the structure is fixed, a separate `ModelConfig` can be omitted, and if the external runtime settings are simple, a separate `RuntimeConfig` can be omitted. Llama passes the configuration to each member in the following constructor. The code below is the in-class definition.

```cpp
Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
: NeuralNet(netCfg)
, modelCfg(modelCfg)
, runtimeCfg(runtimeCfg)
, maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
, embedding({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.trf.embedDim })
, decoder({
      .base = modelCfg.trf,
      .kvCacheSize = maxRuntimeContext,
      .kvCacheDtype = runtimeCfg.kvCacheDtype,
      .sliceLastRow = true,
      .gatingLastOut = runtimeCfg.prefillChunk > 0,
  })
, lmHead({ .inDim = modelCfg.trf.embedDim, .outDim = modelCfg.vocabSize })
{
    this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

    input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");

    causalMask = vai::createCausalMask(device(), 1);
    decoder.setCausalMask(causalMask);
}
```

`decoder` uses this configuration to prepare its internal nodes and KV cache. `causalMask` is created before the first run and passed to the decoder. Finish preparation that execution requires, such as the mask and cache, before the first call. Also write a cache reset method to use when starting an independent prompt ([repeated calls and state management](#5-manage-repeated-calls-and-execution-state)).

Finish connecting the graph before the first call. To change connections after a call, build a new model ([finalizing the graph](../03-usage/neural-net.md#2-finalizing-the-graph-before-the-first-call)).

<a id="3-loading-weights"></a>

## 3. Write the weight loader

<a id="31-mapping-checkpoint-keys-to-slots"></a>

### 3.1 Mapping keys to slots and shapes

Map checkpoint keys to the nodes' weight slots. The shape, dtype, and value semantics required by each slot must also match.

| Checkpoint | Llama slot | Handling |
|---|---|---|
| `model.embed_tokens.weight` | `embedding.weight` | Read in the default weight dtype |
| Normalization weights of each block | `norm1.scale`, `norm2.scale` | Read in FP32 |
| `self_attn.*_proj.weight` | `weight` of each attention projection node | Each key mapped to its projection |
| `mlp.gate_proj.weight`, `mlp.up_proj.weight` | `ffn.gateValue.weight` | Rows concatenated in gate, value order |
| `mlp.down_proj.weight` | `ffn.out.weight` | Output projection weights |
| `model.norm.weight` | `decoder.finalNorm.scale` | Read in FP32 |
| Output weights shared with the embedding | `lmHead.weight` | Embedding tensor assigned to share storage |

The Llama 3.2 example uses no bias in its linear projections. For other models, check every optional weight as well. Even when slot names match, the axis order and formula can differ, so compare against the requirements of the built-in node.

<a id="33-writing-the-weight-loading-function"></a>

<a id="distribution-weightsh"></a>

### 3.2 Completing the loading function

The following is the loader in the `model::production::llama3::meta` namespace. It takes `Net` and `vai::Checkpoint` as arguments, which keeps path selection separate from filling slots. Combining and sharing weights are also needed for the first run, so they are finished in this function.

```cpp
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    auto loadLin = [&](auto& lin, const std::string& wKey) {
        lin["weight"] = vai::Tensor(ckpt[wKey], wDt);
    };
    auto loadRMSNorm = [&](auto& rn, const std::string& wKey) { rn["scale"] = vai::Tensor(ckpt[wKey], normDt); };

    net.embedding["weight"] = vai::Tensor(ckpt["model.embed_tokens.weight"], wDt);

    for (uint32_t i = 0; i < net.modelCfg.trf.nBlocks; ++i)
    {
        std::string prefix = "model.layers." + std::to_string(i) + ".";
        auto& block = net.decoder.blocks[i];

        loadRMSNorm(block.norm1, prefix + "input_layernorm.weight");
        loadRMSNorm(block.norm2, prefix + "post_attention_layernorm.weight");

        block.mhAttn.projQKV["weight"] = vai::concat(
            { ckpt[prefix + "self_attn.q_proj.weight"],
              ckpt[prefix + "self_attn.k_proj.weight"],
              ckpt[prefix + "self_attn.v_proj.weight"] },
            wDt);
        loadLin(block.mhAttn.projOut, prefix + "self_attn.o_proj.weight");

        {
            block.ffn.gateValue["weight"] =
                vai::concat({ ckpt[prefix + "mlp.gate_proj.weight"], ckpt[prefix + "mlp.up_proj.weight"] }, wDt);
        }
        loadLin(block.ffn.out, prefix + "mlp.down_proj.weight");
    }

    loadRMSNorm(net.decoder.finalNorm, "model.norm.weight");

    net.lmHead["weight"] = net.embedding["weight"];
}
```

When the same node type repeats, group the slot filling into a shared function such as `loadLin`. The weight dtype is determined by the tensor placed in the slot. The example distinguishes the model's default weight dtype from FP32 normalization coefficients.

`vai::Checkpoint` opens the `.safetensors` files in the given directory and finds tensors by key. Keep only the files of the checkpoint in use in the directory. Convert other formats to a supported format first.

The repository also provides a `loadWeights<"meta">(net)` convenience function that selects the path. This template specialization is defined outside the namespace block and marked `inline` in a header. Your own project can take the path directly and pass it to the loader above.

<a id="4-running-the-model"></a>

## 4. Run a first input and read the result

The following example is inside an execution function that uses the existing Llama class and loader. `ids` is a non-empty `std::vector<uint32_t>` produced by the tokenizer, and `checkpointDir` is the Llama 3.2 1B checkpoint directory. The input length must be within the configured context range. The example assumes an environment where vAi and its kernels are available.

```cpp
#include "models/production/llama3/meta-weights.h"

namespace llama3 = model::production::llama3;

// Inside the execution function
const auto modelCfg = llama3::ModelConfig::_3_2_1B();
llama3::Net net({}, modelCfg, {.maxRuntimeContext = 4096});
llama3::meta::loadWeights(net, vai::Checkpoint(checkpointDir));
net.resetCache();

vai::Tensor promptTokenIds({static_cast<uint32_t>(ids.size())});
promptTokenIds.setData(ids.data());
vai::Tensor nextTokenId;
net.prefill(promptTokenIds, &nextTokenId);
const uint32_t firstToken = nextTokenId.getData<uint32_t>()[0];
```

`prefill()` is a model-specific method that processes the input token span and returns the first generated token. Internally, it passes names and tensors through the common call API.

```cpp
(*this)({{"inTokenIds", promptTokenIds}}, {{"nextTokenId", &nextTokenId}});
```

The line above is an in-class example of the call syntax. Each output is passed as the address of the tensor that receives the result, and that tensor can be empty. The actual Llama handling of state and execution paths is in the execution methods. `getData<uint32_t>()` waits for the GPU to finish and brings the result to the CPU. Input and output names, shapes, dtypes, and value semantics must also match in the execution example.

For a model with floating-point inputs, `setFloats()` writes values converted to the dtype. Since `setData()` copies bytes without dtype conversion, match the storage format. Tokenization and converting the output to strings are handled outside the model, as in the demo.

<a id="23-managing-state-across-repeated-execution"></a>

<a id="42-managing-state-in-execution-methods"></a>

## 5. Manage repeated calls and execution state

### 5.1 Execution methods and state updates

Combine the preparation and graph call needed for repeated execution into methods, and leave only the order of calls and resets in the execution code.

| To decide | Llama's handling |
|---|---|
| Information to retain | KV cache of each block and the number of tokens processed |
| What updates it | The cache's token count is updated during GPU execution |
| Execution path | Gate selected by whether an output token is needed |
| Reset timing | Before starting an independent prompt |

The following is Llama's actual internal call method.

```cpp
void step(const vai::Tensor& inTokenIds, vai::Tensor* nextTokenId)
{
    decoder.setGateOpen(nextTokenId != nullptr);

    vai::TensorRefDict outputs;
    if (nextTokenId)
        outputs.emplace("nextTokenId", nextTokenId);

    vai::TensorDict inputs = { { "inTokenIds", inTokenIds } };

    (*this)(std::move(inputs), std::move(outputs), false);
}
```

`prefill()` and `decode()` call this method. The last argument, `false`, turns off the default behavior of waiting on the CPU for the previous execution before the call. This implementation updates the cache counters on the GPU. Do not apply this setting unchanged to a model that updates positions or buffers on the CPU.

The engine reuses commands, so CPU code written in `run()` does not run on every call. Handle values that change on every call in the execution methods, following [how nodes pass values](nodes.md#65-passing-changing-values-to-a-kernel). Before changing GPU-readable state on the CPU, wait for completion.

### 5.2 Repeated calls and resets

Continuing with `net` and `nextTokenId` from the first-run example generates the next token. The following example generates one more token.

```cpp
net.decode(&nextTokenId);
const uint32_t token = nextTokenId.getData<uint32_t>()[0];
```

A generation loop must check the end token, the number of generated tokens, and the context limit. To keep a previous result, copy the ID value before the next call. Copying the tensor handle alone does not keep the previous result.

When starting a new prompt, reset the cache position. The actual implementation is as follows.

```cpp
void resetCache()
{
    sync();   // The GPU may still be reading the caches' counts.
    decoder.resetCache();
}
```

`sync()` waits before the CPU changes the cache counters that the GPU uses. After confirming that basic prompt processing and repeated generation are correct, extend to chunked processing and the Gate path.

When the input shape or execution path changes, as when moving from prefill to decode, commands can be re-recorded ([re-recording conditions](../03-usage/neural-net.md#51-conditions-for-re-recording)).

<a id="32-converting-weight-shapes-and-values"></a>

## 6. Support other checkpoints

Checkpoints from other distributors with different keys or file layouts are handled in the loader. If the model structure also differs, change the graph configuration as well. Complete conversions before the first execution, and check each slot's shape, dtype, and formula.

| Difference | Loader action | Implementation example |
|---|---|---|
| Axes and shapes differ | Match the required axes and rows with `permute()`, `reshape()`, and `vai::slice()` | [PaliGemma](../../../models/production/paligemma/google-weights.h) |
| Weights are stored separately | `vai::concat()` in the order the node reads them | [Llama 3](../../../models/production/llama3/meta-weights.h) |
| Values have different meanings | Adjust values to the node's formula | [Gemma 3](../../../models/production/gemma3/google-weights.h) |
| Two slots share weights | Assign the same tensor | [GPT-2](../../../models/production/gpt2/openai-weights.h) |

Fill optional weights such as `bias` or `shift` after checking the node's slots and configuration. If the checkpoint has a required value and it is left out, the model may still run but produce different results.

## 7. Compare results with the reference implementation

- Compare outputs with the reference implementation using the same weights and inputs. Match tokenization, preprocessing, and postprocessing as well.
- Run with each supported shape and dtype. Check the first run, repeated calls, and a rerun after a cache reset separately.
- For stochastic outputs, match random-number and sampling conditions. Where possible, also compare scores before token selection to tell loader or graph errors apart from sampling differences.
- If chunked processing or optional paths are supported, check that their results match the default path.
