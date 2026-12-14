# Model contribution rules

These are the rules for submitting a model to the official repository. Place and build the model, loader, and demo, then record reproducible verification results in the PR. [Writing custom models](../05-build/models.md) covers how to implement a model.

## 1. File placement

Models go in `models/<impl>/<model-name>/`. `<impl>` is `production` for a finished implementation and `experimental` for one still in progress. A new model starts in `models/experimental/<model-name>/`.

| File | Role |
|---|---|
| **`models/<impl>/<model-name>/net.h`** | Model: the complete graph, model configuration, inputs and outputs, and execution state |
| **`models/<impl>/<model-name>/<distribution-name>-weights.h`** | Checkpoint loader: reads checkpoints and assigns tensors to weight slots |
| **`models/<impl>/<model-name>/demo.cpp`** | Execution example: prepares inputs, runs the model, and checks outputs |
| `models/<impl>/<model-name>/CMakeLists.txt` | Build target of the execution example |
| `models/<impl>/<model-name>/groups/*.h` | Add when combining nodes and groups into model-specific blocks |
| `models/<impl>/<model-name>/nodes/*.h` | Add when existing nodes cannot implement the required behavior |
| `models/<impl>/<model-name>/shaders/*.comp` | Add when new GPU computation is needed |
| `data/ckpts/<model-name>/<distribution-name>/` | Default checkpoint directory |
| `data/ckpts/<model-name>/<distribution-name>/<size>/` | Size-specific checkpoint directory (for example, `data/ckpts/gpt2/openai/124M/`) |
| `data/tokenizers/<model-name>/` | Tokenizer files |
| `data/images/` | Input images |

If the original checkpoint is not `.safetensors`, also provide a script that converts it to a supported format. Name the file `<distribution-name>-weights-convertor.py` and put it in the model directory. Separate size-specific checkpoints into the subdirectories shown in the table.

GPT-2 uses `gpt2` as the model name and `openai` as the checkpoint distribution name.

## 2. Writing model declarations and comments

| Item | Rule |
|---|---|
| Code style | Follow the [code conventions](workflow.md#5-code-conventions). |
| Models and groups | Put models in `model::<impl>::<model-name>` and model-specific groups in the `group` namespace under it. Use `struct`, with models inheriting publicly from `vai::NeuralNet` and groups from `vai::NodeGroup`. |
| Model name | Always name the model structure `Net`. Distinguish models by namespace, as in `model::production::gpt2::Net` and `model::production::llama3::Net`. Calling code shortens it with an alias such as `namespace gpt2 = model::production::gpt2;`. |
| Header stamp | Put a block comment in the form `/* === ... === */` at the top of the file. The first field is `Written by`. |
| Model stamp | In `Model`, state the model name and supported sizes. |
| Loader stamp | In `Checkpoint`, state the source, storage path, and any required conversion. |
| Demo stamp | In `Task`, state the execution purpose. In `Assets`, list paths and sources for required external files. |
| Checkpoints | Provide download instructions. For files included in the repository, check their distribution terms and add exceptions to `.gitignore`. |

**Model and group declarations**

The following example shows the format of `net.h`. The node configuration and constructor are omitted. Replace `model_name`, the model name in the comment, and the author email with the contributor's information. Keep the structure name `Net`.

```cpp
/*=============================================================================
  Written by   contributor@example.com
  Model        <model-name> (<supported sizes>)
=============================================================================*/

namespace model::experimental::model_name {

namespace group {

struct Block : public vai::NodeGroup
{
    // ...
};

}   // namespace group

struct Net : public vai::NeuralNet
{
    uint32_t nBlocks = 0;

    void resetState()
    {
        // ...
    }

    // ...
};

}   // namespace model::experimental::model_name
```

**Checkpoint loader comments**

At the top of the checkpoint loader, state the download source and storage path. If conversion is required, also state the original path and conversion method. The following example is for a checkpoint that requires conversion.

```cpp
/*=============================================================================
  Written by   contributor@example.com
  Checkpoint   Each tier reads data/ckpts/yolox/megvii/<tierName>/model.safetensors.
               Megvii ships PyTorch checkpoints in the official YOLOX release:
                 download   github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0
                              -> data/ckpts/yolox/megvii/<tierName>/model.pth
                 convert    megvii-weights-convertor.py
                              -> data/ckpts/yolox/megvii/<tierName>/model.safetensors
=============================================================================*/
```

**Demo comments**

In `Task`, state the execution purpose. In `Assets`, list the storage path of each required external file first, followed by its source on the next line. If a file is included in the repository, state that fact.

```cpp
/*=============================================================================
  Written by   contributor@example.com
  Task         GPT-2 — completes one prompt.
  Assets       data/tokenizers/gpt2/tokenizer.json
                 from  huggingface.co/openai-community/gpt2
=============================================================================*/
```

## 3. Building and running the demo

### 3.1 Registering an executable target

Register the executable target in `models/<impl>/<model-name>/CMakeLists.txt`.
Name it `demo-<model-name>`.

The following is the [GPT-2 build configuration](../../../models/production/gpt2/CMakeLists.txt).

```cmake
cmake_minimum_required(VERSION 3.20)

project(demo-gpt2)

# demo-gpt2 — one-prompt completion with timings
add_executable(${PROJECT_NAME}
    demo.cpp
)
```

This file needs no further registration. The [model build configuration](../../../models/CMakeLists.txt) finds every `models/<impl>/<model-name>/CMakeLists.txt`, adds it to the build, and links `vAi`.
Include model-specific headers in the files that use them.

Put a program that shows a task other than the demo's, such as a chat, in `examples/<task>-<model-name>/`. (Example: `examples/chat-llama3/`.)

If there are model-specific kernels, add `add_dependencies(${PROJECT_NAME} <impl>-<model-name>-shaders)` to the executable target. The model build configuration collects `models/<impl>/<model-name>/shaders/*.comp` and creates this shader target. The compiled kernel path is passed through the `<IMPL>_<MODEL>_SHADER_OUTPUT_DIR` macro.

The [YOLOX build configuration](../../../models/experimental/yolox/CMakeLists.txt) is an example.

### 3.2 Running the demo

Prepare the build environment as described in the [Quickstart](../02-quickstart.md). With the default setting of `VAI_BUILD_MODEL_DEMO`, model demos are included in the build. Run the following commands from the repository root. For a new model, replace `demo-gpt2` with that model's target name.

```bash
cmake -S . -B build
cmake --build build --target demo-gpt2 --config Release
./build/bin/demo-gpt2
```

## 4. Verification results and PR contents

After comparing with the reference output as described in [Comparing results with the reference implementation](../05-build/models.md#7-compare-results-with-the-reference-implementation), write the following in the PR.

- The inputs, dtype, tolerances, and results used in the comparison
- Download, conversion, build, and execution instructions that let other contributors reproduce the results

Submit the required model, loader, demo, and build configuration as described in [File placement](#1-file-placement). If the checkpoint needs conversion, include the conversion script as well. Check the items common to all submissions in [Checks before opening a PR](workflow.md#63-checks-before-opening-a-pr).
