# Node contribution rules

These are the rules for submitting nodes and kernels to the official repository. After a node is included in the build, it needs Python bindings, tests, and any required generated documentation. Implementation is covered in [Writing custom nodes and kernels](../05-build/nodes.md).

## 1. File placement

| Purpose | `Node` | Kernel |
|---|---|---|
| Operations used by multiple models | `vai/nodes/<name>.h` | `vai/shaders/<name>.comp` |
| Operations used by a specific model | `models/<impl>/<model-name>/nodes/<name>.h` | `models/<impl>/<model-name>/shaders/<name>.comp` |

Include the node header in the C++ file that uses it. Python bindings and tests are added for both built-in nodes and model-specific nodes.

| File to write alongside | Location | Applies to |
|---|---|---|
| Python binding | `python/bindings/nodes/<name>.cpp` or `python/bindings/models/<model-name>/nodes/<name>.cpp` | Every new node. The model path does not include the `<impl>` folder. |
| Name export | `python/pyvai/nodes.py` | Built-in nodes |
| Test | `python/tests/nodes/test_<name>.py` or `python/tests/models/<model-name>/test_<name>.py` | Every new node |
| Generated documentation | `docs/ko/06-nodes.md`, `docs/en/06-nodes.md` | Built-in nodes |

## 2. Node and kernel declarations and comments

| Item | Rule |
|---|---|
| `Node` declaration | Inherit from `vai::Node` as `public`. A `class` declaration is allowed. |
| Namespace | Place built-in `Node` types in `vai::node`. Place model-specific `Node` types in `model::<impl>::<model-name>::node`. `<impl>` is `production` or `experimental`. |
| C++ names and formatting | Follow the [code conventions](workflow.md#5-code-conventions). |
| Header definitions | Use header guards. Add `inline` to regular member functions defined outside the class. |
| `Node` comments | Describe the name, computation, the slots and shapes of inputs, outputs, and weights, and supported conditions. |
| Kernel comments | Describe the formula, buffer roles, meanings of specialization constants, and work unit. Choose formatting for the rest of the kernel to suit the implementation. |

Use the following format for a `Node` documentation comment.
The first line contains the actual class name and a summary. If there are weights, add a `Params:` entry as well.
The following example is taken from the input and output section of the `Activation` comment.

```cpp
/*=============================================================================
  Activation - Applies an element-wise activation.
  Input: in0 [any shape]
  Output: activation(in0); optionally in-place

  // ... supported conditions and behavior
=============================================================================*/
```

Use a block comment with the same delimiters for a kernel.
The following example is taken from the comment in `activation.comp`.

```glsl
/*=============================================================================
 activation.comp:
     O[i] = activation(I[i])     (element-wise; activation via spec constant)

 // ... option descriptions
 - O (dtypeO) and I (dtypeI) are fp32 or fp16, accessed through same-binding
   buffer aliases. Dispatch (host): dispatch2(N).
=============================================================================*/
```

## 3. Kernel build integration

The [root build configuration](../../../CMakeLists.txt) collects built-in kernels and builds them with `vAi`.
Request them from the `Node` by name alone, as in `pipelinePool().request("kernel name", {...})`.

The [model build configuration](../../../models/CMakeLists.txt) builds model-specific kernels under the `<impl>-<model-name>-shaders` target. `<impl>` is `production` or `experimental`.
The directory the compiled kernels are placed in is passed through the `<IMPL>_<MODEL>_SHADER_OUTPUT_DIR` macro, and the `Node` reads its kernel from there.
The following code is taken from [YOLOX's SPPF `Node`](../../../models/experimental/yolox/nodes/sppf.h).

```cpp
inline eva::SpvBlob sppfSpv = eva::SpvBlob::readFrom(EXPERIMENTAL_YOLOX_SHADER_OUTPUT_DIR "/sppf.comp.spv");
```

Also add a build dependency to the executable target that uses the kernel.
The following code is from the [YOLOX demo build configuration](../../../models/experimental/yolox/CMakeLists.txt).
Here, `${PROJECT_NAME}` is `demo-yolox`.

```cmake
add_dependencies(${PROJECT_NAME} experimental-yolox-shaders)
```

Place GLSL code shared by multiple kernels in `vai/shaders/common/`.
Include headers from this directory with `#include "common/<name>.h"`.
If buffer declarations or constant layouts in a shared header change, check the kernels that use it as well.

## 4. Writing Python bindings and exporting names

### 4.1 Config fields and binding registration

List the `Config` fields in the binding file and register the binding on the last line. Do not modify lists in other files.
The following excerpt is from the [`Slice` binding](../../../python/bindings/nodes/slice.cpp).

```cpp
static void bindSlice(nb::module_& m)
{
    using C = vai::node::Slice::Config;
    bindNode<vai::node::Slice>(m,
                               "SliceNode",
                               "Take `count` consecutive indices ...",
                               required("start", &C::start),
                               field("count", &C::count).check(atLeast(1u), "must be >= 1"),
                               field("axis", &C::axis));
}
PYVAI_NODE_BINDING(bindSlice);
```

| Function | Meaning |
|---|---|
| `field(name, &C::member)` | The default is the value from `Config{}`. Do not repeat defaults in the binding. dtype fields default to `None` in Python; `None` leaves the `Config{}` value unchanged. |
| `field(name, &C::member, value)` | The binding specifies the default value. |
| `required(name, &C::member)` | No default value. |
| `.check(condition, message)` | Raises `ValueError("<Node>: <name> <message>")` if the condition is false. Prevents invalid arguments from reaching the engine's `VAI_ASSERT`. |
| `PYVAI_NODE_BINDING(function)` | Registers a built-in `Node` binding. |
| `PYVAI_MODEL_NODE_BINDING(model-name, function)` | Registers a model-specific `Node` binding. |

See the comments in [`bind-node.h`](../../../python/bindings/nodes/bind-node.h) for details.

### 4.2 Exporting built-in node names

For a built-in `Node`, add the name to the import list and `__all__` in [`python/pyvai/nodes.py`](../../../python/pyvai/nodes.py).

## 5. Writing and running tests

Tests call `check_node()` with a function that creates the `Node`, input shapes, a reference implementation written with `torch`, and a tolerance.
The following excerpt is from the [`Slice` test](../../../python/tests/nodes/test_slice.py).

```python
def test_slice_axis0_block():
    check_node(
        lambda: nodes.SliceNode(start=1, count=2, axis=0),
        {"in0": (4, 5)},
        lambda in0: in0[1:3],
        tol=EXACT,
    )
```

`check_node()` checks that the output matches the reference implementation within tolerance, remains the same on repeated execution, and contains no `NaN` or `Inf`.
See [`node_check.py`](../../../python/tests/node_check.py) for tolerance types and selection criteria.

After completing the [Python package and test setup](workflow.md#12-python-package-and-tests), run the new test and the completeness check from the repository root. The `Slice` test runs with the following command. For other nodes, change the file path according to [File placement](#1-file-placement).

```bash
python -m pytest python/tests/nodes/test_slice.py python/tests/test_node_completeness.py
```

[`test_node_completeness.py`](../../../python/tests/test_node_completeness.py) fails if any binding, registration, or test is missing. This check covers both built-in nodes and model-specific nodes. `UNTESTED` is an exception list for existing nodes whose tests are still being added; new nodes are not added to it.

<a id="44-node-documentation"></a>

## 6. Generating node documentation

After adding a built-in node or changing a documentation comment, slots, or `Config`, regenerate the documentation from the repository root.

```bash
python docs/tools/gen-node-docs.py
```

The [generator](../../../docs/tools/gen-node-docs.py) reads only the node headers in `vai/nodes/`. Commit the generated `docs/ko/06-nodes.md` and `docs/en/06-nodes.md` together with the node change, and do not edit the generated documents by hand.

## 7. Verification results and PR submission

Check the node and kernel as described in [Verifying supported conditions and repeated runs](../05-build/nodes.md#7-verify-supported-conditions-and-repeated-runs), and include the following in the PR description.

- The inputs and shapes compared, the reference implementation, dtype, tolerance, and results
- How the tests were run and what was checked in repeated runs

Submit the node, kernel, binding, name export, tests, and generated documentation together, according to the "Applies to" column in [File placement](#1-file-placement). Check the common pre-submission items in [Before opening a PR](workflow.md#63-checks-before-opening-a-pr).
