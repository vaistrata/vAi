# 노드 기여 규칙

공식 저장소에 노드(node)와 커널을 제출할 때 지키는 규칙입니다. 노드를 빌드에 포함한 뒤 Python 바인딩, 테스트와 필요한 생성 문서를 갖춥니다. 구현 방법은 [커스텀 노드와 커널 작성](../05-build/nodes.md)에서 다룹니다.

<a id="1-파일-배치와-커널-빌드"></a>

<a id="4-pr에-함께-넣는-파일"></a>

## 1. 파일 배치

| 용도 | `Node` | 커널 |
|---|---|---|
| 여러 모델에서 쓰는 연산 | `vai/nodes/<이름>.h` | `vai/shaders/<이름>.comp` |
| 특정 모델에서 쓰는 연산 | `models/<impl>/<모델명>/nodes/<이름>.h` | `models/<impl>/<모델명>/shaders/<이름>.comp` |

노드를 사용하는 C++ 파일에는 해당 헤더를 포함합니다. Python 바인딩과 테스트는 기본 제공 노드와 모델 전용 노드 모두에 추가합니다.

| 함께 작성할 파일 | 위치 | 적용 대상 |
|---|---|---|
| Python 바인딩 | `python/bindings/nodes/<이름>.cpp` 또는 `python/bindings/models/<모델명>/nodes/<이름>.cpp` | 모든 새 노드. 모델 경로에 `<impl>` 폴더는 넣지 않습니다. |
| 이름 공개 | `python/pyvai/nodes.py` | 기본 제공 노드 |
| 테스트 | `python/tests/nodes/test_<이름>.py` 또는 `python/tests/models/<모델명>/test_<이름>.py` | 모든 새 노드 |
| 생성 문서 | `docs/ko/06-nodes.md`, `docs/en/06-nodes.md` | 기본 제공 노드 |

<a id="3-코드와-주석-작성-규칙"></a>

## 2. 노드와 커널의 선언 및 주석 작성

| 항목 | 규칙 |
|---|---|
| `Node` 선언 | `vai::Node`를 `public`으로 상속합니다. `class`를 사용할 수 있습니다. |
| 네임스페이스 | 기본 제공 `Node`는 `vai::node`에 둡니다. 모델 전용 `Node`는 `model::<impl>::<모델명>::node`에 둡니다. `<impl>`은 `production` 또는 `experimental`입니다. |
| C++ 이름과 형식 | [코드 컨벤션](workflow.md#5-코드-컨벤션)을 따릅니다. |
| 헤더 정의 | 헤더 가드를 둡니다. 클래스 밖에 정의한 일반 멤버 함수에는 `inline`을 붙입니다. |
| `Node` 주석 | 이름, 계산, 입력, 출력, 가중치의 슬롯과 형상, 지원 조건을 적습니다. |
| 커널 주석 | 계산식, 버퍼 역할, 특수화 상수의 의미, 실행 단위를 적습니다. 커널의 나머지 코드 형식은 구현에 맞게 선택합니다. |

`Node`의 설명 주석은 다음 형식을 사용합니다.
첫 줄은 실제 클래스 이름과 요약입니다. 가중치가 있으면 `Params:` 항목도 추가합니다.
다음은 `Activation`의 주석에서 입출력 부분을 발췌한 예시입니다.

```cpp
/*=============================================================================
  Activation - Applies an element-wise activation.
  Input: in0 [any shape]
  Output: activation(in0); optionally in-place

  // ... 지원 조건과 동작 설명
=============================================================================*/
```

커널도 같은 구분선의 블록 주석을 사용합니다.
다음은 `activation.comp`의 주석에서 발췌한 예시입니다.

```glsl
/*=============================================================================
 activation.comp:
     O[i] = activation(I[i])     (element-wise; activation via spec constant)

 // ... 옵션 설명
 - O (typeO) and I (typeI) are fp32 or fp16, accessed through same-binding
   buffer aliases. Dispatch (host): dispatch2(N).
=============================================================================*/
```

## 3. 커널 빌드 연결

기본 제공 커널은 [루트 빌드 설정](../../../CMakeLists.txt)이 수집해 `vAi`와 함께 빌드합니다.
`Node`에서는 `pipelinePool().request("커널 이름", {...})`처럼 이름만으로 요청합니다.

모델 전용 커널은 [모델 빌드 설정](../../../models/CMakeLists.txt)이 `<impl>-<모델명>-shaders` 타깃으로 빌드합니다. `<impl>`은 `production` 또는 `experimental`입니다.
컴파일된 커널이 놓이는 경로는 `<IMPL>_<MODEL>_SHADER_OUTPUT_DIR` 매크로로 전달되고, `Node`는 이 경로에서 커널을 읽습니다.
다음은 [YOLOX의 SPPF `Node`](../../../models/experimental/yolox/nodes/sppf.h)에서 발췌한 코드입니다.

```cpp
inline eva::SpvBlob sppfSpv = eva::SpvBlob::readFrom(EXPERIMENTAL_YOLOX_SHADER_OUTPUT_DIR "/sppf.comp.spv");
```

커널을 사용하는 실행 타깃에도 빌드 의존성을 추가합니다.
다음은 [YOLOX 데모의 빌드 설정](../../../models/experimental/yolox/CMakeLists.txt)에 있는 코드입니다.
여기서 `${PROJECT_NAME}`은 `demo-yolox`입니다.

```cmake
add_dependencies(${PROJECT_NAME} experimental-yolox-shaders)
```

여러 커널이 공유하는 GLSL 코드는 `vai/shaders/common/`에 둡니다.
이 경로의 헤더는 `#include "common/<이름>.h"`로 읽습니다.
공용 헤더의 버퍼 선언이나 상수 구성을 바꾸면 이를 사용하는 커널도 함께 확인합니다.

## 4. Python 바인딩 작성과 이름 공개

<a id="41-python-바인딩"></a>

### 4.1 Config 필드와 바인딩 등록

바인딩 파일에는 `Config`의 필드를 나열하고, 마지막 줄에서 등록합니다. 다른 파일의 목록은 고치지 않습니다.
다음은 [`Slice`의 바인딩](../../../python/bindings/nodes/slice.cpp)에서 발췌한 코드입니다.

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

| 함수 | 의미 |
|---|---|
| `field(이름, &C::멤버)` | 기본값은 `Config{}`의 값입니다. 바인딩에 기본값을 다시 적지 않습니다. dtype 필드는 Python 기본값이 `None`이고, `None`이면 `Config{}`의 값을 그대로 둡니다. |
| `field(이름, &C::멤버, 값)` | 바인딩이 지정한 값이 기본값입니다. |
| `required(이름, &C::멤버)` | 기본값이 없습니다. |
| `.check(조건, 메시지)` | 조건이 거짓이면 `ValueError("<Node>: <이름> <메시지>")`를 발생시킵니다. 잘못된 인자가 엔진의 `VAI_ASSERT`까지 가지 않게 합니다. |
| `PYVAI_NODE_BINDING(함수)` | 기본 제공 `Node`의 바인딩을 등록합니다. |
| `PYVAI_MODEL_NODE_BINDING(모델명, 함수)` | 모델 전용 `Node`의 바인딩을 등록합니다. |

자세한 설명은 [`bind-node.h`](../../../python/bindings/nodes/bind-node.h)의 주석에 있습니다.

<a id="42-이름-공개"></a>

### 4.2 기본 제공 노드의 이름 공개

기본 제공 `Node`는 [`python/pyvai/nodes.py`](../../../python/pyvai/nodes.py)의 가져오기 목록과 `__all__`에 이름을 추가합니다.

<a id="43-테스트"></a>

## 5. 테스트 작성과 실행

테스트는 `check_node()`를 호출합니다. `Node`를 만드는 함수, 입력 형상, `torch`로 작성한 기준 구현, 허용 오차를 전달합니다.
다음은 [`Slice`의 테스트](../../../python/tests/nodes/test_slice.py)에서 발췌한 코드입니다.

```python
def test_slice_axis0_block():
    check_node(
        lambda: nodes.SliceNode(start=1, count=2, axis=0),
        {"in0": (4, 5)},
        lambda in0: in0[1:3],
        tol=EXACT,
    )
```

`check_node()`는 출력이 기준 구현과 허용 오차 안에서 같은지, 다시 실행해도 같은지, `NaN`이나 `Inf`가 없는지를 확인합니다.
허용 오차의 종류와 선택 기준은 [`node_check.py`](../../../python/tests/node_check.py)에 있습니다.

[Python 패키지와 테스트 준비](workflow.md#12-python-패키지와-테스트)를 마친 뒤 저장소 루트에서 작성한 테스트와 완전성 검사를 실행합니다. Slice의 경우 다음 명령을 사용합니다. 다른 노드는 파일 경로를 [파일 배치](#1-파일-배치)에 맞게 바꿉니다.

```bash
python -m pytest python/tests/nodes/test_slice.py python/tests/test_node_completeness.py
```

바인딩, 등록, 테스트 중 하나라도 없으면 [`test_node_completeness.py`](../../../python/tests/test_node_completeness.py)가 실패합니다. 이 검사는 기본 제공 노드와 모델 전용 노드를 모두 확인합니다. `UNTESTED`는 테스트를 추가하는 중인 기존 노드의 예외 목록이며, 새 노드를 여기에 추가하지 않습니다.

<a id="44-노드-문서"></a>

## 6. 노드 문서 생성

기본 제공 노드를 추가하거나 설명 주석, 슬롯, `Config`를 바꾸면 저장소 루트에서 문서를 다시 생성합니다.

```bash
python docs/tools/gen-node-docs.py
```

[생성기](../../../docs/tools/gen-node-docs.py)는 `vai/nodes/`의 노드 헤더를 읽습니다. 생성된 `docs/ko/06-nodes.md`와 `docs/en/06-nodes.md`를 노드 변경과 함께 커밋하고, 생성 문서는 직접 고치지 않습니다. 모델 전용 노드는 이 생성기의 대상에 포함되지 않습니다.

PR의 문서 검사가 실패하면 [노드 문서 검사 해결 방법](workflow.md#44-노드-문서)으로 확인합니다.

<a id="2-검증-기록"></a>

## 7. 검증 결과와 PR 제출물

[지원 조건과 반복 실행 검증](../05-build/nodes.md#7-지원-조건과-반복-실행-검증하기)에 따라 노드와 커널을 확인하고, PR 설명에 다음을 적습니다.

- 비교한 입력과 형상, 기준 구현, dtype, 허용 오차와 결과
- 테스트를 실행한 방법과 반복 실행에서 확인한 내용

[파일 배치](#1-파일-배치)의 적용 대상에 맞춰 노드, 커널, 바인딩, 이름 공개, 테스트와 생성 문서를 함께 제출합니다. 제출 전 공통 항목은 [PR 올리기 전 확인](workflow.md#63-pr-올리기-전-확인)에서 확인합니다.
