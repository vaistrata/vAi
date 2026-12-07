# 신경망(NeuralNet)

`NeuralNet`을 상속해 만든 것이 모델입니다. 모델은 `Node`와 그룹을 연결한 그래프에 입력과 출력의 경계를 정하고, 호출되면 그 그래프를 GPU에서 실행합니다.

`Tensor`의 공유, 업로드, 결과 읽기는 [텐서](tensor.md)에서, 연결과 정렬의 구현은 [엔진 내부: 그래프와 실행 경로](../07-engine/graph.md)에서 다룹니다.

## 1. 입력과 출력 경계

`NeuralNet::input(name)`과 `NeuralNet::output(name)`은 모델의 입력 경계와 출력 경계를 돌려줍니다. 처음 부르면 경계를 만들고, 같은 이름으로 다시 부르면 그 경계를 돌려줍니다. 이름은 반드시 지정합니다.

**모델의 입력과 출력 이름은 노드의 슬롯 이름과 별개입니다.** `input("features")`처럼 이름을 정해도 경계 안의 슬롯 이름은 그대로 `in0`과 `out0`입니다. 호출할 때는 경계에 붙인 이름을 씁니다.

```mermaid
flowchart LR
    I["입력 경계 (모델 입력 이름: in0) | 슬롯: out0"] --> N["연산 Node | 슬롯: in0 / out0"]
    N --> O["출력 경계 (모델 출력 이름: out0) | 슬롯: in0"]
```

다음 모델은 입력 이름을 `in0`, 출력 이름을 `out0`으로 정했습니다.

```cpp
#include "vai/nodes/activation.h"

struct Model : vai::NeuralNet {
    vai::node::Activation relu;

    explicit Model(const vai::NeuralNetConfig& cfg = {})
        : NeuralNet(cfg)
        , relu({.actType = vai::ActType::Relu})
    {
        input("in0") - relu - output("out0");
    }
};
```

이름은 용도에 맞게 정할 수 있습니다. 다음 모델은 입력 이름으로 `features`, 출력 이름으로 `activated`를 씁니다.

```cpp
struct FeatureModel : vai::NeuralNet {
    vai::node::Activation relu;

    explicit FeatureModel(const vai::NeuralNetConfig& cfg = {})
        : NeuralNet(cfg)
        , relu({.actType = vai::ActType::Relu})
    {
        input("features") - relu - output("activated");
    }
};

FeatureModel model;
vai::Tensor features({4});
features.setFloats({-1.f, 2.f, -3.f, 4.f});
vai::Tensor activated;

model({{"features", features}}, {{"activated", &activated}});
```

호스트에서 이름으로 지정할 수 있는 것은 `input()`과 `output()`으로 만든 경계뿐입니다. 그룹이 공개한 슬롯은 그래프 안에서 연결할 때만 씁니다.

## 2. 연결

노드와 그룹은 `-`로 잇고 `/`로 슬롯을 고릅니다. 규칙은 [노드: 연결](node.md#3-연결)에 있습니다. 모델 생성자에서 그래프를 조립하는 순서는 [커스텀 모델 작성](../05-build/models.md#22-노드와-그룹-조립)에서 다룹니다.

연결은 노드와 슬롯의 주소를 가리킵니다. 연결한 노드를 옮기거나 소멸시키면 연결이 무효가 됩니다. 노드를 컨테이너에 담을 때 주의할 점은 [노드그룹: 컨테이너 사용 시 주의할 점](node-group.md#4-컨테이너-사용-시-주의할-점)에 있습니다.

## 3. 호출

```cpp
using TensorDict = std::map<std::string, Tensor>;
using TensorRefDict = std::map<std::string, Tensor*>;

void operator()(TensorDict inputs, TensorRefDict outputs, bool syncPrev = true);
```

```cpp
Model model;
vai::Tensor x({4});
x.setFloats({-1.f, 2.f, -3.f, 4.f});
vai::Tensor y;

model({{"in0", x}}, {{"out0", &y}});
```

- 입력 맵은 비어 있으면 안 됩니다.
- 입력과 출력의 키는 `input(name)`, `output(name)`으로 만든 이름과 같아야 합니다.
- 출력 포인터는 null일 수 없습니다.
- 요청한 출력에 경로가 닿지 못하면 빈 `Tensor`를 받습니다.
- 결과는 출력 경계로만 받습니다. 중간 노드의 `input`, `output`, `temporary` 슬롯 값은 명령을 기록한 뒤 비워집니다. `persistent` 슬롯은 유지됩니다.

입력이 여러 개인 모델은 맵에 입력을 모두 넣습니다. 다음 모델은 두 입력을 `Concat`으로 합칩니다. `"in1"/concat`은 `concat`의 `in1` 입력 슬롯을 고릅니다.

```cpp
#include "vai/nodes/concat.h"

struct ConcatModel : vai::NeuralNet {
    vai::node::Concat concat;

    explicit ConcatModel(const vai::NeuralNetConfig& cfg = {})
        : NeuralNet(cfg)
        , concat({.axis = 0, .inputCount = 2})
    {
        input("a") - concat;            // a -> concat.in0
        input("b") - "in1"/concat;      // b -> concat.in1
        concat - output("joined");
    }
};

ConcatModel model;
vai::Tensor a({1, 2});
a.setFloats({1.f, 2.f});
vai::Tensor b({1, 2});
b.setFloats({3.f, 4.f});
vai::Tensor joined;

model({{"a", a}, {"b", b}}, {{"joined", &joined}});
// joined의 Shape: [2, 2] (axis = 0으로 연결)
const float* values = joined.getData<float>();   // GPU 결과를 Host로 다운로드
// values[0..3]: 1, 2, 3, 4
```

두 입력은 같은 dtype과 차원 수를 가져야 하고, 연결 축(`axis = 0`)을 제외한 차원 크기가 같아야 합니다.

`model(...)`은 GPU에 명령을 제출하고, 연산이 끝나기 전에 반환할 수 있습니다. 결과를 읽는 방법은 [텐서: 결과 읽기](tensor.md#5-결과-읽기)에 있습니다.

## 4. 그래프 확정

모델은 첫 호출에서 입력 경계에서 닿을 수 있는 노드만 골라 실행 순서를 정합니다.

- 그래프에 사이클이 있으면 예외가 발생합니다.
- Gate 합류가 아닌데 한 입력 슬롯에 출력이 둘 이상 연결되어 있으면 예외가 발생합니다.
- Gate와 입력 경계는 각각 최대 64개입니다.

순서를 정한 뒤에는 연결 변경을 감지하지 않습니다. **노드 생성, 경계 등록, 슬롯 연결은 첫 호출 전에 확정합니다.** `invalidateCommandBuffer()`는 명령 재기록만 요청합니다. 구조를 바꾸려면 새 모델 인스턴스를 만듭니다.

## 5. 실행 경로

### 5.1 활성 입력

**활성 입력은 이번 호출에서 실제로 넘긴 입력 이름의 집합입니다.** 등록한 입력 중 일부만 넘길 수 있고, 넘기지 않은 입력이 필요한 노드는 이번 명령 기록에서 빠집니다.

일반 노드는 연결된 입력 슬롯마다 값을 받아야 실행됩니다. 한 슬롯에 생산자가 여럿이면 그중 하나에서 값을 받으면 됩니다. 생산자가 연결되지 않은 입력 슬롯은 이 판정에서 제외되며, 그 슬롯을 쓸 수 있는지는 노드마다 다릅니다.

`partialInputs` 플래그가 있는 노드(예: `Concat`)는 연결된 입력 중 하나 이상에서 값을 받으면 실행됩니다. 어떤 입력을 읽을지는 노드가 정합니다.

### 5.2 Gate

Gate는 `then`과 `else` 출력 중 현재 상태에 맞는 경로만 명령에 넣습니다. 두 가지가 다시 합류하는 노드는 어느 가지가 선택되어도 값을 받으면 실행됩니다.

```cpp
gate.setOpen(false);   // else 경로로 바꾼다
gate.isOpen();         // false
```

`setOpen()`은 상태가 바뀌면 스스로 명령 재기록을 요청합니다. 이전 호출의 GPU 작업이 끝난 뒤에 부릅니다.

## 6. 설정

`NeuralNetConfig`로 모델이 쓸 디바이스와 기본 dtype 등을 정합니다.

| 필드 | 기본값 | 뜻 |
|---|---|---|
| `device` | 프로세스 공용 디바이스 | 버퍼, 파이프라인, 커맨드 버퍼를 만들 디바이스 |
| `uploadChunkSizeMiB` | `256` | 가중치를 업로드할 때 나눠 보내는 크기(MiB) |
| `bufferPool` | 모델 전용 풀 | 버퍼 풀. 여러 모델이 공유할 수 있습니다 |
| `bufferPoolLogLevel` | `0` | 버퍼 풀 로그. `0` 끔, `1` 기본, `2` 자세히 |
| `pipelinePool` | 모델 전용 풀 | 파이프라인 캐시. 여러 모델이 공유할 수 있습니다 |
| `wDefaultDtype` | `Dtype::Fp16` | 가중치 같은 파라미터의 기본 dtype. 노드가 따로 정할 수 있습니다 |
| `oDefaultDtype` | `Dtype::Fp16` | 노드 출력의 기본 dtype. 노드가 따로 정할 수 있습니다 |

두 dtype에는 `Dtype::None`을 쓸 수 없습니다.

## 7. 기록 재사용

**명령 기록과 GPU 계산은 다른 시점에 일어납니다.** 첫 호출에서 기록한 커맨드 버퍼를 이후 호출에서 다시 제출하며, 이때는 `Node::prepare()`와 `Node::run()`을 다시 호출하지 않습니다. GPU 계산은 제출할 때마다 일어납니다. 왜 이렇게 동작하는지는 [vAi의 구조](README.md#2-어떻게-동작하는가)에 있습니다.

입력 값은 기록 조건에 들어가지 않습니다. 같은 입력 `Tensor`에 새 값을 넣고 같은 출력 `Tensor`로 다시 호출하면 값만 업로드하고 기록을 그대로 씁니다.

```cpp
vai::Tensor x({4});
x.setFloats({1.f, 2.f, 3.f, 4.f});
vai::Tensor y;

model({{"in0", x}}, {{"out0", &y}});   // 첫 호출: 실행 순서 확정, 가중치 업로드, 기록, 제출
const float* first = y.getData<float>();
std::vector<float> saved(first, first + y.numElements());   // 다음 호출이 덮어쓰기 전에 복사

x.setFloats({5.f, 6.f, 7.f, 8.f});
model({{"in0", x}}, {{"out0", &y}});   // 반복 호출: 입력 값만 업로드하고 기록을 재사용
const float* second = y.getData<float>();
```

출력 `Tensor`가 이전 호출의 결과와 다른 저장소를 가리키면 다시 기록합니다. 호출마다 새 빈 `Tensor`를 넘기면 매번 다시 기록하므로, 같은 출력 `Tensor`를 계속 넘깁니다. 같은 저장소에 결과가 덮어써지는 점은 [텐서: 결과 덮어쓰기](tensor.md#61-결과-덮어쓰기)에 있습니다.

### 7.1 다시 기록하는 조건

| 바뀌는 것 | 처리 |
|---|---|
| 같은 입력 `Tensor`의 값 | 재기록 없이 값만 업로드 |
| 넘긴 입력의 조합 | 호출이 재기록 |
| 입력의 형상, GPU 버퍼, 오프셋 | 호출이 재기록 |
| 출력 `Tensor`의 저장소 | 호출이 재기록 |
| Gate 선택 | `setOpen()`이 재기록 요청 |
| 프로파일 태그 | `setProfileTag()`, `clearProfileTags()`가 재기록 요청 |
| `invalidateCommandBuffer()` 호출 | 재기록. 실행 순서는 그대로 |
| 경계 생성, 슬롯 연결 | 반영되지 않음. 첫 호출 전에 확정 ([4. 그래프 확정](#4-그래프-확정)) |
| 노드 추가, 이동, 제거 | 연결이 무효가 될 수 있음. 새 모델 인스턴스를 만듦 |

형상이 다른 입력은 새 `Tensor`로 만들어 넘기며, 이때 입력의 GPU 버퍼도 새로 확보합니다.

## 8. 동기화

기본 호출의 `syncPrev = true`는 **이번 실행을 준비하기 전 이전 실행의 완료를 대기**합니다. `NeuralNet::sync()`를 별도로 호출하면 이 모델에 제출된 GPU 작업이 완료되기를 기다릴 수 있습니다. `syncPrev = false`는 해당 기본 대기를 생략하지만, 명령 재기록이나 임시 업로드 버퍼 재사용 과정에서 별도 대기가 발생할 수 있습니다.

GPU가 읽는 공유 상태를 호출 **밖에서** CPU가 수정할 때는 수정 전에 `sync()`를 수행해야 합니다. 동일 버퍼의 내용만 바꾸는 방식과 커맨드 버퍼에 직접 기록된 값을 바꾸는 방식은 재기록 필요성이 다릅니다.
