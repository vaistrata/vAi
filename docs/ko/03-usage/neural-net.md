# 신경망(NeuralNet)

`NeuralNet`을 상속해 만든 것이 모델입니다. 노드와 그룹을 연결한 그래프에 외부 입출력을 정하고, 호출되면 GPU 명령을 제출합니다. [vAi의 구조](README.md#1-어떻게-동작하는가)에서 그래프 확정과 기록 재사용을 관리하는 객체입니다.

이 문서는 Llama 3.2 1B를 예제로 사용합니다. 모델 전용 설정과 준비는 [Llama 3](../04-models/llama3.md), 연결과 실행 경로의 구현은 [엔진 내부](../07-engine/graph.md)에 있습니다.

<a id="1-입력과-출력-경계"></a>

## 1. 모델 입력과 출력

모델 입력은 모델 밖에서 이름으로 텐서를 넣는 지점이고, 모델 출력은 이름으로 결과를 받는 지점입니다. `input(name)`과 `output(name)`으로 만들며, 내부적으로는 연산을 하지 않는 노드로 그래프에 들어갑니다. 같은 이름으로 다시 부르면 같은 객체를 돌려줍니다.

다음은 [Llama 모델](../../../models/production/llama3/net.h)의 연결입니다.

```cpp
input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");
```

| 모델 입출력 이름 | 받거나 돌려주는 값 |
|---|---|
| `inTokenIds` | 입력 토큰 ID를 담은 텐서. 형상은 `[T]` |
| `nextTokenId` | 다음 토큰 ID 하나를 담은 텐서. 형상은 `[1]` |

**모델 입출력 이름과 노드 슬롯 이름은 별개입니다.** 호출할 때는 `inTokenIds`를 사용하지만, 모델 입력이 그래프 안으로 내보내는 슬롯 이름은 `out0`입니다. `embedding`은 이를 자신의 `in0`으로 받습니다. 모델 출력은 내부 노드의 결과를 `in0`으로 받습니다.

그룹이 공개한 슬롯은 그래프 안에서 연결할 때 사용합니다. 모델 밖에서 이름으로 값을 넘기거나 받을 지점은 `input()`과 `output()`으로 등록합니다.

<a id="2-연결"></a>

<a id="4-그래프-확정"></a>

## 2. 첫 호출 전 그래프 확정

모델은 첫 호출에서 등록된 모델 입력으로부터 닿을 수 있는 노드를 모아 실행 순서를 정합니다.

- 그래프에 사이클이 있으면 예외가 발생합니다.
- Gate 경로의 합류가 아닌데 한 입력 슬롯에 출력이 둘 이상 연결되어 있으면 예외가 발생합니다.
- Gate와 모델 입력은 각각 최대 64개입니다.

**노드 생성, 모델 입출력 등록, 슬롯 연결은 첫 호출 전에 끝냅니다.** 실행 순서를 정한 뒤에는 연결 변경을 감지하지 않습니다. `invalidateCommandBuffer()`는 GPU 명령 재기록만 요청하므로, 그래프 구조를 바꾸려면 새 모델 인스턴스를 만듭니다.

슬롯을 잇는 규칙은 [노드: 슬롯 연결](node.md#2-노드의-슬롯-연결), 조립 절차는 [커스텀 모델 작성](../05-build/models.md#21-전체-그래프와-멤버)에 있습니다. 연결한 객체의 주소를 유지하는 방법은 [노드그룹](node-group.md#4-컨테이너에서-노드와-그룹의-주소-유지)을 따릅니다.

<a id="3-호출"></a>

## 3. 모델 호출과 완료 대기

### 3.1 이름으로 입력과 출력 넘기기

모델의 공통 호출 API는 입력 텐서 맵과 결과를 받을 텐서 포인터 맵을 받습니다.

```cpp
using TensorDict = std::map<std::string, Tensor>;
using TensorRefDict = std::map<std::string, Tensor*>;

void operator()(TensorDict inputs, TensorRefDict outputs, bool syncPrev = true);
```

다음은 Llama 모델을 준비하고 한 번 호출하는 부분입니다. `ids`는 토크나이저로 만든 비어 있지 않은 `std::vector<uint32_t>`이며, 체크포인트는 [Llama 문서](../04-models/llama3.md#체크포인트)의 경로에 준비합니다.

```cpp
#include "models/production/llama3/meta-weights.h"

namespace llama3 = model::production::llama3;
const auto modelCfg = llama3::ModelConfig::_3_2_1B();
llama3::Net net({}, modelCfg, { .maxRuntimeContext = 4096 });
loadWeights<"meta">(net);

vai::Tensor tokenIds({static_cast<uint32_t>(ids.size())});
tokenIds.setData(ids.data());
vai::Tensor nextTokenId;

net({{"inTokenIds", tokenIds}}, {{"nextTokenId", &nextTokenId}});
```

- 입력 맵은 비어 있으면 안 됩니다.
- 입력과 출력의 키는 등록한 모델 입출력 이름과 같아야 합니다.
- 출력 포인터는 null일 수 없습니다.
- 요청한 출력까지 실행 경로가 닿지 못하면 빈 `Tensor`를 받습니다.
- 중간 노드의 `input`, `output`, `temporary` 슬롯 값은 기록 뒤 비워집니다. 결과는 모델 출력으로 받습니다.

이 예제의 출력은 `lmHead`가 만든 어휘별 점수를 `TopKSampling`이 처리한 다음 토큰 ID입니다. 결과 읽기와 저장 형식은 [텐서](tensor.md#5-결과-읽기와-수명)에서 다룹니다.

### 3.2 입력이 여러 개인 모델

Llama의 단일 입력과 비교하기 위한 별도 예제입니다.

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
// joined의 형상: [2, 2] (axis = 0으로 연결)
const float* values = joined.getData<float>();   // GPU 결과를 CPU로 다운로드
// values[0..3]: 1, 2, 3, 4
```

두 입력은 같은 dtype과 차원 수를 가져야 하고, 연결 축(`axis = 0`)을 제외한 차원 크기가 같아야 합니다.

<a id="8-동기화"></a>

### 3.3 완료 대기

호출은 GPU에 명령을 제출하고, 계산이 끝나기 전에 반환할 수 있습니다. `net.sync()`는 이 모델에 제출된 GPU 작업의 완료를 기다립니다. CPU에서 결과 데이터를 읽으려면 [텐서의 `getData<T>()`](tensor.md#5-결과-읽기와-수명)를 사용합니다.

기본 인자 `syncPrev = true`는 **이번 실행을 준비하기 전 이전 실행의 완료를 대기**합니다. 이번 호출이 반환할 때 GPU 계산이 끝났다는 뜻은 아닙니다. `syncPrev = false`는 기본 대기를 생략하지만, 명령 재기록이나 임시 업로드 버퍼 재사용 과정에서 별도 대기가 발생할 수 있습니다.

GPU가 읽는 공유 상태를 호출 밖에서 CPU가 수정할 때는 수정 전에 `sync()`로 기다립니다. 버퍼 내용만 바꾼 경우와 명령에 직접 기록된 값을 바꾼 경우는 재기록 필요성이 다릅니다.

<a id="5-실행-경로"></a>

## 4. 입력과 Gate에 따른 실행 경로

<a id="51-활성-입력"></a>

### 4.1 활성 입력

활성 입력은 이번 호출에서 실제로 넘긴 입력 이름의 집합입니다. 등록한 입력 중 일부만 넘길 수 있고, 넘기지 않은 입력이 필요한 노드는 이번 명령 기록에서 빠집니다.

일반 노드는 연결된 입력 슬롯마다 값을 받아야 실행됩니다. 한 슬롯에 생산자가 여럿이면 그중 하나에서 값을 받으면 됩니다. 생산자가 연결되지 않은 입력 슬롯은 이 판정에서 제외되며, 그 슬롯을 쓸 수 있는지는 노드마다 다릅니다.

`partialInputs` 플래그가 있는 노드(예: `Concat`)는 연결된 입력 중 하나 이상에서 값을 받으면 실행됩니다. 어떤 입력을 읽을지는 노드가 정합니다.

<a id="52-gate"></a>

### 4.2 Gate

Gate는 `then`과 `else` 출력 중 선택된 경로만 명령에 넣습니다. 두 경로가 다시 합류하는 노드는 어느 쪽이 선택되어도 값을 받으면 실행됩니다. 합류 연결식은 [노드](node.md#23-gate-경로-합류)에 있습니다.

```cpp
net.sync();
gate.setOpen(false);   // else 경로 선택
gate.isOpen();         // false
```

`gate`는 `net`에 속한 Gate 노드입니다. `setOpen()`은 상태가 바뀌면 스스로 명령 재기록을 요청합니다. 이전 호출의 GPU 작업이 끝난 뒤 상태를 바꿉니다.

Llama는 `prefillChunk`를 지정한 경우 마지막 Transformer 블록에 Gate를 사용합니다. 토큰을 출력하지 않는 중간 청크에서는 FFN 이후 경로를 건너뜁니다. 이 모델 전용 제어는 [Llama 설정](../04-models/llama3.md#runtimeconfig)에 있습니다.

<a id="7-기록-재사용"></a>

## 5. 반복 호출과 명령 재기록

명령 기록과 GPU 계산은 다른 시점에 일어납니다. 기록 조건이 같으면 `Node::prepare()`와 `Node::run()`을 다시 부르지 않고 기존 커맨드 버퍼를 제출합니다. GPU 계산은 제출할 때마다 일어납니다.

Llama의 `prefill()`과 `decode()`는 모델 전용 편의 함수로, 내부에서 공통 호출 API를 사용합니다. 다음은 가중치를 읽은 `net`과 입력 토큰 텐서 `tokenIds`로 생성을 시작하는 예입니다.

```cpp
net.resetCache();
net.prefill(tokenIds, &nextTokenId);
net.decode(&nextTokenId);
net.decode(&nextTokenId);
```

prefill은 입력 토큰 구간을 처리하고, decode는 이전 결과 토큰을 입력으로 사용해 다음 토큰을 만듭니다. **prefill/decode와 첫 호출/반복 호출은 다른 구분입니다.** prefill에서 decode로 바뀔 때 입력 형상이나 버퍼 등이 달라지면 다시 기록합니다. 이후에도 아래 조건이 같을 때만 기록을 재사용합니다. KV 캐시와 생성 반복의 상세는 [Llama 문서](../04-models/llama3.md)에 있습니다.

<a id="71-다시-기록하는-조건"></a>

### 5.1 다시 기록하는 조건

| 바뀌는 것 | 처리 |
|---|---|
| 같은 입력 텐서의 값 | 재기록 없이 바뀐 값을 업로드 |
| 넘긴 입력의 조합 | 호출이 재기록 |
| 입력의 형상, GPU 버퍼, 오프셋 | 호출이 재기록 |
| 출력 텐서의 저장소 | 호출이 재기록 |
| Gate 선택 | `setOpen()`이 재기록 요청 |
| 프로파일 태그 | `setProfileTag()`, `clearProfileTags()`가 재기록 요청 |
| `invalidateCommandBuffer()` 호출 | 재기록. 실행 순서는 그대로 |
| 모델 입출력 생성, 슬롯 연결 | 첫 호출 뒤의 변경은 반영되지 않음 ([그래프 확정](#2-첫-호출-전-그래프-확정)) |
| 노드 추가, 이동, 제거 | 연결이 무효가 될 수 있음. 새 모델 인스턴스를 만듦 |

형상이 다른 입력은 새 `Tensor`로 만들어 넘기며 입력의 GPU 버퍼도 새로 확보합니다. 호출마다 새 빈 출력 텐서를 넘겨도 매번 다시 기록하므로, 같은 출력 텐서를 계속 넘깁니다. 같은 저장소의 결과를 덮어쓰는 동작과 이전 결과 보관법은 [텐서](tensor.md#52-결과-덮어쓰기)에 있습니다.

<a id="6-설정"></a>

## 6. 모델 설정

`NeuralNetConfig`로 모델이 쓸 GPU와 기본 dtype 등을 정합니다.

| 필드 | 기본값 | 뜻 |
|---|---|---|
| `device` | 프로세스 공용 GPU | 버퍼, 파이프라인, 커맨드 버퍼를 만들 GPU |
| `uploadChunkSizeMiB` | `256` | 가중치를 업로드할 때 나눠 보내는 크기(MiB) |
| `bufferPool` | 모델 전용 풀 | 버퍼 풀. 여러 모델이 공유할 수 있습니다 |
| `bufferPoolLogLevel` | `0` | 버퍼 풀 로그. `0` 끔, `1` 기본, `2` 자세히 |
| `pipelinePool` | 모델 전용 풀 | 파이프라인 캐시. 여러 모델이 공유할 수 있습니다 |
| `wDefaultDtype` | `Dtype::Fp16` | 가중치의 기본 dtype. 노드가 따로 정할 수 있습니다 |
| `oDefaultDtype` | `Dtype::Fp16` | 노드 출력의 기본 dtype. 노드가 따로 정할 수 있습니다 |

두 dtype에는 `Dtype::None`을 쓸 수 없습니다.
