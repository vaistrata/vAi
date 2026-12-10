# 모델 실행 과정

이 문서는 입력을 준비해 모델을 호출하고 출력 결과를 읽거나 다음 호출에 사용하는 과정을 설명합니다. 제공 모델 중 하나인 Llama 3.2 1B를 예로 들어 살펴봅니다.

```mermaid
%%{init: {"flowchart": {"rankSpacing": 20, "nodeSpacing": 16, "padding": 8}, "themeVariables": {"fontSize": "14px"}}}%%
flowchart LR
    A["모델과 입력 준비"] --> B["모델 호출"]
    B --> C["출력 Tensor"]
    C --> D["CPU에서 읽기"]
    C --> E["다음 호출의 입력"]
```

## 1. 모델과 입력 준비하기

모델을 만들고 가중치와 입력 텐서를 준비합니다. Llama 모델은 생성자에서 그래프를 연결합니다. 직접 노드를 연결하는 모델이라면 [첫 호출 전에 연결을 마칩니다](neural-net.md#2-첫-호출-전-그래프-확정).

아래의 `ids`는 토크나이저로 만든 토큰 ID 배열(`std::vector<int>`)입니다. 이 예제는 캐시에 4096토큰을 보관하도록 설정합니다. 다음 토큰을 입력할 공간을 남기기 위해 배열의 길이는 1~4095로 가정합니다. 가중치 파일은 [Llama 체크포인트](../04-models/llama3.md#체크포인트)에 안내된 경로에 준비합니다.

```cpp
#include "models/production/llama3/meta-weights.h"

namespace llama3 = model::production::llama3;
llama3::Net net({}, llama3::ModelConfig::_3_2_1B(), {
    .maxRuntimeContext = 4096,
    .prefillChunk = 0,
});
loadWeights<"meta">(net);

vai::Tensor promptTokenIds({static_cast<uint32_t>(ids.size())});
promptTokenIds.setData(ids.data());
vai::Tensor nextTokenId;
```

`setData()`는 입력 값을 CPU 쪽 저장소에 복사합니다. 가중치도 로딩한 시점에는 CPU에 있습니다. 이 데이터는 모델을 호출할 때 GPU로 올라갑니다. 결과를 받을 `nextTokenId`는 빈 텐서로 넘기면 호출 과정에서 출력 형상과 저장소가 정해집니다.

## 2. 모델 호출하기

```cpp
net.prefill(promptTokenIds, &nextTokenId);
```

`prefill()`은 프롬프트의 토큰을 처리해 다음 토큰 ID 하나를 출력합니다. 여기서는 `prefillChunk = 0`이므로 전체 프롬프트를 한 번에 처리합니다. 이 함수는 내부에서 `NeuralNet`의 [공통 호출 API](neural-net.md#31-이름으로-입력과-출력-넘기기)를 사용합니다.

새 모델의 첫 호출에서는 입력을 GPU에 올리고 그래프의 실행 순서를 정한 뒤 가중치를 업로드합니다. 이어서 계산에 필요한 버퍼를 준비하고 GPU 명령을 기록(record)합니다. 이때 기록하는 것은 각 연산이 사용할 버퍼와 실행할 작업입니다. 기록한 명령을 GPU 큐에 제출(submit)하면 GPU가 그 순서대로 계산합니다.

호출이 반환되면 `nextTokenId`는 출력 저장소를 가리키지만, GPU 계산은 아직 진행 중일 수 있습니다. 따라서 결과를 어디에서 사용할지에 따라 다음 단계가 달라집니다.

## 3. 결과 읽기와 다음 입력으로 넘기기

CPU에서 토큰 ID 값을 읽으려면 `getData<uint32_t>()`를 사용합니다. 이 함수는 GPU 계산이 끝나기를 기다리고 결과를 CPU로 내려받은 뒤 포인터를 돌려줍니다.

```cpp
uint32_t token = nextTokenId.getData<uint32_t>()[0];
```

위 코드는 읽은 값을 정수 `token`에 복사합니다. 다음 호출이 출력 텐서를 덮어써도 이 값은 남습니다. 데이터는 읽지 않고 GPU 계산의 완료만 기다릴 때는 `net.sync()`를 사용합니다.

결과를 다음 GPU 계산에 쓰려면 CPU로 내려받을 필요 없이 텐서를 입력으로 넘깁니다. Llama의 `decode()`는 `nextTokenId`에 있는 GPU 데이터를 읽어 다음 토큰을 계산하고 결과를 같은 텐서에 씁니다.

```cpp
net.decode(&nextTokenId);
```

앞에서 CPU로 값을 읽었더라도 GPU 데이터는 남아 있으므로 `setData()`로 다시 넣을 필요가 없습니다. CPU에서 값을 사용할 일이 없다면 `getData()` 호출을 생략하고 바로 `decode()`로 이어갈 수 있습니다.

출력 텐서를 읽거나 다음 입력으로 사용하는 동안에는 그 결과를 만든 모델을 유지합니다. 텐서 핸들의 공유와 결과 보관에 관한 규칙은 [결과 읽기와 수명](tensor.md#5-결과-읽기와-수명)에서 설명합니다.

## 4. 반복 호출에서 달라지는 것

다음 호출도 입력을 받아 GPU에 계산을 맡깁니다. 이때 실행 순서와 업로드한 가중치는 그대로 사용합니다. 입력 형상과 버퍼 등 기록 조건도 같으면 기존 GPU 명령을 다시 제출합니다. 명령을 재사용해도 GPU 계산은 호출할 때마다 수행합니다.

입력과 가중치를 CPU에서 준비한 첫 호출과, 기록 조건이 같은 반복 호출을 비교하면 다음과 같습니다.

| 작업 | 첫 호출 | 반복 호출 |
|---|:---:|:---:|
| 입력 업로드 | O | O* |
| 실행 순서 확정과 가중치 업로드 | O | X |
| GPU 명령 기록 | O | X |
| GPU 명령 제출과 계산 | O | O |

O*는 CPU에서 입력 데이터를 다시 쓴 경우입니다. 앞의 `decode()`처럼 GPU에 있는 결과를 그대로 입력으로 쓰면 입력 업로드도 생략합니다. 이미 GPU에 있는 텐서를 넘기는 경우에는 첫 호출에서도 업로드할 필요가 없습니다.

반복 호출이라고 항상 명령을 재사용하는 것은 아닙니다. 예를 들어 `prefill()`에서 `decode()`로 넘어가면 입력 형상이나 버퍼가 달라져 다시 기록할 수 있습니다. 이후에도 호출마다 새 빈 출력 텐서를 만들면 재기록이 필요하므로, 예제처럼 같은 `nextTokenId`를 계속 넘깁니다. 전체 조건은 [다시 기록하는 조건](neural-net.md#51-다시-기록하는-조건)에 있습니다.

호출 안에서 각 단계가 실행되는 순서와 재사용을 판단하는 구현은 [엔진 내부의 실행 흐름](../07-engine/execution-pipeline.md)에서 설명합니다.
