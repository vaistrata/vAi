# vAi의 구조

이 문서는 vAi의 구성 요소와 모델 실행 방식을 설명합니다. vAi에서 제공하는 모델 중 하나인 Llama 3.2 1B를 예로 들어 노드, 노드그룹, 모델, 텐서의 역할과 관계를 살펴봅니다.

<a id="1-왜-이런-구조인가"></a>

<a id="2-어떻게-동작하는가"></a>

## 1. 어떻게 동작하는가

**vAi는 GPU 명령을 한 번 기록하고, 이후 호출에서는 기록 조건이 같으면 그 기록을 재생합니다.**

[Llama 3.2 1B 모델](../../../models/production/llama3/net.h)은 입력 토큰 ID를 받아 다음 토큰 ID 하나를 돌려줍니다. 다음은 실제 모델의 최상위 연결입니다.

```cpp
input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");
```

```mermaid
%%{init: {"flowchart": {"rankSpacing": 18, "nodeSpacing": 12, "padding": 8, "subGraphTitleMargin": {"top": 4, "bottom": 12}}, "themeVariables": {"fontSize": "14px"}}}%%
flowchart LR
    X["입력 토큰 ID<br/>Tensor"] --> E
    subgraph M["Llama 모델: NeuralNet"]
        E["embedding<br/>Node"] --> D["decoder<br/>NodeGroup"]
        D --> L["lmHead<br/>Node"]
        L --> S["topkSampling<br/>Node"]
    end
    S --> Y["다음 토큰 ID<br/>Tensor"]
```

`Node`는 연산 단위이고, `NodeGroup`은 연결된 노드들을 하나처럼 다루는 묶음입니다. 그림의 `decoder` 그룹 안에는 Transformer 블록들이 들어 있습니다. `NeuralNet`으로 만든 모델은 외부 입출력을 정하고 이 그래프의 실행을 관리합니다. `Tensor`는 입력, 가중치, 중간 결과와 출력을 담는 핸들입니다. 문자열과 토큰 ID의 변환은 모델 밖에서 수행합니다.

이 그래프의 명령을 재사용하기 위해 다음을 지킵니다.

1. **그래프는 첫 호출 전에 확정합니다.** 첫 호출에서 실행 순서를 정합니다. 그 뒤에 바꾼 연결은 반영되지 않으므로, 노드 생성과 연결은 첫 호출 전에 끝냅니다.
2. **연산은 준비와 기록을 나눕니다.** 명령을 기록할 때 각 노드가 입력을 보고 출력 형상 등을 준비한 뒤 GPU 명령을 적습니다. 기록 조건이 같은 반복 호출은 적어 둔 명령을 다시 제출합니다. 입력 형상, 넘긴 입력의 조합, Gate 선택처럼 기록 조건이 바뀌면 다시 준비하고 기록합니다.
3. **데이터는 저장소를 공유하는 핸들로 다룹니다.** 같은 입력 `Tensor`에 새 값을 넣으면 같은 GPU 버퍼로 업로드할 수 있습니다. 이때 버퍼를 가리키는 명령 기록은 재사용할 수 있습니다.

첫 호출과 반복 호출에서 수행하는 작업은 [모델 실행 과정](execution-pipeline.md#4-반복-호출에서-달라지는-것)에서 비교합니다.

<a id="3-문서"></a>
<a id="3-구성-요소별-문서"></a>

## 2. 구성 요소별 문서

| 알고 싶은 것 | 문서 |
|---|---|
| 연산은 어떤 슬롯으로 텐서를 받고, 연결과 값 대입은 어떻게 다른가 | [노드(Node)](node.md) |
| 그룹의 공개 슬롯은 내부의 무엇을 가리키고, 그룹은 어떻게 중첩되는가 | [노드그룹(NodeGroup)](node-group.md) |
| 모델을 어떻게 호출하고, 언제 그래프를 확정하거나 명령을 다시 기록하는가 | [신경망(NeuralNet)](neural-net.md) |
| 데이터는 언제 공유하거나 복사하며, 언제 업로드하고 결과를 읽는가 | [텐서(Tensor)](tensor.md) |

Llama의 설정과 실행은 [Llama 3](../04-models/llama3.md), 직접 정의하는 방법은 [직접 만들기](../05-build/README.md)에서 다룹니다. GPU 명령에 쓰는 객체는 [Vulkan 기본 개념](../09-vulkan-objects.md), 노드별 GPU 시간 측정은 [프로파일링](profiling.md)에 있습니다.
