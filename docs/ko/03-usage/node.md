# 노드(Node)

노드(node)는 연산 하나를 나타내며, 이름 있는 슬롯(slot)으로 텐서를 받고 내보냅니다. 모델의 명령을 준비하고 기록하는 단위가 `Node`입니다.

[Llama 모델](../../../models/production/llama3/net.h)의 끝부분은 `decoder - lmHead - topkSampling`입니다. `lmHead`는 Transformer의 결과를 어휘별 점수로 바꾸는 `Linear` 노드이고, `topkSampling`은 그 점수에서 다음 토큰을 고르는 노드입니다.

다음은 모델 안에서 쓰는 `Linear` 설정과 연결의 발췌입니다. `modelCfg`는 Llama의 모델 설정입니다.

```cpp
vai::node::Linear lmHead({
    .inDim = modelCfg.trf.embedDim,
    .outDim = modelCfg.vocabSize,
});

lmHead - topkSampling;
```

한 노드가 여러 GPU 커널을 기록할 수도 있습니다. `Identity`, `Flatten`처럼 데이터 저장소를 공유하고 계산 명령을 기록하지 않는 노드도 있습니다.

<a id="1-슬롯"></a>

## 1. 슬롯과 텐서

슬롯은 노드가 텐서를 보관하고 다른 노드와 주고받는 자리입니다. 슬롯에는 종류가 없고, 연결과 값을 준비하는 주체에 따라 역할이 나뉩니다.

| 역할 | 값을 준비하는 주체 | 용도 |
|---|---|---|
| 입력 | 앞 노드 또는 모델 입력 | 연산에 넣을 값 |
| 출력 | 노드 | 연산 결과 |
| 가중치와 상태 | 사용자 또는 노드 | 가중치와 실행 사이에 유지할 상태 |
| 작업 공간 | 노드 | 연산 내부의 작업 공간 |
| 가중치 또는 입력 | 사용자 또는 앞 노드 | 가중치로 채우거나 연결로 받는 파라미터 |

### 1.1 입력

앞 노드의 출력을 연결해 받습니다. 그래프의 시작점에서는 모델 입력으로 넘긴 텐서를 받습니다. Llama의 `lmHead`는 `decoder`의 출력을 `in0`으로 받습니다.

### 1.2 출력

노드가 `prepare()`에서 결과의 형상(shape)과 dtype을 정하고 텐서를 준비합니다. `run()`은 그 버퍼를 채울 GPU 명령을 기록합니다. `lmHead`의 `out0`은 어휘별 점수이며, 다음 노드인 `topkSampling`의 `in0`으로 이어집니다.

### 1.3 가중치와 상태

가중치처럼 고정된 값이나 KV 캐시처럼 실행 중 바뀌는 상태를 보관합니다.

- 사용자는 `Linear`의 `weight`처럼 연산에 필요한 가중치를 준비합니다. 필요한 가중치가 없으면 노드가 형상을 검증할 때 실패합니다.
- 노드는 자체 상태를 준비합니다. `CacheManager`의 `K_cache`, `V_cache`와 `Rope`의 `freqs`가 그 예입니다. KV 캐시는 이전 토큰의 키와 값을 보관하는 상태이며, `CacheManager`는 `kvCacheSize`가 0보다 크면 생성 시 캐시 텐서를 만듭니다.

밖에서 넣은 값은 기록 뒤에도 남습니다. 기록이 채운 값(출력, 작업 공간, 앞 노드에서 받은 입력)은 기록 뒤 비워지므로, 추론 결과는 [모델 출력](neural-net.md#1-모델-입력과-출력)으로 받습니다. 연결된 슬롯에는 텐서를 미리 넣을 수 없습니다.

### 1.4 작업 공간

`Linear`의 `partial`처럼 연산 내부에서 사용하는 작업 공간입니다. 필요한 실행 경로에서만 할당할 수 있으며 그래프 연결에는 쓰지 않습니다.

### 1.5 가중치 또는 입력

가중치 로더가 채우거나 앞 노드의 출력을 연결해 받는 파라미터입니다. 연결하지 않으면 로더가 채운 값을, 연결하면 앞 노드의 값을 씁니다. `Linear`의 `bias`와 정규화 노드의 `scale`, `shift`가 그렇습니다. 로더가 채우지 않고 연결도 하지 않으면 적용하지 않습니다.

<a id="21-슬롯-이름"></a>

### 1.6 슬롯 이름과 설정

슬롯 이름은 노드가 생성될 때 정해집니다. 없는 이름으로 접근하면 예외가 발생합니다.

```cpp
lmHead.slot("weight");   // Linear에 있는 슬롯
lmHead.slot("scale");    // Linear에 없는 슬롯: 예외
```

노드 설정에 따라 슬롯이 달라지기도 합니다. `CacheManager`의 `K_cache`, `V_cache`는 `kvCacheSize`가 0보다 클 때만 생깁니다. `Linear`의 `bias`, `scale`, `shift` 슬롯은 항상 있고, 각각 값이 있거나 연결했을 때만 적용됩니다. Llama의 `lmHead`는 편향을 사용하지 않습니다.

기본 제공 노드의 슬롯 구성은 [제공 노드들](../06-nodes.md)의 슬롯 표에 있습니다.

<a id="3-연결"></a>

## 2. 노드의 슬롯 연결

연결 연산자 `-`는 왼쪽 노드의 출력 슬롯을 오른쪽 노드의 입력 슬롯에 잇습니다. 연결된 슬롯들은 텐서 하나를 공유합니다.

```cpp
lmHead/"out0" - "in0"/topkSampling;
```

<a id="31-슬롯-지정"></a>

### 2.1 슬롯 지정

슬롯 지정 연산자 `/`를 노드 왼쪽에 붙이면 입력, 오른쪽에 붙이면 출력 슬롯을 고릅니다. 생략하면 각각 `in0`, `out0`을 씁니다.

| 표기 | 입력 슬롯 | 출력 슬롯 |
|---|---|---|
| `node` | `in0` | `out0` |
| `"X"/node` | `X` | `out0` |
| `node/"Y"` | `in0` | `Y` |
| `"X"/node/"Y"` | `X` | `Y` |

그래서 위 연결은 `lmHead - topkSampling`으로 줄일 수 있습니다. 엔진은 슬롯의 역할을 검사하지 않으므로, 입력 쪽에는 입력 슬롯을, 출력 쪽에는 출력 슬롯을 지정해야 합니다.

<a id="32-슬롯이-여러-개인-경우"></a>

### 2.2 다중 입력과 출력 분기

`Attention`은 `Q`, `K`, `V` 입력을 받으므로 각각의 슬롯을 지정합니다. 다음 그림은 슬롯 연결만 보이도록 중간 변환과 캐시를 생략했습니다.

![Linear 노드 셋의 출력이 Attention의 Q, K, V 슬롯으로 이어진 그래프](../../assets/node-slots.svg)

실제 Llama의 어텐션에서는 변환과 캐시를 거친 값이 각 슬롯으로 들어갑니다. 다음은 [MultiHeadAttention](../../../vai/groups/multi-head-attention.h)의 연결 끝부분입니다.

```cpp
splitQ - "Q"/attn;
cacheMgr/"outK" - "K"/attn;
cacheMgr/"outV" - "V"/attn;
```

한 출력은 여러 입력에 연결할 수 있습니다. 예를 들어 같은 값을 연산 경로와 잔차 연결(residual connection)에 보낼 수 있습니다. 다음은 별도 `Add` 노드로 합치는 예제입니다.

```cpp
input - norm1 - mhAttn - "in0"/add1;
input                  - "in1"/add1;
```

`Add`의 서로 다른 입력에 연결하므로 `in0`, `in1`을 구분합니다. Llama 구현은 별도 `Add` 대신 투영 노드의 `shift` 슬롯을 사용합니다.

### 2.3 Gate 경로 합류

한 입력 슬롯에는 출력 슬롯을 하나만 연결할 수 있습니다. 둘 이상 연결하면 예외가 발생합니다. Gate에서 갈라진 두 경로는 `allowPartialInputs`를 켠 `Concat`으로 합칩니다.

```cpp
gate/"then" - relu        - "in0"/merge;   // merge: Concat, allowPartialInputs = true
gate/"else" - passthrough - "in1"/merge;
```

선택된 경로만 명령에 기록되고, 그 경로의 값이 `merge`의 출력이 됩니다.

<a id="2-슬롯-다루기"></a>

<a id="22-값-읽기와-슬롯-접근"></a>

## 3. 슬롯 값 읽고 쓰기

`[]`는 슬롯에 든 텐서를, `slot()`은 연결에 쓰는 슬롯을 돌려줍니다.

```cpp
net.lmHead["weight"];       // Tensor&
net.lmHead.slot("out0");    // NodeSlot&
```

다음은 [Llama 가중치 로더](../../../models/production/llama3/meta-weights.h)의 대입입니다. `net`은 Llama 모델이며, 로더가 임베딩 가중치를 읽은 뒤 수행합니다.

```cpp
net.lmHead["weight"] = net.embedding["weight"];
```

이 대입은 그래프 연결을 만들지 않습니다. 두 슬롯의 텐서가 같은 가중치 저장소를 가리키게 합니다.

<a id="4-노드의-라이프사이클"></a>

## 4. 실행 시 준비와 기록

모델은 명령을 기록할 때 실행할 각 노드의 `prepare()`와 `run()`을 호출합니다.

| 함수 | 하는 일 |
|---|---|
| `Node::prepare()` | 형상과 dtype을 검증하고 출력 텐서, 작업 공간과 파이프라인을 준비합니다. |
| `Node::run(cmdBuff)` | GPU 명령을 커맨드 버퍼(command buffer)에 기록합니다. |

GPU 계산은 이 기록을 큐에 제출한 뒤 일어납니다. 기록 조건이 같은 반복 호출에서는 두 함수를 다시 부르지 않고 기존 기록을 제출합니다.

입력 형상 등이 바뀌어 다시 기록할 때는 노드도 다시 준비합니다. 형상에 따라 커널이 달라지는 노드는 이때 파이프라인을 다시 고릅니다.
