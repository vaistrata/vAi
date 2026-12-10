# 노드그룹(NodeGroup)

노드그룹(node group)은 연결된 노드들을 하나처럼 다루는 서브그래프입니다. [vAi의 구조](README.md#1-어떻게-동작하는가)의 Llama 모델에서 `decoder`는 여러 Transformer 블록을 묶은 그룹입니다.

그룹은 내부 노드의 슬롯에 외부 이름을 붙여 공개합니다. 모델은 이 슬롯으로 그룹을 연결합니다. 실제 준비와 명령 기록은 내부 `Node`가 맡으며, `NodeGroup`에는 별도의 `prepare()`나 `run()`이 없습니다. 기본 제공 그룹은 [`vai/groups`](../../../vai/groups/)에 있습니다.

## 1. 공개 슬롯과 내부 노드

Llama의 각 Transformer 블록에는 `ffn`이라는 [GatedFeedForward](../../../vai/groups/gated-feed-forward.h) 그룹이 있습니다. 이 그룹의 슬롯은 다음 내부 슬롯을 가리킵니다.

| 그룹의 슬롯 | 내부 슬롯 | 역할 |
|---|---|---|
| `in0` | `gateValue.in0` | FFN에 넣을 값 |
| `out0` | `out.out0` | FFN의 결과 |
| `residual` | `out.residual` | 결과에 더할 값. `acceptResidual`일 때 공개 |

밖에서 `ffn`의 `in0`에 연결하면 실제로는 `gateValue` 노드의 `in0`에 연결됩니다. 그룹 슬롯에 별도의 텐서 저장소가 생기는 것은 아닙니다.

Llama의 기본 설정은 GLU 계산을 첫 `Linear`에 합치므로 FFN의 주 경로는 다음과 같습니다.

```cpp
gateValue - out;
```

`fuseGlu = false`인 설정에서는 중간에 `gatedMul` 노드를 연결합니다.

```cpp
gateValue - gatedMul - out;
```

멤버로 선언된 노드가 모두 그래프에 연결되는 것은 아닙니다. 설정이 달라도 공개 슬롯은 같은 내부 입출력을 가리킵니다. 슬롯을 공개하는 `defineSlot()` 작성법은 [커스텀 그룹 작성](../05-build/groups.md#3-내부-연결과-공개-슬롯-완성하기)에 있습니다.

<a id="1-연결"></a>

## 2. 노드와 그룹 연결

모델에서 그룹과 노드는 같은 연결식에 들어갑니다. 다음은 [Llama 모델](../../../models/production/llama3/net.h)의 일부입니다.

```cpp
embedding - decoder - lmHead;   // 노드 - 그룹 - 노드
```

그룹끼리도 연결할 수 있습니다. `Transformer`는 블록들을 순서대로 잇습니다.

```cpp
for (size_t i = 1; i < blocks.size(); ++i)
    blocks[i - 1] - blocks[i];
```

그룹에서 지정할 수 있는 슬롯은 공개된 이름뿐입니다. `-`와 `/`, 기본 슬롯을 고르는 규칙은 [노드: 슬롯 연결](node.md#2-노드의-슬롯-연결)을 따릅니다.

## 3. 그룹 중첩과 입력 분기

<a id="2-중첩"></a>

### 3.1 중첩된 그룹 읽기

Llama의 `decoder`를 펼치면 다음 관계가 보입니다. 아래는 포함 관계이며 실행 순서나 모든 노드를 나열한 것은 아닙니다.

```text
Llama 모델 (NeuralNet)
└─ decoder: Transformer (NodeGroup)
   ├─ blocks: TransformerBlock들의 묶음
   │  ├─ norm1, norm2: RmsNorm (Node)
   │  ├─ mhAttn: MultiHeadAttention (NodeGroup)
   │  │  └─ 투영, 캐시, Attention 등의 Node
   │  └─ ffn: GatedFeedForward (NodeGroup)
   │     └─ gateValue, out 등의 Node
   └─ finalNorm: RmsNorm (Node)
```

그룹을 중첩해도 바깥 연결식은 공개 슬롯을 사용합니다. `TransformerBlock`의 출력은 내부 `ffn`의 출력으로 이어지고, 그 출력은 다시 `out` 노드의 출력 슬롯을 가리킵니다.

<a id="3-identity"></a>

### 3.2 입력 분기

Transformer 블록은 같은 입력을 주 연산 경로와 잔차 경로로 보냅니다. 다음은 [TransformerBlock](../../../vai/groups/transformer.h)의 연결 발췌입니다.

```cpp
input - norm1 -    mhAttn - lastRow - gate/"then" - norm2 -    ffn;
input - "residual"/mhAttn - lastRow - gate/"then" - "residual"/ffn;
```

여기서 `input`은 데이터를 그대로 내보내는 `Identity` 노드입니다. 첫 줄은 정규화와 어텐션, FFN의 주 경로이고, 둘째 줄은 잔차 입력으로 보내는 경로입니다. Llama는 각 그룹의 마지막 투영 노드에서 잔차를 더합니다.

`lastRow`와 `gate`는 설정에 따라 존재하는 선택적 노드입니다. 비어 있는 `optional`은 연결식에서 건너뜁니다. Llama의 마지막 블록은 마지막 행을 고르는 `lastRow`를 사용하며, 청크 단위 prefill을 켜면 `gate`도 사용합니다. 모델별 설정과 경로는 [Llama 3](../04-models/llama3.md#nodegroup), Gate의 실행 동작은 [신경망](neural-net.md#42-gate)에 있습니다.

<a id="4-컨테이너-사용-시-주의할-점"></a>

## 4. 컨테이너에서 노드와 그룹의 주소 유지

연결은 노드와 슬롯의 주소를 가리키므로, 연결에 쓰는 객체는 생성된 자리에 유지해야 합니다. `Node`와 `NodeGroup`을 컨테이너에 담을 때도 같습니다.

다음은 블록별 설정을 생략한 `Transformer`의 생성 방식입니다.

```cpp
blocks.reserve(config.base.nBlocks);
for (uint32_t i = 0; i < config.base.nBlocks; ++i)
{
    // blockCfg에 블록별 설정을 준비한다
    blocks.emplace_back(blockCfg);
}

for (size_t i = 1; i < blocks.size(); ++i)
    blocks[i - 1] - blocks[i];
```

`std::vector`의 재할당은 기존 원소를 옮깁니다. `push_back(Block(...))`처럼 임시 객체를 넣는 것도 복사나 이동을 일으킵니다. 슬롯이 원래 객체를 가리킨 채 남으면 연결이 무효가 되어 실행 시 잘못된 객체에 접근할 수 있습니다.

| 방법 | 주소를 유지하는 방식 |
|---|---|
| `reserve`와 `emplace_back` | 필요한 자리를 먼저 확보하고 원소를 그 안에 직접 만듭니다. 이후 재할당이 생기지 않도록 합니다. |
| `std::unique_ptr` | 노드는 별도 메모리에 두고 컨테이너에는 포인터를 보관합니다. 포인터가 옮겨져도 노드는 움직이지 않습니다. |

```cpp
std::vector<std::unique_ptr<Block>> blocks;
blocks.push_back(std::make_unique<Block>(blockCfg));
```

vAi의 기본 제공 `Transformer`는 첫 번째 방식을 사용합니다. 다른 컨테이너에서도 원소를 옮기거나 지우는 연산은 연결된 객체의 수명과 주소를 고려해야 합니다.

그룹 정의와 구성 절차는 [커스텀 그룹 작성](../05-build/groups.md), 슬롯 연결의 구현은 [엔진 내부](../07-engine/graph.md)에 있습니다.
