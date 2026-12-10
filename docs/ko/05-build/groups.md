# 커스텀 그룹 작성

그룹은 기존 노드와 연결을 재사용할 부품으로 묶습니다. 이 문서는 Llama의 `GatedFeedForward`를 따라 설정, 멤버, 내부 연결과 공개 슬롯을 작성한 뒤 부모 그래프에 연결합니다. 그룹의 동작과 슬롯의 의미는 [노드그룹](../03-usage/node-group.md)에 있습니다.

기존 노드로 표현할 수 없는 GPU 계산은 [노드와 커널](nodes.md)을 먼저 작성합니다. 공식 저장소에 제출할 때의 파일 배치와 규칙은 [그룹 기여 규칙](../contributing/groups.md)에 있습니다.

<a id="1-그룹으로-묶을-범위와-입출력-정하기"></a>

## 1. 묶을 연산과 공개 입출력 정하기

[Llama 모델](../../../models/production/llama3/net.h)의 `decoder`에는 Transformer 블록들이 있고, 각 블록의 `ffn`이 [GatedFeedForward](../../../vai/groups/gated-feed-forward.h)입니다. 정규화된 입력으로 SwiGLU 계산을 수행하고 잔차 입력을 더합니다.

이 문서의 기본 경로는 Llama가 사용하는 `fuseGlu = true`, `acceptResidual = true`입니다. 그룹 자체의 기본 설정값과 모델이 넘기는 설정값을 구분합니다.

| 공개 슬롯 | 값과 형상 | 내부 슬롯 |
|---|---|---|
| `in0` | FFN 입력 `[..., inDim]` | `gateValue.in0` |
| `residual` | 더할 값. 기본 예제는 출력과 같은 `[..., outDim]` | `out.residual` |
| `out0` | FFN 결과와 잔차를 더한 값 `[..., outDim]` | `out.out0` |

`...`는 유지할 앞쪽 축입니다. Llama는 `inDim`과 `outDim`에 임베딩 크기를 사용합니다. 잔차 입력의 dtype은 출력과 같아야 하며, 더 일반적인 형상 조건은 [Linear](../../../vai/nodes/linear.h)의 검증을 따릅니다. 그룹의 출력 dtype은 내부 노드의 출력 설정을 따릅니다.

<a id="2-설정과-구성-차이-구분하기"></a>

<a id="21-생성자의-설정값"></a>

<a id="3-구성요소를-멤버로-생성하기"></a>

<a id="31-노드-멤버-생성과-설정-전달"></a>

## 2. 설정과 노드 멤버 작성하기

그룹은 `vai::NodeGroup`을 상속하고 노드나 하위 그룹을 멤버로 둡니다. 생성자에서 `Config`를 받아 각 멤버에 필요한 값을 전달합니다.

| 설정 | 전달할 곳 |
|---|---|
| `inDim`, `hiddenDim`, `outDim` | 입력 투영과 출력 투영의 차원 |
| `actType` | SwiGLU 등에 쓸 활성화 함수 |
| `fuseGlu` | 게이트 계산을 입력 투영에 포함할지 선택 |
| `acceptResidual` | 출력 투영의 잔차 입력 사용 여부 |

`gateValue`는 게이트와 값의 가중치를 함께 받습니다. 설정의 `outDim`은 `2 * hiddenDim`이며, GLU를 융합한 경로의 출력은 `hiddenDim` 크기입니다. 뒤의 `out`은 이 크기를 입력으로 받습니다.

여러 멤버가 사용하는 파생값은 그 멤버보다 먼저 선언하고 초기화합니다. C++ 멤버는 초기화 목록이 아니라 멤버 선언 순서로 초기화됩니다. 연결할 노드와 그룹은 사용할 위치에 직접 생성하고 주소를 유지합니다([주소 유지](../03-usage/node-group.md#4-컨테이너에서-노드와-그룹의-주소-유지)).

<a id="4-내부-경로-연결하기"></a>

<a id="41-기본-입출력-연결"></a>

<a id="44-형상과-dtype-조건-계산-순서"></a>

<a id="5-외부에서-사용할-슬롯-공개하기"></a>

<a id="51-내부-슬롯-공개"></a>

## 3. 내부 연결과 공개 슬롯 완성하기

다음은 `GatedFeedForward`의 클래스 본문입니다. 필요한 헤더는 `vai/nodes/linear.h`와 `vai/nodes/gated-mul.h`이며, 코드는 `vai::group` 네임스페이스 안에 있습니다.

```cpp
struct GatedFeedForward : public vai::NodeGroup
{
    vai::node::Linear gateValue;
    vai::node::GatedMul gatedMul;
    vai::node::Linear out;

    struct Config {
        uint32_t inDim;
        uint32_t hiddenDim;
        uint32_t outDim;
        vai::ActType actType = vai::ActType::Silu;
        bool acceptResidual = false;
        bool fuseGlu = false;
    };

    GatedFeedForward(Config config)
    : gateValue(
          { .inDim = config.inDim,
            .outDim = 2 * config.hiddenDim,
            .actType = config.fuseGlu ? config.actType : vai::ActType::None,
            .glu = config.fuseGlu })
    , gatedMul({ config.actType })
    , out({ .inDim = config.hiddenDim, .outDim = config.outDim, .acceptResidual = config.acceptResidual })
    {
        if (config.fuseGlu)
            gateValue - out;
        else
            gateValue - gatedMul - out;

        defineSlot("in0", gateValue.slot("in0"));
        if (config.acceptResidual)
            defineSlot("residual", out.slot("residual"));
        defineSlot("out0", out.slot("out0"));
    }
};
```

기본 경로에서는 `gateValue - out`이 연결됩니다. `gatedMul` 객체도 생성되지만 이 경로에는 연결되지 않습니다. 융합을 끄면 `gateValue - gatedMul - out`으로 연결됩니다.

`defineSlot()`은 외부 이름과 그 이름이 가리킬 내부 슬롯을 받습니다. 하나의 외부 이름에는 하나의 내부 슬롯을 등록합니다. 같은 이름을 다시 등록해도 연결 대상이 늘어나지 않습니다. 입력을 여러 노드에 보내려면 내부에서 출력을 분기합니다.

연결 문법은 [노드의 슬롯 연결](../03-usage/node.md#2-노드의-슬롯-연결)과 같습니다. 연결 연산자는 형상이나 dtype을 변환하지 않습니다. 필요한 변환은 노드로 넣고, 활성화와 잔차 합산의 순서를 유지합니다. 예를 들어 `f(x) + r`과 `f(x + r)`은 다른 계산입니다.

<a id="52-조건부-입력의-공개와-연결"></a>

## 4. 부모 모델이나 그룹에 연결하기

부모는 그룹의 설정과 입력 경로를 정합니다. 다음은 [TransformerBlock](../../../vai/groups/transformer.h)에서 `ffn`으로 들어가는 연결의 발췌입니다. `norm2`와 `gate`는 부모가 생성한 멤버입니다.

```cpp
norm2 - ffn;
gate/"then" - "residual"/ffn;
defineSlot("out0", ffn.slot("out0"));
```

정규화된 값은 `in0`, 잔차 경로의 값은 `residual`에 들어갑니다. 부모 그룹의 출력은 `ffn.out0`을 가리킵니다. 기본 예제처럼 `acceptResidual = true`이면 잔차 입력도 반드시 연결합니다.

실행 전에는 내부 노드의 가중치를 채웁니다. Llama 로더는 `gateValue["weight"]`에 게이트와 값의 가중치를 순서대로 합쳐 넣고, `out["weight"]`에는 출력 투영 가중치를 넣습니다. [모델의 가중치 로더](models.md#3-가중치-로더-작성하기)가 이 대응을 담당합니다.

여기까지 작성하면 부모 그래프에서 사용할 그룹이 완성됩니다. 그룹에 별도 `prepare()`나 `run()`을 작성하지 않으며 실행은 내부 노드가 맡습니다.

<a id="6-작성-참고"></a>

## 5. 중첩과 반복, 조건부 구성으로 확장하기

<a id="53-하위-그룹의-슬롯-공개"></a>

### 5.1 하위 그룹 중첩

부모는 하위 그룹에 전달할 설정을 정하고, 하위 그룹은 내부 노드의 생성과 연결을 담당합니다. 하위 그룹도 노드처럼 멤버로 만들고 연결합니다. 공개할 슬롯은 `defineSlot("out0", ffn.slot("out0"))`처럼 가져옵니다. 서로 바꿔 쓸 그룹들은 슬롯의 이름과 역할, 형상과 dtype 조건이 호환되어야 합니다.

<a id="34-반복-그룹-생성과-주소-유지"></a>

<a id="42-반복-그룹의-순차-연결"></a>

### 5.2 반복 그룹 생성과 연결

반복되는 블록은 벡터에 담을 수 있습니다. `Transformer`는 `std::vector<Block> blocks`를 멤버로 가집니다. 여기서 `Block`은 선택한 `TransformerBlock` 타입의 별칭입니다. 다음은 `Transformer` 생성자에서 블록 생성 코드입니다. 블록별 설정을 적용하는 부분은 생략했습니다.

```cpp
const uint32_t L = config.base.nBlocks;
VAI_ASSERT(L >= 1);

blocks.reserve(L);
for (uint32_t i = 0; i < L; ++i)
{
    const bool last = i == L - 1;
    blocks.emplace_back(typename Block::Config{
        .base = config.base,
        // ...
        .sliceLastRow = config.sliceLastRow && last,
    });
}
```

연결한 그룹의 주소는 유지해야 합니다. 조건은 [컨테이너 사용 시 주의할 점](../03-usage/node-group.md#4-컨테이너에서-노드와-그룹의-주소-유지)에 있습니다.

반복 수와 자식별 설정은 부모 그룹이 정합니다. 예를 들어 마지막 블록에만 적용할 옵션은 부모가 해당 블록을 생성하기 전에 설정하면 됩니다.

모든 블록을 만든 뒤 순서대로 연결합니다.

```cpp
for (size_t i = 1; i < blocks.size(); ++i)
    blocks[i - 1] - blocks[i];
```

각 블록에는 새 `Block::Config`를 만들어 넘깁니다. 마지막 블록에만 적용할 `sliceLastRow`처럼 자식마다 다른 설정은 생성 전에 정하고, 이전 블록의 변경값이 다음 블록에 남지 않도록 합니다.

<a id="33-optional-멤버의-조건부-생성"></a>

### 5.3 조건부 멤버와 슬롯

설정에 따라 추가하거나 생략할 `Node`와 하위 그룹은 `std::optional` 멤버로 둘 수 있습니다.  그룹 생성자에서 설정을 확인하고, 필요한 경우에만 해당 멤버를 생성합니다. 다음은 [`MultiHeadAttention`](../../../vai/groups/multi-head-attention.h)에서 필요한 경우에만 `Node`를 생성하는 코드입니다. 멤버 선언과 생성자 실제 본문에서 발췌했습니다.

```cpp
std::optional<vai::node::RmsNorm> normQ, normK;

// ... 생성자 본문
if (config.qkNormEps > 0.0f)
{
    normQ.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
    normK.emplace(vai::node::RmsNorm::Config{.eps = config.qkNormEps});
}
```

`emplace()`는 전달받은 설정으로 `optional` 안에 `Node`를 직접 생성합니다. 조건을 만족하지 않으면 `optional`은 `Node`가 없는 빈 상태로 남습니다. 그래프를 연결할 때 엔진의 `-` 문법은 중간에 있는 빈 `optional`을 건너뛰고 앞뒤 `Node`나 그룹을 직접 연결합니다.

슬롯은 자신이 속한 `Node`를 참조하고, 연결된 슬롯의 주소를 보관합니다. 따라서 `Node`와 그룹은 보관할 위치에 직접 생성하고, 사용하는 동안 이동하거나 복사하지 않습니다. 연결한 `optional`도 사용하는 동안 비우거나 안의 `Node`를 다시 생성하지 않습니다.

생성과 연결은 같은 설정을 기준으로 작성합니다. 다음은 같은 어텐션 그룹의 연결 발췌입니다.

```cpp
splitQ - normQ - perQ;
```

`normQ`가 있으면 그 노드를 거치고, 비어 있으면 앞뒤 슬롯을 직접 잇습니다. 이 경로는 그룹 생성 시 정해집니다.

공개 슬롯도 내부 노드에 슬롯이 있는 조건에서만 등록합니다. `GatedFeedForward`의 `residual`은 `acceptResidual`이 켜졌을 때만 공개합니다. 외부 연결도 이 조건을 따라야 합니다. GLU 융합 여부는 객체의 존재가 아니라 연결 경로를 바꾸는 설정입니다.

<a id="43-출력-분기와-optional-연결"></a>

### 5.4 입력 분기

다음은 `MultiHeadAttention`에서 `Identity` 멤버인 `input`의 출력을 세 투영에 보내는 연결입니다.

```cpp
input - projQ;
input - projK;
input - projV;
```

공개 입력은 `input.in0`을 가리키고, 내부에서는 `input.out0`을 여러 경로로 보냅니다. 이후 경로에 선택적 정규화가 있으면 같은 연결식에 `optional` 멤버를 넣습니다.

<a id="22-노드와-하위-그룹의-타입-선택"></a>

<a id="23-연결-구조별-그룹-특수화"></a>

<a id="32-타입별-하위-그룹-생성"></a>

### 5.5 타입별 구현과 설정

같은 연결 구조에서 `Node`나 하위 그룹의 타입만 바꿀 수 있습니다. [`TransformerBlock`](../../../vai/groups/transformer.h)의 `Classic`과 `Default`는 연결 구조를 공유하지만, 정규화 `Node`와 `FeedForward` 그룹의 타입이 다릅니다.

다음은 `vai::group` 네임스페이스에 있는 타입 선택 코드입니다.

```cpp
template<TransformerType layout> struct BranchFfn;
template<> struct BranchFfn<TransformerType::Classic> { using Type = FeedForward; };
template<> struct BranchFfn<TransformerType::Default> { using Type = GatedFeedForward; };
```

`Classic`의 `Type`은 `FeedForward`이고, `Default`의 `Type`은 `GatedFeedForward`입니다.
정규화 `Node`를 고르는 `BranchNorm`도 같은 방식으로 `Classic`에는 `LayerNorm`, `Default`에는 `RmsNorm`을 지정합니다. `TransformerBlock`는 선택된 타입으로 멤버를 선언하므로, 구성마다 생성자와 연결 코드를 따로 작성할 필요가 없습니다.

모델이나 부모 그룹에서는 다음과 같이 사용할 블록 구성을 지정합니다.

```cpp
using ClassicBlock = vai::group::TransformerBlock<
    vai::TransformerType::Classic, vai::QkvLayout::Separate>;
```

`Node`나 하위 그룹의 타입은 템플릿 인자로 선택할 수 있습니다. 이렇게 선택한 타입은 컴파일할 때 정해집니다. 차원이나 반복 횟수처럼 값만 달라지는 설정은 그룹을 생성할 때 `Config`로 전달합니다.

선택한 타입으로 멤버를 선언하고 그 타입에 맞는 설정을 전달합니다.

```cpp
typename BranchFfn<layout>::Type ffn;

static auto ffnConfig(const TransformerConfig& base)
{
    if constexpr (layout == TransformerType::Classic)
        return FeedForward::Config{/* ... */};
    else
        return GatedFeedForward::Config{/* ... */};
}
```

이는 설정 필드를 생략한 발췌입니다. 생성자의 `ffn(ffnConfig(config.base))`에서 사용합니다. 설정을 만드는 함수는 값만 정하고, 생성과 연결은 그룹 생성자에 둡니다. `BranchFfn`과 `BranchNorm`에 정의가 없는 선택값은 컴파일되지 않습니다.

필요한 `Node`의 수나 연결 경로가 다르면 그룹 템플릿을 특수화할 수 있습니다. 각 특수화에 멤버, 생성자, 연결 코드를 따로 작성합니다.

다음은 [`MultiHeadAttention`](../../../vai/groups/multi-head-attention.h)의 두 특수화에서 일부 멤버만 발췌한 코드입니다.

```cpp
template<QkvLayout layout> struct MultiHeadAttention;

template<>
struct MultiHeadAttention<QkvLayout::Separate> : public vai::NodeGroup
{
    using Config = MultiHeadAttentionConfig;

    vai::node::Linear projQ, projK, projV;
    // ... 나머지 멤버와 생성자, 연결
};

template<>
struct MultiHeadAttention<QkvLayout::Fused> : public vai::NodeGroup
{
    using Config = MultiHeadAttentionConfig;

    vai::node::Linear projQKV;
    // ... 나머지 멤버와 생성자, 연결
};
```

모델이나 부모 그룹은 템플릿 인자로 사용할 구현을 선택합니다. 선택한 구현의 생성자가 해당 구성의 `Node`를 만들고 연결합니다.

여러 구현이 같은 의미의 설정을 받으면 설정 구조체를 그룹 밖에 정의하고 함께 사용합니다. 예제의 두 특수화는 `using Config = MultiHeadAttentionConfig;`로 같은 설정 타입을 사용합니다. 따라서 내부 구현이 달라도 모델이나 부모 그룹은 같은 설정 타입으로 생성자에 값을 전달할 수 있습니다. 다른 구현과 공유하지 않는 설정은 `FeedForward::Config`처럼 그룹 안에 둘 수 있습니다.

템플릿 특수화는 구현을 나누는 방법이며 엔진이 요구하는 형식은 아닙니다. 차원과 반복 횟수처럼 값만 달라지면 `Config`로 받습니다.

### 5.6 외부 상태 전달

외부 버퍼나 상태가 필요한 노드를 포함하면 그룹에 전달 메서드를 둡니다. 부모는 [모델의 상태 관리](models.md#5-반복-호출과-실행-상태-관리하기)에 맞춰 이 메서드를 호출합니다. GPU가 읽는 상태를 CPU에서 바꿀 때는 이전 실행의 완료를 기다립니다.

## 6. 구성별 입출력과 계산 검증하기

그룹을 작은 검증용 모델에 넣고, 같은 입력과 가중치로 기준 계산과 비교합니다. 가중치 로딩과 모델 호출은 [모델 작성](models.md)의 방법을 사용합니다.

- 공개한 이름이 의도한 내부 슬롯을 가리키는지 확인합니다. `residual`처럼 조건부 슬롯은 설정별로 확인합니다.
- 지원하는 형상과 dtype을 사용하고, 연결된 두 연산의 조건이 맞는지 확인합니다.
- GatedFeedForward는 잔차 합산과 활성화 순서, 게이트와 값의 가중치 순서를 확인합니다. 융합 전후 결과를 dtype에 맞는 허용 오차로 비교합니다.
- 선택적 멤버의 유무, 반복 블록 하나와 여러 개, 마지막 블록의 별도 설정을 확인합니다.
- 연결 이후 멤버 주소가 바뀌지 않는지, 반복 호출에서도 결과가 맞는지 확인합니다.
