# 커스텀 모델 작성

모델은 노드와 그룹을 연결하고 외부 입출력과 실행 상태를 관리합니다. 이 문서는 실제 [Llama 3.2 1B 구현](../../../models/production/llama3/net.h)을 따라 그래프와 가중치 로더를 작성하고, 첫 입력을 실행한 뒤 반복 호출로 확장합니다.

모델 호출과 그래프 확정의 동작은 [신경망](../03-usage/neural-net.md), 데이터 준비와 결과 읽기는 [텐서](../03-usage/tensor.md)에 있습니다. 공식 저장소의 파일 배치와 제출 규칙은 [모델 기여 규칙](../contributing/models.md)에서 다룹니다.

<a id="1-구성-나누기"></a>

<a id="41-입출력-조건"></a>

## 1. 입출력과 구현 범위 정하기

원본 모델의 연산 순서와 체크포인트를 확인합니다. 레이어 수, 차원, 활성화 함수와 정규화 방식이 일치해야 합니다. 먼저 모델이 받을 값과 돌려줄 값을 정합니다.

| 항목 | Llama 3.2 1B 예제 |
|---|---|
| 입력 | `inTokenIds`: 토큰 ID `[T]` |
| 출력 | `nextTokenId`: 샘플링된 다음 토큰 ID `[1]` |
| 저장 형식 | 토큰 ID는 `uint32_t` 바이트로 넣고 읽음 |
| 모델 밖에서 처리 | 문자열의 토큰화, 생성 종료 판단, 토큰 ID의 문자열 변환 |
| 기본 실행 범위 | 청크 분할 없이 프롬프트를 처리하는 `prefillChunk = 0` |

출력은 어휘별 점수 전체가 아니라 샘플링된 ID입니다. 점수가 필요한 모델은 그 값을 출력으로 공개해야 합니다. `Tensor`에 정수 dtype을 지정하는 방식은 쓰지 않으며, 토큰 ID의 저장 방식은 [텐서](../03-usage/tensor.md#31-실수-변환과-바이트-복사)를 따릅니다.

구현은 다음 책임으로 나눕니다. 표의 파일명은 기존 Llama 구현의 예입니다.

| 구성 | 역할 | 예제 |
|---|---|---|
| 모델 | 그래프, 모델 설정, 입출력, 실행 상태 | [net.h](../../../models/production/llama3/net.h) |
| 체크포인트 로더 | 키를 찾아 가중치 슬롯에 할당 | [meta-weights.h](../../../models/production/llama3/meta-weights.h) |
| 실행 코드 | 입력 준비, 실행, 출력 해석 | [demo.cpp](../../../models/production/llama3/demo.cpp) |

필요한 연산을 [기본 제공 노드](../06-nodes.md)와 [기본 제공 그룹](../../../vai/groups/)에서 찾습니다. 없으면 [노드와 커널](nodes.md) 또는 [그룹](groups.md)을 작성합니다. 체크포인트의 키나 저장 형식만 달라지면 모델 그래프 대신 로더를 바꿉니다.

<a id="2-그래프-만들기"></a>

## 2. 모델 클래스와 그래프 작성하기

<a id="22-노드와-그룹-조립"></a>

### 2.1 전체 그래프와 멤버

`vai::NeuralNet`을 상속하고 노드와 그룹을 멤버로 둡니다. 다음은 Llama 클래스의 골격입니다. 생성자와 실행 메서드의 본문은 생략했습니다.

```cpp
namespace model::production::llama3 {

using Transformer = vai::group::Transformer<vai::TransformerType::Default, vai::QkvLayout::Separate>;

struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;
    vai::node::TokenEmbedding embedding;
    Transformer decoder;
    vai::node::Linear lmHead;
    vai::node::TopKSampling topkSampling;
    eva::Buffer causalMask;

    Net(const vai::NeuralNetConfig&, const ModelConfig&, const RuntimeConfig& = {});
    void prefill(const vai::Tensor&, vai::Tensor*);
    void decode(vai::Tensor*);
    void resetCache();
    // ... 내부 실행 메서드
};

}
```

모델 입력에서 출력까지 연결하는 코드는 생성자에 둡니다. 주 경로 외의 잔차 경로나 다중 입력도 각 슬롯 이름에 맞춰 연결합니다. 연결한 노드와 그룹의 [주소는 유지](../03-usage/node-group.md#4-컨테이너에서-노드와-그룹의-주소-유지)해야 합니다.

<a id="21-모델-구조와-실행-설정-분리"></a>

### 2.2 설정 전달과 첫 실행 준비

| 설정 | 정하는 것 |
|---|---|
| `ModelConfig` | 체크포인트가 정하는 블록 수, 임베딩 크기, 어휘 크기 등 |
| `RuntimeConfig` | 실행할 최대 문맥 길이, KV 캐시 dtype, 프롬프트 청크 크기 |
| `vai::NeuralNetConfig` | 장치, 기본 dtype, 버퍼 풀과 파이프라인 풀 |

구조가 고정이면 별도 `ModelConfig`를, 외부 실행 설정이 단순하면 별도 `RuntimeConfig`를 생략할 수 있습니다. Llama는 다음 생성자에서 설정을 각 멤버에 전달합니다. 아래 코드는 클래스 내부 정의입니다.

```cpp
Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
: NeuralNet(netCfg)
, modelCfg(modelCfg)
, runtimeCfg(runtimeCfg)
, maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
, embedding({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.trf.embedDim })
, decoder({
      .base = modelCfg.trf,
      .kvCacheSize = maxRuntimeContext,
      .kvCacheDtype = runtimeCfg.kvCacheDtype,
      .sliceLastRow = true,
      .gatingLastOut = runtimeCfg.prefillChunk > 0,
  })
, lmHead({ .inDim = modelCfg.trf.embedDim, .outDim = modelCfg.vocabSize })
{
    this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

    input("inTokenIds") - embedding - decoder - lmHead - topkSampling - output("nextTokenId");

    causalMask = vai::createCausalMask(device(), 1);
    decoder.setCausalMask(causalMask);
}
```

`decoder`는 이 설정으로 내부 노드와 KV 캐시를 준비합니다. `causalMask`는 첫 실행 전에 만들고 디코더에 전달합니다. 마스크와 캐시처럼 실행에 필수인 준비는 첫 호출 이후로 미루지 않습니다. 독립된 프롬프트를 시작할 때 사용할 캐시 초기화 메서드도 작성합니다([반복 호출과 상태 관리](#5-반복-호출과-실행-상태-관리하기)).

그래프 연결은 첫 호출 전에 끝냅니다. 호출 이후 연결을 바꿔야 하면 새 모델을 구성합니다([그래프 확정](../03-usage/neural-net.md#2-첫-호출-전-그래프-확정)).

<a id="3-가중치-불러오기"></a>

## 3. 가중치 로더 작성하기

<a id="31-체크포인트-키와-슬롯-대응"></a>

### 3.1 키와 슬롯, 형상 대응

체크포인트의 키를 노드의 `persistent` 슬롯에 대응시킵니다. 파일에 있는 텐서를 읽는 것뿐 아니라 슬롯이 요구하는 형상, dtype과 값의 의미까지 맞춰야 합니다.

| 체크포인트 | Llama의 슬롯 | 처리 |
|---|---|---|
| `model.embed_tokens.weight` | `embedding.weight` | 기본 가중치 dtype으로 읽음 |
| 각 블록의 정규화 가중치 | `norm1.scale`, `norm2.scale` | FP32로 읽음 |
| `self_attn.*_proj.weight` | 어텐션의 각 투영 노드 `weight` | 해당 키를 투영별로 대응 |
| `mlp.gate_proj.weight`, `mlp.up_proj.weight` | `ffn.gateValue.weight` | 게이트, 값 순서로 행을 합침 |
| `mlp.down_proj.weight` | `ffn.out.weight` | 출력 투영 가중치 |
| `model.norm.weight` | `decoder.finalNorm.scale` | FP32로 읽음 |
| 임베딩과 공유하는 출력 가중치 | `lmHead.weight` | 임베딩 텐서를 대입해 저장소 공유 |

Llama 3.2 예제는 선형 투영에 편향을 쓰지 않습니다. 다른 모델은 선택 가중치도 빠짐없이 확인합니다. 슬롯 이름이 같아도 축 순서와 수식이 다를 수 있으므로 [기본 제공 노드](../06-nodes.md)의 조건과 대조합니다.

<a id="33-가중치-로딩-함수-작성"></a>

<a id="배포명-weightsh"></a>

### 3.2 로딩 함수 완성

다음은 `model::production::llama3::meta` 네임스페이스의 로더입니다. `Net`과 `vai::Checkpoint`를 인자로 받아 경로 선택과 슬롯 채우기를 분리합니다. 가중치 결합과 공유도 첫 실행에 필요하므로 이 함수에서 끝냅니다.

```cpp
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    auto loadLin = [&](auto& lin, const std::string& wKey) {
        lin["weight"] = vai::Tensor(ckpt[wKey], wDt);
    };
    auto loadRMSNorm = [&](auto& rn, const std::string& wKey) { rn["scale"] = vai::Tensor(ckpt[wKey], normDt); };

    net.embedding["weight"] = vai::Tensor(ckpt["model.embed_tokens.weight"], wDt);

    for (uint32_t i = 0; i < net.modelCfg.trf.nBlocks; ++i)
    {
        std::string prefix = "model.layers." + std::to_string(i) + ".";
        auto& block = net.decoder.blocks[i];

        loadRMSNorm(block.norm1, prefix + "input_layernorm.weight");
        loadRMSNorm(block.norm2, prefix + "post_attention_layernorm.weight");

        loadLin(block.mhAttn.projQ, prefix + "self_attn.q_proj.weight");
        loadLin(block.mhAttn.projK, prefix + "self_attn.k_proj.weight");
        loadLin(block.mhAttn.projV, prefix + "self_attn.v_proj.weight");
        loadLin(block.mhAttn.projOut, prefix + "self_attn.o_proj.weight");

        {
            block.ffn.gateValue["weight"] =
                vai::concat({ ckpt[prefix + "mlp.gate_proj.weight"], ckpt[prefix + "mlp.up_proj.weight"] }, wDt);
        }
        loadLin(block.ffn.out, prefix + "mlp.down_proj.weight");
    }

    loadRMSNorm(net.decoder.finalNorm, "model.norm.weight");

    net.lmHead["weight"] = net.embedding["weight"];
}
```

같은 종류의 노드가 반복되면 `loadLin`처럼 슬롯 채우기를 공통 함수로 묶습니다. 가중치 dtype은 슬롯에 넣은 텐서가 정합니다. 예제는 모델의 기본 가중치 dtype과 FP32 정규화 계수를 구분합니다.

`vai::Checkpoint`는 지정한 폴더의 `.safetensors` 파일들을 열고 키로 텐서를 찾습니다. 폴더에는 사용할 체크포인트의 파일만 둡니다. 다른 형식은 먼저 지원 형식으로 변환합니다.

저장소는 경로를 고르는 `loadWeights<"meta">(net)` 편의 함수도 제공합니다. 이 템플릿 특수화는 네임스페이스 블록 밖에 정의하며 헤더에서는 `inline`을 붙입니다. 자체 프로젝트에서는 경로를 직접 받아 위 로더에 넘길 수 있습니다. 기본 저장 경로와 변환 스크립트의 제출 규칙은 [모델 기여 규칙](../contributing/models.md#1-파일-배치)에 있습니다.

<a id="4-모델-실행하기"></a>

## 4. 첫 입력 실행하고 결과 읽기

다음은 기존 Llama 클래스와 로더를 사용하는 실행 함수 안의 예제입니다. `ids`는 토크나이저가 만든 비어 있지 않은 `std::vector<uint32_t>`, `checkpointDir`는 Llama 3.2 1B 체크포인트 폴더입니다. 입력 길이는 설정한 문맥 범위 안이어야 합니다. vAi와 커널을 사용할 수 있는 실행 환경을 전제로 합니다.

```cpp
#include "models/production/llama3/meta-weights.h"

namespace llama3 = model::production::llama3;

// 실행 함수 안
const auto modelCfg = llama3::ModelConfig::_3_2_1B();
llama3::Net net({}, modelCfg, {.maxRuntimeContext = 4096});
llama3::meta::loadWeights(net, vai::Checkpoint(checkpointDir));
net.resetCache();

vai::Tensor promptTokenIds({static_cast<uint32_t>(ids.size())});
promptTokenIds.setData(ids.data());
vai::Tensor nextTokenId;
net.prefill(promptTokenIds, &nextTokenId);
const uint32_t firstToken = nextTokenId.getData<uint32_t>()[0];
```

`prefill()`은 입력 토큰 구간을 처리하고 첫 생성 토큰을 돌려주는 모델 전용 메서드입니다. 내부에서는 공통 호출 API로 이름과 텐서를 전달합니다.

```cpp
(*this)({{"inTokenIds", promptTokenIds}}, {{"nextTokenId", &nextTokenId}});
```

위 한 줄은 호출 형식을 보여 주는 클래스 내부 예시입니다. 출력은 결과를 받을 텐서의 주소로 넘기며 빈 텐서여도 됩니다. 실제 Llama의 상태와 실행 경로 처리는 실행 메서드에 둡니다. `getData<uint32_t>()`는 GPU 완료를 기다리고 결과를 CPU로 가져옵니다. 입력과 출력 이름, 형상, dtype 및 값의 의미는 실행 예제에서도 일치해야 합니다.

부동소수점 입력을 만드는 모델은 `setFloats()`로 dtype에 맞춰 값을 넣을 수 있습니다. `setData()`는 dtype 변환 없이 바이트를 복사하므로 저장 형식을 맞춥니다. 토큰화와 출력 문자열 변환은 [데모](../../../models/production/llama3/demo.cpp)처럼 모델 밖에서 처리합니다.

<a id="23-반복-실행-상태-관리"></a>

<a id="42-실행-메서드의-상태-관리"></a>

## 5. 반복 호출과 실행 상태 관리하기

### 5.1 실행 메서드와 상태 갱신

반복 실행에 필요한 준비와 그래프 호출을 메서드로 묶고, 실행 코드에는 호출과 초기화 순서를 남깁니다.

| 정할 것 | Llama의 처리 |
|---|---|
| 유지할 정보 | 각 블록의 KV 캐시와 처리한 토큰 수 |
| 갱신 주체 | 캐시의 토큰 수는 GPU 실행에서 갱신 |
| 실행 경로 | 출력 토큰이 필요한지에 따라 Gate 선택 |
| 초기화 시점 | 독립된 프롬프트를 시작하기 전 |

다음은 실제 Llama의 내부 호출 메서드입니다.

```cpp
void step(const vai::Tensor& inTokenIds, vai::Tensor* nextTokenId)
{
    decoder.setGateOpen(nextTokenId != nullptr);

    vai::TensorRefDict outputs;
    if (nextTokenId)
        outputs.emplace("nextTokenId", nextTokenId);

    vai::TensorDict inputs = { { "inTokenIds", inTokenIds } };

    (*this)(std::move(inputs), std::move(outputs), false);
}
```

`prefill()`과 `decode()`가 이 메서드를 호출합니다. 마지막 인자 `false`는 호출 전에 이전 실행을 CPU에서 기다리는 기본 동작을 끕니다. 이 구현은 캐시 카운터를 GPU에서 갱신합니다. CPU에서 위치나 버퍼를 갱신하는 모델에 이 설정을 그대로 적용하지 않습니다.

엔진은 명령을 재사용하므로 `run()`에 쓴 CPU 코드는 매 호출 실행되지 않습니다. 매번 바꿀 값은 [노드의 값 전달 방식](nodes.md#65-바뀌는-값을-커널에-넘기는-방법)에 맞춰 실행 메서드에서 처리합니다. GPU가 읽는 상태를 CPU에서 바꾸기 전에는 완료를 기다립니다.

### 5.2 반복 호출과 초기화

첫 실행 예제의 `net`과 `nextTokenId`를 이어 사용하면 다음 토큰을 생성할 수 있습니다. 다음은 한 번 더 생성하는 예입니다.

```cpp
net.decode(&nextTokenId);
const uint32_t token = nextTokenId.getData<uint32_t>()[0];
```

반복문은 종료 토큰, 생성 개수와 문맥 한계를 확인해야 합니다. 이전 결과를 보관하려면 다음 호출 전에 ID 값을 복사합니다. 텐서 핸들 복사만으로는 이전 결과를 보관하지 못합니다([결과 덮어쓰기](../03-usage/tensor.md#52-결과-덮어쓰기)).

새 프롬프트를 시작할 때는 캐시 위치를 초기화합니다. 실제 구현은 다음과 같습니다.

```cpp
void resetCache()
{
    sync();   // The GPU may still be reading the caches' counts.
    decoder.resetCache();
}
```

`sync()`는 GPU가 사용하는 캐시 카운터를 CPU에서 바꾸기 전에 기다립니다. 기본 프롬프트 처리와 반복 생성이 맞는지 확인한 뒤 청크 처리와 Gate 경로로 확장합니다. 모델 전용 설정은 [Llama 3](../04-models/llama3.md)에 있습니다.

첫 호출과 반복 호출, prefill과 decode는 서로 다른 구분입니다. 입력 형상이나 실행 경로가 바뀌면 명령을 다시 기록할 수 있습니다([재기록 조건](../03-usage/neural-net.md#51-다시-기록하는-조건)).

<a id="32-가중치-형상과-값-변환"></a>

## 6. 다른 체크포인트 지원하기

키나 파일 구성이 다른 배포자의 체크포인트는 로더에서 대응합니다. 모델 구조까지 다르면 그래프 설정도 함께 바꿉니다. 변환은 첫 실행 전에 끝내고 슬롯별 형상, dtype과 수식을 확인합니다.

| 차이 | 로더에서 할 일 | 구현 예시 |
|---|---|---|
| 축과 형상이 다름 | `permute()`, `reshape()`, `vai::slice()`로 필요한 축과 행을 맞춤 | [PaliGemma](../../../models/production/paligemma/google-weights.h) |
| 가중치가 따로 저장됨 | 노드가 읽는 순서로 `vai::concat()` | [Llama 3](../../../models/production/llama3/meta-weights.h) |
| 값의 의미가 다름 | 노드의 수식에 맞춰 값 보정 | [Gemma 3](../../../models/production/gemma3/google-weights.h) |
| 두 슬롯이 가중치를 공유함 | 동일한 텐서를 대입 | [GPT-2](../../../models/production/gpt2/openai-weights.h) |

`bias`나 `shift`처럼 선택적인 가중치는 노드의 슬롯과 설정을 확인한 뒤 채웁니다. 체크포인트에 필요한 값이 있는데 빠뜨리면 실행되더라도 결과가 달라질 수 있습니다.

<a id="5-결과-검증하기"></a>

## 7. 기준 구현과 결과 비교하기

- 같은 가중치와 입력으로 기준 구현의 출력과 비교합니다. 토큰화, 전처리와 후처리도 맞춥니다.
- 지원하는 형상과 dtype별로 실행합니다. 첫 실행, 반복 호출, 캐시 초기화 후 재실행을 각각 확인합니다.
- 확률적 출력은 난수와 샘플링 조건을 맞춥니다. 가능하면 토큰 선택 전 점수도 비교해 로더나 그래프 오류와 샘플링 차이를 구분합니다.
- 청크 처리나 선택적 경로를 지원하면 기본 경로와 결과가 일치하는지 확인합니다.
