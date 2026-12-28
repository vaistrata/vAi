# 커스텀 노드와 커널 작성

새 GPU 연산은 C++ 노드와 GLSL 커널을 함께 작성합니다. 노드는 텐서와 실행 자원을 준비하고 GPU 명령을 기록하며, 커널은 버퍼에서 값을 읽고 계산한 결과를 씁니다. GPU 객체는 [Vulkan 기본 개념](../09-vulkan-objects.md)에 있습니다.

먼저 [기본 제공 노드](../06-nodes.md)를 확인합니다. 기존 노드의 조합으로 표현할 수 있으면 [그룹](groups.md)을 만듭니다. 이 문서는 [Activation](../../../vai/nodes/activation.h)과 [activation.comp](../../../vai/shaders/activation.comp)의 실제 구현을 따라 ReLU의 별도 출력 경로를 완성합니다. 제자리 연산과 추가 상태는 확장 절에서 다룹니다.

<a id="1-연산의-입력과-출력-정하기"></a>

## 1. 연산과 입출력 정하기

먼저 계산할 값과 지원할 입력 조건을 정합니다. 이 조건은 `Node`의 입력 검사, 커널 구현, 결과 검증에 함께 사용합니다.

| 항목 | 정할 내용 | `Activation` 예시 |
|---|---|---|
| 계산 | 입력에서 출력을 구하는 방법 | ReLU: 각 원소에 `max(x, 0)` 적용 |
| 슬롯 이름 | 그래프에서 연결할 입력과 출력 | 입력 `in0`, 출력 `out0` |
| 형상 | 각 축의 의미와 지원 크기 | 입력과 출력의 형상이 같음 |
| dtype | 지원하는 입력과 출력의 저장 형식 | FP32와 FP16 |
| 설정 | `Node`를 만들 때 정할 값 | 활성화 함수 `actType`, 제자리 연산 `inPlace`, 출력 dtype `oDtype` |

축 수, 차원 크기, 정렬 조건에 제한이 있으면 함께 적습니다. 예를 들어 마지막 차원만 정규화하는 연산은 그 축과 가중치의 크기를 명시합니다.

설정은 `Node`를 만들 때 정합니다. 실제 입력의 형상과 `dtype`은 `prepare()`에서 읽습니다. 가중치의 `dtype`은 설정이 아니라 슬롯에 들어온 `Tensor`에서 읽습니다.

출력 `dtype`은 `Node`의 종류에 따라 정해집니다.

| `Node` | 출력 `dtype` |
|---|---|
| 값을 계산하는 `Node` | 설정의 `oDtype`. 정하지 않으면 모델의 기본 출력 `dtype`인 `oDefaultDtype()` |
| 값을 옮기기만 하는 `Node`, 제자리 연산 | 입력의 `dtype`. `Permute`는 설정의 `oDtype`으로 바꿀 수 있음 |

값을 계산하는 `Node`의 출력 `dtype`은 모델이 `tuneDtypes<Name>()`에서 `tune(node.oDtype(), dtype)`으로도 정할 수 있고, 이 값이 설정보다 우선합니다. `Node`는 정해진 값을 `oDtype_`으로 읽습니다.

다음 코드는 ReLU를 선택한 `Node`를 모델의 멤버로 선언하는 작성 예시입니다. `inPlace`는 기본값인 `false`를 사용하도록 했습니다.
```cpp
vai::node::Activation activation{{.actType = vai::ActType::Relu}};
```

<a id="2-노드에서-텐서-준비하기"></a>

<a id="21-생성자의-슬롯-등록과-설정-보관"></a>

## 2. 노드 클래스와 슬롯 작성하기

노드는 `vai::Node`를 상속하고 `prepare()`와 `run()`을 구현합니다. 다음은 `vai/nodes/common.h`를 포함한 `vai::node` 네임스페이스 안의 클래스와 생성자입니다. 파이프라인 선택 조건을 보관하는 `PipeParams`까지 함께 선언합니다.

```cpp
class Activation : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config {
        vai::ActType actType = vai::ActType::None;
        bool inPlace = false;
        vai::Dtype oDtype = vai::Dtype::None;   // None: the net's oDefaultDtype
    } config_;

    Activation(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;
    vai::DtypeKnob& oDtype() { return oDtype_; }

private:
    vai::DtypeKnob oDtype_{ config_.oDtype };
    PipeParams pipeParams;
};


inline Activation::Activation(Config config)
: config_(config)
{
    addSlot("out0");
    addSlot("in0");
}
```

생성자는 설정을 보관하고 슬롯을 이름으로 등록합니다. 슬롯의 역할은 [노드: 슬롯과 텐서](../03-usage/node.md#1-슬롯과-텐서)에 있습니다. ReLU 기본 경로에는 `in0`과 `out0`이 필요합니다.

<a id="3-커널에서-값-계산하기"></a>

## 3. 커널의 계산과 인터페이스 작성하기

커널은 `.comp` 파일에 작성합니다. 먼저 GPU 스레드 하나가 처리할 단위를 정하고 버퍼, 특수화 상수와 푸시 상수를 선언합니다. 다음은 `activation.comp`의 계산 코드입니다. 포함한 공통 헤더가 dtype ID와 `applyActivation()`을 제공합니다.

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_shader_16bit_storage : require
#include "common/activation.h"
#include "common/spec_constants.h"

layout(local_size_x = 256) in;

layout(constant_id = 0) const uint inPlace = 0;   // 0: separate out, 1: in-place
layout(constant_id = SPEC_ID_DTYPE_O) const uint dtypeO = 0;  // O (output) dtype
layout(constant_id = SPEC_ID_DTYPE_I) const uint dtypeI = 0;  // I (input) dtype

layout(set = 0, binding = 0) buffer O_BUF_F32 { float bO_f32[]; };
layout(set = 0, binding = 0) buffer O_BUF_F16 { float16_t bO_f16[]; };
layout(set = 0, binding = 1) buffer I_BUF_F32 { float bI_f32[]; };
layout(set = 0, binding = 1) buffer I_BUF_F16 { float16_t bI_f16[]; };

layout(push_constant) uniform PushConstants { uint N; };

float readI(uint i) { return (dtypeI == DTYPE_F32) ? bI_f32[i] : float(bI_f16[i]); }
float readO(uint i) { return (dtypeO == DTYPE_F32) ? bO_f32[i] : float(bO_f16[i]); }
void writeO(uint i, float v) { if (dtypeO == DTYPE_F32) bO_f32[i] = v; else bO_f16[i] = float16_t(v); }

void main()
{
    uint i = gl_GlobalInvocationID.x;
    if (i >= N) return;

    float x = (inPlace != 0u) ? readO(i) : readI(i);
    writeO(i, applyActivation(x));
}
```

기본 경로는 `inPlace = 0`으로 입력 버퍼를 읽고 출력 버퍼에 씁니다. ReLU를 선택하면 `applyActivation(x)`는 `max(x, 0.0)`을 계산합니다. `readI()`와 `writeO()`는 dtype에 맞는 저장 형식을 사용합니다.

스레드 하나가 원소 하나를 맡습니다. `local_size_x = 256`은 워크그룹 하나의 스레드 수이며 `gl_GlobalInvocationID.x`가 처리할 원소 번호입니다. 마지막 워크그룹에는 범위 밖의 스레드가 생길 수 있으므로 `i >= N`이면 종료합니다. 서로 다른 원소를 쓰므로 이 커널에는 스레드 사이의 결과 합산이 없습니다.

<a id="4-노드와-커널의-연결-맞추기"></a>

## 4. 입력 조건에 맞춰 텐서와 파이프라인 준비하기

<a id="22-prepare의-입력-검사와-출력-설정"></a>

<a id="41-입력-조건별-파이프라인-요청"></a>

<a id="prepare"></a>

### 4.1 입력 검사와 자원 준비

`prepare()`는 실제 입력의 형상과 dtype을 읽고 조건을 검사합니다. 그 조건으로 파이프라인을 선택하고 출력 텐서를 준비합니다. 다음은 `Activation::prepare()` 전체입니다.

```cpp
inline void Activation::prepare()
{
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape());

    const Dtype iDtype = inTen.dtype();
    VAI_ASSERT(!config_.inPlace || oDtype_ == Dtype::None);   // out0 is in0, at its dtype
    const Dtype oDtype = config_.inPlace ? iDtype : (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;

    const PipeParams p = { .iDtype = iDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        pipe = pipelinePool().request("activation", {
            eva::constant_id<0>(config_.inPlace ? 1u : 0u),      // inPlace
            eva::constant_id<SPEC_ID_DTYPE_O>(oDtype),   // dtypeO
            eva::constant_id<SPEC_ID_DTYPE_I>(iDtype),           // dtypeI
            eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t) config_.actType)   // actType
        });
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    if (config_.inPlace)
        (*this)["out0"] = inTen;
    else
        (*this)["out0"] = Tensor(inTen.shape(), oDtype);
}
```

`(*this)["in0"]`으로 입력을 읽고, `out0`에 출력 형상과 dtype을 지정합니다. 엔진은 모든 노드의 `prepare()`를 호출한 뒤에 노드마다 GPU 버퍼를 배정하고 `run()`을 호출하므로, 입력과 출력의 버퍼는 `run()`에서 사용합니다.

`prepare()`는 슬롯에 텐서를 대입합니다.

| 대입하는 텐서 | 쓰는 경우 |
|---|---|
| `Tensor(형상, dtype)` | 새 출력과 작업 공간. 버퍼는 엔진이 배정합니다 |
| 이미 있는 텐서 | 그대로, 또는 형상이나 오프셋만 바꿔 넘길 때 |

앞 노드에 연결된 입력 슬롯은 바꾸지 않습니다. 연결된 슬롯은 텐서 하나를 공유하므로 같은 값을 읽는 다른 노드의 입력까지 바뀝니다.

기록을 시작할 때 비어 있던 슬롯은 그 값을 마지막으로 쓰는 노드의 기록 뒤 비워집니다. 값이 있던 슬롯은 남으므로, 가중치를 재배치한 것으로 바꿀 때도 `(*this)["weight"] = packed`처럼 대입합니다.

파이프라인은 커널과 특수화 설정을 묶은 GPU 실행 객체입니다. `pipelinePool().request()`에 커널 이름과 특수화 상수를 전달합니다. 같은 요청의 파이프라인은 풀에서 재사용합니다. 커널 이름은 확장자를 뺀 파일 이름입니다. 예를 들어 `activation.comp`는 `"activation"`으로 요청합니다. 이 형태는 vAi에 포함된 커널을 찾습니다. 직접 작성한 커널은 컴파일된 `.spv` 파일이 있는 폴더를 첫 인자로 함께 넘깁니다(`pipelinePool().request(폴더, "커널 이름", {...})`).

`PipeParams`는 이 `Node` 안에서 정의한 구조체입니다. 파이프라인 선택에 사용한 입력 dtype을 보관합니다. 그 조건이 바뀌면 파이프라인을 다시 요청합니다. 새 `Node`도 파이프라인 선택에 사용하는 형상이나 dtype을 빠짐없이 비교해야 합니다.

`descSet`은 커널에 바인딩할 버퍼 목록을 담는 디스크립터 셋입니다. 기존 `Node`처럼 공용 풀 `gVaiDestSetPool`에서 확보합니다. 예제는 같은 커널의 버퍼 구성을 사용하므로 이 목록을 재사용합니다. 다른 커널로 바꿀 때 버퍼의 타입, 개수, 바인딩 번호가 다르면 그 구성으로 새로 확보해야 합니다.

### 4.2 C++와 GLSL의 버퍼와 상수 대응

커널이 계산하려면 사용할 버퍼, 데이터 형식, 계산 크기를 알아야 합니다. 각 정보는 다음 방법으로 전달합니다.

| 전달할 정보 | 전달 방법 | `Node`와 커널에서 맞출 내용 |
|---|---|---|
| 입력, 출력, 가중치 버퍼 | 디스크립터: 버퍼를 커널의 바인딩 번호에 지정 | `set`, `binding`, 버퍼의 역할 |
| 파이프라인을 만들 때 정할 값 | 특수화 상수 | 상수 ID, 값의 타입과 의미 |
| 명령에 넣을 작은 값 | 푸시 상수 | 필드의 순서, 크기, 바이트 위치 |

푸시 상수에는 형상, 오프셋, 작은 스칼라 값 등을 넣습니다. 특수화 상수에는 dtype이나 알고리즘 선택처럼 커널을 구성하는 값을 넣습니다. 값을 정할 시점에 따라 전달 방법을 선택합니다.

`Node`에서 전달한 값은 다음 위치로 연결됩니다. 번호와 타입을 함께 확인합니다.

| C++에서 지정할 값 | 커널에서 받을 위치 |
|---|---|
| `descSet.write({outBuf, inBuf})`의 첫 버퍼 | `set = 0, binding = 0`: 출력 |
| 같은 목록의 두 번째 버퍼 | `set = 0, binding = 1`: 입력 |
| `constant_id<0>(...)` | `constant_id = 0`: 제자리 연산 여부 |
| `constant_id<SPEC_ID_DTYPE_O>(...)` | `constant_id = SPEC_ID_DTYPE_O`: 출력 dtype |
| `constant_id<SPEC_ID_DTYPE_I>(...)` | `constant_id = SPEC_ID_DTYPE_I`: 입력 dtype |
| `constant_id<SPEC_ID_ACT_TYPE>(...)` | `common/activation.h`의 `actType`: 활성화 함수 |
| 푸시 상수의 `uint32_t N` | `PushConstants`의 `uint N` |

dtype 상수는 [common/spec_constants.h](../../../vai/shaders/common/spec_constants.h)의 공용 ID와 값을 사용합니다. `activation.comp`는 같은 바인딩 번호에 FP32와 FP16 버퍼를 선언하고, dtype 상수로 사용할 쪽을 선택합니다. 그래서 C++에서는 dtype과 관계없이 같은 순서로 버퍼를 바인딩합니다. 활성화 함수를 선택하는 상수는 `common/activation.h`가 선언합니다. 커널에서는 같은 ID를 다시 선언하지 않습니다.

여러 필드를 푸시 상수로 전달하면 C++ 구조체와 GLSL 블록의 바이트 배치까지 맞춰야 합니다. 특히 배열과 벡터는 선언 순서만 같아도 정렬에 따라 위치가 다를 수 있습니다.

<a id="5-실행-명령-기록하기"></a>

## 5. 실행 명령 기록하고 결과 확인하기

`run()`은 준비한 버퍼와 파이프라인으로 GPU 명령을 기록합니다. GPU 계산은 엔진이 이 명령을 제출한 뒤 수행됩니다.

다음은 `Activation::run()`에서 발췌한 코드입니다.

```cpp
inline void Activation::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf  = config_.inPlace ? eva::Buffer() : (*this)["in0"].buffer();

    descSet.write({ outBuf, inBuf });

    uint32_t N = (*this)["out0"].numElements();
    struct {
        uint32_t N;
    } constants = { N };

    cmdBuff
        .bindPipeline(pipe)
        .bindDescSets({descSet})
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(N)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}
```

위 코드의 `.buffer()`는 `Tensor`가 사용하는 GPU 버퍼 범위를 가져옵니다. 디스크립터와 배리어에 이 범위를 그대로 전달합니다. `Tensor`가 큰 버퍼의 일부를 참조할 때도 올바른 위치를 사용할 수 있습니다.

`setPushConstants()`의 인자는 바이트 오프셋, 데이터 크기, 데이터 주소 순서입니다. 예제는 오프셋 0에 원소 수 `N`을 기록합니다.

### 5.1 작업 단위와 실행 범위

`dispatch2(x, y, z)`에는 각 방향의 스레드 수를 전달합니다. 이 함수가 파이프라인의 워크그룹 크기로 올림 나눗셈해 워크그룹 수를 정합니다. `dispatch(x, y, z)`에는 워크그룹 수를 직접 전달합니다.

예시에서는 원소마다 스레드 하나가 필요하므로 `dispatch2(N)`을 사용합니다. 행이나 타일 단위로 계산하는 커널은 그 단위에 맞게 실행 범위를 정합니다.

<a id="52-커널-간-버퍼-동기화"></a>

### 5.2 출력 버퍼 동기화

`Activation` 커널은 계산 결과를 `outBuf`에 씁니다. 다음 커널이 이 결과를 읽기 전에, 쓰기가 완료되고 그 결과를 읽을 수 있도록 배리어(`.barrier`)를 기록합니다.

```cpp
.barrier(
    eva::SYNC_SCOPE::COMPUTE_WRITE /  // 앞 커널이 값을 씁니다.
    outBuf /                         // 동기화할 버퍼 범위입니다.
    eva::SYNC_SCOPE::COMPUTE_READ);   // 다음 커널이 값을 읽습니다.
```

### 5.3 기본 ReLU 결과 확인

작성한 노드를 모델 멤버로 넣고 입력과 출력에 연결합니다. 다음은 기본 제공 `Activation`을 사용한 검증용 모델입니다. 위 구현을 별도 이름으로 작성했다면 그 노드 타입으로 바꿉니다. vAi와 컴파일된 커널을 사용할 수 있는 실행 환경을 전제로 합니다.

```cpp
#include "vai/nodes/activation.h"
#include "vai/engine/neural-net.h"

struct ReluNet : vai::NeuralNet
{
    vai::node::Activation relu{{.actType = vai::ActType::Relu}};

    ReluNet() : NeuralNet({.oDefaultDtype = vai::Dtype::Fp32})
    {
        input("x") - relu - output("y");
    }
};

// 실행 코드
ReluNet net;
float values[] = {-1.0f, 0.0f, 2.0f};
vai::Tensor x({3}, vai::Dtype::Fp32);
x.setData(values);
vai::Tensor y;
net({{"x", x}}, {{"y", &y}});
const float* result = y.getData<float>();
// result[0..2]를 {0.0f, 0.0f, 2.0f}와 비교합니다.
```

`getData()`는 필요하면 GPU 완료를 기다리고 결과를 다운로드합니다. 이 예제로 기본 계산을 확인한 뒤, 지원할 설정과 형상의 범위를 넓혀 검증합니다.

## 6. 추가 슬롯과 실행 방식 확장하기

### 6.1 가중치, 캐시와 조건부 슬롯

기록 사이에 유지할 `Tensor`(가중치, 캐시)는 생성자나 가중치 로더에서 형상과 dtype을 정합니다. 엔진은 첫 `prepare()` 전에 GPU 버퍼를 배정하고 CPU에 있는 값을 업로드합니다. 초기값이 필요한 캐시는 사용 전에 그 값을 채웁니다. `prepare()`가 빈 슬롯에 넣은 값은 그 노드의 기록 뒤 비워지므로, `prepare()`에서 만들어야 하는 캐시는 노드 멤버에 두고 `prepare()`마다 슬롯에 넣습니다.

설정에 따라 필요한 슬롯만 등록할 수 있습니다. 다음은 `CacheManager`의 생성자에서 발췌한 코드입니다. 캐시를 쓸 때(`kvCacheSize > 0`)만 캐시 슬롯을 등록하고, 그 `Tensor`를 생성자에서 직접 만듭니다.

```cpp
// CacheManager
if (caching)
{
    const uint32_t Hkv = config_.numKVHeads, rows = config_.kvCacheSize;
    const auto shape =
        config_.headFirst
            ? std::vector<uint32_t>{ Hkv, rows, config_.headDim }
            : std::vector<uint32_t>{ rows, Hkv, config_.headDim };
    addSlot("K_cache");
    addSlot("V_cache");
    (*this)["K_cache"] = Tensor(shape, config_.kvCacheDtype);
    (*this)["V_cache"] = Tensor(shape, config_.kvCacheDtype);
}
```

연결했을 때만 쓰는 입력은 조건 없이 등록하고, 값의 형상으로 연결 여부를 확인합니다. 가중치로 채우거나 앞 노드에서 받을 파라미터도 같은 방식으로 등록하고 확인합니다. 다음은 `Linear`의 발췌입니다.

```cpp
addSlot("bias");
addSlot("scale");
addSlot("shift");

bool hasShift() const { return (*this)["shift"].validShape(); }
```

### 6.2 제자리 연산

제자리 연산이 필요하면 모델에서 `Node`를 생성할 때 `Config`의 `inPlace`를 `true`로 지정합니다. 이 경로는 입력과 출력에 같은 `Tensor`를 사용하고 `readO()`로 읽은 위치에 결과를 씁니다. 입력도 출력 버퍼에서 읽으므로 두 번째 버퍼는 비워 둡니다. 출력 dtype은 입력의 dtype이므로 `oDtype`을 함께 지정하지 않습니다. 또한 다른 `Node`가 원래 입력값을 사용하는지도 확인합니다.

### 6.3 여러 스레드의 결과 합산

여러 스레드가 같은 출력 위치에 쓰면 결과가 덮어써질 수 있습니다. `Activation`은 스레드마다 다른 출력 원소를 계산하므로 이 충돌이 없지만, `Argmax` 커널은 여러 스레드가 출력값 하나를 함께 계산합니다. 이런 연산은 각 스레드의 중간 결과를 모아 한 스레드가 최종 값을 쓰게 합니다. 같은 워크그룹에서 중간 결과를 공유할 때는 필요한 값이 모두 준비된 뒤 읽도록 커널 안에서 동기화합니다. `Argmax`는 중간 결과를 합친 뒤 워크그룹의 0번 스레드만 해당 행의 결과 `outIdx[row]`에 씁니다.

`Argmax`의 각 스레드는 자신이 찾은 최댓값과 위치를 공유 메모리에 저장합니다. `barrier()`로 필요한 값이 모두 준비된 뒤 비교합니다. 비교가 끝나면 0번 스레드만 최종 결과를 출력에 씁니다.

```glsl
sMax[tid] = bestVal;
sIdx[tid] = bestIdx;
barrier();

// ... 중간 결과를 비교합니다. 각 비교 단계에서도 barrier()를 호출합니다.

if (tid == 0u) outIdx[row] = sIdx[0];
```
GLSL의 `barrier()`는 같은 워크그룹의 스레드를 동기화합니다. [출력 배리어](#52-출력-버퍼-동기화)의 `.barrier(...)`는 앞뒤 GPU 명령의 버퍼 접근을 동기화합니다. 여기서 `barrier()`는 중간 결과를 읽을 시점을 맞추고, 마지막 `if`문이 최종 결과를 쓰는 스레드를 하나로 정합니다.

### 6.4 여러 커널의 명령 기록

한 `Node`에서 여러 커널을 실행할 때도 앞 커널의 결과를 다음 커널이 읽는 단계 사이에 필요한 배리어를 기록합니다. 다음 작업이 계산 대신 복사라면 `COMPUTE_READ` 대신 복사 작업의 읽기에 맞는 동기화 종류를 지정해야 합니다.

<a id="53-바뀌는-값을-커널에-넘기는-방법"></a>

### 6.5 바뀌는 값을 커널에 넘기는 방법

엔진은 기록한 GPU 명령을 재사용하므로 `prepare()`와 `run()`은 명령을 기록하거나 다시 기록할 때만 호출됩니다. `run()`에서 적은 푸시 상수도 다시 기록할 때까지 그 값 그대로입니다. 그래서 호출 사이에 바뀌는 값은 다음 세 방법 중 하나로 커널에 넘깁니다.

| | 입력 텐서 | 푸시 상수 | CPU가 쓰는 버퍼 |
|---|---|---|---|
| 넘기는 방법 | 노드에 입력 슬롯을 두고 [모델 입력](../03-usage/neural-net.md#1-모델-입력과-출력)과 연결 | 값을 받는 메서드로 저장하고 `run()`에서 `setPushConstants()`로 기록 | `HOST_VISIBLE` 버퍼를 커널에 바인딩하는 메서드로 넘기고, CPU가 `map()`으로 내용을 씀 |
| 노드에 필요한 것 | 입력 슬롯 | 값을 받아 재기록을 요청하는 메서드 | 바인딩할 버퍼를 받는 메서드 |
| 값을 바꿀 때 | 같은 `Tensor`에 새 값을 넣음 | 그 메서드가 `invalidateCommandBuffer()`로 재기록 요청 | `sync()`로 이전 추론의 완료를 기다린 뒤 씀 |
| 비용 | 스테이징 버퍼(staging buffer)를 거치는 업로드 | 재기록 | 완료 대기 |
| 담을 수 있는 것 | 텐서 | 작은 값 | 구조체, 마스크, 인덱스 표 |
| 알맞은 경우 | 매 호출 바뀌는 값 | 잘 바뀌지 않는 값 | 잘 바뀌지 않는 값, 매 단계 완료를 기다리는 루프 |
| 예 | GPT-2의 `inTokenIds` | `Rope::setGridWidth()` | Gemma3의 `decoder.setCausalMask()` |

**입력 텐서**는 그래프의 일부라 엔진이 업로드와 기록 재사용을 처리합니다. 형상과 버퍼가 그대로면 값만 바꿔도 다시 기록하지 않습니다.

**푸시 상수**는 값이 명령 안에 들어가므로 값을 바꾸려면 명령을 다시 기록합니다. 값을 받는 메서드는 값이 실제로 바뀔 때만 재기록을 요청합니다.

```cpp
inline void Rope::setGridWidth(uint32_t width)
{
    if (width == gridWidth_)
        return;
    gridWidth_ = width;
    ownedNet_->invalidateCommandBuffer();
}
```

특수화 상수로 들어가는 설정을 바꾸는 메서드도 같은 방식입니다. 재기록할 때 `prepare()`가 다시 호출되어 파이프라인을 새로 고릅니다.

**CPU가 쓰는 버퍼**는 바인딩이 그대로이므로 내용을 바꿔도 다시 기록하지 않습니다. 버퍼를 받는 메서드는 첫 호출 전에 부릅니다. GPU가 그 버퍼를 아직 읽고 있을 수 있으므로 쓰기 전에 모델의 `sync()`로 이전 추론의 완료를 기다립니다. 이 대기 동안 CPU와 GPU가 함께 일하지 못하므로 자주 바뀌는 값에는 맞지 않습니다. LLM 디코드 루프처럼 매 단계 결과를 읽느라 어차피 기다리는 경우에는 추가 비용이 거의 없습니다.

```cpp
sync();   // The GPU may still be reading the masks.
vai::writeCausalMask(causalMask, causalBits, blockEnd);
vai::writeCausalMask(localMask, causalBits, blockEnd, modelCfg.slidingWindow);
```

<a id="6-결과-확인하기"></a>

## 7. 지원 조건과 반복 실행 검증하기

빌드한 뒤 다음을 확인합니다.

- 지원하는 형상과 dtype 조합으로 실행합니다.
- 최소 크기와 워크그룹 크기의 배수가 아닌 입력을 확인합니다. 예제 커널은 원소 수 1, 256, 257로 경계를 확인할 수 있습니다.
- 선택한 계산식의 경계값을 확인합니다. ReLU는 음수, 0, 양수를 입력해 결과를 비교합니다.
- 같은 그래프를 반복 실행하고, 입력 형상을 바꾼 뒤에도 결과를 비교합니다.
- 출력 공유, 제자리 연산, 임시 `Tensor`가 있으면 해당 경로도 확인합니다.
