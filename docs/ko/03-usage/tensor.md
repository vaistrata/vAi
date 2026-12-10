# 텐서(Tensor)

텐서(tensor)는 입력, 가중치, 중간 결과와 출력을 담는 핸들입니다. [vAi의 구조](README.md#1-어떻게-동작하는가)에서 같은 GPU 버퍼를 가리키는 명령을 재사용할 수 있는 이유를 데이터 관점에서 설명합니다.

Llama에서는 입력 토큰 ID `[T]`, 노드 슬롯의 가중치, 다음 토큰 ID `[1]`을 `Tensor`로 다룹니다. 슬롯 접근은 [노드](node.md#3-슬롯-값-읽고-쓰기), 저장소와 버퍼의 구현은 [엔진 내부](../07-engine/tensor.md)에 있습니다.

<a id="1-핸들"></a>

<a id="62-공유-데이터-변경"></a>

## 1. 형상과 공유 저장소

`Tensor`는 형상(shape)과 dtype, 시작 위치인 오프셋(offset)을 제공합니다. 실제 데이터 저장소는 핸들끼리 공유합니다.

```cpp
vai::Tensor tokenIds({4});
vai::Tensor shared = tokenIds;
vai::Tensor batched = tokenIds.reshape({1, 4});
```

복사, `reshape()`, `view()`로 만든 핸들은 같은 저장소를 가리킵니다. 한쪽에서 데이터를 바꾸면 다른 쪽에도 반영됩니다. 형상과 오프셋은 핸들마다 따로 가집니다.

| 속성 | 의미 |
|---|---|
| 형상 | 축의 개수와 각 축의 크기. `numElements()`는 전체 원소 수, `numBytes()`는 바이트 크기를 돌려줍니다. |
| dtype | `Dtype::Fp32` 또는 `Dtype::Fp16`. 생성할 때 정하며 바꿀 수 없습니다. 다른 dtype이 필요하면 새 텐서를 만듭니다. |
| 오프셋 | 저장소에서 읽기 시작할 위치. 바이트가 아닌 원소 단위입니다. |

Llama의 [가중치 로더](../../../models/production/llama3/meta-weights.h)는 출력 `Linear`와 토큰 임베딩의 가중치를 공유합니다. 다음 대입은 가중치 데이터를 새로 복사하지 않습니다.

```cpp
net.lmHead["weight"] = net.embedding["weight"];
```

데이터는 CPU 메모리, GPU 버퍼 또는 둘 다에 있을 수 있습니다.

| 상태 | 확인 |
|---|---|
| 저장소가 없는 빈 핸들 | `Tensor()` 또는 `dtype() == Dtype::None` |
| 형상과 dtype이 정해짐. 데이터는 아직 없을 수 있음 | `validShape()` |
| CPU 데이터가 있음 | `hasHostData()` |
| GPU 버퍼가 바인딩됨 | `gpuBufferBound()` |
| 모델 실행의 결과로 받은 저장소 | `lastSubmission().second != 0` |

<a id="2-만들기"></a>

## 2. 입력과 가중치 텐서 만들기

<a id="21-shape-지정"></a>

### 2.1 형상 지정

```cpp
vai::Tensor tokenIds({tokenCount});   // 기본 dtype: Fp32
vai::Tensor values({rows, cols}, vai::Dtype::Fp16);
vai::Tensor nextTokenId;              // 출력 받을 빈 핸들
```

`tokenCount`, `rows`, `cols`는 각 축의 크기입니다. 텐서 생성과 데이터 메모리 확보는 별개입니다. CPU 메모리는 값을 넣거나 파일에서 읽을 때, GPU 버퍼는 모델이 실행을 준비할 때 확보합니다.

### 2.2 체크포인트에서 만들기

`vai::Checkpoint`는 폴더의 `.safetensors` 파일을 모두 열고 키로 가중치를 찾습니다. 파일이 여러 개로 나뉘어 있어도 같은 코드로 읽습니다. 다음은 Llama 3.2 1B의 임베딩 가중치를 읽는 예입니다.

```cpp
vai::Checkpoint ckpt(VAI_DATA_DIR "/ckpts/llama3/meta/3.2-1B");

vai::Tensor weight(ckpt["model.embed_tokens.weight"]);
vai::Tensor half(ckpt["model.embed_tokens.weight"], vai::Dtype::Fp16);
```

목표 dtype이 파일과 다르면 읽으면서 변환합니다.

| 파일 형식 | 목표 dtype을 생략했을 때 | 변환 |
|---|---|---|
| F32 | `Dtype::Fp32` | 목표 dtype에 따라 변환 |
| F16 | `Dtype::Fp16` | 목표 dtype에 따라 변환 |
| BF16 | `Dtype::Fp32` | FP32 또는 지정한 FP16으로 변환 |

BF16은 `Tensor`의 dtype으로 쓰지 않습니다. 노드는 슬롯에 들어온 텐서의 dtype을 읽습니다. Llama 로더는 일반 가중치를 모델의 `wDefaultDtype`으로, 정규화 계수를 FP32로 읽습니다.

```cpp
const vai::Dtype wDt = net.config().wDefaultDtype;
net.embedding["weight"] = vai::Tensor(ckpt["model.embed_tokens.weight"], wDt);
```

형상을 맞추는 연산은 [형상 변경과 데이터 복사](#4-형상-변경과-데이터-복사), 전체 로더 작성법은 [커스텀 모델 작성](../05-build/models.md#3-가중치-로더-작성하기)에 있습니다.

<a id="3-값-넣기"></a>

## 3. 값 넣기와 GPU 업로드

### 3.1 실수 변환과 바이트 복사

`setFloats()`는 FP32 값을 받아 텐서의 dtype으로 변환합니다. `setData<T>()`는 변환 없이 바이트를 복사합니다.

```cpp
vai::Tensor values({4}, vai::Dtype::Fp16);
values.setFloats({1.f, 2.f, 3.f, 4.f});   // FP32 값을 FP16으로 변환
```

Llama의 토큰 ID는 정수 바이트로 넣습니다. `ids`는 토크나이저가 반환한 비어 있지 않은 `std::vector<uint32_t>`입니다.

```cpp
vai::Tensor tokenIds({static_cast<uint32_t>(ids.size())});
tokenIds.setData(ids.data());
```

이 텐서의 dtype은 기본값인 `Fp32`이지만, `setData()`는 ID를 실수로 변환하지 않습니다. 4바이트 원소 공간에 정수 바이트를 보관하고 토큰을 처리하는 노드가 정수로 읽습니다. `Tensor`에 별도의 정수 dtype이 있는 것은 아닙니다.

- `setData<T>()`의 `sizeof(T)`는 텐서의 원소 크기와 같아야 합니다. 포인터는 전체 원소를 읽을 수 있는 메모리를 가리켜야 합니다.
- `setFloats()`와 `setData()`는 오프셋이 0인 텐서에만 사용합니다.

### 3.2 업로드 시점

값을 넣거나 슬롯에 대입하는 것만으로 GPU에 업로드되지는 않습니다. 모델을 호출할 때 필요한 데이터를 업로드합니다.

| 데이터 | 업로드 | 업로드 뒤 CPU 사본 |
|---|---|---|
| 가중치 등 `persistent` 슬롯의 CPU 데이터 | 첫 호출 | 제거 |
| 입력 | 호출할 때 바뀐 값만 | 유지 |

가중치를 CPU에서 재배열하거나 결합하는 작업은 첫 호출 전에 끝냅니다. 같은 입력 텐서에 새 값을 넣으면 같은 GPU 버퍼로 업로드합니다. 이때 명령을 재사용할 수 있는 조건은 [신경망: 명령 재기록](neural-net.md#5-반복-호출과-명령-재기록)에 있습니다.

<a id="4-host-전용-연산"></a>

## 4. 형상 변경과 데이터 복사

| 연산 | 기능 | 데이터 |
|---|---|---|
| `reshape()` | 원소 수를 유지하며 형상 변경 | 원본과 공유 |
| `view()` | 형상과 오프셋으로 일부 구간 지정 | 원본과 공유 |
| `permute()` | 축 순서에 맞춰 데이터 재배열 | 새로 복사. CPU 데이터 필요 |
| `split()` | 첫 번째 축을 기준으로 나눔 | 조각마다 새로 복사. CPU 데이터 필요 |
| `concat()` | 첫 번째 축을 기준으로 결합 | 새로 복사. CPU 데이터 필요 |

`view()`는 원본과 원소 수가 달라도 됩니다.

```cpp
vai::Tensor original({8});
vai::Tensor part = original.view({3}, 3);   // 네 번째 원소부터 3개
```

GPU 버퍼가 바인딩되어 있으면 지정한 범위가 버퍼를 넘지 않는지 검사합니다. CPU 데이터의 범위는 검사하지 않습니다.

Llama의 FFN 가중치 로더는 `gate_proj`와 `up_proj` 가중치를 첫 번째 축으로 결합합니다. 다음 예제는 첫 블록의 가중치를 사용합니다.

```cpp
const std::string prefix = "model.layers.0.mlp.";
vai::Tensor gate(ckpt[prefix + "gate_proj.weight"], wDt);
vai::Tensor up(ckpt[prefix + "up_proj.weight"], wDt);
vai::Tensor gateUp = gate.concat(up);

// 로더처럼 체크포인트 항목을 바로 결합할 수도 있다
vai::Tensor same = vai::concat({
    ckpt[prefix + "gate_proj.weight"],
    ckpt[prefix + "up_proj.weight"],
}, wDt);
```

결합하는 텐서의 dtype과 첫 번째 축을 제외한 크기는 같아야 합니다. 축을 바꾸거나 다시 나누는 API는 다음처럼 사용합니다. 아래 변환은 사용법 예제이며 Llama 로더의 추가 단계는 아닙니다.

```cpp
vai::Tensor transposed = gate.permute(1, 0);
auto [gatePart, upPart] = gateUp.split(gate.shape()[0]);
```

일부 구간을 공유해도 되는 경우에는 `split()` 대신 `view()`로 복사를 피할 수 있습니다. 공유 저장소의 변경은 모든 핸들에 반영됩니다([형상과 공유 저장소](#1-형상과-공유-저장소)).

<a id="5-결과-읽기"></a>

<a id="6-주의"></a>

## 5. 결과 읽기와 수명

### 5.1 GPU 결과를 CPU에서 읽기

모델 호출이 반환할 때 GPU 계산이 끝나지 않았을 수 있습니다. `getData<T>()`는 계산 완료와 다운로드를 기다린 뒤 CPU 데이터의 포인터를 돌려줍니다. `downloadToHost()`는 포인터를 돌려주지 않고 다운로드만 수행합니다.

다음은 가중치가 준비된 Llama 모델 `net`을 호출하고 결과 토큰을 읽는 예입니다.

```cpp
vai::Tensor nextTokenId;
net({{"inTokenIds", tokenIds}}, {{"nextTokenId", &nextTokenId}});

const uint32_t* ids = nextTokenId.getData<uint32_t>();
uint32_t token = ids[0];
```

`T`는 결과의 실제 저장 형식과 맞아야 합니다. Llama의 `TopKSampling`은 토큰 ID를 정수로 저장하므로 `getData<uint32_t>()`를 씁니다. 실수 결과를 읽는 노드는 그 형식에 맞춰 읽습니다.

- `getData()`와 `downloadToHost()`는 모델 실행의 출력으로 받은 텐서에 사용합니다.
- 같은 결과를 다시 읽으면 다시 다운로드하지 않고 CPU 사본을 씁니다.
- 반환한 포인터는 텐서의 CPU 사본을 가리킵니다. 그 사본이 바뀌거나 해제되면 사용할 수 없습니다.

결과를 다른 GPU 연산에 넘길 때는 다운로드하지 않고 해당 텐서를 입력으로 넘길 수 있습니다.

<a id="61-결과-덮어쓰기"></a>

### 5.2 결과 덮어쓰기

```cpp
vai::Tensor saved = nextTokenId;   // 같은 저장소를 가리킴
```

핸들 복사는 이전 결과를 따로 보관하지 않습니다. 반복 호출에서 같은 출력 저장소를 사용하면 다음 결과가 이전 결과를 덮어쓸 수 있습니다. 이전 결과가 필요하면 다음 호출 전에 CPU 값으로 복사합니다.

```cpp
uint32_t savedToken = nextTokenId.getData<uint32_t>()[0];
net.decode(&nextTokenId);
```

원소가 여러 개인 결과는 읽은 값들을 별도 배열이나 벡터에 복사합니다.

<a id="63-모델과-버퍼의-수명"></a>

### 5.3 모델과 버퍼의 수명

출력을 읽는 동안에는 그 결과를 만든 모델을 유지합니다.

모든 핸들이 사라지면 GPU 버퍼는 버퍼 풀로 돌아가 이후 요청에서 재사용됩니다. 핸들이 사라지는 것과 GPU 메모리가 해제되는 것은 별개입니다.
