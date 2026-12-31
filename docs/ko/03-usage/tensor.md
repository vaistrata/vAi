# 텐서(Tensor)

텐서(tensor)는 입력, 가중치, 중간 결과와 출력을 담는 핸들입니다.

Llama에서는 입력 토큰 ID `[T]`, 노드 슬롯의 가중치, 다음 토큰 ID `[1]`을 `Tensor`로 다룹니다.

<a id="1-핸들"></a>

<a id="62-공유-데이터-변경"></a>

## 1. 형상과 공유 저장소

`Tensor`는 형상(shape)과 dtype, 시작 위치인 오프셋(offset)을 제공합니다. 실제 데이터 저장소는 핸들끼리 공유합니다.

```cpp
vai::Tensor tokenIds({4});
vai::Tensor shared = tokenIds;
vai::Tensor batched = tokenIds.reshape({1, 4});
```

복사, `reshape()`, `view()`로 만든 핸들은 같은 저장소를 가리킵니다. 한쪽에서 데이터를 바꾸면 다른 쪽에도 반영됩니다. 형상과 오프셋은 핸들마다 따로 있습니다.

| 속성 | 의미 |
|---|---|
| 형상 | 축의 개수와 각 축의 크기. `numElements()`는 전체 원소 수, `numBytes()`는 바이트 크기를 돌려줍니다. |
| dtype | `Dtype::Fp32` 또는 `Dtype::Fp16`. [양자화 가중치](#23-양자화-dtype)에는 `Dtype::Qint8`과 `Dtype::Qint4`를 씁니다. 생성할 때 정하며 바꿀 수 없습니다. 다른 dtype이 필요하면 새 텐서를 만듭니다. |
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

`tokenCount`, `rows`, `cols`는 각 축의 크기입니다. CPU 메모리는 값을 넣거나 파일에서 읽을 때, GPU 버퍼는 모델이 실행을 준비할 때 확보합니다.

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

목표 dtype을 `Dtype::Qint8` 또는 `Dtype::Qint4`로 지정하면 읽으면서 양자화합니다. 2차원 이상이고 마지막 축 `K`가 32의 배수인 항목이 아니면 FP16으로 읽습니다. 양자화 텐서의 구조와 제약은 [2.3 양자화 dtype](#23-양자화-dtype)에 있습니다.

```cpp
vai::Tensor quantized(ckpt["model.layers.0.mlp.down_proj.weight"], vai::Dtype::Qint8);
```

### 2.3 양자화 dtype

`Dtype::Qint8`과 `Dtype::Qint4`는 값을 양자화해 저장합니다. 양자화 텐서는 2차원 이상이고 마지막 축의 크기 `K`가 32(`quantizeBlock`)의 배수여야 합니다. 가중치는 `[N, K]`입니다. 한 버퍼에 모든 원소의 quant를 먼저 두고, 그 뒤에 행 방향으로 원소 32개 블록마다 FP16 scale을 하나씩 둡니다. 원소의 값은 quant에 그 블록의 scale을 곱한 값입니다.

| dtype | quant | 원소 32개 블록의 바이트 |
|---|---|---|
| `Dtype::Qint8` | 부호 있는 8비트 정수 | 34 |
| `Dtype::Qint4` | 4비트 정수 | 18 |

양자화 dtype에는 고정된 원소 크기가 없습니다. `bytesPerElement()`는 0을 돌려주고, `numBytes()`는 scale을 포함한 크기를 `tensorBytes()`로 계산합니다.

scale 하나가 덮는 원소 수가 다르거나 scale마다 오프셋(offset)을 두는 양자화 dtype은 `qDtype()`으로 만듭니다. 돌려받은 값도 `Dtype`이므로 `Dtype`을 받는 곳에 그대로 넘깁니다.

```cpp
const vai::Dtype wide = vai::qDtype(vai::Dtype::Qint8, 128);              // scale 하나가 원소 128개
const vai::Dtype withOffset = vai::qDtype(vai::Dtype::Qint4, 32, true);   // scale마다 FP16 오프셋

vai::Tensor weight(ckpt["model.layers.0.mlp.down_proj.weight"], wide);
```

| 인자 | 의미 |
|---|---|
| 이름 | `Dtype::Qint8` 또는 `Dtype::Qint4`. quant의 비트 수를 정합니다. |
| `elemPerScale` | 행에서 scale 하나가 덮는 원소 수. 8의 배수이고, `K`는 이 수의 배수여야 합니다. `K`와 같으면 행마다 scale이 하나입니다. |
| `offset` | `true`이면 scale 옆에 FP16 오프셋을 하나씩 둡니다. 원소의 값은 scale × quant + 오프셋입니다. 기본값은 `false`입니다. |

`Dtype::Qint8`과 `Dtype::Qint4`는 `elemPerScale`이 32이고 오프셋이 없는 dtype입니다.

양자화 텐서는 실수 데이터에서 만들고, 만든 뒤에는 그대로 씁니다.

- **체크포인트에서 읽기**: `Tensor(SafetensorRef, Dtype)`와, 체크포인트 항목(`SafetensorRef`)을 받는 `concat()`, `slice()`는 파일의 실수 텐서를 읽으면서 양자화합니다. 구간별로 읽으므로 실수 데이터 전체를 메모리에 두지 않습니다. 양자화 dtype으로 담을 수 없는 항목, 곧 1차원이거나 마지막 축 `K`가 `elemPerScale`의 배수가 아닌 항목은 FP16으로 읽습니다.
- **값 넣기**: `<<`와 `setData()`는 메모리에 있는 실수 값을 양자화합니다.
- **실수 텐서 변환**: `convert(tensor, dtype)`는 CPU 데이터가 있는 실수 텐서를 양자화한 새 텐서를 돌려줍니다. 담을 수 없는 형상은 FP16으로 바꿉니다.
- **유한하지 않은 값**: NaN과 무한대는 양자화할 수 없습니다. 이런 값을 읽거나 넣으면 `std::runtime_error`를 던집니다.

**양자화 텐서는 quant와 scale을 그대로 두는 연산을 받습니다.** `split()`과 멤버 `concat()`은 실수 텐서처럼 첫 번째 축을 기준으로 동작하고, `reshape()`는 2차원 이상이고 마지막 축이 `elemPerScale`의 배수인 형상을 받습니다. 이 연산들은 quant와 scale을 그대로 옮기거나 공유하며, 다시 양자화하지 않습니다. `view()`도 같은 형상을 받습니다. 시작 위치는 텐서의 처음에서 `elemPerScale`의 두 배(`Qint8`과 `Qint4`는 64)의 배수만큼 떨어진 원소이고, 오프셋이 있는 dtype은 `elemPerScale`의 배수면 됩니다. `view()`로 만든 텐서는 그 행들의 quant와 scale을 제자리에서 읽으며, 이 텐서를 읽는 노드는 두 위치를 모두 이 텐서에서 받습니다. `permute()`와 `setRawData()`는 양자화 텐서를 받지 않으며, 양자화 텐서를 다시 실수 dtype(`Fp32`, `Fp16`)으로 바꾸지 않습니다.

양자화 dtype은 가중치와 KV 캐시를 위한 것입니다. [`Linear`](../06-nodes.md#linear)와 [`TokenEmbedding`](../06-nodes.md#tokenembedding)은 `weight` 슬롯의 양자화 텐서를 읽습니다. [`CacheManager`](../06-nodes.md#cachemanager)는 `kvCacheDtype`이 양자화 dtype이면 캐시의 행을 쓰면서 양자화합니다. 4비트 캐시는 8비트 캐시보다 품질 손실이 큽니다. 모델의 `wDefaultDtype`과 `oDefaultDtype`은 실수 dtype이어야 합니다.

<a id="3-값-넣기"></a>

## 3. 값 넣기와 GPU 업로드

### 3.1 실수 변환과 바이트 복사

`setData()`는 값의 타입에 따라 동작합니다. `float`과 FP16 비트(`uint16_t`) 값은 텐서의 dtype으로 변환하고, 정수(`int32_t`, `uint32_t`)는 `Fp32` 텐서에 바이트 그대로 둡니다. `tensor << values`는 `tensor.setData(values)`와 같습니다.

```cpp
vai::Tensor values({4}, vai::Dtype::Fp16);
values.setData({1.f, 2.f, 3.f, 4.f});   // FP32 값을 FP16으로 변환
```

Llama의 토큰 ID는 정수로 넣습니다. `ids`는 토크나이저가 반환한 비어 있지 않은 `std::vector<uint32_t>`입니다.

```cpp
vai::Tensor tokenIds({static_cast<uint32_t>(ids.size())});
tokenIds << ids;
```

이 텐서의 dtype은 기본값인 `Fp32`이지만, ID를 실수로 변환하지 않습니다. 4바이트 원소 공간에 정수 바이트를 보관하고 토큰을 처리하는 노드가 정수로 읽습니다.

- 값의 개수는 텐서의 원소 수와 같아야 합니다.
- `setData(std::move(values))`는 변환이 필요 없으면 벡터를 복사하지 않고 넘겨받습니다.
- `setRawData(pointer)`는 값을 복사하지 않고 포인터만 보관합니다. `sizeof(T)`가 텐서의 원소 크기와 같아야 하고, 다른 값을 넣거나 텐서가 사라질 때까지 그 메모리를 유지해야 합니다.
- 값을 넣는 함수는 오프셋이 0인 텐서에만 사용합니다.

### 3.2 업로드 시점

값을 넣거나 슬롯에 대입하는 것만으로 GPU에 업로드되지는 않습니다. 모델을 호출할 때 필요한 데이터를 업로드합니다.

| 데이터 | 업로드 | 업로드 뒤 CPU 사본 |
|---|---|---|
| 가중치 등 로더가 채운 슬롯의 CPU 데이터 | 첫 호출 | 제거 |
| 입력 | 호출할 때 바뀐 값만 | 유지 |

가중치를 CPU에서 재배열하거나 결합하는 작업은 첫 호출 전에 끝냅니다. 같은 입력 텐서에 새 값을 넣으면 같은 GPU 버퍼로 업로드합니다.

<a id="4-host-전용-연산"></a>

## 4. 형상 변경과 데이터 복사

| 연산 | 기능 | 데이터 |
|---|---|---|
| `reshape()` | 원소 수를 유지하며 형상 변경 | 원본과 공유 |
| `view()` | 형상과 오프셋으로 일부 구간 지정 | 원본과 공유 |
| `permute()` | 축 순서에 맞춰 데이터 재배열 | 새로 복사. CPU 데이터 필요 |
| `split()` | 첫 번째 축을 기준으로 나눔 | 조각마다 새로 복사. CPU 데이터 필요 |
| `concat()` | 첫 번째 축을 기준으로 결합 | 새로 복사. CPU 데이터 필요 |

[양자화 텐서](#23-양자화-dtype)는 `reshape()`, `split()`, `concat()`과 scale 단위 행의 `view()`를 받습니다. `permute()`는 실수 dtype의 텐서에만 씁니다.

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

결합하는 텐서의 dtype과 첫 번째 축을 제외한 크기는 같아야 합니다. 축을 바꾸거나 다시 나누는 API는 다음처럼 사용합니다. 아래 변환은 Llama 로더에 없는 사용법 예제입니다.

```cpp
vai::Tensor transposed = gate.permute(1, 0);
auto [gatePart, upPart] = gateUp.split(gate.shape()[0]);
```

일부 구간을 공유해도 되는 경우에는 `split()` 대신 `view()`로 복사를 피할 수 있습니다. 공유 저장소의 데이터를 바꾸면 모든 핸들에 반영됩니다.

<a id="5-결과-읽기"></a>

<a id="6-주의"></a>

## 5. 결과 읽기와 수명

### 5.1 GPU 결과를 CPU에서 읽기

모델 호출이 반환할 때 GPU 계산이 끝나지 않았을 수 있습니다. `getData<T>()`는 계산 완료와 다운로드를 기다린 뒤 값을 `std::vector<T>`로 복사해 돌려줍니다. `downloadToHost()`는 값을 돌려주지 않고 다운로드만 수행합니다.

다음은 가중치가 준비된 Llama 모델 `net`을 호출하고 결과 토큰을 읽는 예입니다.

```cpp
vai::Tensor nextTokenId;
net({{"inTokenIds", tokenIds}}, {{"nextTokenId", &nextTokenId}});

const std::vector<uint32_t> ids = nextTokenId.getData<uint32_t>();
uint32_t token = ids[0];
```

`T`가 `float`이 아니면 결과의 실제 저장 형식과 맞아야 합니다. Llama의 `TopKSampling`은 토큰 ID를 정수로 저장하므로 `getData<uint32_t>()`를 씁니다. 실수 결과는 기본값인 `getData<float>()`로 읽으며, FP16 결과는 FP32로 변환해 돌려줍니다.

- `getData()`, `getRawData()`, `downloadToHost()`는 모델 실행의 출력으로 받은 텐서에 사용합니다.
- 같은 결과를 다시 읽으면 다시 다운로드하지 않고 CPU 사본을 씁니다.
- `getRawData<T>()`는 값을 복사하거나 변환하지 않고 CPU 사본의 포인터를 돌려줍니다. `sizeof(T)`가 원소 크기와 같아야 하고, 포인터는 그 사본이 바뀌거나 해제되면 사용할 수 없습니다.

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

`getData()`가 돌려준 벡터는 사본이므로 원소가 여러 개인 결과도 그대로 보관할 수 있습니다.

<a id="63-모델과-버퍼의-수명"></a>

### 5.3 모델과 버퍼의 수명

출력을 읽는 동안에는 그 결과를 만든 모델을 유지합니다.

모든 핸들이 사라지면 GPU 버퍼는 버퍼 풀로 돌아가 이후 요청에서 재사용됩니다.
