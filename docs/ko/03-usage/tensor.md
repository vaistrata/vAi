# 텐서(Tensor)

`Tensor`는 입력, 가중치, 중간 결과, 출력을 담는 핸들입니다. 노드의 슬롯에 들어가며, 슬롯 이름으로 읽고 씁니다.

```cpp
linear["weight"]    // Tensor&    슬롯에 든 Tensor
linear.slot("out0") // NodeSlot&  연결에 쓰는 슬롯
```

슬롯을 다루는 방법은 [노드: 값 읽기와 슬롯 접근](node.md#22-값-읽기와-슬롯-접근)에, 저장소와 버퍼의 구현은 [엔진 내부: 텐서 저장소와 버퍼](../07-engine/tensor.md)에 있습니다.

## 1. 핸들

`Tensor`는 Shape, Dtype, 시작 위치(Offset)를 가진 핸들이고, 실제 데이터 저장소는 핸들끼리 공유합니다. `Tensor`를 복사하거나 `reshape()`, `view()`로 새 `Tensor`를 만들면 데이터는 복사되지 않고 같은 저장소를 가리킵니다.

```cpp
Tensor a({M, N});                // Fp32, Shape: [M, N]
Tensor b = a;                    // a와 같은 저장소
Tensor c = a.reshape({M * N});   // Shape만 다르고 저장소는 같다
```

공유한 저장소의 데이터가 바뀌면 그 저장소를 가리키는 모든 `Tensor`에 반영됩니다. Shape와 Offset은 핸들마다 따로 가집니다.

- **Shape**: 차원과 각 차원의 크기입니다. `numElements()`는 전체 원소 수, `numBytes()`는 바이트 크기를 돌려줍니다.
- **Dtype**: `Dtype::Fp32` 또는 `Dtype::Fp16`입니다. 만들 때 정하며 바꿀 수 없습니다. 다른 Dtype이 필요하면 새 `Tensor`를 만듭니다.
- **Offset**: 저장소에서 읽기 시작할 위치입니다. 바이트가 아닌 원소 단위입니다.

`Tensor`의 데이터는 CPU가 쓰는 Host 메모리, GPU가 쓰는 Device 버퍼, 또는 둘 다에 있을 수 있습니다. 상태는 다음 함수로 확인합니다.

| 상태 | 뜻 | 확인 |
|---|---|---|
| 빈 핸들 | 저장소가 없는 초기 상태 | `Tensor()` 또는 `dtype() == Dtype::None` |
| 형상 지정 | Shape와 Dtype이 정해진 상태. 데이터는 아직 없을 수 있음 | `validShape() == true` |
| Host 데이터 | CPU에서 읽을 데이터가 있는 상태 | `hasHostData() == true` |
| Device 버퍼 | GPU가 쓸 버퍼가 연결된 상태 | `gpuBufferBound() == true` |
| 실행 결과 | 모델 실행의 출력으로 받은 상태 | `lastSubmission().second != 0` |

## 2. 만들기

### 2.1 Shape 지정

```cpp
Tensor x({M, N});                  // 기본 Dtype: Fp32
Tensor y({H, W}, Dtype::Fp16);
Tensor empty;                      // 빈 핸들
```

`Tensor`를 만드는 것과 메모리를 확보하는 것은 별개입니다. Host 메모리는 값을 넣거나 파일에서 읽을 때 확보하고, Device 버퍼는 모델이 실행을 준비할 때 확보합니다.

### 2.2 체크포인트에서 만들기

가중치는 `vai::Checkpoint`로 체크포인트 폴더를 열고 키로 읽습니다. 폴더의 `.safetensors` 파일을 모두 열기 때문에 가중치가 여러 파일에 나뉘어 있어도 같은 코드로 읽습니다.

```cpp
vai::Checkpoint ckpt(VAI_DATA_DIR "/ckpts/mnist/jroot");

Tensor w(ckpt["fc.weight"]);                  // 파일의 Dtype을 따른다
Tensor half(ckpt["fc.weight"], Dtype::Fp16);  // Fp16으로 변환해 읽는다
```

목표 Dtype이 파일의 데이터 타입과 다르면 읽으면서 변환합니다.

| 파일 데이터 타입 | 목표 Dtype을 정하지 않았을 때 | 변환 |
|---|---|---|
| F32 | `Dtype::Fp32` | 목표 Dtype에 따라 변환 |
| F16 | `Dtype::Fp16` | 목표 Dtype에 따라 변환 |
| BF16 | `Dtype::Fp32` | Fp32 또는 지정한 Fp16으로 변환 |

BF16은 `Tensor`의 Dtype으로 쓰지 않습니다.

가중치의 Dtype은 `Tensor`가 정하고, 노드는 슬롯에 들어온 `Tensor`의 Dtype을 읽습니다. 제공 모델의 로더는 가중치를 모델의 `wDefaultDtype`으로, 정규화 계수를 Fp32로 읽습니다.

```cpp
const vai::Dtype wDt = net.config().wDefaultDtype;
linear["weight"] = Tensor(ckpt["fc.weight"], wDt);
```

체크포인트의 형상이 노드가 요구하는 형상과 다르면 [Host 전용 연산](#4-host-전용-연산)으로 맞춥니다. 로더를 작성하는 방법은 [커스텀 모델 작성](../05-build/models.md#3-가중치-불러오기)에서 다룹니다.

## 3. 값 넣기

`setFloats()`는 Fp32 값을 받아 `Tensor`의 Dtype으로 변환해 넣고, `setData<T>()`는 바이트를 변환 없이 복사합니다.

```cpp
// Fp32 값을 Fp16으로 변환해 넣는다
std::vector<float> pixels(28 * 28);
Tensor img({1, 28, 28}, Dtype::Fp16);
img.setFloats(pixels);

// 정수 바이트를 그대로 넣는다
std::vector<int32_t> tokenIds = {101, 102, 103};
Tensor tokens({static_cast<uint32_t>(tokenIds.size())});
tokens.setData(tokenIds.data());
```

- `setData<T>()`의 `sizeof(T)`는 `Tensor`의 원소 크기와 같아야 합니다. 포인터는 전체 원소를 읽을 수 있는 메모리를 가리켜야 합니다.
- 두 함수 모두 Offset이 0인 `Tensor`에만 쓸 수 있습니다.

**슬롯에 넣거나 바꾼 값은 모델을 호출할 때 GPU에 올라갑니다.**

- 가중치(`persistent` 슬롯)는 첫 호출에서 올라가고, 올린 뒤 Host 사본은 지워집니다. 그래서 가중치를 고치는 Host 전용 연산은 첫 호출 전에 끝냅니다.
- 입력은 호출할 때마다 바뀐 값만 올라가고 Host 사본은 남습니다. 같은 `Tensor`에 새 값을 넣고 다시 호출하면 같은 Device 버퍼로 올라갑니다.

입력 값을 바꿔도 기록이 재사용되는 조건은 [신경망: 기록 재사용](neural-net.md#7-기록-재사용)에 있습니다.

## 4. Host 전용 연산

다음 연산은 주로 가중치를 읽은 뒤 노드가 요구하는 형상으로 바꿀 때 씁니다.

| 연산 | 기능 | 데이터 |
|---|---|---|
| `reshape()` | 원소 수를 유지하며 Shape 변경 | 원본과 공유 |
| `view()` | Shape와 Offset을 정해 일부 구간을 가리킴 | 원본과 공유 |
| `permute()` | 축 순서를 바꿔 데이터 재배열 | 새로 복사 |
| `split()` | 첫 번째 축을 기준으로 나눔 | 조각마다 새로 복사 |
| `concat()` | 첫 번째 축을 기준으로 이어 붙임 | 새로 복사 |

`view()`는 원본과 원소 수가 달라도 됩니다.

```cpp
Tensor original({8}, Dtype::Fp32);
Tensor part = original.view({3}, 3);   // 네 번째 원소부터 3개
```

Device 버퍼가 연결되어 있으면 `view()`는 지정한 범위가 버퍼를 넘지 않는지 검사합니다. Host 데이터의 범위는 검사하지 않습니다.

**`permute()`, `split()`, `concat()`**은 Host 데이터를 새로 복사합니다. Host 데이터가 있어야 실행됩니다.

```cpp
// 축 순서 변경
Tensor transposed = Tensor(ckpt["attn.c_attn.weight"], wDt).permute(1, 0);

// 첫 번째 축을 Q, K, V 구간으로 분할
auto [q, k, v] = Tensor(ckpt["attn.c_attn.weight"], wDt).split(D, 2 * D);

// 첫 번째 축을 기준으로 결합
Tensor gateUp = Tensor(ckpt["gate.weight"], wDt).concat(Tensor(ckpt["up.weight"], wDt));
Tensor same = vai::concat({ ckpt["gate.weight"], ckpt["up.weight"] }, wDt);   // 체크포인트에서 바로 결합
```

결합할 `Tensor`는 Dtype과 첫 번째 축을 제외한 차원 크기가 같아야 합니다. 따로 저장할 필요가 없는 구간이면 `split()` 대신 `view()`를 써서 복사를 피할 수 있습니다. 이때 원본과 저장소를 공유한다는 점에 주의합니다.

## 5. 결과 읽기

`model(...)`은 GPU에 명령을 제출하고 반환하므로, 반환한 시점에 GPU 계산이 끝나지 않았을 수 있습니다. CPU에서 결과를 쓰려면 `getData<T>()`로 읽습니다.

```cpp
Tensor out;
model({{"x", inputTensor}}, {{"y", &out}});

const float* values = out.getData<float>();
```

- `getData<T>()`는 결과를 Host로 가져올 때까지 기다린 뒤 포인터를 돌려줍니다. `downloadToHost()`는 포인터 없이 가져오기만 합니다.
- `T`는 실제 저장 형식과 맞아야 합니다.
- 같은 결과를 다시 읽으면 다시 가져오지 않고 Host 사본을 씁니다.
- 반환한 포인터는 `Tensor`의 Host 사본을 가리킵니다. 그 사본이 바뀌거나 해제되면 쓸 수 없습니다.
- 두 함수는 모델 실행의 출력으로 받은 `Tensor`에만 씁니다.

결과를 다른 GPU 연산에 넘길 때는 Host로 가져오지 않고 그 `Tensor`를 그대로 입력으로 넘길 수 있습니다.

## 6. 주의

### 6.1 결과 덮어쓰기

출력 `Tensor`를 복사하면 같은 저장소를 가리킵니다.

```cpp
Tensor saved = out;   // out과 같은 저장소
```

반복 호출에서 같은 출력 저장소를 다시 쓰면 다음 결과가 이전 결과를 덮어쓸 수 있습니다. 이전 결과를 남기려면 다음 호출 전에 `getData<T>()`로 읽은 값을 따로 복사해 둡니다.

### 6.2 공유 데이터 변경

복사, `reshape()`, `view()`로 만든 `Tensor`는 저장소를 공유합니다. 한쪽에서 데이터를 바꾸면 다른 쪽에도 반영됩니다.

### 6.3 모델과 버퍼의 수명

출력을 읽는 동안에는 그 결과를 만든 모델을 유지합니다.

모든 핸들이 사라지면 Device 버퍼는 버퍼 풀로 돌아가고, 이후 요청에서 다시 쓰입니다. 핸들이 사라지는 것과 GPU 메모리가 해제되는 것은 별개입니다.
