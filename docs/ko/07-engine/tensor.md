# 텐서 저장소와 버퍼

이 문서는 `Tensor`의 데이터 저장과 전송, GPU 버퍼의 수명과 재사용을 담당하는 내부 구현을 설명합니다.

CPU에서 넣은 입력값은 GPU 연산 전에 업로드하고, GPU 출력은 CPU에서 읽을 때 내려받습니다. 이 과정에서 여러 `Tensor`가 같은 저장소를 공유할 수 있고, 마지막 참조가 사라진 저장소의 GPU 버퍼는 풀로 돌아갑니다. 텐서를 만들고 값을 넣거나 결과를 읽는 방법은 [텐서](../03-usage/tensor.md)에서 다룹니다.

## 1. Tensor와 TensorData

`Tensor`는 핸들이고, 실제 저장소는 `TensorData`입니다.

```cpp
class TensorData
{
    HostBuffer hostData_;             // Host 데이터 (std::vector<char>)
    bool hostUploaded_ = false;       // Host 데이터가 Device에 올라갔는지
    const Dtype dtype_;               // 데이터 타입
    vai::PooledBuffer buffer_;        // Device 버퍼와 반환 책임

    std::pair<NeuralNet*, uint64_t> lastSubmission_{nullptr, 0}; // 마지막 GPU 출력의 제출 정보
    std::pair<NeuralNet*, uint64_t> hostSyncedAt_{nullptr, 0};   // Host로 내려받은 GPU 출력
};

class Tensor
{
    std::shared_ptr<TensorData> data_; // 공유 저장소
    std::vector<uint32_t> shape_;      // Shape
    uint32_t baseOffset_ = 0;          // 시작 위치 (원소 단위)
};
```

Shape와 Offset은 `Tensor`가, Host 데이터와 Device 버퍼, Dtype, 전송 상태는 `TensorData`가 가집니다. 복사, `reshape()`, `view()`는 `shared_ptr`만 늘리고 `TensorData`를 공유합니다. `permute()`, `split()`, `concat()`은 새 `TensorData`를 만들고 Host 데이터를 복사합니다.

Shape를 지정해 만들면 `std::make_shared<TensorData>(dtype)`로 저장소를 만들며, 이때 Host 데이터는 비어 있고 Device 버퍼도 없습니다. 바이트 위치는 `byteOffset()`이 Offset과 원소 크기를 곱해 계산합니다.

## 2. PooledBuffer

`TensorData` 안에서 GPU 버퍼를 보관하고 풀로 반환하는 책임은 `PooledBuffer`가 맡습니다.

`PooledBuffer`는 GPU 버퍼 핸들 `eva::Buffer`와 그 버퍼를 관리하는 `BufferPool`의 `std::shared_ptr`를 가집니다. 한 버퍼를 풀에 두 번 반환하지 않도록 복사를 금지하고 이동만 허용합니다. 그래서 `TensorData`도 복사할 수 없습니다. 이동하면 원본의 버퍼 핸들은 빈 상태가 됩니다.

```mermaid
flowchart TD
    A["Tensor A<br/>Shape A, Offset A"] -->|shared_ptr| D["TensorData"]
    B["Tensor B<br/>Shape B, Offset B"] -->|shared_ptr| D

    D --> H["HostBuffer<br/>Host 데이터"]
    D --> P["PooledBuffer<br/>Device 버퍼 반환 책임"]

    P --> G["eva::Buffer<br/>GPU 버퍼 핸들"]
    P --> O["BufferPool<br/>GPU 버퍼 관리와 재사용"]

    G -.->|release 시 반환| O
```

`PooledBuffer`가 `BufferPool`의 `shared_ptr`를 가지므로 버퍼를 쓰는 동안 풀의 수명도 유지됩니다.

## 3. 값 설정과 상태 플래그

CPU에서 텐서에 새 값을 쓰면 기존 GPU 버퍼의 내용과 달라질 수 있습니다. 엔진이 다음 호출에서 업로드 여부를 판단할 수 있도록, 값을 쓰는 함수는 데이터와 함께 전송 상태도 갱신합니다.

`setFloats()`와 `setData<T>()`는 `hostData_.resize()`로 크기를 맞춘 뒤 값을 씁니다. 기존 용량이 충분하면 다시 할당하지 않습니다. 쓴 뒤에는 다음 상태를 초기화합니다.

- `hostUploaded_ = false`: 새 Host 데이터가 아직 Device에 올라가지 않았음을 표시
- `lastSubmission_ = {nullptr, 0}`: 이전 GPU 출력 정보 해제

연결된 Device 버퍼는 그대로 둡니다.

`setFloats(std::vector<float>&&)`는 받은 벡터를 내부 임시 벡터로 이동한 뒤 Host 저장소에 기록합니다. 입력 벡터의 메모리를 그대로 인수하지 않으므로 Dtype에 따라 복사나 변환이 일어납니다.

| 플래그 | 역할 | 바뀌는 시점 |
|---|---|---|
| `hostUploaded_` | Host 데이터의 업로드 여부 | Setter에서 `false`, 입력 업로드 기록 시 `true` |
| `lastSubmission_` | 마지막 GPU 출력의 제출 정보 | GPU 출력 제출 시 갱신, Setter에서 초기화 |
| `hostSyncedAt_` | Host로 마지막에 내려받은 GPU 출력 | `downloadToHost()` 완료 시 갱신 |

## 4. 업로드

CPU에 쓴 데이터를 GPU 연산에 사용하려면 GPU 버퍼로 전송해야 합니다. 입력은 호출마다 바뀔 수 있고 가중치는 GPU에 올린 뒤 유지하므로, 두 경우의 업로드는 서로 다른 함수가 담당합니다.

### 4.1 입력

`NeuralNet::prepareInputs()`는 이번 호출의 활성 입력마다 다음을 처리합니다. `hasHostData() && !hostUploaded() && !lastSubmission().second`이면 올릴 데이터가 있는 것으로 판단합니다. Device 버퍼도 없고 올릴 데이터도 없으면 assert로 실패합니다.

1. Device 버퍼가 없으면 `requestBuffer(STORAGE | TRANSFER_SRC | TRANSFER_DST, DEVICE_LOCAL, bytes, nextPow2(bytes))`로 확보합니다.
2. `HOST_VISIBLE | HOST_COHERENT` Staging 버퍼를 풀에서 받아 `memcpy`합니다.
3. 업로드 커맨드 버퍼에 배리어와 `copyBuffer()`를 기록합니다.
4. `markHostUploaded()`로 `hostUploaded_`를 `true`로 바꿉니다. Host 사본은 남습니다.

업로드 커맨드 버퍼는 `kInputUploadRing`(3)개를 돌려 씁니다. Staging 버퍼는 `pendingStaging_`에 제출 번호와 함께 보관했다가, 타임라인이 그 번호를 지나면 풀로 돌려보냅니다.

### 4.2 가중치

`NeuralNet::uploadModelParams()`는 정렬된 노드의 `persistent` 슬롯 중 Shape가 있고 Device 버퍼가 없는 `Tensor`를 처리합니다.

1. `requestBuffer(STORAGE | TRANSFER_DST, DEVICE_LOCAL, bytes, bytes)`로 정확한 크기의 버퍼를 확보합니다.
2. Host 데이터가 있으면 `TensorUploader::upload()`로 전송을 기록하고, `clearHostData(true)`로 Host 데이터를 지우고 용량을 반환합니다.
3. 버퍼를 `bindBuffer()`로 연결합니다.

`TensorUploader`는 `uploadChunkSizeMiB` 크기의 Staging 버퍼로 데이터를 나눠 보내고, 가득 찬 청크는 `flush()`해 다시 씁니다. 소멸자에서도 `flush()`하므로 함수가 끝나면 전송이 완료되어 있습니다. 이미 Device 버퍼가 있는 가중치는 다시 올리지 않습니다.

```mermaid
flowchart LR
    H["TensorData<br/>Host 데이터"]
    S["Staging 버퍼<br/>HOST_VISIBLE"]
    D["Device 버퍼<br/>DEVICE_LOCAL"]
    G["GPU 연산"]

    H -->|"CPU memcpy"| S
    S -->|"GPU copyBuffer"| D
    D --> G
```

## 5. 다운로드

GPU가 만든 결과를 CPU에서 읽으려면 반대 방향으로 복사해야 합니다. 이때는 같은 결과를 이미 내려받았는지 확인해 불필요한 전송을 건너뜁니다.

`Tensor::downloadToHost()`는 `lastSubmission_`이 있는 `Tensor`, 즉 모델 실행의 출력에만 씁니다.

1. `hostSyncedAt_ == lastSubmission_`이면 이미 내려받은 결과이므로 바로 반환합니다.
2. `HOST_CACHED | HOST_VISIBLE` Readback 버퍼를 `requestBuffer(TRANSFER_DST, ..., bytes, nextPow2(bytes))`로 받습니다.
3. 다운로드 전용 커맨드 버퍼에 `copyBuffer()`를 기록하고 `submit().wait()`로 완료를 기다립니다.
4. `map()` 뒤 `invalidate()`로 Device 쓰기를 CPU에 보이게 하고 `hostData_`로 복사합니다.
5. `hostSyncedAt_`을 `lastSubmission_`으로 갱신합니다.

이 함수는 Readback 복사 명령의 완료만 기다립니다. 서로 다른 큐나 외부 GPU 작업과 데이터를 공유할 때는 `eva`의 큐 순서와 동기화 계약을 확인합니다.

`getData<T>()`는 `downloadToHost()`를 부른 뒤 `hostData_`를 `const T*`로 돌려줍니다.

## 6. 용도별 흐름

값 설정과 전송이 일어나는 시점은 텐서의 용도에 따라 달라집니다. 가중치, 입력, 중간 결과와 최종 출력이 만들어지고 사용되는 과정을 따라가면 데이터가 언제 이동하고 GPU 버퍼가 얼마나 유지되는지 알 수 있습니다.

### 6.1 가중치

```text
체크포인트에서 Host 데이터 생성
  → 필요하면 Host 전용 연산
  → persistent 슬롯에 대입
  → 첫 실행의 uploadModelParams()에서 Device 버퍼 확보와 전송
  → Host 데이터 제거
  → Device 버퍼 유지
```

`persistent` 슬롯은 명령 기록 뒤에도 초기화되지 않으므로, `TensorData` 참조가 남아 있는 동안 Device 버퍼를 계속 씁니다.

### 6.2 입력

```text
Shape와 Dtype을 정해 생성
  → Setter로 Host 데이터 설정
  → 첫 실행의 prepareInputs()에서 Device 버퍼 확보와 전송
  → Setter로 새 값 설정
  → 다음 실행에서 같은 Device 버퍼로 전송
```

Shape, Device 버퍼, Offset이 그대로면 입력 값이 바뀌어도 커맨드 버퍼를 다시 쓸 수 있습니다.

### 6.3 중간 결과

```text
Node::prepare()에서 출력 Shape 결정
  → recordCommands()에서 BufferPool로 Device 버퍼 확보
  → 다음 노드의 입력 슬롯에 같은 TensorData 전달
  → GPU 명령 기록
  → persistent 이외 슬롯 핸들 초기화
  → 마지막 참조 해제 시 버퍼 반환
```

`output`과 `temporary` 슬롯에 Device 버퍼가 없으면 `requestBuffer(STORAGE | TRANSFER_SRC | TRANSFER_DST, DEVICE_LOCAL, bytes, bytes * 2.5)`로 확보합니다. Shape가 없는 `temporary` 슬롯은 건너뜁니다. 노드의 `run(cmd)`을 기록한 직후 그 노드의 `persistent` 이외 슬롯을 비우므로, 반환된 버퍼는 같은 기록 안의 뒤쪽 노드가 다시 받을 수 있습니다.

### 6.4 최종 출력

출력 경계에 연결된 출력 슬롯은 버퍼를 새로 받기 전에 사용자가 넘긴 출력 `Tensor`를 확인합니다. 그 `Tensor`에 Device 버퍼가 있고, Offset이 0이며, Dtype이 같고, 크기가 충분하면 그 `TensorData`를 그대로 씁니다. 반복 호출에서 같은 출력 `Tensor`를 넘기면 결과가 같은 버퍼에 덮어써지는 이유입니다.

```text
OutputNode::run()이 결과를 cachedOutput_에 보관
  → operator()가 제출 뒤 사용자 출력 Tensor에 핸들 대입
        ├─ CPU에서 사용: downloadToHost() / getData<T>()
        └─ GPU에서 사용: 같은 Device 버퍼를 다음 입력으로 전달
```

## 7. 반환과 재사용

용도마다 버퍼를 유지하는 기간은 달라도, 저장소의 마지막 참조가 사라질 때 풀로 반환하는 과정은 같습니다. 풀은 반환된 버퍼를 보관했다가 조건이 맞는 다음 요청에 다시 제공합니다.

### 7.1 소멸

`Tensor`가 소멸하면 `TensorData`의 참조가 하나 줄어듭니다. 마지막 참조가 사라지면 `TensorData` 소멸자가 `PooledBuffer::release()`를 부릅니다.

```mermaid
sequenceDiagram
    participant T as Tensor
    participant D as TensorData
    participant P as PooledBuffer
    participant B as BufferPool

    T->>D: shared_ptr 참조 해제

    alt 마지막 참조
        D->>P: release()
        P->>B: Device 버퍼 반환
        Note over B: 재사용을 위해 보관
    else 다른 참조 있음
        Note over D: Host 데이터와 Device 버퍼 유지
    end
```

`release()`는 버퍼를 `bufferPool_[usage]`의 여유 목록으로 옮깁니다. **`Tensor` 소멸, 풀 반환, GPU 메모리 해제는 서로 다른 단계입니다.**

### 7.2 BufferPool 재사용 조건

풀에 버퍼가 남아 있어도 새 요청의 크기, 용도와 메모리 속성이 맞아야 재사용할 수 있습니다.

`BufferPool::requestBuffer(usageFlags, reqMemProps, minSize, maxSize)`는 여유 목록에서 다음을 모두 만족하는 버퍼를 찾습니다.

1. 같은 `usageFlags` 그룹에 속합니다.
2. 크기가 `minSize` 이상 `maxSize` 이하입니다. `lower_bound(minSize)`부터 찾습니다.
3. 메모리 속성이 `reqMemProps`를 모두 포함합니다.

찾으면 목록에서 빼서 새 `PooledBuffer`로 돌려주고, 없으면 `device_.createBuffer()`로 만듭니다.

## 8. 비용

같은 저장소를 가리키는 텐서 핸들을 복사할 때와 실제 데이터를 복사할 때의 비용은 다릅니다. CPU에서의 복사, GPU 전송과 완료 대기를 구분하면 다음과 같습니다.

| 동작 | Host 복사 | GPU 전송 | 주요 비용 |
|---|---|---|---|
| `Tensor b = a` | 없음 | 없음 | Shape 복사, 참조 수 증가 |
| `Tensor b = std::move(a)` | 없음 | 없음 | 핸들 이동 |
| `reshape()`, `view()` | 없음 | 없음 | 핸들 생성 |
| `permute()`, `split()`, `concat()` | 있음 | 없음 | Host 할당과 복사 |
| `setFloats()` | 복사 또는 변환 | 없음 | Host 기록, 필요하면 재할당 |
| Host → Device 업로드 | Staging 복사 | 있음 | 전송, 필요하면 Device 버퍼 할당 |
| `downloadToHost()` | Readback 뒤 복사 | 있음 | 전송, 완료 대기, Host 복사 |
| `PooledBuffer::release()` | 없음 | 없음 | 풀 반환 |

`lastSubmission_`의 `NeuralNet*`는 비소유 포인터이므로, 출력을 읽는 동안 그 모델이 살아 있어야 합니다.
