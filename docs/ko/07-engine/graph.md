# 그래프와 실행 경로

이 문서는 `NeuralNet`이 그래프를 연결하고, 정렬하고, 이번 호출에 실행할 노드를 고르는 구현을 설명합니다. 사용자가 보는 동작은 [신경망](../03-usage/neural-net.md)에서 다룹니다.

## 1. 주요 객체와 책임

| 객체 | 책임 |
|---|---|
| `NeuralNet` | 이름별 입력과 출력 경계 관리, 노드 정렬, 활성 입력 선택, 리소스 준비, GPU 명령 기록, 제출, 동기화 |
| `Node` | 이름별 슬롯 정의와 조회, `prepare()`로 연산 준비, `run(cmd)`로 GPU 명령 기록 |
| `NodeSlot` | 슬롯 타입, 소속 노드, 연결된 상대 슬롯 목록, 현재 `Tensor` 값 보관 |
| `InputNode` | 외부 입력을 그래프의 출력 슬롯으로 전달 |
| `OutputNode` | 도달한 그래프 출력을 별도 핸들로 보관하고 도달 여부 기록 |
| `NodeFlow`, `NodeGroup` | `-`와 `/`로 연결을 기술하며, 그룹은 내부 슬롯을 외부 이름으로 노출 |
| `GraphController` | 활성 입력과 Gate 분기에 따라 명령 기록에 포함할 노드 판정 |

`NodeSlot`은 **그래프 연결 위치**이고, `Tensor`는 그 슬롯에 현재 연결된 **데이터 핸들**입니다. `Node::slot(name)`은 `NodeSlot&`를, `Node::operator[]`는 같은 이름 인자로 슬롯의 `Tensor&`를 반환합니다.

## 2. NodeSlot

### 2.1 구성

```cpp
class NodeSlot {
public:
    enum Type { input, output, temporary, persistent, none };

private:
    Type type_;                          // 슬롯의 역할
    Node& parent_;                       // 소속 노드
    std::vector<NodeSlot*> connections_; // 연결된 상대 슬롯 (비소유 포인터)
    Tensor value_;                       // 슬롯의 현재 Tensor 핸들
};
```

슬롯은 `Node` 파생 클래스의 생성자에서 `addSlot(name, type)`으로 추가합니다. 같은 이름의 슬롯을 다시 추가하면 `try_emplace`에 의해 중복 생성되지 않습니다. `slot()`과 `operator[]`는 해당 이름이 없으면 `std::map::at()`의 예외를 발생시킵니다.

### 2.2 공통 규칙

- **연결 가능 조합**: `NodeSlot::connect(a, b)`는 `a.type() == output`이고 `b.type() == input`인 경우만 허용합니다.
- **버퍼와 슬롯은 별개**: 슬롯은 `Tensor` 핸들을 담습니다. `input`과 `output` 연결은 데이터 복사가 아닌 핸들 전달입니다.
- **기록 후 정리**: `persistent`를 제외한 슬롯 값은 실행 명령을 기록한 뒤 초기화됩니다. 최종 출력은 `OutputNode::cachedOutput_`에 따로 보관됩니다.
- **비활성 노드**: 실행에서 제외된 노드의 슬롯도 `persistent`를 제외하고 초기화됩니다.

## 3. 연결

### 3.1 입력과 출력 경계

`NeuralNet::input(name)`은 이름별 `InputNode`를, `NeuralNet::output(name)`은 이름별 `OutputNode`를 반환합니다. 내부적으로 `std::map::try_emplace()`를 사용하므로 처음 호출할 때 생성하고, 같은 이름을 다시 부르면 기존 경계를 반환합니다.

`InputNode`에는 `in0`(`input`)과 `out0`(`output`) 슬롯이 있고, `OutputNode`에는 `in0`(`input`) 슬롯만 있습니다.

외부 입력은 해당 `InputNode`의 `in0`에 대입되고, `InputNode::prepare()`에서 `out0`으로 전달됩니다. 일반 노드 사이에서는 출력 슬롯의 값이 연결된 입력 슬롯으로 전파됩니다. `OutputNode::run()`은 도달한 `in0` 값을 `cachedOutput_`에 옮기고 `reached_`를 표시합니다.

### 3.2 `NodeSlot::connect()`와 해제

연결의 최종 동작은 `NodeSlot::connect(a, b)`입니다.

```cpp
NodeSlot::connect(producer.slot("out0"), consumer.slot("in0"));
NodeSlot::disconnect(producer.slot("out0"), consumer.slot("in0"));
```

`connect()`는 슬롯 타입을 검사하고 양쪽 `connections_`에 상대 `NodeSlot*`를 저장합니다. 같은 방향의 중복 연결은 추가하지 않습니다. `disconnect()`는 양쪽 목록에서 상대 포인터를 제거합니다. 두 함수 모두 그래프 재분석이나 커맨드 버퍼 재기록 플래그를 갱신하지 않습니다.

### 3.3 `-`와 `/` 연산자

`graph-flow.h`의 `NodeFlow`는 연결할 노드와 기본 슬롯 이름을 임시로 보관합니다. `-`는 왼쪽의 출력 슬롯을 오른쪽의 입력 슬롯에 연결하며, 기본 이름은 `out0`과 `in0`입니다. `/`는 기본 슬롯 대신 지정한 슬롯을 선택합니다.

`NodeGroup`은 `defineSlot("groupName", member.slot("slotName"))`으로 멤버 슬롯의 **포인터**를 공개합니다. 또한 `std::optional<Node 파생형>`과 `std::optional<NodeGroup 파생형>`이 비어 있을 때 해당 연결 지점을 건너뜁니다.

### 3.4 포인터와 객체 수명

`connections_`, `sortedNodes_`, `NodeGroup`에 노출한 슬롯은 소유권이 없는 포인터를 사용합니다. 노드나 슬롯의 주소가 바뀌거나 해당 객체가 소멸하면 연결 정보가 무효화될 수 있습니다.

`Node` 생성자는 `NeuralNet::current()`로 현재 `NeuralNet`의 비소유 포인터를 보관합니다. `NeuralNet` 생성자는 thread-local `currentNet_`을 설정하지만, 소멸자는 이를 초기화하지 않습니다. 모델이 소멸한 뒤 이 포인터를 참조하면 안 됩니다.

## 4. 그래프 정렬

`NeuralNet::sortNodes()`는 **모든 입력 경계**를 시작점으로 각 노드의 `output` 슬롯 연결을 DFS로 추적합니다. 도달한 노드와 간선을 대상으로 진입 차수를 계산하고 **Kahn 알고리즘**으로 위상 정렬하여 `sortedNodes_`에 저장합니다. 정렬된 노드 수와 방문한 노드 수가 다르면 사이클 오류를 발생시킵니다.

정렬 대상은 출력 경계에서 역으로 추적한 최소 부분 그래프가 아니라 **입력 경계에서 도달 가능한 모든 노드**입니다. 위상 정렬 뒤에는 `GraphController::build(sortedNodes_, totalInputs)`를 수행하고, Gate 합류가 아닌 입력 슬롯의 다중 생산자를 검사합니다.

구조 분석, 파라미터 준비, 커맨드 버퍼 기록은 서로 다른 단계입니다.

### 4.1 정렬 시점

`needToRebuildGraph_`의 초기값은 `true`이며, 첫 실행에서 `sortNodes()`를 호출한 뒤 `false`로 바뀝니다. 연결 변경을 감지해 이 플래그를 다시 `true`로 만드는 경로는 없습니다.

`sortNodes()`는 공개 함수이지만 직접 호출해도 리소스와 명령의 무효화가 함께 처리되지는 않습니다. `invalidateCommandBuffer()`는 기존 그래프에 대한 명령 재기록만 요청합니다.

## 5. 실행 경로 선택

`GraphController::build()`는 정렬된 그래프를 읽고, 각 노드에 도달하는 Gate 가지와 그 노드를 실행하기 위한 **최소 활성 입력 조합**을 계산합니다. Gate 수와 입력 경계 수는 각각 최대 64개입니다.

커맨드 버퍼를 기록할 때 `beginRecord(activeInputs)`는 현재 Gate의 `isOpen()` 상태와 이번에 제공된 입력 집합을 반영합니다. 각 노드에 대해 `hasNeedsFed(nodeIdx)`가 `true`인 경우에만 `prepare()`와 `run(cmd)`가 호출됩니다. 활성 경로에 포함되지 않은 노드는 명령 기록에서 빠집니다.

입력 슬롯에 생산자 연결이 전혀 없으면 그 슬롯은 `GraphController`의 입력 의존성 조합에서 제외됩니다.

## 6. 호출 한 번의 순서

`NeuralNet::operator()`(`neural-net.h`)는 다음 순서로 동작합니다.

1. 입력 이름마다 `InputNode`를 찾아 `in0`에 대입합니다. 활성 입력 목록이 이전 호출과 다르면 재기록을 표시합니다.
2. `syncPrev`이면 `sync()`로 이전 제출의 완료를 기다립니다.
3. `prepareInputs()`로 활성 입력을 업로드합니다.
4. 기록 조건을 비교해 바뀌었으면 재기록을 표시합니다(6.1).
5. `needToRebuildGraph_`이면 `sortNodes()`를 부르고 `needToUploadParams_`를 켭니다. 첫 호출에서만 일어납니다.
6. `needToUploadParams_`이면 `uploadModelParams()`를 부르고 재기록을 표시합니다.
7. 재기록이 표시됐으면 `recordCommands(outputs)`를 부릅니다. 이 함수는 시작할 때 `sync()`합니다.
8. 커맨드 버퍼를 큐에 제출하고 타임라인 값 `++submitCount_`를 signal로 겁니다.
9. 도달한 출력 경계의 `cachedOutput_`에 `lastSubmission_ = {this, submitCount_}`를 기록하고, 요청한 출력 포인터에 대입합니다. 도달하지 못한 출력에는 빈 `Tensor`를 대입합니다.

`syncPrev = false`는 2번만 건너뜁니다. 7번의 `sync()`와, 입력 업로드 커맨드 버퍼를 돌려 쓸 때의 타임라인 대기는 그대로 일어납니다.

`uploadModelParams()`는 정렬된 모든 노드의 `persistent` 슬롯을 처리하므로, 현재 Gate에서 선택되지 않은 가지의 가중치도 첫 호출에 올라갑니다.

### 6.1 재기록 판단 기준

| 바뀌는 것 | 비교 대상 |
|---|---|
| 활성 입력 목록 | 이전 `activeInputs_` |
| 입력 형상 | `InputNode::recordedShape_` |
| 입력 GPU 버퍼 | `InputNode::recordedInputBuffer_` |
| 입력 오프셋 | `InputNode::recordedInputBaseOffset_` |
| 출력 저장소 | 요청 출력 `Tensor`의 `data_`와 `cachedOutput_.data_` |
| 프로파일 태그 | `setProfileTag()`, `clearProfileTags()`가 직접 무효화 |
| Gate 선택 | `Gate::setOpen()`이 상태가 바뀌면 `invalidateCommandBuffer()` 호출 |
| 명시적 요청 | `invalidateCommandBuffer()` |
| 가중치 준비 | `uploadModelParams()` 직후 |

`InputNode::prepare()`가 기록할 때 형상, 버퍼, 오프셋을 `recorded*_`에 저장합니다. 입력 값은 비교하지 않습니다.

### 6.2 단계별 함수

| 단계 | 핵심 함수 | 그래프와 슬롯에 대한 동작 |
|---|---|---|
| 그래프 분석 | `sortNodes()` | 입력에서 도달 가능한 노드를 정렬하고 제어 정보 구축 |
| 입력 준비 | `prepareInputs()` | 이번에 활성화된 외부 입력을 GPU에서 쓸 수 있도록 준비 |
| 파라미터 준비 | `uploadModelParams()` | 정렬된 노드의 `persistent` 슬롯 검사와 초기 GPU 버퍼 준비 |
| 명령 기록 | `recordCommands()` | 노드 선택, `prepare()`, 출력 연결과 임시 버퍼 준비, `run(cmd)` |
| 기록 후 정리 | `recordCommands()` 내부 | `persistent` 이외 슬롯 핸들 초기화. 최종 출력은 별도 캐시 |
| 실행 제출 | `operator()` | GPU 큐에 커맨드 버퍼 제출, 요청된 출력 핸들 대입 |
| 완료 대기 | `sync()` | 해당 `NeuralNet`에서 제출한 GPU 작업 완료 대기 |

사용자가 보는 재기록 조건은 [신경망: 다시 기록하는 조건](../03-usage/neural-net.md#71-다시-기록하는-조건)에 있습니다.
