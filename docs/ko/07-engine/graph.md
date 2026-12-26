# 그래프와 실행 경로

이 문서는 노드의 연결 정보를 저장하고, 그 연결에서 실행 순서와 실행할 노드를 결정하는 내부 구현을 설명합니다.

그래프 분석과 GPU 명령 기록에는 두 가지 판단이 필요합니다. 먼저 어떤 노드가 다른 노드보다 앞서야 하는지 정하고, 명령을 기록할 때는 주어진 입력과 Gate 상태로 실행할 수 있는 노드를 고릅니다.

## 1. 주요 객체와 책임

모델 호출은 `NeuralNet`에서 시작하지만, 연결 정보를 보관하고 실행 경로를 고르는 일은 아래 객체가 나눠 맡습니다.

| 객체 | 책임 |
|---|---|
| `NeuralNet` | 이름별 입력과 출력 경계 관리, 노드 정렬, 활성 입력 선택, 리소스 준비, GPU 명령 기록, 제출, 동기화 |
| `Node` | 이름별 슬롯 정의와 조회, `prepare()`로 연산 준비, `run(cmd)`로 GPU 명령 기록 |
| `NodeSlot` | 소속 노드와, 연결된 슬롯들이 공유하는 `Wire`(현재 `Tensor` 값과 연결 정보) 보관 |
| `InputNode` | 외부 입력을 그래프의 출력 슬롯으로 전달 |
| `OutputNode` | 도달한 그래프 출력을 `cachedOutput_`에 별도 핸들로 보관 |
| `NodeFlow`, `NodeGroup` | `-`와 `/`로 연결을 기술하며, 그룹은 내부 슬롯을 외부 이름으로 노출 |
| `GraphController` | 활성 입력과 Gate 분기에 따라 명령 기록에 포함할 노드 판정 |

## 2. NodeSlot

`NodeSlot`은 그래프의 연결 위치이고, `Tensor`는 그 슬롯에 현재 담긴 데이터 핸들입니다. `Node::slot(name)`은 `NodeSlot&`를, `Node::operator[]`는 같은 이름 인자로 슬롯의 `Tensor&`를 반환합니다.

### 2.1 구성

```cpp
class NodeSlot {
    struct Wire {
        Tensor tensor;                    // 연결된 슬롯들이 함께 보는 Tensor 핸들
        NodeSlot* from = nullptr;         // 값을 내보내는 슬롯
        std::vector<NodeSlot*> to;        // 값을 받는 슬롯들
        const Node* lastUser = nullptr;   // 이 노드의 기록 뒤 tensor를 비움. nullptr이면 남김
    };

    Node& parent_;                        // 소속 노드
    std::shared_ptr<Wire> wire_;          // 연결된 슬롯들은 같은 Wire를 가리킴
};
```

연결하지 않은 슬롯은 자기만의 `Wire`를 갖습니다.

슬롯은 `Node` 파생 클래스의 생성자에서 `addSlot(name)`으로 추가합니다. 같은 이름의 슬롯을 다시 추가해도 `try_emplace`를 쓰므로 중복 생성되지 않습니다. `slot()`과 `operator[]`는 해당 이름이 없으면 `std::map::at()`의 예외를 발생시킵니다.

`fromSlot()`은 이 슬롯에 값을 주는 슬롯을 돌려주며, 없으면 `nullptr`입니다. `toSlots()`는 이 슬롯이 값을 주는 슬롯들을 돌려줍니다. 정렬과 실행 경로 판정은 이 방향을 기준으로 동작합니다.

### 2.2 공통 규칙

- **연결 검사**: `NodeSlot::connect(a, b)`는 슬롯의 역할을 검사하지 않습니다. 값은 `a`에서 `b`로 흐릅니다. 한 입력 슬롯에 출력을 둘 이상 연결하면 예외가 발생합니다.
- **슬롯 값**: 연결된 슬롯들은 `Tensor` 핸들 하나를 공유합니다. 노드가 출력 슬롯에 준비한 텐서는 연결된 입력 슬롯에서 바로 보입니다.

## 3. 연결

### 3.1 입력과 출력 경계

`NeuralNet::input(name)`은 이름별 `InputNode`를, `NeuralNet::output(name)`은 이름별 `OutputNode`를 반환합니다. 내부적으로 `std::map::try_emplace()`를 사용하므로 처음 호출할 때 생성하고, 같은 이름을 다시 부르면 기존 경계를 반환합니다.

`InputNode`에는 `in0`과 `out0` 슬롯이 있고, `OutputNode`에는 `in0` 슬롯만 있습니다.

외부 입력은 해당 `InputNode`의 `in0`에 대입되고, `InputNode::prepare()`에서 `out0`으로 전달됩니다. 그 뒤로는 연결된 슬롯이 같은 `Tensor`를 봅니다. `OutputNode::prepare()`는 도달한 `in0`의 핸들을 `cachedOutput_`에 복사해 다음 기록까지 보관합니다. 기록이 도달하지 않은 출력은 `cachedOutput_`이 비어 있습니다.

### 3.2 `NodeSlot::connect()`와 해제

모델 내부에서는 한 노드의 출력 슬롯을 다음 노드의 입력 슬롯에 연결합니다. 양쪽 슬롯에 연결 정보를 남기는 함수가 `NodeSlot::connect(a, b)`입니다.

```cpp
NodeSlot::connect(producer.slot("out0"), consumer.slot("in0"));
NodeSlot::disconnect(producer.slot("out0"), consumer.slot("in0"));
```

`connect(a, b)`는 `b`가 `a`의 `Wire`를 가리키게 하고, 그 `Wire`의 `from`과 `to`에 두 슬롯을 기록합니다. 같은 방향의 중복 연결은 추가하지 않습니다. `disconnect(a, b)`는 `to`에서 `b`를 빼고 `b`에 새 `Wire`를 줍니다. 두 함수 모두 그래프 재분석이나 커맨드 버퍼 재기록 플래그를 갱신하지 않습니다.

### 3.3 `-`와 `/` 연산자

모델 코드에서 쓰는 연결 연산자도 최종적으로 `NodeSlot::connect()`를 호출합니다.

`graph-flow.h`의 `NodeFlow`는 연결할 노드와 기본 슬롯 이름을 임시로 보관합니다. `-`는 왼쪽의 출력 슬롯을 오른쪽의 입력 슬롯에 연결하며, 기본 이름은 `out0`과 `in0`입니다. `/`는 기본 슬롯 대신 지정한 슬롯을 선택합니다.

`NodeGroup`은 `defineSlot("groupName", member.slot("slotName"))`으로 멤버 슬롯의 **포인터**를 공개합니다. 또한 `std::optional<Node 파생형>`과 `std::optional<NodeGroup 파생형>`이 비어 있을 때 해당 연결 지점을 건너뜁니다.

### 3.4 포인터와 객체 수명

`sortedNodes_`와 `NodeGroup`에 노출한 슬롯은 소유권이 없는 포인터를 사용합니다. 노드나 슬롯의 주소가 바뀌거나 해당 객체가 소멸하면 이 정보가 무효화될 수 있습니다. `Wire`는 연결된 슬롯들이 함께 소유하고, 슬롯이 소멸하면 소멸자가 그 슬롯의 연결을 끊습니다.

`Node` 생성자는 `NeuralNet::current()`로 현재 `NeuralNet`의 비소유 포인터를 보관합니다. `NeuralNet` 생성자는 thread-local `currentNet_`을 설정하지만, 소멸자는 이를 초기화하지 않습니다. 모델이 소멸한 뒤 이 포인터를 참조하면 안 됩니다.

## 4. 그래프 정렬

슬롯을 연결하면 텐서를 주고받을 상대가 정해집니다. 명령을 기록할 때는 입력을 만드는 노드를 그 입력을 사용하는 노드보다 먼저 처리해야 합니다. `sortNodes()`는 연결 정보를 따라 이 순서를 정합니다.

`NeuralNet::sortNodes()`는 **모든 입력 경계**를 시작점으로 각 슬롯의 나가는 연결(`toSlots()`)을 DFS로 추적합니다. 도달한 노드와 간선을 대상으로 진입 차수를 계산하고 **Kahn 알고리즘**으로 위상 정렬하여 `sortedNodes_`에 저장합니다. 정렬된 노드 수와 방문한 노드 수가 다르면 사이클 오류를 발생시킵니다.

정렬 대상은 출력에 쓰이는지와 관계없이 입력 경계에서 도달할 수 있는 모든 노드입니다. 위상 정렬 뒤에는 `GraphController::build(sortedNodes_, totalInputs)`를 수행합니다.

`sortNodes()`는 구조만 분석하고, 가중치 준비와 커맨드 버퍼 기록은 뒤 단계에서 따로 합니다.

### 4.1 정렬 시점

`needToRebuildGraph_`의 초기값은 `true`이며, 첫 실행에서 `sortNodes()`를 호출한 뒤 `false`로 바뀝니다. 연결 변경을 감지해 이 플래그를 다시 `true`로 만드는 경로는 없습니다.

`sortNodes()`는 공개 함수이지만 직접 호출해도 리소스와 명령의 무효화가 함께 처리되지는 않습니다. `invalidateCommandBuffer()`는 정렬은 그대로 두고 명령 재기록만 요청합니다.

## 5. 실행 경로 선택

정렬된 목록에는 모델 입력에서 도달할 수 있는 모든 노드가 들어 있습니다. 이 중 이번 기록에 포함할 노드는 주어진 입력과 Gate 상태에 따라 달라집니다. `GraphController`가 이 선택을 담당합니다.

`GraphController::build()`는 정렬된 그래프를 읽고, 각 노드에 도달하는 Gate 가지와 그 노드를 실행하기 위한 **최소 활성 입력 조합**을 계산합니다. Gate 수와 입력 경계 수는 각각 최대 64개입니다.

커맨드 버퍼를 기록할 때 `beginRecord()`는 현재 Gate의 `isOpen()` 상태와, 입력 노드의 `in0`에 텐서가 있는지를 반영합니다. `hasNeedsFed(nodeIdx)`가 `true`인 노드에서만 `prepare()`와 `run(cmd)`를 호출합니다.

입력 슬롯에 생산자 연결이 전혀 없으면 그 슬롯은 `GraphController`의 입력 의존성 조합에서 제외됩니다.

<a id="6-호출-한-번의-순서"></a>
<a id="61-재기록-판단-기준"></a>
<a id="61-gpu-명령을-다시-기록하는-조건"></a>
<a id="62-단계별-함수"></a>
<a id="62-실행을-담당하는-내부-함수"></a>

그래프 분석과 경로 선택이 호출 과정에서 사용되는 시점은 [실행 흐름: 단계별 동작](execution-pipeline.md#2-단일-호출의-단계별-동작), 기존 명령을 다시 기록하는 기준은 [재기록 조건](execution-pipeline.md#32-명령을-다시-기록하는-조건)에서 설명합니다.
