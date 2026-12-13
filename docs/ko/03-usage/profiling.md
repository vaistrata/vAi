# 프로파일링

vAi는 각 노드의 GPU 실행 시간을 측정할 수 있습니다. 노드의 `run()` 앞뒤에 타임스탬프를 기록하고, forward가 끝난 뒤 그 값을 읽어 누적합니다.

## 1. 프로파일링 활성화

태그는 모델 넷이 `defineProfileTags<"이름">()` 특수화로 정합니다. 노드에 태그를 다는 곳은 여기뿐입니다.

```cpp
struct Net : public vai::NeuralNet
{
    ...

    template <vai::FixedString Name>
    void defineProfileTags(vai::ProfileTagger& tag) = delete;
};

template <>
inline void Net::defineProfileTags<"profile0">(vai::ProfileTagger& tag)
{
    for (auto& b : decoder.blocks)
        tag(b.mhAttn.attn, "Attn");
}
```

제공 모델은 특수화를 `profile.h`에 두므로, `enableProfile()`을 부르는 파일이 이를 포함해야 합니다.

`enableProfile()`을 호출하면 `"profile0"`의 태그가 노드에 달리고 프로파일링이 켜집니다. 호출하지 않으면 추가 비용이 없습니다.

```cpp
net.enableProfile();
```


## 2. 같은 태그는 합쳐진다

같은 태그를 단 노드의 시간은 하나로 합산됩니다.

```cpp
for (auto& b : decoder.blocks)
{
    tag(b.norm1, "LayerNorm");
    tag(b.norm2, "LayerNorm");
}
```

블록이 12개라면 총 24개 노드의 시간이 `LayerNorm` 한 줄에 모입니다.

태그에 `.`을 넣으면 계층으로 묶을 수 있습니다.

```cpp
tag(b.mhAttn.projQKV, "Linear.[768x2304]");
tag(b.mhAttn.projOut, "Linear.[768x768]");
```

이 경우 `Linear` 아래에 형상별 시간이 나뉘며, 부모에는 그 아래 항목의 시간이 합산됩니다.

## 3. 여러 forward는 평균으로 누적된다

forward가 끝날 때마다 측정값이 누적되고, `printProfile()`은 지금까지 기록된 forward의 평균을 출력합니다.

```cpp
for (int i = 0; i < 5; ++i)   // 워밍업
    net(inDict);

net.resetProfileRecords();   // 워밍업 기록을 버린다

for (int i = 0; i < 10; ++i)
    net(inDict);

net.printProfile();          // 10회 평균
```

초기 실행에는 셰이더 컴파일이나 버퍼 준비 같은 일회성 비용이 섞일 수 있으므로, 워밍업 뒤에 측정합니다. `resetProfileRecords()`는 지금까지 누적된 기록을 모두 지우고 다시 측정할 때 사용합니다.

## 4. 출력과 기록 리셋

```text
=== Per-node GPU profile (avg over 10 iters) ===
  ├── Conv1x1bn                 :  28.1411 ms  (15.05%)  ██████
  │   ├── [1024x256@80]         :   3.5974 ms  ( 1.92%)  █
  │   └── [1280x512@40]         :   4.7626 ms  ( 2.55%)  █
  ├── Conv3x3s1                 : 129.6934 ms  (69.36%)  ████████████████████████████
  OTHER (untagged)              :   6.1002 ms  ( 3.25%)
  TOTAL (full forward)          : 187.5394 ms
```

| 항목      | 의미                     |
| ------- | ---------------------- |
| `ms`    | forward 한 번당 평균 GPU 시간 |
| `%`     | `TOTAL` 대비 비율          |
| `TOTAL` | 전체 forward의 GPU 시간     |
| `OTHER` | 태그가 붙지 않은 구간의 시간       |

`OTHER`가 크면 아직 태그를 달지 않은 구간에서 시간을 많이 씁니다.

`printProfile()`은 기본적으로 출력한 뒤 누적 기록을 초기화합니다. 기록을 유지한 채 중간 결과만 확인하려면 `printProfile(false)`를 사용합니다.

기본 동작을 이용하면 prefill과 decode처럼 같은 태그 구성의 두 구간을 간단히 나눠 측정할 수 있습니다.

```cpp
net(inDict);
net.printProfile();          // prefill 출력 후 기록 초기화

for (int i = 0; i < maxNewTokens; ++i)
    net(inDict);

net.printProfile();          // decode 구간만 출력
```

첫 번째 출력과 함께 기록이 초기화되므로, 두 번째 출력에는 decode에서 새로 누적된 기록만 포함됩니다.

## 5. 프로파일 골라 켜기

특수화를 이름별로 여러 개 두고 `enableProfile<"이름">()`으로 골라 켭니다. 특수화가 없는 이름은 컴파일 오류입니다.

```cpp
net.enableProfile<"profile1">();   // defineProfileTags<"profile1">()의 태그로 측정
```

`disableProfile()`은 모든 태그를 떼어 프로파일링을 끕니다.

측정 도중 호출해도 됩니다. 바뀐 태그는 다음 forward에서 커맨드 버퍼를 다시 기록할 때 반영됩니다.

태그 구성이 바뀌면 기존 기록은 초기화됩니다. 측정 대상이 서로 다른 값을 하나의 평균에 섞지 않기 위해서입니다.

## 6. 값으로 읽기

출력하지 않고 특정 태그의 평균 GPU 시간만 숫자로 읽을 수도 있습니다.

```cpp
double ms = net.getGpuTimeMs("Linear.[768x2304]");
```

`getGpuTimeMs()`는 `.`을 계층으로 해석하지 않고 태그 전체를 하나의 이름으로 찾습니다. 계층형 태그를 사용했다면 `"Linear"`가 아니라 `"Linear.[768x2304]"`처럼 정확한 전체 태그를 넘겨야 합니다.

해당 태그가 없거나 아직 기록된 forward가 없다면 `0.0`을 반환합니다.

## 7. 알아둘 점

`printProfile()`, `getGpuTimeMs()`, `resetProfileRecords()`는 GPU 타임스탬프를 읽기 위해 내부에서 이전 forward의 완료를 기다립니다. 측정 루프 안에서 매번 호출하면 실행이 직렬화될 수 있으므로 가능하면 루프 밖에서 호출합니다.

프로파일링 중에는 태그가 붙은 노드의 앞뒤에 타임스탬프 명령이 추가됩니다. 측정 단위는 노드까지이며, 한 노드가 여러 커널을 디스패치해도 전체를 한 구간으로 측정합니다.

## 8. API 정리

| API                                         | 역할                      |
| ------------------------------------------- | ----------------------- |
| `Net::defineProfileTags<Name>(tag)`         | 모델 넷이 이름별로 특수화해 태그 지정 |
| `NeuralNet::enableProfile<Name>()`          | 그 이름의 태그를 달아 프로파일링 켜기. 기본 이름은 `"profile0"` |
| `NeuralNet::disableProfile()`               | 모든 태그 제거                |
| `NeuralNet::resetProfileRecords()`          | 누적 기록 초기화               |
| `NeuralNet::printProfile(withResetRecords)` | 평균 출력. 기본값은 출력 후 기록 초기화 |
| `NeuralNet::getGpuTimeMs(tag)`              | 특정 태그의 평균 GPU 시간 반환     |
