# 모델 기여 규칙

공식 저장소에 모델을 제출할 때 지키는 규칙입니다. 모델, 로더와 데모를 배치하고 빌드한 뒤 재현 가능한 검증 결과를 PR에 기록합니다. 구현 방법은 [커스텀 모델 작성](../05-build/models.md)에서 다룹니다.

## 1. 파일 배치

모델은 `models/<impl>/<모델명>/`에 둡니다. `<impl>`은 정식 구현이면 `production`, 아직 진행 중이면 `experimental`입니다. 새 모델은 `models/experimental/<모델명>/`에서 시작합니다.

| 파일 | 역할 |
|---|---|
| **`models/<impl>/<모델명>/net.h`** | 모델 - 전체 그래프, 모델 설정, 입출력, 실행 상태 |
| **`models/<impl>/<모델명>/<배포명>-weights.h`** | 체크포인트 로더 - 체크포인트를 읽고 가중치 슬롯에 할당 |
| **`models/<impl>/<모델명>/demo.cpp`** | 실행 예제 - 입력 준비, 모델 실행, 출력 확인 |
| `models/<impl>/<모델명>/CMakeLists.txt` | 실행 예제의 빌드 타깃 |
| `models/<impl>/<모델명>/groups/*.h` | 모델 전용 블록을 `Node`와 그룹으로 조합할 때 추가 |
| `models/<impl>/<모델명>/nodes/*.h` | 기존 `Node`로 필요한 동작을 구현할 수 없을 때 추가 |
| `models/<impl>/<모델명>/shaders/*.comp` | 새 GPU 계산이 필요할 때 추가 |
| `data/ckpts/<모델명>/<배포명>/` | 체크포인트 기본 저장 경로 |
| `data/ckpts/<모델명>/<배포명>/<크기>/` | 크기별 체크포인트 경로 (예: `data/ckpts/gpt2/openai/124M/`) |
| `data/tokenizers/<모델명>/` | 토크나이저 파일 |
| `data/images/` | 입력 이미지 |

원본 체크포인트가 `.safetensors`가 아니면 지원 형식으로 바꾸는 스크립트를 함께 제공합니다. 파일 이름은 `<배포명>-weights-convertor.py`로 정하고 모델 폴더에 둡니다. 크기별 체크포인트는 표의 하위 폴더로 구분합니다.

GPT-2는 모델 이름으로 `gpt2`, 체크포인트 배포명으로 `openai`를 사용합니다.

<a id="4-코드와-주석-작성-규칙"></a>

## 2. 모델 선언과 주석 작성

| 항목 | 규칙 |
|---|---|
| 코드 형식 | [코드 컨벤션](workflow.md#5-코드-컨벤션)을 따릅니다. |
| 모델과 그룹 | 모델은 `model::<impl>::<모델명>`, 모델 전용 그룹은 그 아래 `group` 네임스페이스에 둡니다. `struct`를 사용해 모델은 `vai::NeuralNet`, 그룹은 `vai::NodeGroup`을 `public`으로 상속합니다. |
| 모델 이름 | 모델 구조체 이름은 `Net`으로 고정합니다. `model::production::gpt2::Net`, `model::production::llama3::Net`처럼 네임스페이스로 구분합니다. 사용하는 코드에서는 `namespace gpt2 = model::production::gpt2;`처럼 별칭으로 줄여 씁니다. |
| 헤더 스탬프 | 파일 상단에 `/* === ... === */` 형식의 블록 주석을 둡니다. 첫 항목은 `Written by`입니다. |
| 모델 스탬프 | `Model`에 모델 이름과 지원 크기를 적습니다. |
| 로더 스탬프 | `Checkpoint`에 출처, 저장 경로, 필요한 변환 방법을 적습니다. |
| 데모 스탬프 | `Task`에 실행 목적을 적습니다. `Assets`에 필요한 외부 파일의 경로와 출처를 적습니다. |
| 체크포인트 | 다운로드 방법을 제공합니다. 저장소에 포함할 파일은 배포 조건을 확인하고 `.gitignore`에 예외를 등록합니다. |

**모델과 그룹의 선언**

타입, 함수와 변수의 이름 및 중괄호 위치는 [코드 컨벤션](workflow.md#5-코드-컨벤션)을 따릅니다.

다음은 `net.h`의 작성 형식을 보여주는 예제입니다. `Node` 구성과 생성자는 생략했습니다. `model_name`과 주석의 모델명과 작성자 이메일은 기여자의 정보로 바꾸면 됩니다. 이때 구조체 이름 `Net`은 유지합니다.

```cpp
/*=============================================================================
  Written by   contributor@example.com
  Model        <모델명> (<지원 크기>)
=============================================================================*/

namespace model::experimental::model_name {

namespace group {

struct Block : public vai::NodeGroup
{
    // ...
};

}   // namespace group

struct Net : public vai::NeuralNet
{
    uint32_t nBlocks = 0;

    void resetState()
    {
        // ...
    }

    // ...
};

}   // namespace model::experimental::model_name
```

**체크포인트 로더의 주석**

체크포인트 로더 상단에는 다운로드 출처와 저장 경로를 적습니다. 변환이 필요하면 원본 경로와 변환 방법도 적습니다. 다음은 변환이 필요한 체크포인트의 작성 예시입니다.

```cpp
/*=============================================================================
  Written by   contributor@example.com
  Checkpoint   Each tier reads data/ckpts/yolox/megvii/<tierName>/model.safetensors.
               Megvii ships PyTorch checkpoints in the official YOLOX release:
                 download   github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0
                              -> data/ckpts/yolox/megvii/<tierName>/model.pth
                 convert    megvii-weights-convertor.py
                              -> data/ckpts/yolox/megvii/<tierName>/model.safetensors
=============================================================================*/
```

**데모의 주석**

`Task`에는 실행 목적을 적습니다. `Assets`에는 필요한 외부 파일의 저장 경로를 먼저 적고, 다음 줄에 출처를 적습니다. 저장소에 포함된 파일이면 그 사실을 적습니다.

```cpp
/*=============================================================================
  Written by   contributor@example.com
  Task         GPT-2 — completes one prompt.
  Assets       data/tokenizers/gpt2/tokenizer.json
                 from  huggingface.co/openai-community/gpt2
=============================================================================*/
```

<a id="3-빌드와-검증-기록"></a>

## 3. 데모 빌드와 실행

<a id="2-실행-타겟-등록"></a>

### 3.1 실행 타깃 등록

`models/<impl>/<모델명>/CMakeLists.txt`에 실행 타깃을 등록합니다.
타깃 이름은 `demo-<모델명>`으로 정합니다.

다음은 [GPT-2 빌드 구성](../../../models/production/gpt2/CMakeLists.txt)입니다.

```cmake
cmake_minimum_required(VERSION 3.20)

project(demo-gpt2)

# demo-gpt2 — one-prompt completion with timings
add_executable(${PROJECT_NAME}
    demo.cpp
)
```

이 파일은 따로 등록하지 않아도 됩니다. [모델 빌드 설정](../../../models/CMakeLists.txt)이 `models/<impl>/<모델명>/CMakeLists.txt`를 모두 찾아 빌드에 포함하고, `vAi`를 링크합니다.
모델 전용 헤더는 사용하는 파일에 포함합니다.

대화처럼 데모와 다른 작업을 보여주는 프로그램은 `examples/<작업>-<모델명>/`에 둡니다. (예: `examples/chat-llama3/`.)

전용 커널이 있으면 실행 타깃에 `add_dependencies(${PROJECT_NAME} <impl>-<모델명>-shaders)`를 추가합니다. 모델 빌드 설정이 `models/<impl>/<모델명>/shaders/*.comp`를 수집해 이 셰이더 타깃을 만듭니다. 그리고 컴파일된 커널의 경로는 `<IMPL>_<MODEL>_SHADER_OUTPUT_DIR` 매크로로 전달됩니다.

[YOLOX 빌드 구성](../../../models/experimental/yolox/CMakeLists.txt)이 그 예입니다.

`Node`에서 이 경로를 사용하는 방법은 [노드 기여 규칙](nodes.md#3-커널-빌드-연결)에서 다룹니다.

### 3.2 데모 실행

빌드 환경은 [빠른 실행](../02-quickstart.md)에 따라 준비합니다. 모델 데모는 `VAI_BUILD_MODEL_DEMO`의 기본 설정에서 빌드에 포함됩니다. 저장소 루트에서 다음 명령을 실행합니다. 새 모델을 추가했다면 `demo-gpt2`를 해당 모델의 타깃 이름으로 바꿉니다.

```bash
cmake -S . -B build
cmake --build build --target demo-gpt2 --config Release
./build/bin/demo-gpt2
```

## 4. 검증 결과와 PR 제출물

[기준 구현과 결과 비교](../05-build/models.md#7-기준-구현과-결과-비교하기)에 따라 기준 출력과 비교한 뒤, PR에 다음을 적습니다.

- 비교에 사용한 입력, dtype, 허용 오차, 결과
- 다른 기여자가 재현할 수 있는 다운로드, 변환, 빌드, 실행 방법

[파일 배치](#1-파일-배치)에 따라 필요한 모델, 로더, 데모와 빌드 설정을 제출합니다. 체크포인트 변환이 필요하면 변환 스크립트도 포함합니다. 제출 전 공통 항목은 [PR 올리기 전 확인](workflow.md#63-pr-올리기-전-확인)에서 확인합니다.
